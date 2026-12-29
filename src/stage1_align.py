"""Stage 1: Fast mmap-INT8 MMS_FA forced alignment with silence-preserving compression across PVQD, AVFAD, SVD."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

import nspfile
import numpy as np
import pandas as pd
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forced_aligner import (  # noqa: E402
    AVFAD_OSOL_TARGETS,
    AVFAD_OSOL_WORDS,
    AVFAD_SENTENCES,
    BaseEnglishForcedAligner,
    MMSForcedAligner,
    PVQD_TARGETS,
    PVQD_WORDS,
    SVD_TARGETS,
    SVD_WORDS,
    extract_pvqd_vowel_a,
    extract_target_spans,
    find_avfad_trial_chunks,
    find_pvqd_candidates,
)


def compress_silences(
    y: np.ndarray, sr: int, pad_s: float = 0.07, min_sil_s: float = 0.20, db_drop: float = 32.0
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
    """
    Keep all active speech chunks padded by +-pad_s and map compressed timestamps back to original seconds.
    Returns (y_comp, segments) where each segment is (comp_t0, comp_t1, orig_t0, orig_t1).
    """
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y[:, 0]
    dur = len(y) / sr
    if dur <= 4.0:
        return y, [(0.0, dur, 0.0, dur)]

    hop = max(1, int(0.01 * sr))
    win = max(1, int(0.025 * sr))
    frames = []
    for s in range(0, max(1, len(y) - win + 1), hop):
        seg = y[s : s + win]
        frames.append(float(np.sqrt(np.mean(seg * seg) + 1e-18)))
    if not frames:
        return y, [(0.0, dur, 0.0, dur)]
    rms = np.asarray(frames, dtype=np.float64)
    ref = float(np.percentile(rms, 95))
    thr = ref * (10.0 ** (-db_drop / 20.0))
    active = rms > thr

    # Smooth small gaps < min_sil_s
    min_sil_frames = max(1, int(round(min_sil_s / 0.01)))
    pad_frames = int(round(pad_s / 0.01))
    # Dilate active mask by pad_frames
    dil = np.zeros_like(active)
    for i, flag in enumerate(active):
        if flag:
            dil[max(0, i - pad_frames) : min(len(dil), i + pad_frames + 1)] = True
    # Fill tiny silent gaps
    i = 0
    while i < len(dil):
        if not dil[i]:
            j = i
            while j < len(dil) and not dil[j]:
                j += 1
            if (j - i) < min_sil_frames and i > 0 and j < len(dil):
                dil[i:j] = True
            i = j
        else:
            i += 1

    # Extract contiguous intervals
    orig_segs = []
    i = 0
    while i < len(dil):
        if dil[i]:
            j = i
            while j < len(dil) and dil[j]:
                j += 1
            t0 = max(0.0, i * 0.01)
            t1 = min(dur, j * 0.01 + 0.025)
            orig_segs.append((t0, t1))
            i = j
        else:
            i += 1

    if not orig_segs or sum(b - a for a, b in orig_segs) > 0.88 * dur:
        return y, [(0.0, dur, 0.0, dur)]

    chunks = []
    mapping = []
    cur_t = 0.0
    for t0, t1 in orig_segs:
        s0, s1 = int(round(t0 * sr)), int(round(t1 * sr))
        seg_y = y[s0:s1]
        if len(seg_y) == 0:
            continue
        seg_dur = len(seg_y) / sr
        chunks.append(seg_y)
        mapping.append((cur_t, cur_t + seg_dur, s0 / sr, s1 / sr))
        cur_t += seg_dur
    if not chunks:
        return y, [(0.0, dur, 0.0, dur)]
    return np.concatenate(chunks), mapping


def map_comp_time(t_comp: float, mapping: list[tuple[float, float, float, float]]) -> float:
    for c0, c1, o0, o1 in mapping:
        if t_comp <= c1 + 1e-6:
            return o0 + max(0.0, min(c1 - c0, t_comp - c0))
    c0, c1, o0, o1 = mapping[-1]
    return o1


def align_with_compression(
    align_fn: Any, y: np.ndarray, sr: int, words: list[str], t_offset: float = 0.0
) -> tuple[list[dict[str, Any]], float]:
    y_comp, mapping = compress_silences(y, sr)
    aligned, sc = align_fn(y_comp, sr, words, t_offset=0.0)
    for w in aligned:
        w["start"] = t_offset + map_comp_time(w["start"], mapping)
        w["end"] = t_offset + map_comp_time(w["end"], mapping)
        for ch in w["chars"]:
            ch["start"] = t_offset + map_comp_time(ch["start"], mapping)
            ch["end"] = t_offset + map_comp_time(ch["end"], mapping)
    return aligned, sc


def align_batch_with_compression(
    aligner: Any, items: list[tuple[np.ndarray, int, list[str], float]]
) -> list[tuple[list[dict[str, Any]], float]]:
    """Apply silence compression per item, run batched alignment, and map timestamps back."""
    if not items:
        return []
    comp_items = []
    mappings = []
    t_offsets = []
    for y, sr, words, t_offset in items:
        if len(y) / sr > 4.0:
            y_comp, mapping = compress_silences(y, sr)
        else:
            dur = len(y) / sr
            y_comp, mapping = y, [(0.0, dur, 0.0, dur)]
        comp_items.append((y_comp, sr, words, 0.0))
        mappings.append(mapping)
        t_offsets.append(t_offset)
    raw_res = aligner.align_words_batch(comp_items)
    out = []
    for (aligned, sc), mapping, t_off in zip(raw_res, mappings, t_offsets):
        for w in aligned:
            w["start"] = t_off + map_comp_time(w["start"], mapping)
            w["end"] = t_off + map_comp_time(w["end"], mapping)
            for ch in w["chars"]:
                ch["start"] = t_off + map_comp_time(ch["start"], mapping)
                ch["end"] = t_off + map_comp_time(ch["end"], mapping)
        out.append((aligned, sc))
    return out


def align_pvqd_batch_with_compression(
    aligner: BaseEnglishForcedAligner, items: list[tuple[np.ndarray, int, float]]
) -> list[dict[str, Any]]:
    """Apply silence compression, run adaptive CAPE-V PVQD alignment, and map timestamps back."""
    if not items:
        return []
    comp_items = []
    mappings = []
    t_offsets = []
    for y, sr, t_offset in items:
        if len(y) / sr > 4.0:
            y_comp, mapping = compress_silences(y, sr)
        else:
            dur = len(y) / sr
            y_comp, mapping = y, [(0.0, dur, 0.0, dur)]
        comp_items.append((y_comp, sr, 0.0))
        mappings.append(mapping)
        t_offsets.append(t_offset)
    raw_res = aligner.align_pvqd_adaptive_batch(comp_items)
    for res, mapping, t_off in zip(raw_res, mappings, t_offsets):
        for w in res["words"]:
            w["start"] = t_off + map_comp_time(w["start"], mapping)
            w["end"] = t_off + map_comp_time(w["end"], mapping)
            for ch in w["chars"]:
                ch["start"] = t_off + map_comp_time(ch["start"], mapping)
                ch["end"] = t_off + map_comp_time(ch["end"], mapping)
        for sp in res["targets"]:
            sp["c_start"] = t_off + map_comp_time(sp["c_start"], mapping)
            sp["c_end"] = t_off + map_comp_time(sp["c_end"], mapping)
    return raw_res


def load_done_keys(jsonl_path: Path, key_col: str) -> set[str]:
    done = set()
    if jsonl_path.exists():
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done.add(str(rec[key_col]))
                except Exception:
                    pass
    return done


def run_pvqd(aligner: BaseEnglishForcedAligner, batch_size: int = 6) -> None:
    df = pd.read_csv(ROOT / "data" / "pvqd" / "pvqd_curated.csv")
    out_path = ROOT / "results" / "pvqd_aligned.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_keys(out_path, "norm_id")
    todo = df[~df["norm_id"].astype(str).isin(done)].copy()
    print(f"[PVQD] total={len(df)}, cached={len(done)}, todo={len(todo)}", flush=True)
    if len(todo) == 0:
        return

    todo_rows = [row for _, row in todo.iterrows()]
    t_start = time.time()
    processed = 0
    with open(out_path, "a", encoding="utf-8") as fw:
        for b0 in range(0, len(todo_rows), batch_size):
            chunk = todo_rows[b0 : b0 + batch_size]
            states = []
            pass1_items = []
            pass1_idx = []
            for row in chunk:
                nid = str(row["norm_id"])
                try:
                    y, sr = sf.read(str(ROOT / row["wav_relpath"]))
                    if y.ndim > 1:
                        y = y[:, 0]
                    segs, candidates, dur = find_pvqd_candidates(y, sr)
                    st = {
                        "row": row,
                        "nid": nid,
                        "y": y,
                        "sr": sr,
                        "segs": segs,
                        "cands": candidates,
                        "dur": dur,
                        "best_res": None,
                        "best_score": -1.0,
                        "best_span": (0.0, dur),
                        "span_dur": 99.0,
                        "error": None,
                    }
                    t0, t1 = candidates[0]
                    s0, s1 = int(round(t0 * sr)), int(round(t1 * sr))
                    pass1_idx.append(len(states))
                    pass1_items.append((y[s0:s1], sr, t0))
                    states.append(st)
                except Exception as exc:
                    states.append({"row": row, "nid": nid, "error": str(exc)})

            if pass1_items:
                res1 = align_pvqd_batch_with_compression(aligner, pass1_items)
                for idx_st, res in zip(pass1_idx, res1):
                    st = states[idx_st]
                    words = res["words"]
                    sc = res["align_score"]
                    span_dur = words[-1]["end"] - words[0]["start"] if words else 99.0
                    eff = sc - (0.25 if span_dur > 24.0 else 0.0)
                    st["best_res"] = res
                    st["best_score"] = eff
                    st["span_dur"] = span_dur
                    st["best_span"] = (
                        max(0.0, words[0]["start"] - 0.15),
                        min(st["dur"], words[-1]["end"] + 0.15),
                    ) if words else (0.0, st["dur"])

            fb_items = []
            fb_map = []
            for idx_st, st in enumerate(states):
                if st.get("error") is not None:
                    continue
                if st["best_score"] >= 0.65 and st["span_dur"] <= 24.0:
                    continue
                y, sr = st["y"], st["sr"]
                for t0, t1 in st["cands"][1:]:
                    s0, s1 = int(round(t0 * sr)), int(round(t1 * sr))
                    fb_items.append((y[s0:s1], sr, t0))
                    fb_map.append(idx_st)
            for f0 in range(0, len(fb_items), max(1, min(4, batch_size))):
                res_fb = align_pvqd_batch_with_compression(aligner, fb_items[f0 : f0 + max(1, min(4, batch_size))])
                for idx_st, res in zip(fb_map[f0 : f0 + max(1, min(4, batch_size))], res_fb):
                    st = states[idx_st]
                    words = res["words"]
                    sc = res["align_score"]
                    span_dur = words[-1]["end"] - words[0]["start"] if words else 99.0
                    eff = sc - (0.25 if span_dur > 24.0 else 0.0)
                    if eff > st["best_score"]:
                        st["best_score"] = eff
                        st["best_res"] = res
                        st["span_dur"] = span_dur
                        st["best_span"] = (
                            max(0.0, words[0]["start"] - 0.15),
                            min(st["dur"], words[-1]["end"] + 0.15),
                        ) if words else (0.0, st["dur"])

            for st in states:
                row = st["row"]
                nid = st["nid"]
                if st.get("error") is not None:
                    rec = {"norm_id": nid, "wav_relpath": row["wav_relpath"], "error": st["error"]}
                else:
                    cs0, cs1 = st["best_span"]
                    va, va_s, va_e = extract_pvqd_vowel_a(st["y"], st["sr"], st["segs"], cs0, cs1)
                    va_len = len(va) / st["sr"] if va is not None else 0.0
                    res = st["best_res"]
                    rec = {
                        "norm_id": nid,
                        "wav_relpath": row["wav_relpath"],
                        "sr": int(st["sr"]),
                        "cs_start": float(cs0),
                        "cs_end": float(cs1),
                        "vowel_a_start": float(va_s),
                        "vowel_a_end": float(va_e),
                        "vowel_a_dur_s": float(va_len),
                        "align_score": float(st["best_score"]),
                        "sent_order": res["sent_order"],
                        "s5_variant": res["s5_variant"],
                        "targets": res["targets"],
                    }
                fw.write(json.dumps(rec) + "\n")
                processed += 1
            fw.flush()
            dt = time.time() - t_start
            rate = dt / processed
            eta = rate * (len(todo_rows) - processed) / 60.0
            print(f"  [PVQD] {processed}/{len(todo_rows)} ({rate:.1f}s/spk, ETA {eta:.1f}m)", flush=True)


def run_avfad(aligner: MMSForcedAligner) -> None:
    df = pd.read_csv(ROOT / "data" / "avfad" / "avfad_curated.csv", dtype={"task": str})
    df["task"] = df["task"].astype(str).str.zfill(3)
    df_cs = df[df["task"].isin(["004", "005", "007", "009", "010"])].copy()
    df_cs["item_key"] = df_cs["speaker_id"].astype(str) + "_" + df_cs["task"]
    out_path = ROOT / "results" / "avfad_aligned.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_keys(out_path, "item_key")
    todo = df_cs[~df_cs["item_key"].isin(done)].copy()
    print(f"[AVFAD] total_tasks={len(df_cs)}, cached={len(done)}, todo={len(todo)}", flush=True)
    if len(todo) == 0:
        return

    todo["fsize"] = todo["wav_relpath"].apply(lambda p: os.path.getsize(ROOT / p) if (ROOT / p).exists() else 0)
    short_rows = [r for _, r in todo[todo["task"] != "010"].sort_values("fsize").iterrows()]
    long_rows = [r for _, r in todo[todo["task"] == "010"].sort_values("fsize").iterrows()]

    # Pre-split short AVFAD tasks (004, 005, 007, 009) into individual repetition trials
    chunk_jobs: list[tuple[float, str, str, int, int, float, float, Any]] = []
    ik_meta: dict[str, dict[str, Any]] = {}
    err_recs: list[dict[str, Any]] = []
    for row in short_rows:
        ik = str(row["item_key"])
        task = str(row["task"]).zfill(3)
        try:
            y, sr = sf.read(str(ROOT / row["wav_relpath"]))
            if y.ndim > 1:
                y = y[:, 0]
            chunks = find_avfad_trial_chunks(y, sr)
            if not chunks:
                err_recs.append({"item_key": ik, "speaker_id": str(row["speaker_id"]), "task": task, "error": "empty_audio"})
                continue
            ik_meta[ik] = {
                "speaker_id": str(row["speaker_id"]),
                "task": task,
                "wav_relpath": row["wav_relpath"],
                "sr": int(sr),
                "expected": len(chunks),
                "trials": [],
            }
            for rep_i, (a, b) in enumerate(chunks, 1):
                chunk_jobs.append((b - a, ik, task, rep_i, len(chunks), a, b, row))
        except Exception as exc:
            err_recs.append({"item_key": ik, "speaker_id": str(row["speaker_id"]), "task": task, "error": str(exc)})

    # Sort all short repetition chunks by duration so padded MMS_FA batch waste is minimal
    chunk_jobs.sort(key=lambda x: x[0])
    print(f"[AVFAD] Short trials={len(chunk_jobs)} across {len(ik_meta)} tasks + O Sol={len(long_rows)}", flush=True)

    t_start = time.time()
    processed_tasks = 0
    total_todo = len(short_rows) + len(long_rows)
    with open(out_path, "a", encoding="utf-8") as fw:
        for rec in err_recs:
            fw.write(json.dumps(rec) + "\n")
            processed_tasks += 1
        fw.flush()

        for b0 in range(0, len(chunk_jobs), 16):
            batch_specs = chunk_jobs[b0 : b0 + 16]
            items = []
            meta = []
            for _, ik, task, rep_i, _, a, b, row in batch_specs:
                y, sr = sf.read(str(ROOT / row["wav_relpath"]))
                if y.ndim > 1:
                    y = y[:, 0]
                s0, s1 = int(round(a * sr)), int(round(b * sr))
                words, targets = AVFAD_SENTENCES[task]
                seg_y = y[s0:s1]
                # If single long unsegmented chunk (>5.2s on 005/007/009 or >8.0s on 004), pass full; align_words_batch handles it
                items.append((seg_y, sr, words, a))
                meta.append((ik, task, rep_i, targets))
            res = align_batch_with_compression(aligner, items) if items else []
            for (ik, task, rep_i, targets), (aligned, sc) in zip(meta, res):
                st = ik_meta[ik]
                spans = extract_target_spans(aligned, targets)
                for sp in spans:
                    sp["rep"] = rep_i
                st["trials"].append((float(sc), spans))
                if len(st["trials"]) == st["expected"]:
                    # Filter noisy cough trials if valid trials exist; keep top <=3
                    valid_tr = [t for t in st["trials"] if t[0] >= 0.30] or st["trials"]
                    valid_tr.sort(key=lambda x: x[0], reverse=True)
                    kept_tr = valid_tr[:3]
                    all_spans = [sp for _, sps in kept_tr for sp in sps]
                    rec = {
                        "item_key": ik,
                        "speaker_id": st["speaker_id"],
                        "task": task,
                        "wav_relpath": st["wav_relpath"],
                        "sr": st["sr"],
                        "align_score": float(np.mean([sc_t for sc_t, _ in kept_tr])),
                        "n_trials": len(kept_tr),
                        "targets": all_spans,
                    }
                    fw.write(json.dumps(rec) + "\n")
                    processed_tasks += 1
                    del ik_meta[ik]
            fw.flush()
            if ((b0 // 16) + 1) % 4 == 0 or (b0 + 16) >= len(chunk_jobs):
                dt = time.time() - t_start
                print(f"  [AVFAD short] chunks={min(b0+16, len(chunk_jobs))}/{len(chunk_jobs)}, tasks={processed_tasks}/{total_todo} ({dt/60:.1f}m elapsed)", flush=True)

        # Passage 010 (O Sol)
        for b0 in range(0, len(long_rows), 4):
            chunk = long_rows[b0 : b0 + 4]
            items = []
            meta = []
            for row in chunk:
                ik = str(row["item_key"])
                task = "010"
                try:
                    y, sr = sf.read(str(ROOT / row["wav_relpath"]))
                    if y.ndim > 1:
                        y = y[:, 0]
                    items.append((y, sr, AVFAD_OSOL_WORDS, 0.0))
                    meta.append((row, ik, task, sr, AVFAD_OSOL_TARGETS, None))
                except Exception as exc:
                    meta.append((row, ik, task, 0, [], str(exc)))

            res = align_batch_with_compression(aligner, items) if items else []
            res_it = iter(res)
            for row, ik, task, sr, targets, err in meta:
                if err is not None:
                    rec = {"item_key": ik, "speaker_id": str(row["speaker_id"]), "task": task, "error": err}
                else:
                    aligned, sc = next(res_it)
                    spans = extract_target_spans(aligned, targets)
                    rec = {
                        "item_key": ik,
                        "speaker_id": str(row["speaker_id"]),
                        "task": task,
                        "wav_relpath": row["wav_relpath"],
                        "sr": int(sr),
                        "align_score": float(sc),
                        "targets": spans,
                    }
                fw.write(json.dumps(rec) + "\n")
                processed_tasks += 1
            fw.flush()
            dt = time.time() - t_start
            rem_010 = max(0, len(long_rows) - (b0 + len(chunk)))
            done_010 = b0 + len(chunk)
            rate_010 = dt / max(1, processed_tasks)
            print(f"  [AVFAD 010] {done_010}/{len(long_rows)}, total_tasks={processed_tasks}/{total_todo} ({dt/60:.1f}m elapsed)", flush=True)


def run_svd(aligner: MMSForcedAligner, batch_size: int = 16) -> None:
    df = pd.read_csv(ROOT / "data" / "svd" / "svd_curated.csv")
    df = df[df["phrase_nsp"].notna() & (df["phrase_nsp"] != "")].copy()
    # Keep all sessions that are either Healthy or in our target clinical groups
    df = df[df["clinical_group"].isin(["Healthy", "Hyperfunctional", "Functional_Unspecified", "Organic_Structural", "Organic_Neurogenic"])].copy()
    # Deduplicate to 1 primary session per speaker (preferring non-post-op & earliest session)
    df = df.sort_values(["is_post_op", "n_pathologies", "AufnahmeDatum", "AufnahmeID"]).drop_duplicates("SprecherID", keep="first")

    out_path = ROOT / "results" / "svd_aligned.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_keys(out_path, "AufnahmeID")
    todo = df[~df["AufnahmeID"].astype(str).isin(done)].copy()
    print(f"[SVD] unique_speakers={len(df)}, cached={len(done)}, todo={len(todo)}", flush=True)
    if len(todo) == 0:
        return

    todo["fsize"] = todo["phrase_nsp"].apply(lambda p: os.path.getsize(ROOT / p) if (ROOT / p).exists() else 0)
    todo_rows = [r for _, r in todo.sort_values("fsize").iterrows()]

    t_start = time.time()
    processed = 0
    with open(out_path, "a", encoding="utf-8") as fw:
        for b0 in range(0, len(todo_rows), batch_size):
            chunk = todo_rows[b0 : b0 + batch_size]
            items = []
            meta = []
            for row in chunk:
                aid = str(row["AufnahmeID"])
                try:
                    sr, sig = nspfile.read(str(ROOT / row["phrase_nsp"]))
                    y = sig.astype(np.float32).squeeze() / 32768.0
                    items.append((y, int(sr), SVD_WORDS, 0.0))
                    meta.append((aid, str(row["SprecherID"]), int(sr), None))
                except Exception as exc:
                    meta.append((aid, str(row["SprecherID"]), 0, str(exc)))

            res = align_batch_with_compression(aligner, items) if items else []
            res_it = iter(res)
            for aid, spk_id, sr, err in meta:
                if err is not None:
                    rec = {"AufnahmeID": aid, "SprecherID": spk_id, "error": err}
                else:
                    aligned, sc = next(res_it)
                    spans = extract_target_spans(aligned, SVD_TARGETS)
                    rec = {
                        "AufnahmeID": aid,
                        "SprecherID": spk_id,
                        "sr": int(sr),
                        "align_score": float(sc),
                        "targets": spans,
                    }
                fw.write(json.dumps(rec) + "\n")
                processed += 1
            fw.flush()
            if processed == len(chunk) or processed % 48 == 0 or processed == len(todo_rows):
                dt = time.time() - t_start
                rate = dt / processed
                eta = rate * (len(todo_rows) - processed) / 60.0
                print(f"  [SVD] {processed}/{len(todo_rows)} ({rate:.2f}s/spk, ETA {eta:.1f}m)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", choices=["pvqd", "avfad", "svd", "all"], required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--quantize", action="store_true", help="Use onednn INT8 dynamic quantization (slower on CPU, lower RAM)")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    if args.corpus in ("pvqd", "all"):
        t0 = time.time()
        en_aligner = BaseEnglishForcedAligner()
        print(f"BaseEnglishForcedAligner loaded in {time.time()-t0:.1f}s (threads={args.threads})", flush=True)
        run_pvqd(en_aligner, batch_size=6)
        del en_aligner
        gc.collect()

    if args.corpus in ("avfad", "svd", "all"):
        t0 = time.time()
        mms_aligner = MMSForcedAligner(quantize=args.quantize)
        mode = "INT8" if args.quantize else "FP32"
        print(f"MMSForcedAligner {mode} loaded in {time.time()-t0:.1f}s (threads={args.threads})", flush=True)
        if args.corpus in ("avfad", "all"):
            run_avfad(mms_aligner)
        if args.corpus in ("svd", "all"):
            run_svd(mms_aligner, batch_size=16)


if __name__ == "__main__":
    main()
