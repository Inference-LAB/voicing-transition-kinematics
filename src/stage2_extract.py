"""Stage 2: Multi-worker acoustic, RFF/VTK, aRFF-B, CPPS/AVQI, and EGG extraction from Stage 1 alignments."""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

import nspfile
import numpy as np
import pandas as pd
import parselmouth
from parselmouth.praat import call
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rff_kinematics import (  # noqa: E402
    compute_arff_b_berardi,
    compute_pn_rff_vtk,
    estimate_speaker_f0_bounds,
    extract_egg_rff,
    extract_praat_pulses,
)
from static_acoustics import compute_avqi_v0301, compute_snr_audit  # noqa: E402


def _unpack_traj(prefix: str, arr: np.ndarray | None) -> dict[str, float]:
    out = {}
    if arr is None or len(arr) != 10:
        for i in range(1, 11):
            out[f"{prefix}_c{i}"] = float("nan")
    else:
        for i in range(1, 11):
            out[f"{prefix}_c{i}"] = float(arr[i - 1])
    return out


def _process_token_list(
    cs: np.ndarray,
    sr: int,
    targets: list[dict[str, Any]],
    t_offset: float,
    pulses_adapt: np.ndarray,
    pulses_75: np.ndarray,
    f0_75: tuple[np.ndarray, np.ndarray],
    egg: np.ndarray | None = None,
    sr_egg: int | None = None,
    f0_med: float = 140.0,
) -> list[dict[str, Any]]:
    rows = []
    for sp in targets:
        c0 = float(sp["c_start"]) - t_offset
        c1 = float(sp["c_end"]) - t_offset
        if c0 < 0.05 or c1 > (len(cs) / sr) - 0.05:
            continue
        pn = compute_pn_rff_vtk(cs, sr, pulses_adapt, c0, c1, sp["manner"])
        ab = compute_arff_b_berardi(cs, sr, pulses_75, f0_75, 0.5 * (c0 + c1))

        row: dict[str, Any] = {
            "token_id": sp["token_id"],
            "word": sp["word"],
            "consonant": sp["consonant"],
            "manner": sp["manner"],
            "boundary": sp["boundary"],
            "word_score": float(sp["word_score"]),
            "c_start": c0,
            "c_end": c1,
        }
        for k, v in pn.items():
            if k.endswith("_traj"):
                continue
            row[k] = v
        row.update(_unpack_traj("pn_off", pn.get("pn_off_traj")))
        row.update(_unpack_traj("pn_on", pn.get("pn_on_traj")))
        row.update(_unpack_traj("pn_off_det", pn.get("pn_off_det_traj")))
        row.update(_unpack_traj("pn_on_det", pn.get("pn_on_det_traj")))

        for k, v in ab.items():
            if k.endswith("_traj"):
                continue
            row[k] = v
        row.update(_unpack_traj("arff_b_off", ab.get("arff_b_off_traj")))
        row.update(_unpack_traj("arff_b_on", ab.get("arff_b_on_traj")))

        if egg is not None and sr_egg is not None and pn.get("gap_reason", "") == "":
            eg = extract_egg_rff(egg, sr_egg, pn["t_v1_off"], pn["t_v2_on"], f0_med)
            for k, v in eg.items():
                if k.endswith("_traj"):
                    continue
                row[k] = v
            row.update(_unpack_traj("egg_off", eg.get("egg_off_traj")))
            row.update(_unpack_traj("egg_on", eg.get("egg_on_traj")))
        rows.append(row)
    return rows


def _aggregate_speaker_tokens(tok_df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate token-level kinematics to speaker level (overall + fricative/stop stratified)."""
    out: dict[str, Any] = {"n_tokens": int(len(tok_df))}
    if len(tok_df) == 0:
        return out

    # Analyzability / retention rates
    out["pn_off_ret"] = float(tok_df["pn_off_ok"].mean())
    out["pn_on_ret"] = float(tok_df["pn_on_ok"].mean())
    out["pn_off10_ret"] = float(tok_df["pn_off_10cyc"].mean())
    out["pn_on10_ret"] = float(tok_df["pn_on_10cyc"].mean())
    out["arff_b_off_ret"] = float(tok_df["arff_b_off_ok"].mean())
    out["arff_b_on_ret"] = float(tok_df["arff_b_on_ok"].mean())

    num_cols = [
        "pn_off10", "pn_off10_rob", "pn_off10_det", "pn_off_slope", "pn_off_auc",
        "pn_on1", "pn_on1_rob", "pn_on1_det", "pn_on_slope", "pn_on_auc",
        "pn_asym", "pn_asym_det", "off_jitter_st", "on_jitter_st",
        "gap_ms", "delta_tilt_db", "delta_h1h2_db", "delta_cpp_db",
        "arff_b_off10", "arff_b_on1",
    ]
    for col in num_cols:
        if col in tok_df.columns:
            vals = pd.to_numeric(tok_df[col], errors="coerce").dropna()
            out[f"{col}_mean"] = float(vals.mean()) if len(vals) else float("nan")
            out[f"{col}_sd"] = float(vals.std(ddof=1)) if len(vals) >= 2 else float("nan")

    # VOT mean and Coefficient of Variation (VOT-CoV across stop tokens)
    stops = tok_df[tok_df["manner"] == "stop"]
    vots = pd.to_numeric(stops["vot_ms"], errors="coerce").dropna() if (len(stops) and "vot_ms" in stops.columns) else pd.Series(dtype=float)
    out["vot_ms_mean"] = float(vots.mean()) if len(vots) else float("nan")
    out["vot_ms_sd"] = float(vots.std(ddof=1)) if len(vots) >= 2 else float("nan")
    out["vot_cov"] = float(vots.std(ddof=1) / (vots.mean() + 1e-9)) if len(vots) >= 2 and vots.mean() > 0 else float("nan")

    # Manner-stratified summaries (fricative vs stop)
    for m_tag in ("fricative", "stop"):
        sub = tok_df[tok_df["manner"] == m_tag]
        out[f"{m_tag}_n"] = int(len(sub))
        if len(sub):
            out[f"{m_tag}_pn_off_ret"] = float(sub["pn_off_ok"].mean())
            out[f"{m_tag}_pn_on_ret"] = float(sub["pn_on_ok"].mean())
            for col in ("pn_off10", "pn_off10_det", "pn_on1", "pn_on1_det", "pn_on_slope", "arff_b_on1", "gap_ms"):
                vals = pd.to_numeric(sub[col], errors="coerce").dropna() if col in sub.columns else pd.Series(dtype=float)
                out[f"{m_tag}_{col}_mean"] = float(vals.mean()) if len(vals) else float("nan")

    # EGG aggregates (SVD)
    if "egg_off_ok" in tok_df.columns:
        out["egg_off_ret"] = float(pd.to_numeric(tok_df["egg_off_ok"], errors="coerce").fillna(0).mean())
        out["egg_on_ret"] = float(pd.to_numeric(tok_df["egg_on_ok"], errors="coerce").fillna(0).mean())
        for col in ("egg_off10", "egg_on1", "egg_off_det", "egg_on_det", "egg_cq_on_early", "egg_cq_on_steady", "egg_cq_delta", "egg_gap_ms"):
            if col in tok_df.columns:
                vals = pd.to_numeric(tok_df[col], errors="coerce").dropna()
                out[f"{col}_mean"] = float(vals.mean()) if len(vals) else float("nan")
    return out


def _worker_pvqd(item: tuple[dict[str, Any], dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    meta_row, aln = item
    nid = str(meta_row["norm_id"])
    if "error" in aln:
        return {**meta_row, "extract_ok": False, "error": aln["error"]}, []
    y, sr = sf.read(str(ROOT / aln["wav_relpath"]))
    if y.ndim > 1:
        y = y[:, 0]
    cs0, cs1 = float(aln["cs_start"]), float(aln["cs_end"])
    cs = y[int(round(cs0 * sr)) : int(round(cs1 * sr))]
    va = None
    va0, va1 = aln.get("vowel_a_start", float("nan")), aln.get("vowel_a_end", float("nan"))
    if np.isfinite(va0) and np.isfinite(va1) and va1 > va0 + 0.3:
        va = y[int(round(va0 * sr)) : int(round(va1 * sr))]

    snr = compute_snr_audit(cs, sr)
    stat = compute_avqi_v0301(cs, va, sr)
    f0_med, f0_lo, f0_hi = estimate_speaker_f0_bounds(cs, sr)
    pulses_adapt = extract_praat_pulses(cs, sr, f0_lo, f0_hi)
    pulses_75 = extract_praat_pulses(cs, sr, 75.0, 500.0)
    snd_cs = parselmouth.Sound(cs.astype(np.float64), sampling_frequency=float(sr))
    pitch75 = call(snd_cs, "To Pitch", 0.0, 75.0, 500.0)
    f0_75 = (pitch75.xs(), pitch75.selected_array["frequency"])

    toks = _process_token_list(cs, sr, aln["targets"], cs0, pulses_adapt, pulses_75, f0_75, f0_med=f0_med)
    for t in toks:
        t.update(
            {
                "norm_id": nid,
                "clinical_group": meta_row.get("clinical_group"),
                "diag_clean": meta_row.get("diag_clean"),
                "sex": meta_row.get("sex"),
                "age": meta_row.get("age"),
                "CAPE-V Severity": meta_row.get("CAPE-V Severity"),
                "CAPE-V Strain": meta_row.get("CAPE-V Strain"),
                "CAPE-V Roughness": meta_row.get("CAPE-V Roughness"),
                "CAPE-V Breathiness": meta_row.get("CAPE-V Breathiness"),
            }
        )
    agg = _aggregate_speaker_tokens(pd.DataFrame(toks))
    spk_row = {
        **meta_row,
        "extract_ok": True,
        "align_score": float(aln["align_score"]),
        "cs_dur_s": float(cs1 - cs0),
        "vowel_a_dur_s": float(len(va) / sr if va is not None else 0.0),
        **snr,
        **stat,
        **agg,
    }
    return spk_row, toks


def _worker_avfad(item: tuple[str, dict[str, Any], list[dict[str, Any]], str | None]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    spk, spk_meta, aln_list, vowel_a_rel = item
    # Concatenate 010 (or CAPE-V sentences) for global CPPS/SNR; compute tokens per task recording!
    toks = []
    cs_chunks = []
    sr_ref = 48000
    for aln in aln_list:
        if "error" in aln:
            continue
        y, sr = sf.read(str(ROOT / aln["wav_relpath"]))
        if y.ndim > 1:
            y = y[:, 0]
        sr_ref = int(sr)
        if aln["task"] == "010":
            cs_chunks.insert(0, y)
        else:
            cs_chunks.append(y)
        f0_med, f0_lo, f0_hi = estimate_speaker_f0_bounds(y, sr)
        pulses_adapt = extract_praat_pulses(y, sr, f0_lo, f0_hi)
        pulses_75 = extract_praat_pulses(y, sr, 75.0, 500.0)
        snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(sr))
        pitch75 = call(snd, "To Pitch", 0.0, 75.0, 500.0)
        f0_75 = (pitch75.xs(), pitch75.selected_array["frequency"])
        t_rows = _process_token_list(y, sr, aln["targets"], 0.0, pulses_adapt, pulses_75, f0_75, f0_med=f0_med)
        for tr in t_rows:
            tr.update(
                {
                    "speaker_id": spk,
                    "task": aln["task"],
                    "clinical_group": spk_meta["clinical_group"],
                    "diag_clean": spk_meta["diag_clean"],
                }
            )
        toks.extend(t_rows)

    if not cs_chunks:
        return {**spk_meta, "extract_ok": False}, []
    cs_main = cs_chunks[0]  # Reading passage 010 if available, else concatenated sentences
    va = None
    if vowel_a_rel:
        va, sr_va = sf.read(str(ROOT / vowel_a_rel))
        if va.ndim > 1:
            va = va[:, 0]
    snr = compute_snr_audit(cs_main, sr_ref)
    stat = compute_avqi_v0301(cs_main, va, sr_ref)
    agg = _aggregate_speaker_tokens(pd.DataFrame(toks))
    spk_row = {
        **spk_meta,
        "extract_ok": True,
        "align_score": float(np.mean([a.get("align_score", np.nan) for a in aln_list if "error" not in a])),
        **snr,
        **stat,
        **agg,
    }
    return spk_row, toks


def _worker_svd(item: tuple[dict[str, Any], dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    meta_row, aln = item
    aid = str(meta_row["AufnahmeID"])
    if "error" in aln:
        return {**meta_row, "extract_ok": False, "error": aln["error"]}, []
    sr, sig = nspfile.read(str(ROOT / meta_row["phrase_nsp"]))
    y = sig.astype(np.float64).squeeze() / 32768.0
    egg = None
    sr_egg = None
    egg_rel = meta_row.get("phrase_egg", "")
    if isinstance(egg_rel, str) and egg_rel and (ROOT / egg_rel).exists():
        sr_egg, esig = nspfile.read(str(ROOT / egg_rel))
        egg = esig.astype(np.float64).squeeze() / 32768.0
    va = None
    va_rel = meta_row.get("vowel_an_nsp", "")
    if isinstance(va_rel, str) and va_rel and (ROOT / va_rel).exists():
        _, vsig = nspfile.read(str(ROOT / va_rel))
        va = vsig.astype(np.float64).squeeze() / 32768.0

    snr = compute_snr_audit(y, int(sr))
    stat = compute_avqi_v0301(y, va, int(sr))
    f0_med, f0_lo, f0_hi = estimate_speaker_f0_bounds(y, int(sr))
    pulses_adapt = extract_praat_pulses(y, int(sr), f0_lo, f0_hi)
    pulses_75 = extract_praat_pulses(y, int(sr), 75.0, 500.0)
    snd = parselmouth.Sound(y, sampling_frequency=float(sr))
    pitch75 = call(snd, "To Pitch", 0.0, 75.0, 500.0)
    f0_75 = (pitch75.xs(), pitch75.selected_array["frequency"])

    toks = _process_token_list(
        y, int(sr), aln["targets"], 0.0, pulses_adapt, pulses_75, f0_75, egg=egg, sr_egg=int(sr_egg) if sr_egg else None, f0_med=f0_med
    )
    for t in toks:
        t.update(
            {
                "AufnahmeID": aid,
                "SprecherID": str(meta_row["SprecherID"]),
                "clinical_group": meta_row["clinical_group"],
                "primary_pathology": meta_row["primary_pathology"],
                "is_post_op": meta_row["is_post_op"],
                "sex": meta_row["sex"],
                "age": meta_row["age"],
            }
        )
    agg = _aggregate_speaker_tokens(pd.DataFrame(toks))
    spk_row = {
        **meta_row,
        "extract_ok": True,
        "align_score": float(aln["align_score"]),
        **snr,
        **stat,
        **agg,
    }
    return spk_row, toks


def run_corpus(corpus: str, workers: int) -> None:
    t0 = time.time()
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    if corpus == "pvqd":
        df_meta = pd.read_csv(ROOT / "data" / "pvqd" / "pvqd_curated.csv")
        aln_map = {}
        with open(out_dir / "pvqd_aligned.jsonl", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    aln_map[str(rec["norm_id"])] = rec
        jobs = [(row.to_dict(), aln_map[str(row["norm_id"])]) for _, row in df_meta.iterrows() if str(row["norm_id"]) in aln_map]
        fn = _worker_pvqd
    elif corpus == "avfad":
        df_meta = pd.read_csv(ROOT / "data" / "avfad" / "avfad_curated.csv", dtype={"task": str})
        aln_by_spk: dict[str, list[dict[str, Any]]] = {}
        with open(out_dir / "avfad_aligned.jsonl", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    aln_by_spk.setdefault(str(rec["speaker_id"]), []).append(rec)
        jobs = []
        for spk, grp in df_meta.groupby("speaker_id"):
            spk_s = str(spk)
            if spk_s not in aln_by_spk:
                continue
            v_rows = grp[grp["task"].astype(str).str.zfill(3) == "002"]
            v_rel = str(v_rows.iloc[0]["wav_relpath"]) if len(v_rows) else None
            spk_meta = {
                "speaker_id": spk_s,
                "diag_raw": grp.iloc[0]["diag_raw"],
                "diag_clean": grp.iloc[0]["diag_clean"],
                "clinical_group": grp.iloc[0]["clinical_group"],
            }
            jobs.append((spk_s, spk_meta, aln_by_spk[spk_s], v_rel))
        fn = _worker_avfad
    elif corpus == "svd":
        df_meta = pd.read_csv(ROOT / "data" / "svd" / "svd_curated.csv")
        aln_map = {}
        with open(out_dir / "svd_aligned.jsonl", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    aln_map[str(rec["AufnahmeID"])] = rec
        jobs = [(row.to_dict(), aln_map[str(row["AufnahmeID"])]) for _, row in df_meta.iterrows() if str(row["AufnahmeID"]) in aln_map]
        fn = _worker_svd
    else:
        raise ValueError(corpus)

    print(f"[Stage2 {corpus.upper()}] Processing {len(jobs)} speakers with {workers} workers...", flush=True)
    spk_rows = []
    tok_rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, j) for j in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            sr_row, t_list = fut.result()
            spk_rows.append(sr_row)
            tok_rows.extend(t_list)
            if idx % 50 == 0 or idx == len(jobs):
                print(f"  [{corpus.upper()}] {idx}/{len(jobs)} ({time.time()-t0:.1f}s)", flush=True)

    pd.DataFrame(spk_rows).to_csv(out_dir / f"{corpus}_speakers.csv", index=False)
    pd.DataFrame(tok_rows).to_csv(out_dir / f"{corpus}_tokens.csv", index=False)
    print(f"Saved {corpus}_speakers.csv ({len(spk_rows)}) and {corpus}_tokens.csv ({len(tok_rows)}) in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", choices=["pvqd", "avfad", "svd"], required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run_corpus(args.corpus, args.workers)


if __name__ == "__main__":
    main()
