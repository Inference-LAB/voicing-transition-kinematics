"""Download and curate diagnosed AVFAD speakers (A-C cohort, n=160) from Mendeley."""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "data_audit"
OUT_DIR = ROOT / "data" / "avfad"
WAV_DIR = OUT_DIR / "wav"
META_DIR = OUT_DIR / "meta"

# 002=/a/, 004,005,007,009=CAPE-V sentences with voiceless obstruents, 010=O Sol reading passage
TARGET_TASKS = {"002", "004", "005", "007", "009", "010"}
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}
_TLS = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_TLS, "sess"):
        _TLS.sess = requests.Session()
        _TLS.sess.headers.update(HEADERS)
    return _TLS.sess


def map_avfad_diagnosis(diag_raw: str) -> tuple[str, str]:
    """Map CMVD-I Dimension 1 labels to clinical groups."""
    d = str(diag_raw).strip()
    dl = d.lower()
    if dl == "normal":
        return "Normal", "Healthy"
    if any(k in dl for k in ["nodule", "polyp", "muscle tension", "ventricular", "granuloma", "hemorrhage"]):
        if "muscle tension" in dl or "ventricular" in dl:
            return d, "Hyperfunctional"
        return d, "Hyperfunctional_Phonotraumatic"
    if any(k in dl for k in ["paralysis", "presbyphonia", "parkinson", "als"]):
        return d, "Organic_Neurogenic"
    if any(k in dl for k in ["reinke", "cyst", "scar", "trauma", "varix", "reflux"]):
        return d, "Organic_Structural"
    return d, "Other"


def download_file(entry: dict) -> tuple[str, bool, str]:
    fn = entry["filename"]
    expected_sz = int(entry["size"])
    out_path = WAV_DIR / fn
    if out_path.exists() and out_path.stat().st_size == expected_sz:
        try:
            if fn.lower().endswith(".wav"):
                sf.info(str(out_path))
            return fn, True, "cached"
        except Exception:
            out_path.unlink(missing_ok=True)

    url = entry["content_details"]["download_url"]
    sess = _get_session()
    for attempt in range(4):
        try:
            r = sess.get(url, timeout=45, allow_redirects=True)
            if r.status_code == 200 and len(r.content) > 1000:
                if not fn.lower().endswith(".wav") or r.content[:4] == b"RIFF":
                    out_path.write_bytes(r.content)
                    if fn.lower().endswith(".wav"):
                        sf.info(str(out_path))
                    return fn, True, "downloaded"
        except Exception:
            pass
        time.sleep(1.0 * (attempt + 1))
    return fn, False, "failed"


def main() -> None:
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    ac_src = AUDIT_DIR / "avfad" / "A-C.xlsx"
    ac_dst = META_DIR / "A-C.xlsx"
    if not ac_dst.exists():
        ac_dst.write_bytes(ac_src.read_bytes())

    ac = pd.read_excel(ac_dst)
    ac["speaker_id"] = ac["File ID"].astype(str).str.strip().str.upper()
    ac["diag_raw"] = ac["CMVD-I Dimension 1 (word system)"].astype(str).str.strip()
    mapped = ac["diag_raw"].map(map_avfad_diagnosis)
    ac["diag_clean"] = [m[0] for m in mapped]
    ac["clinical_group"] = [m[1] for m in mapped]
    diagnosed_ids = set(ac["speaker_id"])

    with open(AUDIT_DIR / "avfad_meta.json", encoding="utf-8") as f:
        meta = json.load(f)

    targets = []
    for x in meta["files"]:
        fn = x["filename"]
        if not fn.lower().endswith(".wav"):
            continue
        stem = fn[:-4]
        if len(stem) != 6:
            continue
        spk, task = stem[:3].upper(), stem[3:]
        if spk in diagnosed_ids and task in TARGET_TASKS:
            targets.append(x)

    tot_mb = sum(x["size"] for x in targets) / 1048576
    print(f"Downloading {len(targets)} AVFAD WAV files ({tot_mb:.1f} MB) for {len(diagnosed_ids)} speakers...", flush=True)

    ok = 0
    fail = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(download_file, x) for x in targets]
        for idx, fut in enumerate(as_completed(futs), 1):
            fn, success, msg = fut.result()
            if success:
                ok += 1
            else:
                fail.append(fn)
            if idx % 25 == 0 or idx == len(targets):
                print(f"  progress: {idx}/{len(targets)} (ok={ok}, fail={len(fail)})", flush=True)

    if fail:
        print("AVFAD failed files:", fail[:20], flush=True)

    # Build curated manifest
    rows = []
    for p in sorted(WAV_DIR.glob("*.wav")):
        stem = p.stem
        spk, task = stem[:3].upper(), stem[3:]
        info = sf.info(str(p))
        rows.append(
            {
                "speaker_id": spk,
                "task": task,
                "wav_filename": p.name,
                "wav_relpath": str(p.relative_to(ROOT)),
                "sr": info.samplerate,
                "duration_s": info.duration,
            }
        )
    df = pd.DataFrame(rows).merge(ac[["speaker_id", "diag_raw", "diag_clean", "clinical_group"]], on="speaker_id", how="left")
    df.to_csv(OUT_DIR / "avfad_curated.csv", index=False)
    print("Curated AVFAD rows:", len(df), "speakers:", df["speaker_id"].nunique(), flush=True)
    print(ac["clinical_group"].value_counts(), flush=True)


if __name__ == "__main__":
    main()
