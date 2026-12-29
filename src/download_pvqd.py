"""Download and curate the Perceptual Voice Qualities Database (PVQD v4)."""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "data_audit"
OUT_DIR = ROOT / "data" / "pvqd"
WAV_DIR = OUT_DIR / "wav"
META_DIR = OUT_DIR / "meta"

BOX_SHARED_NAME = "yj4o8zzxt45e8yqleqpwlbb69jo25kq5"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}


def normalize_id(raw: str) -> str:
    """Normalize participant/file IDs across PVQD spreadsheets and WAV filenames."""
    s = str(raw).strip()
    s = re.sub(r"\.wav$", "", s, flags=re.I)
    s = re.sub(r"[\s_]*\._?ENSS$", "", s, flags=re.I)
    s = re.sub(r"[\s_]*E_?NSS$", "", s, flags=re.I)
    s = s.strip().upper()
    aliases = {"ST1001": "SJ1001", "ST2004": "SJ2004"}
    return aliases.get(s, s)


def map_pvqd_diagnosis(diag_raw: object) -> tuple[str, str]:
    """Map raw PVQD Diagnosis strings to (clean_label, clinical_group)."""
    if pd.isna(diag_raw):
        return "Unspecified_NaN", "Unspecified"
    d = str(diag_raw).strip()
    dl = d.lower()
    if dl == "n":
        return "Normal", "Healthy"
    if dl == "y":
        return "Complaint_Unspecified", "Unspecified"

    # Mixed diagnoses explicitly flagged
    if "," in dl and ("mtd" in dl or "atrophy" in dl or "paralysis" in dl or "edema" in dl or "lesion" in dl):
        return d, "Mixed"
    if "mtd" in dl:
        return "MTD", "Hyperfunctional"
    if any(k in dl for k in ["nodule", "polyp", "paolyp", "phonotraum", "lesion", "granuloma"]):
        return "Phonotraumatic_Lesion", "Hyperfunctional_Phonotraumatic"
    if any(k in dl for k in ["paralysis", "parlysis", "paresis", "atrophy", "spasmodic", "parkinson", "tremor"]):
        return "Neurogenic_Or_Atrophy", "Organic_Neurogenic"
    if any(k in dl for k in ["scar", "edema", "cyst", "leukoplakia", "carcinoma", "cancer", "laryngitis", "stenosis"]):
        return "Organic_Structural", "Organic_Structural"
    if any(k in dl for k in ["pvfm", "cough", "goiter"]):
        return d, "Other"
    return d, "Other"


def copy_metadata() -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)
    src_meta = AUDIT_DIR / "pvqd"
    for p in src_meta.iterdir():
        if p.is_file() and p.suffix.lower() in {".xlsx", ".pdf"}:
            dst = META_DIR / p.name
            if not dst.exists():
                shutil.copy2(p, dst)


def download_one_box(item: dict) -> tuple[str, bool, str]:
    name = item["name"]
    expected_sz = int(item["itemSize"])
    out_path = WAV_DIR / name
    if out_path.exists() and out_path.stat().st_size == expected_sz:
        try:
            sf.info(str(out_path))
            return name, True, "cached"
        except Exception:
            out_path.unlink(missing_ok=True)

    url = (
        f"https://app.box.com/index.php?rm=box_download_shared_file"
        f"&shared_name={BOX_SHARED_NAME}&file_id={item['typedID']}"
    )
    for attempt in range(4):
        try:
            r = requests.get(url, headers=HEADERS, timeout=60, allow_redirects=True)
            if r.status_code == 200 and r.content[:4] == b"RIFF":
                out_path.write_bytes(r.content)
                sf.info(str(out_path))
                return name, True, "downloaded"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(1.0 * (attempt + 1))
    return name, False, f"failed"


def build_curated_table(box_items: list[dict]) -> pd.DataFrame:
    demo = pd.read_excel(META_DIR / "Demographics.xlsx")
    demo = demo[
        demo["Participant ID "].notna()
        & ~demo["Gender"].isin(["MEAN", "MEDIAN", "MIN", "MAX", "RANGE"])
    ].copy()
    demo["norm_id"] = demo["Participant ID "].map(normalize_id)
    demo["sex"] = demo["Gender"].astype(str).str.strip().str.upper().str[0]
    demo["age"] = pd.to_numeric(demo["Age"], errors="coerce")
    demo["diag_raw"] = demo["Diagnosis "]
    mapped = demo["diag_raw"].map(map_pvqd_diagnosis)
    demo["diag_clean"] = [m[0] for m in mapped]
    demo["clinical_group"] = [m[1] for m in mapped]

    r_cap = pd.read_excel(META_DIR / "Ratings_both_scales.xlsx", sheet_name="CAPE-V")
    r_cap["norm_id"] = r_cap["File"].map(normalize_id)
    cap_mean = r_cap.pivot_table(
        index="norm_id", columns="Characteristics", values="Average all ratings all times", aggfunc="mean"
    )
    cap_sd = r_cap.pivot_table(
        index="norm_id", columns="Characteristics", values="Standard Deviation", aggfunc="mean"
    )
    cap_sd.columns = [f"{c} SD" for c in cap_sd.columns]

    r_grb = pd.read_excel(META_DIR / "Ratings_both_scales.xlsx", sheet_name="GRBAS")
    r_grb["norm_id"] = r_grb["File"].map(normalize_id)
    grb_mean = r_grb.pivot_table(
        index="norm_id", columns="Characteristics", values="Average all ratings all times", aggfunc="mean"
    )

    # Index downloaded WAV files
    wav_rows = []
    for p in sorted(WAV_DIR.glob("*.wav")):
        if p.name.startswith("._"):
            continue
        info = sf.info(str(p))
        wav_rows.append(
            {
                "norm_id": normalize_id(p.name),
                "wav_filename": p.name,
                "wav_relpath": str(p.relative_to(ROOT)),
                "sr": info.samplerate,
                "duration_s": info.duration,
            }
        )
    df_wav = pd.DataFrame(wav_rows).drop_duplicates(subset=["norm_id"])

    merged = (
        df_wav.merge(
            demo[["norm_id", "Participant ID ", "sex", "age", "diag_raw", "diag_clean", "clinical_group"]]
            .drop_duplicates("norm_id"),
            on="norm_id",
            how="left",
        )
        .merge(cap_mean, on="norm_id", how="left")
        .merge(cap_sd, on="norm_id", how="left")
        .merge(grb_mean, on="norm_id", how="left")
    )
    merged.to_csv(OUT_DIR / "pvqd_curated.csv", index=False)
    return merged


def main() -> None:
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    copy_metadata()
    with open(AUDIT_DIR / "pvqd_box_items.json", encoding="utf-8") as f:
        items = [x for x in json.load(f) if not x["name"].startswith("._")]
    print(f"Downloading {len(items)} PVQD audio files from Box...", flush=True)
    ok = 0
    fail = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(download_one_box, it) for it in items]
        for idx, fut in enumerate(as_completed(futs), 1):
            name, success, msg = fut.result()
            if success:
                ok += 1
            else:
                fail.append((name, msg))
            if idx % 50 == 0 or idx == len(items):
                print(f"  progress: {idx}/{len(items)} (ok={ok}, fail={len(fail)})", flush=True)
    if fail:
        print("Failures:", fail[:10], flush=True)
    df = build_curated_table(items)
    print("Curated PVQD rows:", len(df), flush=True)
    print(df["clinical_group"].value_counts(dropna=False), flush=True)


if __name__ == "__main__":
    main()
