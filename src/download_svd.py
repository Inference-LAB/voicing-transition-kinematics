"""Partially download SVD connected-speech (phrase + EGG) and /a_n/ files via Zenodo HTTP Range."""

from __future__ import annotations

import io
import json
import os
import struct
import threading
import time
from types import SimpleNamespace
import unicodedata
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
import sbvoicedb.download as sd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "svd"
FILES_DIR = OUT_DIR / "files"

ZENODO_RECORD_URL = "https://zenodo.org/api/records/16874898"

TARGET_PATHOLOGIES = [
    "healthy",
    "Hyperfunktionelle Dysphonie",
    "Funktionelle Dysphonie",
    "Phonationsknötchen",
    "Taschenfaltenstimme",
    "Reinke Ödem",
    "Stimmlippenpolyp",
    "Kontaktpachydermie",
    "Laryngitis",
    "Leukoplakie",
    "Cyste",
    "Stimmlippenkarzinom",
    "Chordektomie",
    "Rekurrensparese",
    "Spasmodische Dysphonie",
    "Vox senilis",
    "Hypofunktionelle Dysphonie",
]


class HTTPRangeFile(io.RawIOBase):
    """Minimal seekable file over HTTP Range requests with block cache for ZIP Central Directory."""

    def __init__(self, url: str, block_size: int = 262144):
        self.url = url
        self.session = requests.Session()
        for attempt in range(8):
            try:
                r = self.session.get(url, headers={"Range": "bytes=0-0"}, timeout=30)
                if r.status_code in (200, 206):
                    break
                if r.status_code == 429:
                    time.sleep(float(r.headers.get("Retry-After", 5 * (attempt + 1))))
                    continue
                r.raise_for_status()
            except Exception:
                if attempt == 7:
                    raise
                time.sleep(min(20.0, 1.5 * (attempt + 1)))
        self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0
        self.block_size = block_size
        self.cache: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n == 0 or self.pos >= self.size:
            return b""
        if n < 0:
            n = self.size - self.pos
        if n <= self.block_size:
            blk_idx = self.pos // self.block_size
            blk_start = blk_idx * self.block_size
            blk_end = min(blk_start + self.block_size - 1, self.size - 1)
            if blk_idx not in self.cache:
                for attempt in range(8):
                    try:
                        r = self.session.get(
                            self.url, headers={"Range": f"bytes={blk_start}-{blk_end}"}, timeout=45
                        )
                        if r.status_code in (200, 206) and len(r.content) > 0:
                            self.cache[blk_idx] = r.content
                            break
                        if r.status_code == 429:
                            time.sleep(float(r.headers.get("Retry-After", 5 * (attempt + 1))))
                            continue
                    except Exception:
                        pass
                    time.sleep(min(20.0, 1.5 * (attempt + 1)))
                else:
                    raise RuntimeError(f"Failed Range read at {blk_start}-{blk_end}")
            blk = self.cache[blk_idx]
            off = self.pos - blk_start
            take = min(n, len(blk) - off)
            out = blk[off : off + take]
            self.pos += len(out)
            if len(out) < n and self.pos < self.size:
                return out + self.read(n - len(out))
            return out
        end = min(self.pos + n - 1, self.size - 1)
        for attempt in range(8):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=60)
                if r.status_code in (200, 206):
                    self.pos += len(r.content)
                    return r.content
                if r.status_code == 429:
                    time.sleep(float(r.headers.get("Retry-After", 5 * (attempt + 1))))
                    continue
                r.raise_for_status()
            except Exception:
                if attempt == 7:
                    raise
                time.sleep(min(20.0, 1.5 * (attempt + 1)))
        raise RuntimeError(f"Failed large Range read at {self.pos}-{end}")


_TLS = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_TLS, "sess"):
        _TLS.sess = requests.Session()
    return _TLS.sess


def extract_entry_range(url: str, zi: zipfile.ZipInfo, dst_root: Path) -> tuple[str, bool, str]:
    """Fetch a single ZIP member via one HTTP Range GET from its local header offset."""
    out_path = dst_root / zi.filename
    if out_path.exists() and out_path.stat().st_size == zi.file_size:
        return zi.filename, True, "cached"

    # Local header is 30 bytes + fname_len + extra_len (generous padding: 512 bytes)
    span = 30 + len(zi.filename.encode("utf-8")) + 512 + zi.compress_size
    start = zi.header_offset
    end = start + span - 1
    sess = _get_session()

    for attempt in range(8):
        try:
            r = sess.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=90)
            if r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After", 5 * (attempt + 1))))
                continue
            if r.status_code not in (200, 206):
                time.sleep(min(20.0, 1.5 * (attempt + 1)))
                continue
            buf = r.content
            if buf[:4] != b"PK\x03\x04":
                raise ValueError("Bad local file header signature")
            _, _, flags, method, _, _, crc, comp_sz, uncomp_sz, fn_len, ex_len = struct.unpack(
                "<4sHHHHHIIIHH", buf[:30]
            )
            data_off = 30 + fn_len + ex_len
            use_comp_sz = zi.compress_size if (flags & 0x08) else comp_sz
            payload = buf[data_off : data_off + use_comp_sz]
            if len(payload) < use_comp_sz:
                # Re-fetch exact needed range if extra header exceeded 512 bytes
                r2 = sess.get(
                    url,
                    headers={"Range": f"bytes={start + data_off}-{start + data_off + use_comp_sz - 1}"},
                    timeout=60,
                )
                if r2.status_code not in (200, 206):
                    raise RuntimeError(f"Range follow-up failed: {r2.status_code}")
                payload = r2.content
            if method == zipfile.ZIP_STORED:
                raw = payload
            elif method == zipfile.ZIP_DEFLATED:
                raw = zlib.decompress(payload, -zlib.MAX_WBITS)
            else:
                raise ValueError(f"Unsupported compression method {method}")
            if (zlib.crc32(raw) & 0xFFFFFFFF) != zi.CRC:
                raise ValueError("CRC mismatch")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(raw)
            return zi.filename, True, "downloaded"
        except Exception:
            time.sleep(min(20.0, 1.5 * (attempt + 1)))
    return zi.filename, False, "failed"


def want_member(fn: str) -> bool:
    if fn.endswith("/"):
        return False
    low = fn.lower()
    if low == "overview.csv":
        return True
    if "/sentences/" in low and (low.endswith("-phrase.nsp") or low.endswith("-phrase-egg.egg")):
        return True
    if "/vowels/" in low and low.endswith("-a_n.nsp"):
        return True
    return False


def map_svd_group(path_str: str, diag_str: str) -> tuple[str, str, bool]:
    """Return (primary_pathology, clinical_group, is_post_op_or_followup)."""
    p = str(path_str or "").strip()
    d = str(diag_str or "").strip().lower()
    is_post_op = any(
        k in d
        for k in [
            "zustand nach",
            "z.n.",
            "z. n.",
            "nach op",
            "abtragung",
            "chordektomie",
            "teilresektion",
            "nach therapie",
            "nach laser",
        ]
    )
    if not p:
        return "healthy", "Healthy", False
    parts = [x.strip() for x in p.split(",") if x.strip()]
    primary = parts[0]
    pl = p.lower()
    if "hyperfunktionelle" in pl or "phonationsknötchen" in pl or "taschenfaltenstimme" in pl:
        grp = "Hyperfunctional"
    elif "rekurrensparese" in pl or "spasmodische dysphonie" in pl or "vox senilis" in pl or "hypofunktionelle" in pl:
        grp = "Organic_Neurogenic"
    elif any(
        k in pl
        for k in ["reinke", "polyp", "kontaktpachydermie", "laryngitis", "leukoplakie", "cyste", "karzinom", "chordektomie"]
    ):
        grp = "Organic_Structural"
    elif "funktionelle dysphonie" in pl:
        grp = "Functional_Unspecified"
    else:
        grp = "Other"
    return primary, grp, is_post_op


def curate_metadata() -> pd.DataFrame:
    rows = list(sd.download_database())
    df = pd.DataFrame(rows)
    df["AufnahmeID"] = df["AufnahmeID"].astype(str).str.strip()
    df["SprecherID"] = df["SprecherID"].astype(str).str.strip()
    df["sex"] = df["Geschlecht"].astype(str).str.strip().str.lower().replace({"w": "F", "m": "M"})

    def calc_age(row):
        try:
            dob = datetime.strptime(str(row["Geburtsdatum"]).strip(), "%Y-%m-%d")
            rec = datetime.strptime(str(row["AufnahmeDatum"]).strip(), "%Y-%m-%d")
            return round((rec - dob).days / 365.25, 1)
        except Exception:
            return float("nan")

    df["age"] = df.apply(calc_age, axis=1)
    mapped = [map_svd_group(p, d) for p, d in zip(df["Pathologien"], df["Diagnose"])]
    df["primary_pathology"] = [m[0] for m in mapped]
    df["clinical_group"] = [m[1] for m in mapped]
    df["is_post_op"] = [m[2] for m in mapped]
    df["n_pathologies"] = df["Pathologien"].apply(lambda x: 0 if not str(x).strip() else len([k for k in str(x).split(",") if k.strip()]))

    # Check which extracted files exist on disk
    df["phrase_nsp"] = df["AufnahmeID"].apply(
        lambda aid: str((FILES_DIR / aid / "sentences" / f"{aid}-phrase.nsp").relative_to(ROOT))
        if (FILES_DIR / aid / "sentences" / f"{aid}-phrase.nsp").exists()
        else ""
    )
    df["phrase_egg"] = df["AufnahmeID"].apply(
        lambda aid: str((FILES_DIR / aid / "sentences" / f"{aid}-phrase-egg.egg").relative_to(ROOT))
        if (FILES_DIR / aid / "sentences" / f"{aid}-phrase-egg.egg").exists()
        else ""
    )
    df["vowel_an_nsp"] = df["AufnahmeID"].apply(
        lambda aid: str((FILES_DIR / aid / "vowels" / f"{aid}-a_n.nsp").relative_to(ROOT))
        if (FILES_DIR / aid / "vowels" / f"{aid}-a_n.nsp").exists()
        else ""
    )
    df.to_csv(OUT_DIR / "svd_curated.csv", index=False)
    return df


def main() -> None:
    FILES_DIR.mkdir(parents=True, exist_ok=True)
    cd_cache_dir = OUT_DIR / ".cd_cache"
    cd_cache_dir.mkdir(parents=True, exist_ok=True)
    repo = requests.get(ZENODO_RECORD_URL, timeout=45).json()
    file_map = {
        unicodedata.normalize("NFC", f["key"]): f["links"]["self"]
        for f in repo["files"]
    }

    for path_name in TARGET_PATHOLOGIES:
        key = unicodedata.normalize("NFC", f"{path_name}.zip")
        url = file_map.get(key)
        if not url:
            print(f"Missing Zenodo key for {key}", flush=True)
            continue
        cd_file = cd_cache_dir / f"{unicodedata.normalize('NFC', path_name)}.json"
        print(f"\n=== Inspecting {key} ===", flush=True)
        targets = None
        if cd_file.exists():
            try:
                raw_cd = json.loads(cd_file.read_text(encoding="utf-8"))
                targets = [SimpleNamespace(**rec) for rec in raw_cd]
                print(f"  Loaded {len(targets)} cached CD entries", flush=True)
            except Exception:
                targets = None
        if targets is None:
            for ztry in range(5):
                try:
                    hf = HTTPRangeFile(url)
                    with zipfile.ZipFile(hf) as z:
                        raw_targets = [zi for zi in z.infolist() if want_member(zi.filename)]
                    cd_payload = [
                        {
                            "filename": zi.filename,
                            "header_offset": zi.header_offset,
                            "compress_size": zi.compress_size,
                            "file_size": zi.file_size,
                            "CRC": zi.CRC,
                        }
                        for zi in raw_targets
                    ]
                    cd_file.write_text(json.dumps(cd_payload), encoding="utf-8")
                    targets = [SimpleNamespace(**rec) for rec in cd_payload]
                    break
                except Exception as exc:
                    print(f"  CD retry {ztry+1}/5 failed for {key}: {exc}", flush=True)
                    time.sleep(min(20.0, 3.0 * (ztry + 1)))
        if not targets:
            print(f"  Skipping {key} after CD retries", flush=True)
            continue
        tot_mb = sum(zi.compress_size for zi in targets) / 1048576
        print(f"  {len(targets)} target files ({tot_mb:.1f} MB compressed)", flush=True)

        ok = 0
        fail = []
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(extract_entry_range, url, zi, FILES_DIR) for zi in targets]
            for idx, fut in enumerate(as_completed(futs), 1):
                fn, success, _ = fut.result()
                if success:
                    ok += 1
                else:
                    fail.append(fn)
                if idx % 200 == 0 or idx == len(targets):
                    print(f"    {idx}/{len(targets)} (ok={ok}, fail={len(fail)})", flush=True)
        if fail:
            print(f"  Failed in {key}: {fail[:10]}", flush=True)

    df = curate_metadata()
    avail = df[df["phrase_nsp"] != ""]
    print(f"\nSVD curated sessions with phrase.nsp: {len(avail)} (unique speakers={avail['SprecherID'].nunique()})", flush=True)
    print(avail.groupby("clinical_group")["SprecherID"].nunique(), flush=True)


if __name__ == "__main__":
    main()
