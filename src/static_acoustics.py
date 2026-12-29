"""Static & global voice quality acoustic baselines (CPPS, AVQI v03.01, SNR/noise audit)."""

from __future__ import annotations

import numpy as np
import parselmouth
from parselmouth.praat import call


def compute_snr_audit(y: np.ndarray, sr: int) -> dict[str, float]:
    """Estimate active speech RMS, noise floor dBFS, SNR (dB), and clipping rate."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim > 1:
        y = y[:, 0]
    if len(y) < int(0.1 * sr):
        return {"snr_db": np.nan, "noise_floor_dbfs": np.nan, "speech_rms_dbfs": np.nan, "clip_frac": np.nan}
    y = y - np.mean(y)
    win = max(1, int(0.02 * sr))
    hop = max(1, int(0.01 * sr))
    frames = []
    for start in range(0, len(y) - win + 1, hop):
        seg = y[start : start + win]
        frames.append(float(np.sqrt(np.mean(seg * seg) + 1e-18)))
    rms_arr = np.asarray(frames, dtype=np.float64)
    noise_rms = float(np.percentile(rms_arr, 10))
    speech_rms = float(np.percentile(rms_arr, 90))
    noise_db = 20.0 * np.log10(max(noise_rms, 1e-9))
    speech_db = 20.0 * np.log10(max(speech_rms, 1e-9))
    clip_frac = float(np.mean(np.abs(y) >= 0.999))
    return {
        "snr_db": speech_db - noise_db,
        "noise_floor_dbfs": noise_db,
        "speech_rms_dbfs": speech_db,
        "clip_frac": clip_frac,
    }


def extract_cpps_praat(snd: parselmouth.Sound, mode: str = "standard") -> float:
    """Compute Praat CPPS on a Sound object."""
    try:
        if snd.duration < 0.15:
            return float("nan")
        pc = call(snd, "To PowerCepstrogram", 60.0, 0.002, 5000.0, 50.0)
        if mode == "avqi":
            return float(
                call(
                    pc,
                    "Get CPPS",
                    "yes",
                    0.02,
                    0.0005,
                    60.0,
                    330.0,
                    0.05,
                    "parabolic",
                    0.001,
                    0.0,
                    "Straight",
                    "Robust",
                )
            )
        return float(
            call(
                pc,
                "Get CPPS",
                "no",
                0.01,
                0.001,
                60.0,
                330.0,
                0.05,
                "parabolic",
                0.001,
                0.0,
                "Exponential decay",
                "Robust",
            )
        )
    except Exception:
        return float("nan")


def extract_voiced_continuous_segment(
    y: np.ndarray, sr: int, max_voiced_s: float = 3.0
) -> np.ndarray:
    """Extract voiced frames from connected speech (mimicking Barsties & Maryn AVQI voiced-only CS)."""
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(sr))
    pp = call(snd, "To PointProcess (periodic, cc)", 60.0, 500.0)
    tg = call(pp, "To TextGrid (vuv)", 0.02, 0.01)
    n_int = int(call(tg, "Get number of intervals", 1))
    chunks = []
    tot_samples = 0
    cap = int(max_voiced_s * sr)
    for idx in range(1, n_int + 1):
        lab = str(call(tg, "Get label of interval", 1, idx)).strip()
        if lab == "V":
            t0 = float(call(tg, "Get start time of interval", 1, idx))
            t1 = float(call(tg, "Get end time of interval", 1, idx))
            s0, s1 = max(0, int(round(t0 * sr))), min(len(y), int(round(t1 * sr)))
            if s1 > s0:
                seg = y[s0:s1]
                need = cap - tot_samples
                if need <= 0:
                    break
                if len(seg) > need:
                    seg = seg[:need]
                chunks.append(seg)
                tot_samples += len(seg)
    if not chunks:
        return y[: min(len(y), cap)]
    return np.concatenate(chunks)


def compute_avqi_v0301(
    cs_audio: np.ndarray,
    vowel_audio: np.ndarray | None,
    sr: int,
) -> dict[str, float]:
    """
    Compute AVQI v03.01 (Barsties & Maryn 2016) + component acoustics.
    If sustained vowel_audio is unavailable, uses connected speech only for CS-CPPS and reports NaN for AVQI.
    """
    cs = np.asarray(cs_audio, dtype=np.float64)
    if cs.ndim > 1:
        cs = cs[:, 0]
    cs = cs - np.mean(cs)
    if np.max(np.abs(cs)) > 0:
        cs = cs / (np.max(np.abs(cs)) + 1e-12) * 0.9

    snd_cs = parselmouth.Sound(cs, sampling_frequency=float(sr))
    cpps_cs_std = extract_cpps_praat(snd_cs, mode="standard")
    cpps_cs_voiced = float("nan")
    voiced_cs = extract_voiced_continuous_segment(cs, sr, max_voiced_s=3.0)
    if len(voiced_cs) >= int(0.25 * sr):
        cpps_cs_voiced = extract_cpps_praat(
            parselmouth.Sound(voiced_cs, sampling_frequency=float(sr)), mode="standard"
        )

    out = {
        "cpps_cs_all": cpps_cs_std,
        "cpps_cs_voiced": cpps_cs_voiced,
        "cpps_vowel_a": float("nan"),
        "avqi_v0301": float("nan"),
        "avqi_cpps": float("nan"),
        "avqi_hnr": float("nan"),
        "avqi_shim_pct": float("nan"),
        "avqi_shdb": float("nan"),
        "avqi_slope": float("nan"),
        "avqi_tilt": float("nan"),
        "cs_f0_median_hz": float("nan"),
        "cs_f0_iqr_st": float("nan"),
        "cs_voiced_frac": float("nan"),
    }

    # Global pitch statistics on connected speech
    try:
        pitch = call(snd_cs, "To Pitch", 0.0, 60.0, 500.0)
        f0_vals = pitch.selected_array["frequency"]
        f0_v = f0_vals[f0_vals > 0]
        out["cs_voiced_frac"] = float(len(f0_v) / max(1, len(f0_vals)))
        if len(f0_v) >= 5:
            out["cs_f0_median_hz"] = float(np.median(f0_v))
            st_v = 12.0 * np.log2(f0_v / np.median(f0_v))
            out["cs_f0_iqr_st"] = float(np.percentile(st_v, 75) - np.percentile(st_v, 25))
    except Exception:
        pass

    if vowel_audio is None or len(vowel_audio) < int(0.3 * sr):
        return out

    vw = np.asarray(vowel_audio, dtype=np.float64)
    if vw.ndim > 1:
        vw = vw[:, 0]
    vw = vw - np.mean(vw)
    # Trim up to medial 3.0 s of sustained vowel
    target_n = int(3.0 * sr)
    if len(vw) > target_n:
        mid = len(vw) // 2
        vw = vw[mid - target_n // 2 : mid + target_n // 2]
    if np.max(np.abs(vw)) > 0:
        vw = vw / (np.max(np.abs(vw)) + 1e-12) * 0.9

    snd_vw = parselmouth.Sound(vw, sampling_frequency=float(sr))
    out["cpps_vowel_a"] = extract_cpps_praat(snd_vw, mode="standard")

    # Concatenate voiced continuous speech + 3s vowel for AVQI v03.01
    if len(voiced_cs) > 0 and np.max(np.abs(voiced_cs)) > 0:
        voiced_cs_norm = voiced_cs / (np.max(np.abs(voiced_cs)) + 1e-12) * 0.9
    else:
        voiced_cs_norm = voiced_cs
    combo = np.concatenate([voiced_cs_norm, vw])
    snd_combo = parselmouth.Sound(combo, sampling_frequency=float(sr))

    try:
        cpps_a = extract_cpps_praat(snd_combo, mode="avqi")
        hnr_obj = call(snd_combo, "To Harmonicity (cc)", 0.01, 75.0, 0.1, 1.0)
        hnr = float(call(hnr_obj, "Get mean", 0.0, 0.0))
        pp = call(snd_combo, "To PointProcess (periodic, cc)", 60.0, 500.0)
        shim = float(call([snd_combo, pp], "Get shimmer (local)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6)) * 100.0
        shdb = float(call([snd_combo, pp], "Get shimmer (local_dB)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6))
        ltas = call(snd_combo, "To Ltas", 1.0)
        slope = float(call(ltas, "Get slope", 0.0, 1000.0, 1000.0, 10000.0, "energy"))
        ltas_trend = call(ltas, "Compute trend line", 1.0, 10000.0)
        tilt = float(call(ltas_trend, "Get slope", 0.0, 1000.0, 1000.0, 10000.0, "energy"))

        avqi = (4.152 - 0.177 * cpps_a - 0.006 * hnr - 0.037 * shim + 0.941 * shdb + 0.010 * slope + 0.093 * tilt) * 2.8902
        out.update(
            {
                "avqi_v0301": float(avqi),
                "avqi_cpps": cpps_a,
                "avqi_hnr": hnr,
                "avqi_shim_pct": shim,
                "avqi_shdb": shdb,
                "avqi_slope": slope,
                "avqi_tilt": tilt,
            }
        )
    except Exception:
        pass
    return out
