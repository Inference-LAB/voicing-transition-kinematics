"""Automated RFF, Voicing-Transition Kinematics (PN-RFF / VTK), aRFF-B baseline, and EGG RFF."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.signal import butter, filtfilt, find_peaks


def estimate_speaker_f0_bounds(y: np.ndarray, sr: int) -> tuple[float, float, float]:
    """Estimate speaker median F0 (Hz) and safe adaptive search bounds [55 Hz, f0_hi]."""
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(sr))
    pitch = snd.to_pitch_cc(pitch_floor=55.0, pitch_ceiling=450.0)
    f0 = pitch.selected_array["frequency"]
    v = f0[f0 > 0]
    if len(v) < 5:
        return 140.0, 55.0, 450.0
    med = float(np.median(v))
    # Never raise f0_lo above 55 Hz so subharmonic / strained / male low cycles are retained
    f0_hi = 450.0 if med >= 280.0 else min(500.0, max(320.0, 2.3 * med))
    return med, 55.0, f0_hi


def extract_praat_pulses(
    y: np.ndarray, sr: int, f0_lo: float = 60.0, f0_hi: float = 500.0
) -> np.ndarray:
    """Extract glottal pulses (seconds) using Praat periodic cross-correlation."""
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(sr))
    pp = call(snd, "To PointProcess (periodic, cc)", float(f0_lo), float(f0_hi))
    n = int(call(pp, "Get number of points"))
    if n == 0:
        return np.array([], dtype=np.float64)
    return np.array([float(call(pp, "Get time from index", i)) for i in range(1, n + 1)], dtype=np.float64)


def _band_rms_envelope(y: np.ndarray, sr: int, lo_hz: float, hi_hz: float, hop_ms: float = 2.0, win_ms: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    nyq = 0.5 * sr
    hi = min(hi_hz, nyq * 0.95)
    lo = max(20.0, lo_hz)
    if hi <= lo:
        hi = nyq * 0.9
    b, a = butter(4, [lo / nyq, hi / nyq], btype="band")
    yf = filtfilt(b, a, y.astype(np.float64))
    win = max(8, int(round(win_ms * 1e-3 * sr)))
    hop = max(4, int(round(hop_ms * 1e-3 * sr)))
    times = []
    vals = []
    for s in range(0, max(1, len(yf) - win + 1), hop):
        seg = yf[s : s + win]
        times.append((s + 0.5 * win) / sr)
        vals.append(float(np.sqrt(np.mean(seg * seg) + 1e-18)))
    return np.asarray(times, dtype=np.float64), np.asarray(vals, dtype=np.float64)


def refine_vcv_boundaries(
    y: np.ndarray,
    sr: int,
    pulses: np.ndarray,
    c_start_coarse: float,
    c_end_coarse: float,
    manner: str,
) -> dict[str, Any]:
    """
    Refine V1-offset, consonant gap, stop burst (if stop), and V2-onset around a coarse forced-aligned span.
    Returns acoustic boundary timestamps and VOT / gap metrics.
    """
    collar = 0.09
    w0 = max(0.0, c_start_coarse - collar)
    w1 = min(len(y) / sr, c_end_coarse + collar)
    c_mid = 0.5 * (c_start_coarse + c_end_coarse)

    # Candidate glottal pulse gaps inside [w0, w1]
    in_win = pulses[(pulses >= w0 - 0.15) & (pulses <= w1 + 0.15)]
    if len(in_win) < 4:
        return {"valid_gap": False, "reason": "insufficient_local_pulses"}

    gaps = np.diff(in_win)
    # Local median period outside immediate center
    med_T = float(np.median(gaps[gaps < 0.025])) if np.any(gaps < 0.025) else float(np.median(gaps))
    # Find largest glottal gap whose midpoint is near c_mid
    cand_idx = []
    for i, g in enumerate(gaps):
        gm = 0.5 * (in_win[i] + in_win[i + 1])
        if w0 <= gm <= w1 and g >= max(0.020, 2.2 * med_T):
            cand_idx.append(i)

    if not cand_idx:
        # Fallback: pick pulse closest to c_start_coarse and c_end_coarse if a voiceless gap >= 16ms exists
        cand_all = [i for i, g in enumerate(gaps) if w0 <= 0.5 * (in_win[i] + in_win[i + 1]) <= w1 and g >= 0.015]
        if not cand_all:
            return {"valid_gap": False, "reason": "no_devoicing_gap"}
        best_i = max(cand_all, key=lambda idx: gaps[idx] - 0.5 * abs(0.5 * (in_win[idx] + in_win[idx + 1]) - c_mid))
    else:
        best_i = max(cand_idx, key=lambda idx: gaps[idx] - 0.8 * abs(0.5 * (in_win[idx] + in_win[idx + 1]) - c_mid))

    t_v1_off = float(in_win[best_i])
    t_v2_on = float(in_win[best_i + 1])
    gap_ms = (t_v2_on - t_v1_off) * 1000.0
    if gap_ms > 350.0:
        return {"valid_gap": False, "reason": "long_pause_gt_350ms"}

    # Stop burst & VOT detection inside [t_v1_off, t_v2_on]
    vot_ms = float("nan")
    burst_t = float("nan")
    if manner == "stop" and (t_v2_on - t_v1_off) >= 0.012:
        s0 = int(max(0, round((t_v1_off + 0.003) * sr)))
        s1 = int(min(len(y), round((t_v2_on - 0.002) * sr)))
        if s1 - s0 > int(0.010 * sr):
            seg = y[s0:s1]
            t_env, hf_env = _band_rms_envelope(seg, sr, 1500.0, 7500.0, hop_ms=1.0, win_ms=4.0)
            if len(hf_env) >= 6:
                # Look for sharp positive jump after the minimum closure energy
                min_idx = int(np.argmin(hf_env[: max(2, int(0.8 * len(hf_env)))]))
                post = hf_env[min_idx:]
                d_post = np.diff(post, prepend=post[0])
                pk = int(np.argmax(d_post))
                # Verify burst spike exceeds 2.5x median closure floor
                floor = float(np.median(hf_env[: min_idx + 1]) + 1e-9)
                if post[pk] > 2.2 * floor:
                    burst_t = (s0 / sr) + float(t_env[min_idx + pk])
                    cand_vot = (t_v2_on - burst_t) * 1000.0
                    if 2.0 <= cand_vot <= 180.0:
                        vot_ms = float(cand_vot)

    return {
        "valid_gap": True,
        "t_v1_off": t_v1_off,
        "t_v2_on": t_v2_on,
        "gap_ms": gap_ms,
        "burst_t": burst_t,
        "vot_ms": vot_ms,
        "med_T": med_T,
    }


def compute_arff_b_berardi(
    y: np.ndarray,
    sr: int,
    pulses_75_500: np.ndarray,
    f0_contour_75_500: tuple[np.ndarray, np.ndarray],
    fric_loc: float,
) -> dict[str, Any]:
    """
    Faithful Python replication of Berardi et al. (2025) aRFF-B pipeline (RFF_auto_MB.m).
    Returns offset/onset RFF (10 cycles) and exact rejection flags/reasons.
    """
    f0_times, f0_vals = f0_contour_75_500
    off_p = pulses_75_500[pulses_75_500 < fric_loc].copy()
    on_p = pulses_75_500[pulses_75_500 > fric_loc].copy()

    off_rej = ""
    on_rej = ""
    if len(off_p) < 11:
        off_rej = "not_enough_pulses"
    if len(on_p) < 11:
        on_rej = "not_enough_pulses"

    if not off_rej and not on_rej:
        if on_p[0] - off_p[-1] > 0.25:
            off_rej = "long_pause_between_phonemes"
            on_rej = "long_pause_between_phonemes"

    off_rff = np.full(10, np.nan)
    if not off_rej:
        # Step 1: median f0 < 100 Hz ("vocal fry")
        mask = (f0_times < fric_loc) & (f0_times > off_p[-11]) & (f0_vals > 0)
        med_f0 = float(np.median(f0_vals[mask])) if np.any(mask) else 0.0
        if med_f0 < 100.0:
            off_rej = "vocal_fry_lt_100hz"
        else:
            off_T = np.diff(off_p)
            # Step 2: last period outlier
            if len(off_T) >= 10 and off_T[-1] > np.percentile(off_T[-10:], 65) * 1.5:
                off_p = off_p[:-1]
                off_T = np.diff(off_p)
                if len(off_T) < 10 or off_T[-1] > np.percentile(off_T[-10:], 65) * 1.5:
                    off_rej = "offset_period_outlier"
            if not off_rej and len(off_T) >= 10:
                t10 = off_T[-10:]
                if float(np.var(t10, ddof=1)) > 2.9e-6:
                    off_rej = "high_variance_in_periods"
                elif np.sum(t10 > np.percentile(t10, 65) * 1.5) > 0:
                    off_rej = "other_periods_outlier"
                else:
                    off_F = 1.0 / t10
                    cand = 12.0 * np.log2(off_F / off_F[0])
                    if abs(cand[1]) > 0.8:
                        off_rej = "failure_steady_state"
                    else:
                        off_rff = cand

    on_rff = np.full(10, np.nan)
    if not on_rej:
        mask = (f0_times > fric_loc) & (f0_times < on_p[10]) & (f0_vals > 0)
        med_f0 = float(np.median(f0_vals[mask])) if np.any(mask) else 0.0
        if med_f0 < 100.0:
            on_rej = "vocal_fry_lt_100hz"
        else:
            on_T = np.diff(on_p)
            if len(on_T) >= 10 and on_T[0] > np.percentile(on_T[:10], 65) * 1.5:
                on_p = on_p[1:]
                on_T = np.diff(on_p)
                if len(on_T) < 10 or on_T[0] > np.percentile(on_T[:10], 65) * 1.5:
                    on_rej = "onset_period_outlier"
            if not on_rej and len(on_T) >= 10:
                t10 = on_T[:10]
                if float(np.var(t10, ddof=1)) > 2.9e-6:
                    on_rej = "high_variance_in_periods"
                elif np.sum(t10[1:] > np.percentile(t10, 65) * 1.5) > 0:
                    on_rej = "other_periods_outlier"
                else:
                    on_F = 1.0 / t10
                    cand = 12.0 * np.log2(on_F / on_F[9])
                    if abs(cand[8]) > 0.8:
                        on_rej = "failure_steady_state"
                    else:
                        on_rff = cand

    return {
        "arff_b_off_ok": off_rej == "",
        "arff_b_on_ok": on_rej == "",
        "arff_b_off_rej": off_rej,
        "arff_b_on_rej": on_rej,
        "arff_b_off10": float(off_rff[9]),
        "arff_b_on1": float(on_rff[0]),
        "arff_b_off_traj": off_rff,
        "arff_b_on_traj": on_rff,
    }


def _compute_local_transition_acoustics(y: np.ndarray, sr: int, t_off: float, t_on: float) -> dict[str, float]:
    """Compute pre-consonant vs post-consonant spectral tilt, CPP, and H1-H2 delta."""
    def win_feats(t0: float, t1: float) -> tuple[float, float, float]:
        s0 = max(0, int(round(t0 * sr)))
        s1 = min(len(y), int(round(t1 * sr)))
        if s1 - s0 < int(0.035 * sr):
            return float("nan"), float("nan"), float("nan")
        seg = y[s0:s1].astype(np.float64)
        seg = seg - np.mean(seg)
        if np.max(np.abs(seg)) < 1e-8:
            return float("nan"), float("nan"), float("nan")
        # Spectral tilt (1-5 kHz vs 0.1-1 kHz energy ratio in dB)
        w = np.hanning(len(seg))
        spec = np.abs(np.fft.rfft(seg * w)) ** 2
        freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
        e_lo = float(np.sum(spec[(freqs >= 80) & (freqs <= 1000)]) + 1e-18)
        e_hi = float(np.sum(spec[(freqs > 1000) & (freqs <= 5000)]) + 1e-18)
        tilt_db = 10.0 * np.log10(e_hi / e_lo)
        # H1-H2 proxy via harmonic peaks near F0 and 2*F0
        h1h2 = float("nan")
        try:
            snd = parselmouth.Sound(seg, sampling_frequency=float(sr))
            pitch = call(snd, "To Pitch", 0.0, 55.0, 500.0)
            f0s = pitch.selected_array["frequency"]
            fv = f0s[f0s > 0]
            if len(fv) >= 1:
                f0 = float(np.median(fv))
                m1 = (freqs >= 0.8 * f0) & (freqs <= 1.2 * f0)
                m2 = (freqs >= 1.7 * f0) & (freqs <= 2.3 * f0)
                if np.any(m1) and np.any(m2):
                    h1h2 = 10.0 * np.log10((float(np.max(spec[m1])) + 1e-18) / (float(np.max(spec[m2])) + 1e-18))
            pc = call(snd, "To PowerCepstrogram", 60.0, 0.002, 5000.0, 50.0)
            cpp = float(call(pc, "Get CPPS", "no", 0.01, 0.001, 60.0, 330.0, 0.05, "parabolic", 0.001, 0.0, "Exponential decay", "Robust"))
        except Exception:
            cpp = float("nan")
        return tilt_db, h1h2, cpp

    off_tilt, off_h1h2, off_cpp = win_feats(t_off - 0.06, t_off)
    on_tilt, on_h1h2, on_cpp = win_feats(t_on, t_on + 0.06)
    return {
        "off_tilt_db": off_tilt,
        "on_tilt_db": on_tilt,
        "delta_tilt_db": on_tilt - off_tilt if np.isfinite(on_tilt) and np.isfinite(off_tilt) else float("nan"),
        "off_h1h2_db": off_h1h2,
        "on_h1h2_db": on_h1h2,
        "delta_h1h2_db": on_h1h2 - off_h1h2 if np.isfinite(on_h1h2) and np.isfinite(off_h1h2) else float("nan"),
        "off_cpp_db": off_cpp,
        "on_cpp_db": on_cpp,
        "delta_cpp_db": on_cpp - off_cpp if np.isfinite(on_cpp) and np.isfinite(off_cpp) else float("nan"),
    }


def _extract_contiguous_cycles(
    pulses: np.ndarray, t_edge: float, side: str, max_cycles: int = 10, min_cycles: int = 6
) -> tuple[np.ndarray, str, dict[str, float]]:
    """
    Extract up to 10 pitch-invariant validated cycles adjacent to t_edge ('off' or 'on').
    Allows at most 1 extreme boundary glitch trim and enforces contiguous cycle chain.
    """
    if side == "off":
        sub = pulses[pulses <= t_edge + 0.002]
        if len(sub) < min_cycles + 1:
            return np.array([]), "too_few_pulses", {}
        sub = sub[-(max_cycles + 3) :]
        T = np.diff(sub)
        med_T = float(np.median(T[:-1])) if len(T) > 3 else float(np.median(T))
        # Trim at most 1 extreme boundary outlier if period deviates >80% or <45%
        if len(T) >= min_cycles + 1 and (T[-1] > 1.80 * med_T or T[-1] < 0.45 * med_T):
            sub = sub[:-1]
            T = np.diff(sub)
        valid_T = []
        for dt in T[::-1]:
            if dt > 1.75 * med_T or dt < 0.45 * med_T:
                break
            valid_T.append(dt)
            if len(valid_T) == max_cycles:
                break
        valid_T = np.asarray(valid_T[::-1], dtype=np.float64)
    else:
        sub = pulses[pulses >= t_edge - 0.002]
        if len(sub) < min_cycles + 1:
            return np.array([]), "too_few_pulses", {}
        sub = sub[: (max_cycles + 3)]
        T = np.diff(sub)
        med_T = float(np.median(T[1:])) if len(T) > 3 else float(np.median(T))
        if len(T) >= min_cycles + 1 and (T[0] > 1.80 * med_T or T[0] < 0.45 * med_T):
            sub = sub[1:]
            T = np.diff(sub)
        valid_T = []
        for dt in T:
            if dt > 1.75 * med_T or dt < 0.45 * med_T:
                break
            valid_T.append(dt)
            if len(valid_T) == max_cycles:
                break
        valid_T = np.asarray(valid_T, dtype=np.float64)

    if len(valid_T) < min_cycles:
        return np.array([]), "too_few_contiguous_cycles", {"n_valid_cycles": float(len(valid_T))}

    # Pitch-invariant log-period irregularity (semitones)
    step_st = 12.0 * np.diff(np.log2(valid_T))
    steady_steps = step_st[:-1] if side == "off" else step_st[1:]
    jitter_st = float(np.std(steady_steps)) if len(steady_steps) >= 2 else float(np.std(step_st))
    edge_jitter_st = float(np.std(step_st[-3:] if side == "off" else step_st[:3])) if len(step_st) >= 3 else jitter_st
    max_steady_jump_st = float(np.max(np.abs(steady_steps))) if len(steady_steps) > 0 else 0.0
    max_edge_jump_st = float(np.abs(step_st[-1] if side == "off" else step_st[0])) if len(step_st) > 0 else 0.0

    # Reject only chaotic/octave-jumping vowel tracking (>6.5 ST steady jump, >9.5 ST edge jump, or >3.5 ST steady jitter)
    if max_steady_jump_st > 6.5 or max_edge_jump_st > 9.5 or jitter_st > 3.5:
        return np.array([]), "extreme_aperiodicity", {
            "n_valid_cycles": float(len(valid_T)),
            "jitter_st": jitter_st,
            "edge_jitter_st": edge_jitter_st,
        }

    return valid_T, "", {
        "n_valid_cycles": float(len(valid_T)),
        "jitter_st": jitter_st,
        "edge_jitter_st": edge_jitter_st,
    }


def _trajectory_metrics(T: np.ndarray, side: str) -> dict[str, Any]:
    """Compute raw RFF, prosody-detrended RFF, slopes, and AUCs from cycle periods T."""
    n = len(T)
    if n < 6:
        return {}
    F = 1.0 / T
    # Pad to 10-slot canonical array if 6..9 cycles
    # For offset: align at cycle 10 (closest to consonant = index 9)
    # For onset: align at cycle 1 (closest to consonant = index 0)
    if side == "off":
        f_ref = F[0]
        f_ref3 = float(np.median(F[: min(3, n)]))
        raw = 12.0 * np.log2(F / f_ref)
        rob = 12.0 * np.log2(F / f_ref3)
        k_fit = max(3, min(5, n - 2))
        x = np.arange(n, dtype=np.float64)
        slope_fit, inter_fit = np.polyfit(x[:k_fit], 12.0 * np.log2(F[:k_fit] / f_ref3), 1)
        detrend = rob - (slope_fit * x + inter_fit)
        off_canon = np.full(10, np.nan)
        det_canon = np.full(10, np.nan)
        off_canon[10 - n :] = raw
        det_canon[10 - n :] = detrend
        slope_edge = float((raw[-1] - raw[-3]) / 2.0)
        return {
            "n_cycles": n,
            "traj": off_canon,
            "det_traj": det_canon,
            "edge": float(raw[-1]),          # Off10
            "edge_rob": float(rob[-1]),
            "edge_det": float(detrend[-1]),
            "edge_slope": slope_edge,
            "auc": float(np.mean(raw)),
            "det_auc": float(np.mean(detrend)),
            "prosody_slope": float(slope_fit),
        }
    else:
        f_ref = F[-1]
        f_ref3 = float(np.median(F[-min(3, n) :]))
        raw = 12.0 * np.log2(F / f_ref)
        rob = 12.0 * np.log2(F / f_ref3)
        k_fit = max(3, min(5, n - 2))
        x = np.arange(n, dtype=np.float64)
        slope_fit, inter_fit = np.polyfit(x[-k_fit:], 12.0 * np.log2(F[-k_fit:] / f_ref3), 1)
        detrend = rob - (slope_fit * x + inter_fit)
        on_canon = np.full(10, np.nan)
        det_canon = np.full(10, np.nan)
        on_canon[:n] = raw
        det_canon[:n] = detrend
        slope_edge = float((raw[2] - raw[0]) / 2.0)
        return {
            "n_cycles": n,
            "traj": on_canon,
            "det_traj": det_canon,
            "edge": float(raw[0]),           # On1
            "edge_rob": float(rob[0]),
            "edge_det": float(detrend[0]),
            "edge_slope": slope_edge,
            "auc": float(np.mean(raw)),
            "det_auc": float(np.mean(detrend)),
            "prosody_slope": float(slope_fit),
        }


def compute_pn_rff_vtk(
    y: np.ndarray,
    sr: int,
    pulses_adapt: np.ndarray,
    c_start_coarse: float,
    c_end_coarse: float,
    manner: str,
) -> dict[str, Any]:
    """Compute Pitch- & Prosody-Normalized RFF + full Voicing-Transition Kinematics for one VCV token."""
    bnd = refine_vcv_boundaries(y, sr, pulses_adapt, c_start_coarse, c_end_coarse, manner)
    if not bnd["valid_gap"]:
        loc_ac = _compute_local_transition_acoustics(y, sr, c_start_coarse, c_end_coarse)
        out = {
            "pn_off_ok": False,
            "pn_on_ok": False,
            "pn_off_10cyc": False,
            "pn_on_10cyc": False,
            "n_cycles_off": 0,
            "n_cycles_on": 0,
            "pn_off_rej": bnd["reason"],
            "pn_on_rej": bnd["reason"],
            "gap_reason": bnd["reason"],
            "vot_ms": float("nan"),
            "gap_ms": float("nan"),
        }
        out.update(loc_ac)
        return out

    t_off = bnd["t_v1_off"]
    t_on = bnd["t_v2_on"]
    off_T, off_rej, off_meta = _extract_contiguous_cycles(pulses_adapt, t_off, "off")
    on_T, on_rej, on_meta = _extract_contiguous_cycles(pulses_adapt, t_on, "on")

    off_m = _trajectory_metrics(off_T, "off") if off_rej == "" else {}
    on_m = _trajectory_metrics(on_T, "on") if on_rej == "" else {}
    loc_ac = _compute_local_transition_acoustics(y, sr, t_off, t_on)

    res: dict[str, Any] = {
        "pn_off_ok": off_rej == "",
        "pn_on_ok": on_rej == "",
        "pn_off_10cyc": off_m.get("n_cycles", 0) == 10,
        "pn_on_10cyc": on_m.get("n_cycles", 0) == 10,
        "n_cycles_off": off_m.get("n_cycles", int(off_meta.get("n_valid_cycles", 0))),
        "n_cycles_on": on_m.get("n_cycles", int(on_meta.get("n_valid_cycles", 0))),
        "pn_off_rej": off_rej,
        "pn_on_rej": on_rej,
        "gap_reason": "",
        "t_v1_off": t_off,
        "t_v2_on": t_on,
        "gap_ms": bnd["gap_ms"],
        "vot_ms": bnd["vot_ms"],
        "off_jitter_st": off_meta.get("edge_jitter_st", float("nan")),
        "on_jitter_st": on_meta.get("edge_jitter_st", float("nan")),
        "pn_off10": off_m.get("edge", float("nan")),
        "pn_off10_rob": off_m.get("edge_rob", float("nan")),
        "pn_off10_det": off_m.get("edge_det", float("nan")),
        "pn_off_slope": off_m.get("edge_slope", float("nan")),
        "pn_off_auc": off_m.get("auc", float("nan")),
        "pn_on1": on_m.get("edge", float("nan")),
        "pn_on1_rob": on_m.get("edge_rob", float("nan")),
        "pn_on1_det": on_m.get("edge_det", float("nan")),
        "pn_on_slope": on_m.get("edge_slope", float("nan")),
        "pn_on_auc": on_m.get("auc", float("nan")),
        "pn_off_traj": off_m.get("traj", np.full(10, np.nan)),
        "pn_on_traj": on_m.get("traj", np.full(10, np.nan)),
        "pn_off_det_traj": off_m.get("det_traj", np.full(10, np.nan)),
        "pn_on_det_traj": on_m.get("det_traj", np.full(10, np.nan)),
    }
    res.update(loc_ac)
    if res["pn_off_ok"] and res["pn_on_ok"]:
        res["pn_asym"] = res["pn_on1"] - res["pn_off10"]
        res["pn_asym_det"] = res["pn_on1_det"] - res["pn_off10_det"]
    else:
        res["pn_asym"] = float("nan")
        res["pn_asym_det"] = float("nan")
    return res


_EGG_CACHE: dict[tuple[int, float, float], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _prepare_egg_gci(egg: np.ndarray, sr_egg: int, f0_spk_med: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bandpass EGG, auto-orient closure polarity from dEGG, and extract Praat-CC EGG glottal pulses."""
    step = max(1, len(egg) // 32)
    key = (len(egg), float(np.sum(egg[::step])), float(egg[len(egg) // 2]))
    if key in _EGG_CACHE:
        return _EGG_CACHE[key]
    if len(_EGG_CACHE) > 8:
        _EGG_CACHE.clear()
    nyq = 0.5 * sr_egg
    b, a = butter(3, [50.0 / nyq, min(1500.0, nyq * 0.9) / nyq], btype="band")
    ef = filtfilt(b, a, egg)
    degg = np.gradient(ef)

    # Auto-detect GCI closure polarity from overall voiced dEGG skewness
    pos_pk = float(np.percentile(degg, 99.5))
    neg_pk = float(np.abs(np.percentile(degg, 0.5)))
    gci_sig = degg if pos_pk >= neg_pk else -degg
    egg_pol = ef if pos_pk >= neg_pk else -ef

    f0_lo = 55.0
    f0_hi = min(500.0, max(250.0, 2.5 * f0_spk_med))
    gci_times = extract_praat_pulses(egg_pol, sr_egg, f0_lo, f0_hi)
    _EGG_CACHE[key] = (egg_pol, gci_sig, gci_times)
    return egg_pol, gci_sig, gci_times


def extract_egg_rff(
    egg: np.ndarray,
    sr_egg: int,
    t_off_ac: float,
    t_on_ac: float,
    f0_spk_med: float,
) -> dict[str, Any]:
    """
    Extract ground-truth glottal-closure-instant (hybrid Praat-CC + dEGG) RFF and Contact Quotient (CQ)
    from SVD 50 kHz EGG waveform aligned to acoustic transition timestamps.
    """
    egg = np.asarray(egg, dtype=np.float64).squeeze()
    egg_pol, _, gci_times = _prepare_egg_gci(egg, sr_egg, f0_spk_med)

    # Locate EGG consonant gap overlapping/nearest acoustic [t_off_ac, t_on_ac]
    loc_gci = gci_times[(gci_times >= t_off_ac - 0.16) & (gci_times <= t_on_ac + 0.16)]
    if len(loc_gci) < 6:
        return {"egg_off_ok": False, "egg_on_ok": False}

    c_mid = 0.5 * (t_off_ac + t_on_ac)
    gaps = np.diff(loc_gci)
    cand = [i for i, g in enumerate(gaps) if (t_off_ac - 0.045) <= 0.5 * (loc_gci[i] + loc_gci[i + 1]) <= (t_on_ac + 0.045) and g >= 0.012]
    if not cand:
        # Fallback: evaluate directly at acoustic boundary edges if Praat-CC bridged faint voicing
        t_off_egg = t_off_ac
        t_on_egg = t_on_ac
    else:
        best_i = max(cand, key=lambda idx: gaps[idx] - 0.5 * abs(0.5 * (loc_gci[idx] + loc_gci[idx + 1]) - c_mid))
        t_off_egg = float(loc_gci[best_i])
        t_on_egg = float(loc_gci[best_i + 1])

    off_T, off_rej, _ = _extract_contiguous_cycles(gci_times, t_off_egg, "off")
    on_T, on_rej, _ = _extract_contiguous_cycles(gci_times, t_on_egg, "on")
    off_m = _trajectory_metrics(off_T, "off") if off_rej == "" else {}
    on_m = _trajectory_metrics(on_T, "on") if on_rej == "" else {}

    # Compute Contact Quotient (25% hybrid threshold) on first 3 onset cycles vs steady 8-10 cycles
    def mean_cq(times_arr: np.ndarray) -> float:
        cqs = []
        for a_t, b_t in zip(times_arr[:-1], times_arr[1:]):
            i0, i1 = int(round(a_t * sr_egg)), int(round(b_t * sr_egg))
            if i1 - i0 < 15:
                continue
            cyc = egg_pol[i0:i1]
            cmin, cmax = float(np.min(cyc)), float(np.max(cyc))
            if cmax - cmin <= 1e-8:
                continue
            thr = cmin + 0.25 * (cmax - cmin)
            cqs.append(float(np.mean(cyc >= thr)))
        return float(np.mean(cqs)) if cqs else float("nan")

    cq_on_early = float("nan")
    cq_on_steady = float("nan")
    on_sub = gci_times[gci_times >= t_on_egg - 0.001][:11]
    if len(on_sub) >= 10:
        cq_on_early = mean_cq(on_sub[:4])
        cq_on_steady = mean_cq(on_sub[6:10])

    return {
        "egg_off_ok": off_rej == "",
        "egg_on_ok": on_rej == "",
        "egg_gap_ms": (t_on_egg - t_off_egg) * 1000.0,
        "egg_off10": off_m.get("edge", float("nan")),
        "egg_on1": on_m.get("edge", float("nan")),
        "egg_off_det": off_m.get("edge_det", float("nan")),
        "egg_on_det": on_m.get("edge_det", float("nan")),
        "egg_off_traj": off_m.get("traj", np.full(10, np.nan)),
        "egg_on_traj": on_m.get("traj", np.full(10, np.nan)),
        "egg_cq_on_early": cq_on_early,
        "egg_cq_on_steady": cq_on_steady,
        "egg_cq_delta": cq_on_early - cq_on_steady if np.isfinite(cq_on_early) and np.isfinite(cq_on_steady) else float("nan"),
    }
