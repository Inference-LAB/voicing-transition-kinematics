"""Comprehensive experimental evaluation suite (Exp 1 - Exp 5) for Journal of Voice study."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
TAB_DIR = RES_DIR / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)


def paired_bootstrap_delta(
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_full: np.ndarray,
    metric: str = "r2",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap CI and two-sided p-value for delta metric (full - base)."""
    rng = np.random.default_rng(seed)
    mask = np.isfinite(y_true) & np.isfinite(pred_base) & np.isfinite(pred_full)
    yt, pb, pf = y_true[mask], pred_base[mask], pred_full[mask]
    n = len(yt)
    if n < 15:
        return {"delta": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p": float("nan")}

    def calc(y, p1, p2):
        if metric == "r2":
            return r2_score(y, p2) - r2_score(y, p1)
        if metric == "mae":
            return mean_absolute_error(y, p2) - mean_absolute_error(y, p1)
        if metric == "auroc":
            if len(np.unique(y)) < 2:
                return np.nan
            return roc_auc_score(y, p2) - roc_auc_score(y, p1)
        raise ValueError(metric)

    obs = calc(yt, pb, pf)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        d = calc(yt[idx], pb[idx], pf[idx])
        if np.isfinite(d):
            deltas.append(d)
    arr = np.asarray(deltas)
    lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
    # Two-sided bootstrap p around 0
    if metric == "mae":
        p = float(2.0 * min(np.mean(arr >= 0), np.mean(arr <= 0)))
    else:
        p = float(2.0 * min(np.mean(arr <= 0), np.mean(arr >= 0)))
    return {"delta": float(obs), "ci_lo": lo, "ci_hi": hi, "p": min(1.0, max(p, 1.0 / n_boot))}


def add_fdr(df: pd.DataFrame, p_col: str, q_col: str = "fdr_q") -> pd.DataFrame:
    """Attach Benjamini-Hochberg FDR q-values cleanly when finite p-values exist."""
    if len(df) == 0 or p_col not in df.columns:
        return df
    out = df.copy()
    out[q_col] = np.nan
    m = np.isfinite(out[p_col].to_numpy(dtype=float))
    if m.sum() >= 1:
        _, qvals, _, _ = multipletests(out.loc[m, p_col].to_numpy(dtype=float), method="fdr_bh")
        out.loc[m, q_col] = qvals
    return out


def exp1_retention_and_egg(
    pvqd_tok: pd.DataFrame,
    avfad_tok: pd.DataFrame | None,
    svd_tok: pd.DataFrame | None,
) -> None:
    """Exp 1A: Retention / bias audit (aRFF-B vs PN-RFF); Exp 1B: SVD EGG ground-truth validation."""
    print("\n=== Experiment 1: Retention Bias Audit & Simultaneous EGG Validation ===", flush=True)
    svd_tok_prim = svd_tok[~svd_tok["is_post_op"].fillna(False)].copy() if svd_tok is not None and "is_post_op" in svd_tok.columns else svd_tok
    ret_rows = []
    for cname, df in [("PVQD", pvqd_tok), ("AVFAD", avfad_tok), ("SVD_primary", svd_tok_prim)]:
        if df is None or len(df) == 0:
            continue
        for grp, sub in [("ALL", df)] + [(g, d) for g, d in df.groupby("clinical_group")]:
            ret_rows.append(
                {
                    "corpus": cname,
                    "group": grp,
                    "n_tokens": len(sub),
                    "arff_b_off_ret_pct": 100.0 * sub["arff_b_off_ok"].mean(),
                    "arff_b_on_ret_pct": 100.0 * sub["arff_b_on_ok"].mean(),
                    "arff_b_both_ret_pct": 100.0 * (sub["arff_b_off_ok"] & sub["arff_b_on_ok"]).mean(),
                    "pn_off_ret_pct": 100.0 * sub["pn_off_ok"].mean(),
                    "pn_on_ret_pct": 100.0 * sub["pn_on_ok"].mean(),
                    "pn_both_ret_pct": 100.0 * (sub["pn_off_ok"] & sub["pn_on_ok"]).mean(),
                }
            )
    pd.DataFrame(ret_rows).to_csv(TAB_DIR / "exp1a_retention_by_group.csv", index=False)

    # Bias audit in PVQD: Sex & Severity chi-square / odds ratio check
    bias_rows = []
    bias_test_rows = []
    if "sex" in pvqd_tok.columns:
        for sx, sub in pvqd_tok.groupby("sex"):
            bias_rows.append(
                {
                    "corpus": "PVQD",
                    "stratum": f"Sex={sx}",
                    "n_tokens": len(sub),
                    "arff_b_both_pct": 100.0 * (sub["arff_b_off_ok"] & sub["arff_b_on_ok"]).mean(),
                    "arff_b_fry_rej_pct": 100.0 * ((sub["arff_b_off_rej"] == "vocal_fry_lt_100hz") | (sub["arff_b_on_rej"] == "vocal_fry_lt_100hz")).mean(),
                    "arff_b_var_rej_pct": 100.0 * ((sub["arff_b_off_rej"] == "high_variance_in_periods") | (sub["arff_b_on_rej"] == "high_variance_in_periods")).mean(),
                    "pn_both_pct": 100.0 * (sub["pn_off_ok"] & sub["pn_on_ok"]).mean(),
                }
            )
        m_sub = pvqd_tok[pvqd_tok["sex"] == "M"]
        f_sub = pvqd_tok[pvqd_tok["sex"] == "F"]
        if len(m_sub) > 10 and len(f_sub) > 10:
            for test_name, m_flag, f_flag in [
                ("Sex_M_vs_F_aRFF_B_Fry_Rej", (m_sub["arff_b_off_rej"] == "vocal_fry_lt_100hz") | (m_sub["arff_b_on_rej"] == "vocal_fry_lt_100hz"), (f_sub["arff_b_off_rej"] == "vocal_fry_lt_100hz") | (f_sub["arff_b_on_rej"] == "vocal_fry_lt_100hz")),
                ("Sex_M_vs_F_aRFF_B_Both_Ret", m_sub["arff_b_off_ok"] & m_sub["arff_b_on_ok"], f_sub["arff_b_off_ok"] & f_sub["arff_b_on_ok"]),
                ("Sex_M_vs_F_PN_Both_Ret", m_sub["pn_off_ok"] & m_sub["pn_on_ok"], f_sub["pn_off_ok"] & f_sub["pn_on_ok"]),
            ]:
                tab = np.array([[int(m_flag.sum()), int((~m_flag).sum())], [int(f_flag.sum()), int((~f_flag).sum())]])
                or_val, p_val = stats.fisher_exact(tab)
                bias_test_rows.append({"test": test_name, "m_pct": 100.0 * float(m_flag.mean()), "f_pct": 100.0 * float(f_flag.mean()), "odds_ratio": float(or_val), "p_val": float(p_val)})
    if "CAPE-V Severity" in pvqd_tok.columns:
        sev_bins = pd.cut(pvqd_tok["CAPE-V Severity"], bins=[-1, 10, 35, 65, 101], labels=["Normal(<10)", "Mild(10-35)", "Mod(35-65)", "Severe(>65)"])
        for b, sub in pvqd_tok.groupby(sev_bins, observed=False):
            bias_rows.append(
                {
                    "corpus": "PVQD",
                    "stratum": f"Sev={b}",
                    "n_tokens": len(sub),
                    "arff_b_both_pct": 100.0 * (sub["arff_b_off_ok"] & sub["arff_b_on_ok"]).mean(),
                    "arff_b_fry_rej_pct": 100.0 * ((sub["arff_b_off_rej"] == "vocal_fry_lt_100hz") | (sub["arff_b_on_rej"] == "vocal_fry_lt_100hz")).mean(),
                    "arff_b_var_rej_pct": 100.0 * ((sub["arff_b_off_rej"] == "high_variance_in_periods") | (sub["arff_b_on_rej"] == "high_variance_in_periods")).mean(),
                    "pn_both_pct": 100.0 * (sub["pn_off_ok"] & sub["pn_on_ok"]).mean(),
                }
            )
        norm_s = pvqd_tok[pvqd_tok["CAPE-V Severity"] <= 10]
        sev_s = pvqd_tok[pvqd_tok["CAPE-V Severity"] > 65]
        if len(norm_s) > 10 and len(sev_s) > 10:
            for test_name, n_f, s_f in [
                ("Sev_Normal_vs_Severe_aRFF_B_Ret", norm_s["arff_b_off_ok"] & norm_s["arff_b_on_ok"], sev_s["arff_b_off_ok"] & sev_s["arff_b_on_ok"]),
                ("Sev_Normal_vs_Severe_PN_Ret", norm_s["pn_off_ok"] & norm_s["pn_on_ok"], sev_s["pn_off_ok"] & sev_s["pn_on_ok"]),
            ]:
                tab = np.array([[int(s_f.sum()), int((~s_f).sum())], [int(n_f.sum()), int((~n_f).sum())]])
                or_val, p_val = stats.fisher_exact(tab)
                bias_test_rows.append({"test": test_name, "m_pct": 100.0 * float(n_f.mean()), "f_pct": 100.0 * float(s_f.mean()), "odds_ratio": float(or_val), "p_val": float(p_val)})
    pd.DataFrame(bias_rows).to_csv(TAB_DIR / "exp1a_pvqd_bias_audit.csv", index=False)
    if bias_test_rows:
        pd.DataFrame(bias_test_rows).to_csv(TAB_DIR / "exp1a_pvqd_bias_tests.csv", index=False)

    # Exp 1B: SVD Simultaneous EGG validation
    if svd_tok is not None and "egg_on1" in svd_tok.columns:
        egg_rows = []
        pairs = [
            ("Offset_RFF10", "pn_off10", "egg_off10", "PN-RFF"),
            ("Offset_RFF10_det", "pn_off10_det", "egg_off_det", "PN-RFF_detrended"),
            ("Offset_RFF10_aRFF-B", "arff_b_off10", "egg_off10", "aRFF-B"),
            ("Onset_RFF1", "pn_on1", "egg_on1", "PN-RFF"),
            ("Onset_RFF1_det", "pn_on1_det", "egg_on_det", "PN-RFF_detrended"),
            ("Onset_RFF1_aRFF-B", "arff_b_on1", "egg_on1", "aRFF-B"),
        ]
        for grp, sub in [("ALL", svd_tok)] + [(g, d) for g, d in svd_tok.groupby("clinical_group")]:
            for metric_name, ac_col, eg_col, method in pairs:
                m = np.isfinite(sub[ac_col]) & np.isfinite(sub[eg_col])
                if m.sum() < 15:
                    continue
                x = sub.loc[m, ac_col].to_numpy()
                y = sub.loc[m, eg_col].to_numpy()
                r, p_r = stats.pearsonr(x, y)
                rho, _ = stats.spearmanr(x, y)
                rmse = float(np.sqrt(np.mean((x - y) ** 2)))
                mae = float(np.mean(np.abs(x - y)))
                mbe = float(np.mean(x - y))
                egg_rows.append(
                    {
                        "group": grp,
                        "metric": metric_name,
                        "method": method,
                        "n_valid_pairs": int(m.sum()),
                        "pearson_r": float(r),
                        "p_val": float(p_r),
                        "spearman_rho": float(rho),
                        "rmse_st": rmse,
                        "mae_st": mae,
                        "mbe_st": mbe,
                    }
                )
        # Also quantify false rejections by aRFF-B where EGG had valid glottal cycles!
        ab_off = svd_tok["arff_b_off_ok"].fillna(False).astype(bool)
        ab_on = svd_tok["arff_b_on_ok"].fillna(False).astype(bool)
        pn_off = svd_tok["pn_off_ok"].fillna(False).astype(bool)
        pn_on = svd_tok["pn_on_ok"].fillna(False).astype(bool)
        eg_off = svd_tok["egg_off_ok"].fillna(False).astype(bool)
        eg_on = svd_tok["egg_on_ok"].fillna(False).astype(bool)
        false_rej_off = int(((~ab_off) & eg_off).sum())
        false_rej_on = int(((~ab_on) & eg_on).sum())
        pn_rec_off = int((pn_off & (~ab_off) & eg_off).sum())
        pn_rec_on = int((pn_on & (~ab_on) & eg_on).sum())
        egg_summary = {
            "total_svd_tokens": int(len(svd_tok)),
            "arff_b_false_rej_with_valid_egg_off": false_rej_off,
            "arff_b_false_rej_with_valid_egg_on": false_rej_on,
            "pn_recovered_with_valid_egg_off": pn_rec_off,
            "pn_recovered_with_valid_egg_on": pn_rec_on,
        }
        pd.DataFrame([egg_summary]).to_csv(TAB_DIR / "exp1b_egg_false_rejection_audit.csv", index=False)
        pd.DataFrame(egg_rows).to_csv(TAB_DIR / "exp1b_egg_validation.csv", index=False)

        # Physiological EGG Contact Quotient dynamics across clinical groups & top primary pathologies
        cq_rows = []
        cq_src = svd_tok_prim if svd_tok_prim is not None else svd_tok
        cq_cols = [c for c in ("egg_cq_on_early", "egg_cq_on_steady", "egg_cq_delta", "egg_gap_ms") if c in cq_src.columns]
        if cq_cols:
            h_df = cq_src[cq_src["clinical_group"] == "Healthy"]
            for col_name, subsets in [
                ("clinical_group", list(cq_src.groupby("clinical_group"))),
                (
                    "primary_pathology",
                    [(p, d) for p, d in cq_src.groupby("primary_pathology") if len(d) >= 30],
                ),
            ]:
                for lvl, gdf in subsets:
                    rec = {"stratum_type": col_name, "stratum": lvl, "n_tokens": int(len(gdf))}
                    for c in cq_cols:
                        vals = pd.to_numeric(gdf[c], errors="coerce").dropna()
                        hv = pd.to_numeric(h_df[c], errors="coerce").dropna()
                        rec[f"{c}_mean"] = float(vals.mean()) if len(vals) else float("nan")
                        rec[f"{c}_sd"] = float(vals.std(ddof=1)) if len(vals) >= 2 else float("nan")
                        if lvl != "Healthy" and lvl != "healthy" and len(vals) >= 10 and len(hv) >= 10:
                            _, p_mw = stats.mannwhitneyu(vals, hv, alternative="two-sided")
                            rec[f"{c}_p_vs_healthy"] = float(p_mw)
                        else:
                            rec[f"{c}_p_vs_healthy"] = float("nan")
                    cq_rows.append(rec)
            pd.DataFrame(cq_rows).to_csv(TAB_DIR / "exp1b_egg_cq_by_group.csv", index=False)
        print("  Saved Exp 1A & 1B tables.", flush=True)


def exp2_trajectories_and_manner(
    pvqd_tok: pd.DataFrame,
    avfad_tok: pd.DataFrame | None,
    svd_tok: pd.DataFrame | None,
) -> None:
    """Exp 2: Consonant manner (fricative vs stop) + cross-linguistic trajectories + LMM tests."""
    print("\n=== Experiment 2: Consonant Manner & Cross-Linguistic Trajectory LMMs ===", flush=True)
    traj_rows = []
    lmm_rows = []

    datasets = [("PVQD_en", pvqd_tok, "norm_id")]
    if avfad_tok is not None and len(avfad_tok):
        datasets.append(("AVFAD_pt", avfad_tok, "speaker_id"))
    if svd_tok is not None and len(svd_tok):
        svd_p = svd_tok[~svd_tok["is_post_op"].fillna(False)].copy() if "is_post_op" in svd_tok.columns else svd_tok
        datasets.append(("SVD_de", svd_p, "SprecherID"))

    for cname, df, spk_col in datasets:
        sub_df = df[df["clinical_group"].isin(["Healthy", "Hyperfunctional", "Hyperfunctional_Phonotraumatic", "Organic_Neurogenic", "Organic_Structural"])].copy()
        sub_df["macro_group"] = sub_df["clinical_group"].replace(
            {
                "Hyperfunctional_Phonotraumatic": "Hyperfunctional",
                "Organic_Structural": "Organic",
                "Organic_Neurogenic": "Organic",
            }
        )
        for manner in ["fricative", "stop", "glottal_h", "ALL"]:
            m_df = sub_df if manner == "ALL" else sub_df[sub_df["manner"] == manner]
            if len(m_df) == 0:
                continue
            for grp, gdf in m_df.groupby("macro_group"):
                for side, pref in [("offset", "pn_off"), ("onset", "pn_on"), ("offset_det", "pn_off_det"), ("onset_det", "pn_on_det")]:
                    row = {"corpus": cname, "manner": manner, "group": grp, "side": side, "n_tokens": len(gdf)}
                    for c in range(1, 11):
                        vals = pd.to_numeric(gdf[f"{pref}_c{c}"], errors="coerce").dropna()
                        row[f"c{c}_mean"] = float(vals.mean()) if len(vals) else float("nan")
                        row[f"c{c}_se"] = float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) >= 2 else float("nan")
                    traj_rows.append(row)

        # Mixed-Effects Model on edge cycles (pn_on1, pn_off10, pn_on1_det) testing macro_group & manner
        for outcome in ["pn_on1", "pn_on1_det", "pn_off10", "pn_off10_det", "gap_ms", "vot_ms"]:
            mdf = sub_df[[spk_col, "macro_group", "manner", outcome]].dropna().copy()
            if outcome == "vot_ms":
                mdf = mdf[mdf["manner"] == "stop"]
            if len(mdf) < 40 or mdf["macro_group"].nunique() < 2:
                continue
            mdf = mdf.rename(columns={spk_col: "spk", outcome: "y"})
            covs = ["C(macro_group, Treatment(reference='Healthy'))"]
            if mdf["manner"].nunique() >= 2 and outcome != "vot_ms":
                covs.append("C(manner)")
            if "age" in sub_df.columns and "sex" in sub_df.columns:
                extra = sub_df.loc[mdf.index, ["age", "sex"]].dropna()
                if len(extra) > 0.8 * len(mdf):
                    mdf = mdf.join(extra).dropna()
                    covs.extend(["age", "C(sex)"])
            formula = "y ~ " + " + ".join(covs)
            try:
                res = smf.mixedlm(formula, mdf, groups=mdf["spk"]).fit(reml=False)
                for term, coef in res.fe_params.items():
                    if "macro_group" in term or "manner" in term:
                        lmm_rows.append(
                            {
                                "corpus": cname,
                                "outcome": outcome,
                                "n_obs": int(len(mdf)),
                                "n_speakers": int(mdf["spk"].nunique()),
                                "term": term,
                                "beta": float(coef),
                                "se": float(res.bse_fe[term]),
                                "z": float(res.tvalues[term]),
                                "p_val": float(res.pvalues[term]),
                            }
                        )
            except Exception:
                pass

    pd.DataFrame(traj_rows).to_csv(TAB_DIR / "exp2_cycle_trajectories.csv", index=False)
    add_fdr(pd.DataFrame(lmm_rows), "p_val").to_csv(TAB_DIR / "exp2_mixed_effects.csv", index=False)
    print("  Saved Exp 2 trajectory & LMM tables.", flush=True)


def exp3_perceptual_prediction(pvqd_spk: pd.DataFrame) -> None:
    """Exp 3: Speaker-grouped CV prediction of CAPE-V & GRBAS Strain, Roughness, Breathiness, Severity."""
    print("\n=== Experiment 3: PVQD Perceptual Prediction (Static vs +VTK) ===", flush=True)
    df = pvqd_spk[pvqd_spk["extract_ok"].fillna(False)].copy()
    df["sex_m"] = (df["sex"].astype(str).str.upper() == "M").astype(float)

    demo_cols = ["age", "sex_m"]
    static_cols = ["age", "sex_m", "cpps_cs_all", "cpps_cs_voiced", "cpps_vowel_a", "avqi_v0301", "avqi_hnr", "avqi_shim_pct", "avqi_tilt", "cs_voiced_frac"]
    rff_cols = [
        "age", "sex_m", "pn_off10_mean", "pn_on1_mean", "pn_off10_det_mean", "pn_on1_det_mean",
        "pn_off_slope_mean", "pn_on_slope_mean", "pn_off_auc_mean", "pn_on_auc_mean",
        "pn_asym_mean", "pn_on1_sd", "pn_off10_sd",
    ]
    vtk_cols = rff_cols + [
        "pn_off_ret", "pn_on_ret", "off_jitter_st_mean", "on_jitter_st_mean",
        "gap_ms_mean", "vot_ms_mean", "vot_cov",
        "delta_tilt_db_mean", "delta_h1h2_db_mean", "delta_cpp_db_mean",
        "fricative_pn_on1_mean", "stop_pn_on1_mean",
    ]
    full_cols = list(dict.fromkeys(static_cols + vtk_cols))

    feature_sets = {
        "M0_Demo": [c for c in demo_cols if c in df.columns],
        "M1_Static": [c for c in static_cols if c in df.columns],
        "M2_RFF_Only": [c for c in rff_cols if c in df.columns],
        "M3_VTK_Only": [c for c in vtk_cols if c in df.columns],
        "M4_Full_Static_Plus_VTK": [c for c in full_cols if c in df.columns],
    }

    # Add Residual Strain (Strain orthogonal to Overall Severity) as mechanistic test!
    sev_ok = df["CAPE-V Severity"].notna() & df["CAPE-V Strain"].notna()
    df["CAPE-V Strain_Residual"] = np.nan
    if sev_ok.sum() > 20:
        slope, inter, *_ = stats.linregress(df.loc[sev_ok, "CAPE-V Severity"], df.loc[sev_ok, "CAPE-V Strain"])
        df.loc[sev_ok, "CAPE-V Strain_Residual"] = df.loc[sev_ok, "CAPE-V Strain"] - (slope * df.loc[sev_ok, "CAPE-V Severity"] + inter)

    targets = [
        "CAPE-V Strain", "CAPE-V Roughness", "CAPE-V Breathiness", "CAPE-V Severity",
        "CAPE-V Strain_Residual", "GRBAS Strain", "GRBAS Roughness", "GRBAS Grade",
    ]
    perf_rows = []
    delta_rows = []
    oof_store: dict[str, dict[str, np.ndarray]] = {}

    for tgt in targets:
        if tgt not in df.columns:
            continue
        sub = df[df[tgt].notna()].reset_index(drop=True)
        y = sub[tgt].to_numpy(dtype=float)
        groups = sub["norm_id"].astype(str).to_numpy()
        # Stratified-by-quantile grouped folds
        bins = pd.qcut(y, q=5, labels=False, duplicates="drop")
        splitter = StratifiedGroupKFold(n_splits=5)
        folds = list(splitter.split(sub, bins, groups))

        for model_kind in ["Ridge", "HistGBM"]:
            preds_by_fs = {}
            for fs_name, cols in feature_sets.items():
                X = sub[cols].to_numpy(dtype=float)
                oof = np.full(len(y), np.nan)
                for tr, te in folds:
                    if model_kind == "Ridge":
                        pipe = Pipeline([
                            ("imp", SimpleImputer(strategy="median")),
                            ("sc", StandardScaler()),
                            ("reg", RidgeCV(alphas=np.logspace(-2, 4, 25))),
                        ])
                    else:
                        pipe = Pipeline([
                            ("imp", SimpleImputer(strategy="median")),
                            ("reg", HistGradientBoostingRegressor(max_depth=3, max_iter=80, learning_rate=0.05, min_samples_leaf=12, random_state=42)),
                        ])
                    pipe.fit(X[tr], y[tr])
                    oof[te] = pipe.predict(X[te])
                preds_by_fs[fs_name] = oof
                r2 = float(r2_score(y, oof))
                mae = float(mean_absolute_error(y, oof))
                r, p_r = stats.pearsonr(y, oof)
                rho, _ = stats.spearmanr(y, oof)
                perf_rows.append(
                    {
                        "target": tgt,
                        "model": model_kind,
                        "feature_set": fs_name,
                        "n": int(len(y)),
                        "oof_r2": r2,
                        "oof_pearson_r": float(r),
                        "oof_spearman_rho": float(rho),
                        "oof_mae": mae,
                        "p_corr": float(p_r),
                    }
                )
            oof_store[f"{tgt}__{model_kind}"] = {"y": y, **preds_by_fs}
            d_r2 = paired_bootstrap_delta(y, preds_by_fs["M1_Static"], preds_by_fs["M4_Full_Static_Plus_VTK"], "r2")
            d_mae = paired_bootstrap_delta(y, preds_by_fs["M1_Static"], preds_by_fs["M4_Full_Static_Plus_VTK"], "mae")
            delta_rows.append(
                {
                    "target": tgt,
                    "model": model_kind,
                    "n": int(len(y)),
                    "r2_static": float(r2_score(y, preds_by_fs["M1_Static"])),
                    "r2_full": float(r2_score(y, preds_by_fs["M4_Full_Static_Plus_VTK"])),
                    "delta_r2": d_r2["delta"],
                    "delta_r2_ci_lo": d_r2["ci_lo"],
                    "delta_r2_ci_hi": d_r2["ci_hi"],
                    "delta_r2_p": d_r2["p"],
                    "delta_mae": d_mae["delta"],
                    "delta_mae_p": d_mae["p"],
                }
            )

    # Also compute standardized OLS regression betas for Full VTK + Static on CAPE-V Strain & Roughness
    beta_rows = []
    for tgt in ["CAPE-V Strain", "CAPE-V Roughness", "CAPE-V Breathiness", "CAPE-V Severity"]:
        sub = df[df[tgt].notna()].copy()
        cols = [c for c in ["age", "sex_m", "cpps_cs_all", "avqi_v0301", "pn_off10_det_mean", "pn_on1_det_mean", "pn_on_slope_mean", "pn_on_ret", "on_jitter_st_mean", "vot_ms_mean", "vot_cov", "delta_tilt_db_mean", "delta_cpp_db_mean"] if c in sub.columns]
        X_df = sub[cols].copy()
        for c in cols:
            X_df[c] = (X_df[c].fillna(X_df[c].median()) - X_df[c].mean()) / (X_df[c].std() + 1e-9)
        y_z = (sub[tgt] - sub[tgt].mean()) / (sub[tgt].std() + 1e-9)
        ols = sm.OLS(y_z, sm.add_constant(X_df)).fit()
        for term in cols:
            beta_rows.append(
                {
                    "target": tgt,
                    "feature": term,
                    "std_beta": float(ols.params[term]),
                    "se": float(ols.bse[term]),
                    "p_val": float(ols.pvalues[term]),
                }
            )

    pd.DataFrame(perf_rows).to_csv(TAB_DIR / "exp3_perceptual_cv.csv", index=False)
    add_fdr(pd.DataFrame(delta_rows), "delta_r2_p").to_csv(TAB_DIR / "exp3_incremental_deltas.csv", index=False)
    add_fdr(pd.DataFrame(beta_rows), "p_val").to_csv(TAB_DIR / "exp3_standardized_betas.csv", index=False)
    print("  Saved Exp 3 perceptual prediction tables.", flush=True)


def _eval_binary_task(
    df: pd.DataFrame,
    task_name: str,
    corpus: str,
    group_col: str,
    y_col: str,
    feature_sets: dict[str, list[str]],
    severity_residualize: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sub = df[df[y_col].notna()].reset_index(drop=True)
    y = sub[y_col].astype(int).to_numpy()
    if len(np.unique(y)) < 2 or min(np.bincount(y)) < 10:
        return [], []
    groups = sub[group_col].astype(str).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5)
    folds = list(splitter.split(sub, y, groups))

    perf_rows = []
    delta_rows = []
    for model_kind in ["LogReg", "HistGBM"]:
        probs_by_fs = {}
        for fs_name, cols in feature_sets.items():
            cols_use = [c for c in cols if c in sub.columns]
            if not cols_use:
                continue
            X = sub[cols_use].to_numpy(dtype=float)
            oof = np.full(len(y), np.nan)
            for tr, te in folds:
                Xtr, Xte = X[tr].copy(), X[te].copy()
                if severity_residualize and "cpps_cs_all" in sub.columns and fs_name not in ("M0_Demo",):
                    sev = sub["cpps_cs_all"].fillna(sub["cpps_cs_all"].median()).to_numpy()
                    # Regress out cpps_cs_all linearly inside training fold only (leakage-free!)
                    imp = SimpleImputer(strategy="median").fit(Xtr)
                    Xtr_i, Xte_i = imp.transform(Xtr), imp.transform(Xte)
                    s_tr, s_te = sev[tr], sev[te]
                    for j in range(Xtr_i.shape[1]):
                        if cols_use[j] in ("age", "sex_m", "cpps_cs_all", "avqi_v0301"):
                            continue
                        sl, ic, *_ = stats.linregress(s_tr, Xtr_i[:, j])
                        if np.isfinite(sl):
                            Xtr_i[:, j] -= (sl * s_tr + ic)
                            Xte_i[:, j] -= (sl * s_te + ic)
                    Xtr, Xte = Xtr_i, Xte_i

                if model_kind == "LogReg":
                    pipe = Pipeline([
                        ("imp", SimpleImputer(strategy="median")),
                        ("sc", StandardScaler()),
                        ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42)),
                    ])
                else:
                    pipe = Pipeline([
                        ("imp", SimpleImputer(strategy="median")),
                        ("clf", HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.05, min_samples_leaf=10, class_weight="balanced", random_state=42)),
                    ])
                pipe.fit(Xtr, y[tr])
                oof[te] = pipe.predict_proba(Xte)[:, 1]
            probs_by_fs[fs_name] = oof
            auc = float(roc_auc_score(y, oof))
            bal_acc = float(balanced_accuracy_score(y, (oof >= 0.5).astype(int)))
            perf_rows.append(
                {
                    "corpus": corpus,
                    "task": task_name + ("_SevResid" if severity_residualize else ""),
                    "model": model_kind,
                    "feature_set": fs_name,
                    "n": int(len(y)),
                    "n_pos": int(y.sum()),
                    "n_neg": int((1 - y).sum()),
                    "auroc": auc,
                    "bal_acc": bal_acc,
                }
            )
        if "M1_Static" in probs_by_fs and "M4_Full" in probs_by_fs:
            d_auc = paired_bootstrap_delta(y, probs_by_fs["M1_Static"], probs_by_fs["M4_Full"], "auroc")
            delta_rows.append(
                {
                    "corpus": corpus,
                    "task": task_name + ("_SevResid" if severity_residualize else ""),
                    "model": model_kind,
                    "auc_static": float(roc_auc_score(y, probs_by_fs["M1_Static"])),
                    "auc_full": float(roc_auc_score(y, probs_by_fs["M4_Full"])),
                    "delta_auc": d_auc["delta"],
                    "ci_lo": d_auc["ci_lo"],
                    "ci_hi": d_auc["ci_hi"],
                    "p_val": d_auc["p"],
                }
            )
    return perf_rows, delta_rows


def exp4_pathology_and_cross_corpus(
    pvqd_spk: pd.DataFrame,
    avfad_spk: pd.DataFrame | None,
    svd_spk: pd.DataFrame | None,
) -> None:
    """Exp 4: Hyperfunctional vs Organic vs Healthy classification + Cross-corpus external generalization."""
    print("\n=== Experiment 4: Pathology Classification & Cross-Corpus Transfer ===", flush=True)
    perf_all = []
    delta_all = []

    base_vtk = [
        "pn_off10_mean", "pn_on1_mean", "pn_off10_det_mean", "pn_on1_det_mean",
        "pn_off_slope_mean", "pn_on_slope_mean", "pn_off_auc_mean", "pn_on_auc_mean",
        "pn_asym_mean", "pn_off_ret", "pn_on_ret", "off_jitter_st_mean", "on_jitter_st_mean",
        "gap_ms_mean", "vot_ms_mean", "vot_cov", "delta_tilt_db_mean", "delta_h1h2_db_mean", "delta_cpp_db_mean",
    ]
    base_static = ["cpps_cs_all", "cpps_cs_voiced", "cpps_vowel_a", "avqi_v0301", "avqi_hnr", "avqi_shim_pct", "avqi_tilt", "cs_voiced_frac"]

    corpus_cfg = [("PVQD", pvqd_spk, "norm_id", True)]
    if avfad_spk is not None and len(avfad_spk):
        corpus_cfg.append(("AVFAD", avfad_spk, "speaker_id", False))
    if svd_spk is not None and len(svd_spk):
        # Filter primary non-post-op SVD speakers
        svd_prim = svd_spk[~svd_spk["is_post_op"].fillna(False)].copy()
        corpus_cfg.append(("SVD_primary", svd_prim, "SprecherID", True))

    for cname, df_in, gcol, has_demo in corpus_cfg:
        df = df_in[df_in["extract_ok"].fillna(False)].copy()
        if has_demo and "sex" in df.columns:
            df["sex_m"] = (df["sex"].astype(str).str.upper() == "M").astype(float)
            demo = ["age", "sex_m"]
        else:
            demo = []

        fs = {
            **({"M0_Demo": demo} if demo else {}),
            "M1_Static": demo + [c for c in base_static if c in df.columns],
            "M3_VTK_Only": demo + [c for c in base_vtk if c in df.columns],
            "M4_Full": demo + [c for c in base_static + base_vtk if c in df.columns],
        }

        # Task A: Healthy (0) vs Any Confirmed Dysphonia (1)
        df["y_dys"] = np.nan
        df.loc[df["clinical_group"] == "Healthy", "y_dys"] = 0
        df.loc[df["clinical_group"].isin(["Hyperfunctional", "Hyperfunctional_Phonotraumatic", "Organic_Structural", "Organic_Neurogenic"]), "y_dys"] = 1
        p, d = _eval_binary_task(df, "Healthy_vs_Dysphonia", cname, gcol, "y_dys", fs, severity_residualize=False)
        perf_all.extend(p); delta_all.extend(d)

        # Task B: Hyperfunctional (1) vs Organic (0) — both unadjusted and CPPS-severity-residualized!
        df["y_hyp_vs_org"] = np.nan
        df.loc[df["clinical_group"].isin(["Hyperfunctional", "Hyperfunctional_Phonotraumatic"]), "y_hyp_vs_org"] = 1
        df.loc[df["clinical_group"].isin(["Organic_Structural", "Organic_Neurogenic"]), "y_hyp_vs_org"] = 0
        p, d = _eval_binary_task(df, "Hyperfunctional_vs_Organic", cname, gcol, "y_hyp_vs_org", fs, severity_residualize=False)
        perf_all.extend(p); delta_all.extend(d)
        p, d = _eval_binary_task(df, "Hyperfunctional_vs_Organic", cname, gcol, "y_hyp_vs_org", fs, severity_residualize=True)
        perf_all.extend(p); delta_all.extend(d)

        # Task C: Hyperfunctional (1) vs Healthy (0)
        df["y_hyp_vs_h"] = np.nan
        df.loc[df["clinical_group"] == "Healthy", "y_hyp_vs_h"] = 0
        df.loc[df["clinical_group"].isin(["Hyperfunctional", "Hyperfunctional_Phonotraumatic"]), "y_hyp_vs_h"] = 1
        p, d = _eval_binary_task(df, "Hyperfunctional_vs_Healthy", cname, gcol, "y_hyp_vs_h", fs, severity_residualize=False)
        perf_all.extend(p); delta_all.extend(d)

    # Cross-Corpus Zero-Shot Transfer (Bidirectional: SVD -> PVQD/AVFAD & PVQD -> SVD/AVFAD)
    xfer_rows = []
    xfer_delta_rows = []
    corpora_avail = [("PVQD", pvqd_spk[pvqd_spk["extract_ok"].fillna(False)].copy())]
    if avfad_spk is not None and len(avfad_spk):
        corpora_avail.append(("AVFAD", avfad_spk[avfad_spk["extract_ok"].fillna(False)].copy()))
    if svd_spk is not None and len(svd_spk):
        corpora_avail.append(("SVD", svd_spk[(~svd_spk["is_post_op"].fillna(False)) & (svd_spk["extract_ok"].fillna(False))].copy()))
    cmap = dict(corpora_avail)

    shared_static = [c for c in ["cpps_cs_all", "cpps_vowel_a", "avqi_v0301", "avqi_hnr", "avqi_tilt", "cs_voiced_frac"] if all(c in d.columns for _, d in corpora_avail)]
    shared_vtk = [c for c in ["pn_off10_det_mean", "pn_on1_det_mean", "pn_on_slope_mean", "pn_off_ret", "pn_on_ret", "on_jitter_st_mean", "gap_ms_mean", "delta_tilt_db_mean", "delta_cpp_db_mean"] if all(c in d.columns for _, d in corpora_avail)]

    for tr_name in [k for k in ("SVD", "PVQD") if k in cmap]:
        tr_base = cmap[tr_name]
        for task_label, pos_grps, neg_grps in [
            ("Healthy_vs_Dysphonia", ["Hyperfunctional", "Hyperfunctional_Phonotraumatic", "Organic_Structural", "Organic_Neurogenic"], ["Healthy"]),
            ("Hyperfunctional_vs_Organic", ["Hyperfunctional", "Hyperfunctional_Phonotraumatic"], ["Organic_Structural", "Organic_Neurogenic"]),
        ]:
            tr = tr_base[tr_base["clinical_group"].isin(pos_grps + neg_grps)].copy()
            y_tr = tr["clinical_group"].isin(pos_grps).astype(int).to_numpy()
            if len(np.unique(y_tr)) < 2 or min(np.bincount(y_tr)) < 10:
                continue
            for t_name, t_df in corpora_avail:
                if t_name == tr_name:
                    continue
                te = t_df[t_df["clinical_group"].isin(pos_grps + neg_grps)].copy()
                y_te = te["clinical_group"].isin(pos_grps).astype(int).to_numpy()
                if len(np.unique(y_te)) < 2 or min(np.bincount(y_te)) < 8:
                    continue
                probs_x = {}
                for fs_name, cols in [("M1_Static", shared_static), ("M3_VTK_Only", shared_vtk), ("M4_Full", shared_static + shared_vtk)]:
                    X_tr = tr[cols].copy()
                    X_te = te[cols].copy()
                    for c in cols:
                        m1, s1 = X_tr[c].median(), X_tr[c].std() + 1e-9
                        m2, s2 = X_te[c].median(), X_te[c].std() + 1e-9
                        X_tr[c] = (X_tr[c].fillna(m1) - m1) / s1
                        X_te[c] = (X_te[c].fillna(m2) - m2) / s2
                    clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42)
                    clf.fit(X_tr.to_numpy(), y_tr)
                    p_te = clf.predict_proba(X_te.to_numpy())[:, 1]
                    probs_x[fs_name] = p_te
                    xfer_rows.append(
                        {
                            "train_corpus": tr_name,
                            "test_corpus": t_name,
                            "task": task_label,
                            "feature_set": fs_name,
                            "n_train": len(y_tr),
                            "n_test": len(y_te),
                            "auroc": float(roc_auc_score(y_te, p_te)),
                            "bal_acc": float(balanced_accuracy_score(y_te, (p_te >= 0.5).astype(int))),
                        }
                    )
                if "M1_Static" in probs_x and "M4_Full" in probs_x:
                    dx = paired_bootstrap_delta(y_te, probs_x["M1_Static"], probs_x["M4_Full"], "auroc")
                    xfer_delta_rows.append(
                        {
                            "train_corpus": tr_name,
                            "test_corpus": t_name,
                            "task": task_label,
                            "auc_static": float(roc_auc_score(y_te, probs_x["M1_Static"])),
                            "auc_full": float(roc_auc_score(y_te, probs_x["M4_Full"])),
                            "delta_auc": dx["delta"],
                            "ci_lo": dx["ci_lo"],
                            "ci_hi": dx["ci_hi"],
                            "p_val": dx["p"],
                        }
                    )

    pd.DataFrame(perf_all).to_csv(TAB_DIR / "exp4_within_corpus_classification.csv", index=False)
    add_fdr(pd.DataFrame(delta_all), "p_val").to_csv(TAB_DIR / "exp4_incremental_auc_deltas.csv", index=False)
    pd.DataFrame(xfer_rows).to_csv(TAB_DIR / "exp4_cross_corpus_transfer.csv", index=False)
    if xfer_delta_rows:
        add_fdr(pd.DataFrame(xfer_delta_rows), "p_val").to_csv(TAB_DIR / "exp4_cross_corpus_transfer_deltas.csv", index=False)
    print("  Saved Exp 4 classification & cross-corpus transfer tables.", flush=True)


def exp5_snr_and_shortcut_audit(
    pvqd_spk: pd.DataFrame,
    avfad_spk: pd.DataFrame | None,
    svd_spk: pd.DataFrame | None,
) -> None:
    """Exp 5: Audit recording-room noise-floor/SNR shortcuts across Healthy vs Pathological in all 3 corpora."""
    print("\n=== Experiment 5: Recording-Room / SNR Confound Audit ===", flush=True)
    rows = []
    svd_p = svd_spk[~svd_spk["is_post_op"].fillna(False)].copy() if svd_spk is not None and "is_post_op" in svd_spk.columns else svd_spk
    for cname, df_in in [("PVQD", pvqd_spk), ("AVFAD", avfad_spk), ("SVD_primary", svd_p)]:
        if df_in is None or len(df_in) == 0:
            continue
        df = df_in[df_in["extract_ok"].fillna(False)].copy()
        df["is_path"] = np.where(df["clinical_group"] == "Healthy", 0, np.where(df["clinical_group"].isin(["Hyperfunctional", "Hyperfunctional_Phonotraumatic", "Organic_Structural", "Organic_Neurogenic"]), 1, np.nan))
        sub = df[df["is_path"].notna()].copy()
        for feat in ["snr_db", "noise_floor_dbfs", "cpps_cs_all", "avqi_v0301", "pn_on1_det_mean", "pn_off10_det_mean", "pn_on_ret", "delta_tilt_db_mean"]:
            if feat not in sub.columns:
                continue
            m = np.isfinite(sub[feat])
            if m.sum() < 20 or len(np.unique(sub.loc[m, "is_path"])) < 2:
                continue
            h_vals = sub.loc[m & (sub["is_path"] == 0), feat]
            p_vals = sub.loc[m & (sub["is_path"] == 1), feat]
            auc = float(roc_auc_score(sub.loc[m, "is_path"], sub.loc[m, feat]))
            auc = max(auc, 1.0 - auc)
            # Also compute partial correlation with is_path controlling for noise_floor_dbfs & snr_db
            part_df = sub.loc[m, ["is_path", feat, "snr_db", "noise_floor_dbfs"]].dropna()
            part_r = float("nan")
            part_p = float("nan")
            if len(part_df) >= 25:
                try:
                    r_y = sm.OLS(part_df["is_path"], sm.add_constant(part_df[["snr_db", "noise_floor_dbfs"]])).fit().resid
                    r_x = sm.OLS(part_df[feat], sm.add_constant(part_df[["snr_db", "noise_floor_dbfs"]])).fit().resid
                    part_r, part_p = stats.pearsonr(r_y, r_x)
                except Exception:
                    pass
            _, p_u = stats.mannwhitneyu(h_vals, p_vals, alternative="two-sided")
            rows.append(
                {
                    "corpus": cname,
                    "feature": feat,
                    "healthy_mean": float(h_vals.mean()),
                    "healthy_sd": float(h_vals.std()),
                    "path_mean": float(p_vals.mean()),
                    "path_sd": float(p_vals.std()),
                    "mw_p": float(p_u),
                    "univar_auc": auc,
                    "snr_adj_partial_r": float(part_r),
                    "snr_adj_p": float(part_p),
                }
            )
    add_fdr(add_fdr(pd.DataFrame(rows), "mw_p", "mw_fdr_q"), "snr_adj_p", "snr_adj_fdr_q").to_csv(TAB_DIR / "exp5_snr_shortcut_audit.csv", index=False)
    print("  Saved Exp 5 SNR/shortcut audit table.", flush=True)


def main() -> None:
    pvqd_spk = pd.read_csv(RES_DIR / "pvqd_speakers.csv", low_memory=False)
    pvqd_tok = pd.read_csv(RES_DIR / "pvqd_tokens.csv", low_memory=False)
    avfad_spk = pd.read_csv(RES_DIR / "avfad_speakers.csv", low_memory=False) if (RES_DIR / "avfad_speakers.csv").exists() else None
    avfad_tok = pd.read_csv(RES_DIR / "avfad_tokens.csv", low_memory=False) if (RES_DIR / "avfad_tokens.csv").exists() else None
    svd_spk = pd.read_csv(RES_DIR / "svd_speakers.csv", low_memory=False) if (RES_DIR / "svd_speakers.csv").exists() else None
    svd_tok = pd.read_csv(RES_DIR / "svd_tokens.csv", low_memory=False) if (RES_DIR / "svd_tokens.csv").exists() else None

    exp1_retention_and_egg(pvqd_tok, avfad_tok, svd_tok)
    exp2_trajectories_and_manner(pvqd_tok, avfad_tok, svd_tok)
    exp3_perceptual_prediction(pvqd_spk)
    exp4_pathology_and_cross_corpus(pvqd_spk, avfad_spk, svd_spk)
    exp5_snr_and_shortcut_audit(pvqd_spk, avfad_spk, svd_spk)
    print("\nALL EXPERIMENTS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
