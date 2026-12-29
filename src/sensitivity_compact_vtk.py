"""Sensitivity analysis comparing pre-specified 7-feature Compact VTK against Static CPPS+AVQI and Full VTK."""

from __future__ import annotations

import warnings
from pathlib import Path
import sys

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments import add_fdr, paired_bootstrap_delta  # noqa: E402

RES_DIR = ROOT / "results"
TAB_DIR = RES_DIR / "tables"

COMPACT_VTK_WITHIN = [
    "pn_off10_det_mean",
    "pn_on1_det_mean",
    "pn_off_ret",
    "pn_on_ret",
    "vot_ms_mean",
    "delta_cpp_db_mean",
    "delta_tilt_db_mean",
]

COMPACT_VTK_XFER = [
    "pn_off10_det_mean",
    "pn_on1_det_mean",
    "pn_off_ret",
    "pn_on_ret",
    "gap_ms_mean",
    "delta_cpp_db_mean",
    "delta_tilt_db_mean",
]

STATIC_WITHIN = [
    "cpps_cs_all",
    "cpps_cs_voiced",
    "cpps_vowel_a",
    "avqi_v0301",
    "avqi_hnr",
    "avqi_shim_pct",
    "avqi_tilt",
    "cs_voiced_frac",
]

STATIC_XFER = [
    "cpps_cs_all",
    "cpps_vowel_a",
    "avqi_v0301",
    "avqi_hnr",
    "avqi_tilt",
    "cs_voiced_frac",
]


def run_exp3_compact(pvqd_spk: pd.DataFrame) -> None:
    df = pvqd_spk[pvqd_spk["extract_ok"].fillna(False)].copy()
    df["sex_m"] = (df["sex"].astype(str).str.upper() == "M").astype(float)

    sev_ok = df["CAPE-V Severity"].notna() & df["CAPE-V Strain"].notna()
    df["CAPE-V Strain_Residual"] = np.nan
    if sev_ok.sum() > 20:
        slope, inter, *_ = stats.linregress(df.loc[sev_ok, "CAPE-V Severity"], df.loc[sev_ok, "CAPE-V Strain"])
        df.loc[sev_ok, "CAPE-V Strain_Residual"] = df.loc[sev_ok, "CAPE-V Strain"] - (slope * df.loc[sev_ok, "CAPE-V Severity"] + inter)

    demo = ["age", "sex_m"]
    m1 = demo + [c for c in STATIC_WITHIN if c in df.columns]
    m3_c = demo + [c for c in COMPACT_VTK_WITHIN if c in df.columns]
    m4_c = m1 + [c for c in COMPACT_VTK_WITHIN if c in df.columns and c not in m1]

    targets = ["CAPE-V Strain", "CAPE-V Roughness", "CAPE-V Breathiness", "CAPE-V Severity", "CAPE-V Strain_Residual", "GRBAS Strain", "GRBAS Roughness", "GRBAS Grade"]
    rows = []
    for tgt in targets:
        if tgt not in df.columns:
            continue
        sub = df[df[tgt].notna()].reset_index(drop=True)
        y = sub[tgt].to_numpy(dtype=float)
        groups = sub["norm_id"].astype(str).to_numpy()
        bins = pd.qcut(y, q=5, labels=False, duplicates="drop")
        folds = list(StratifiedGroupKFold(n_splits=5).split(sub, bins, groups))

        for mk in ["Ridge", "HistGBM"]:
            preds = {}
            for fs_name, cols in [("M1_Static", m1), ("M3_CompactVTK", m3_c), ("M4_Compact", m4_c)]:
                X = sub[cols].to_numpy(dtype=float)
                oof = np.full(len(y), np.nan)
                for tr, te in folds:
                    if mk == "Ridge":
                        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", RidgeCV(alphas=np.logspace(-2, 4, 25)))])
                    else:
                        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("reg", HistGradientBoostingRegressor(max_depth=3, max_iter=80, learning_rate=0.05, min_samples_leaf=12, random_state=42))])
                    pipe.fit(X[tr], y[tr])
                    oof[te] = pipe.predict(X[te])
                preds[fs_name] = oof

            d = paired_bootstrap_delta(y, preds["M1_Static"], preds["M4_Compact"], "r2")
            rows.append(
                {
                    "target": tgt,
                    "model": mk,
                    "n": int(len(y)),
                    "r2_static": float(r2_score(y, preds["M1_Static"])),
                    "r2_compact_vtk": float(r2_score(y, preds["M3_CompactVTK"])),
                    "r2_compact_full": float(r2_score(y, preds["M4_Compact"])),
                    "delta_r2": d["delta"],
                    "ci_lo": d["ci_lo"],
                    "ci_hi": d["ci_hi"],
                    "p_val": d["p"],
                }
            )
    add_fdr(pd.DataFrame(rows), "p_val").to_csv(TAB_DIR / "exp3_compact_sensitivity.csv", index=False)


def run_exp4_compact(pvqd_spk: pd.DataFrame, avfad_spk: pd.DataFrame, svd_spk: pd.DataFrame) -> None:
    svd_p = svd_spk[~svd_spk["is_post_op"].fillna(False)].copy()
    cfg = [("PVQD", pvqd_spk, "norm_id", True), ("AVFAD", avfad_spk, "speaker_id", False), ("SVD_primary", svd_p, "SprecherID", True)]
    rows = []
    for cname, df_in, gcol, has_demo in cfg:
        df = df_in[df_in["extract_ok"].fillna(False)].copy()
        if has_demo and "sex" in df.columns:
            df["sex_m"] = (df["sex"].astype(str).str.upper() == "M").astype(float)
            demo = ["age", "sex_m"]
        else:
            demo = []
        m1 = demo + [c for c in STATIC_WITHIN if c in df.columns]
        m3_c = demo + [c for c in COMPACT_VTK_WITHIN if c in df.columns]
        m4_c = m1 + [c for c in COMPACT_VTK_WITHIN if c in df.columns and c not in m1]

        df["y_dys"] = np.where(df["clinical_group"] == "Healthy", 0, np.where(df["clinical_group"].isin(["Hyperfunctional", "Hyperfunctional_Phonotraumatic", "Organic_Structural", "Organic_Neurogenic"]), 1, np.nan))
        df["y_ho"] = np.where(df["clinical_group"].isin(["Hyperfunctional", "Hyperfunctional_Phonotraumatic"]), 1, np.where(df["clinical_group"].isin(["Organic_Structural", "Organic_Neurogenic"]), 0, np.nan))

        for tname, ycol, sev_res in [("Healthy_vs_Dysphonia", "y_dys", False), ("Hyperfunctional_vs_Organic", "y_ho", False), ("Hyperfunctional_vs_Organic_SevResid", "y_ho", True)]:
            sub = df[df[ycol].notna()].reset_index(drop=True)
            y = sub[ycol].astype(int).to_numpy()
            groups = sub[gcol].astype(str).to_numpy()
            folds = list(StratifiedGroupKFold(n_splits=5).split(sub, y, groups))
            for mk in ["LogReg", "HistGBM"]:
                probs = {}
                for fs_name, cols in [("M1_Static", m1), ("M3_CompactVTK", m3_c), ("M4_Compact", m4_c)]:
                    X = sub[cols].to_numpy(dtype=float)
                    oof = np.full(len(y), np.nan)
                    for tr, te in folds:
                        Xtr, Xte = X[tr].copy(), X[te].copy()
                        if sev_res and "cpps_cs_all" in sub.columns:
                            sev = sub["cpps_cs_all"].fillna(sub["cpps_cs_all"].median()).to_numpy()
                            imp = SimpleImputer(strategy="median").fit(Xtr)
                            Xtr_i, Xte_i = imp.transform(Xtr), imp.transform(Xte)
                            for j in range(Xtr_i.shape[1]):
                                if cols[j] in ("age", "sex_m", "cpps_cs_all", "avqi_v0301"):
                                    continue
                                sl, ic, *_ = stats.linregress(sev[tr], Xtr_i[:, j])
                                if np.isfinite(sl):
                                    Xtr_i[:, j] -= (sl * sev[tr] + ic)
                                    Xte_i[:, j] -= (sl * sev[te] + ic)
                            Xtr, Xte = Xtr_i, Xte_i
                        if mk == "LogReg":
                            pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42))])
                        else:
                            pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.05, min_samples_leaf=10, class_weight="balanced", random_state=42))])
                        pipe.fit(Xtr, y[tr])
                        oof[te] = pipe.predict_proba(Xte)[:, 1]
                    probs[fs_name] = oof
                d = paired_bootstrap_delta(y, probs["M1_Static"], probs["M4_Compact"], "auroc")
                rows.append(
                    {
                        "corpus": cname,
                        "task": tname,
                        "model": mk,
                        "n": int(len(y)),
                        "auc_static": float(roc_auc_score(y, probs["M1_Static"])),
                        "auc_compact_vtk": float(roc_auc_score(y, probs["M3_CompactVTK"])),
                        "auc_compact_full": float(roc_auc_score(y, probs["M4_Compact"])),
                        "delta_auc": d["delta"],
                        "ci_lo": d["ci_lo"],
                        "ci_hi": d["ci_hi"],
                        "p_val": d["p"],
                    }
                )
    add_fdr(pd.DataFrame(rows), "p_val").to_csv(TAB_DIR / "exp4_compact_sensitivity.csv", index=False)

    # Also cross-corpus compact sensitivity
    cmap = {
        "PVQD": pvqd_spk[pvqd_spk["extract_ok"].fillna(False)].copy(),
        "AVFAD": avfad_spk[avfad_spk["extract_ok"].fillna(False)].copy(),
        "SVD": svd_p[svd_p["extract_ok"].fillna(False)].copy(),
    }
    xrows = []
    for tr_n in ("SVD", "PVQD"):
        for tlabel, pos, neg in [
            ("Healthy_vs_Dysphonia", ["Hyperfunctional", "Hyperfunctional_Phonotraumatic", "Organic_Structural", "Organic_Neurogenic"], ["Healthy"]),
            ("Hyperfunctional_vs_Organic", ["Hyperfunctional", "Hyperfunctional_Phonotraumatic"], ["Organic_Structural", "Organic_Neurogenic"]),
        ]:
            tr = cmap[tr_n][cmap[tr_n]["clinical_group"].isin(pos + neg)].copy()
            y_tr = tr["clinical_group"].isin(pos).astype(int).to_numpy()
            for te_n in ("PVQD", "AVFAD", "SVD"):
                if te_n == tr_n:
                    continue
                te = cmap[te_n][cmap[te_n]["clinical_group"].isin(pos + neg)].copy()
                y_te = te["clinical_group"].isin(pos).astype(int).to_numpy()
                probs_x = {}
                for fs_n, cols in [("M1_Static", STATIC_XFER), ("M3_CompactVTK", COMPACT_VTK_XFER), ("M4_Compact", STATIC_XFER + COMPACT_VTK_XFER)]:
                    Xtr, Xte = tr[cols].copy(), te[cols].copy()
                    for c in cols:
                        m1, s1 = Xtr[c].median(), Xtr[c].std() + 1e-9
                        m2, s2 = Xte[c].median(), Xte[c].std() + 1e-9
                        Xtr[c] = (Xtr[c].fillna(m1) - m1) / s1
                        Xte[c] = (Xte[c].fillna(m2) - m2) / s2
                    clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42)
                    clf.fit(Xtr.to_numpy(), y_tr)
                    probs_x[fs_n] = clf.predict_proba(Xte.to_numpy())[:, 1]
                dx = paired_bootstrap_delta(y_te, probs_x["M1_Static"], probs_x["M4_Compact"], "auroc")
                xrows.append(
                    {
                        "train_corpus": tr_n,
                        "test_corpus": te_n,
                        "task": tlabel,
                        "auc_static": float(roc_auc_score(y_te, probs_x["M1_Static"])),
                        "auc_compact_vtk": float(roc_auc_score(y_te, probs_x["M3_CompactVTK"])),
                        "auc_compact_full": float(roc_auc_score(y_te, probs_x["M4_Compact"])),
                        "delta_auc": dx["delta"],
                        "ci_lo": dx["ci_lo"],
                        "ci_hi": dx["ci_hi"],
                        "p_val": dx["p"],
                    }
                )
    add_fdr(pd.DataFrame(xrows), "p_val").to_csv(TAB_DIR / "exp4_compact_xfer_sensitivity.csv", index=False)


def main() -> None:
    pvqd = pd.read_csv(RES_DIR / "pvqd_speakers.csv", low_memory=False)
    avfad = pd.read_csv(RES_DIR / "avfad_speakers.csv", low_memory=False)
    svd = pd.read_csv(RES_DIR / "svd_speakers.csv", low_memory=False)
    run_exp3_compact(pvqd)
    run_exp4_compact(pvqd, avfad, svd)
    print("Compact sensitivity CSVs saved cleanly.")


if __name__ == "__main__":
    main()
