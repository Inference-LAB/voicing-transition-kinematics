"""Generate publication-ready 300-DPI figures for Journal of Voice from compiled experimental tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
TAB_DIR = RES_DIR / "tables"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    }
)

PAL = {
    "Healthy": "#009E73",
    "Hyperfunctional": "#D55E00",
    "Organic": "#0072B2",
    "aRFF-B": "#CC79A7",
    "PN-RFF": "#0072B2",
    "Static": "#7F7F7F",
    "VTK": "#E69F00",
    "Full": "#0072B2",
}


def fig1_retention_and_egg() -> None:
    bias_path = TAB_DIR / "exp1a_pvqd_bias_audit.csv"
    svd_tok_path = RES_DIR / "svd_tokens.csv"
    egg_val_path = TAB_DIR / "exp1b_egg_validation.csv"
    if not bias_path.exists():
        return

    bias = pd.read_csv(bias_path)
    has_egg = svd_tok_path.exists() and egg_val_path.exists()
    fig, axes = plt.subplots(1, 2 if has_egg else 1, figsize=(12.5 if has_egg else 6.5, 4.8))
    ax1 = axes[0] if has_egg else axes

    x = np.arange(len(bias))
    w = 0.36
    stratum_map = {
        "Sex=F": "Female",
        "Sex=M": "Male",
        "Sev=Normal(<10)": "CAPE-V <= 10",
        "Sev=Mild(10-35)": "CAPE-V 10-35",
        "Sev=Mod(35-65)": "CAPE-V 35-65",
        "Sev=Severe(>65)": "CAPE-V > 65",
    }
    ax1.bar(x - w / 2, bias["arff_b_both_pct"], w, label="aRFF-B (Berardi et al., 2025)", color=PAL["aRFF-B"])
    ax1.bar(x + w / 2, bias["pn_both_pct"], w, label="PN-RFF (Proposed)", color=PAL["PN-RFF"])
    ax1.set_xticks(x)
    ax1.set_xticklabels([stratum_map.get(s, s) for s in bias["stratum"]], rotation=22, ha="right")
    ax1.set_ylabel("Valid Both-Sided VCV Retention (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("A. Token Retention by Sex and Dysphonia Severity (PVQD)")
    ax1.legend(frameon=False)
    for i, r in bias.iterrows():
        ax1.text(i - w / 2, r["arff_b_both_pct"] + 1.5, f"{r['arff_b_both_pct']:.0f}%", ha="center", fontsize=8)
        ax1.text(i + w / 2, r["pn_both_pct"] + 1.5, f"{r['pn_both_pct']:.0f}%", ha="center", fontsize=8)

    if has_egg:
        ax2 = axes[1]
        svd_tok = pd.read_csv(svd_tok_path, low_memory=False)
        egg_val = pd.read_csv(egg_val_path)
        m = np.isfinite(svd_tok["pn_on1"]) & np.isfinite(svd_tok["egg_on1"])
        sub = svd_tok.loc[m].copy()
        if len(sub) > 10:
            ax2.scatter(sub["egg_on1"], sub["pn_on1"], alpha=0.22, s=13, color=PAL["PN-RFF"], edgecolors="none", label="SVD tokens")
            lo = min(float(sub["egg_on1"].quantile(0.01)), float(sub["pn_on1"].quantile(0.01)), -4.5)
            hi = max(float(sub["egg_on1"].quantile(0.99)), float(sub["pn_on1"].quantile(0.99)), 6.5)
            lim = [lo - 0.5, hi + 0.5]
            ax2.plot(lim, lim, "k--", lw=1.2, label="Identity (y = x)")
            ax2.set_xlim(lim)
            ax2.set_ylim(lim)
            row_r = egg_val[(egg_val["group"] == "ALL") & (egg_val["metric"] == "Onset_RFF1")]
            if len(row_r):
                rr = row_r.iloc[0]
                ax2.text(
                    0.05, 0.87,
                    f"r = {rr['pearson_r']:.3f} (n = {int(rr['n_valid_pairs'])})\nRMSE = {rr['rmse_st']:.2f} ST",
                    transform=ax2.transAxes,
                    bbox=dict(boxstyle="round", facecolor="white", alpha=0.88, edgecolor="#CCCCCC"),
                )
            ax2.set_xlabel("Simultaneous 50 kHz dEGG Onset RFF1 (ST)")
            ax2.set_ylabel("Acoustic PN-RFF Onset RFF1 (ST)")
            ax2.set_title("B. Acoustic vs. 50 kHz dEGG Onset RFF1 (SVD)")
            ax2.legend(frameon=False, loc="lower right")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_retention_and_egg.png", bbox_inches="tight")
    plt.close(fig)


def fig2_cross_corpus_trajectories() -> None:
    p = TAB_DIR / "exp2_cycle_trajectories.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    corpora = [c for c in ["PVQD_en", "AVFAD_pt", "SVD_de"] if c in df["corpus"].unique()]
    if not corpora:
        return

    fig, axes = plt.subplots(len(corpora), 2, figsize=(11.5, 3.4 * len(corpora)), sharex=False, sharey=True)
    if len(corpora) == 1:
        axes = np.array([axes])

    titles_c = {"PVQD_en": "PVQD (English CAPE-V)", "AVFAD_pt": "AVFAD (Portuguese CAPE-V + O Sol)", "SVD_de": "SVD (German Sentence)"}
    for r_i, corp in enumerate(corpora):
        for c_i, manner in enumerate(["fricative", "stop"]):
            ax = axes[r_i, c_i]
            sub = df[(df["corpus"] == corp) & (df["manner"] == manner)]
            for grp in ["Healthy", "Hyperfunctional", "Organic"]:
                off = sub[(sub["group"] == grp) & (sub["side"] == "offset_det")]
                on = sub[(sub["group"] == grp) & (sub["side"] == "onset_det")]
                if len(off):
                    vals = [off.iloc[0][f"c{k}_mean"] for k in range(1, 11)]
                    ses = [off.iloc[0][f"c{k}_se"] for k in range(1, 11)]
                    x_off = np.arange(-10, 0)
                    ax.errorbar(x_off, vals, yerr=ses, marker="o", ms=3.5, lw=1.6, color=PAL[grp], label=grp if (r_i == 0 and c_i == 0) else None)
                if len(on):
                    vals = [on.iloc[0][f"c{k}_mean"] for k in range(1, 11)]
                    ses = [on.iloc[0][f"c{k}_se"] for k in range(1, 11)]
                    x_on = np.arange(1, 11)
                    ax.errorbar(x_on, vals, yerr=ses, marker="o", ms=3.5, lw=1.6, color=PAL[grp])
            ax.axvline(0, color="#666666", ls=":", lw=1.2)
            ax.axhline(0, color="#AAAAAA", ls="--", lw=0.8)
            ax.set_title(f"{titles_c.get(corp, corp)}: Voiceless {manner.capitalize()}s")
            if r_i == len(corpora) - 1:
                ax.set_xlabel("Offset Cycles (-10 to -1)  |  Onset Cycles (1 to 10)")
            if c_i == 0:
                ax.set_ylabel("Detrended RFF (ST)")
            if r_i == 0 and c_i == 0:
                ax.legend(frameon=False, loc="upper left")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_cross_corpus_trajectories.png", bbox_inches="tight")
    plt.close(fig)


def fig3_perceptual_prediction() -> None:
    p_cv = TAB_DIR / "exp3_perceptual_cv.csv"
    p_beta = TAB_DIR / "exp3_standardized_betas.csv"
    if not p_cv.exists():
        return
    cv = pd.read_csv(p_cv)
    sub = cv[(cv["model"] == "Ridge") & (cv["target"].isin(["CAPE-V Strain", "CAPE-V Roughness", "CAPE-V Breathiness", "CAPE-V Severity", "CAPE-V Strain_Residual"]))]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    ax1 = axes[0]
    targets = ["CAPE-V Strain", "CAPE-V Roughness", "CAPE-V Breathiness", "CAPE-V Severity", "CAPE-V Strain_Residual"]
    x = np.arange(len(targets))
    w = 0.25
    for idx, (fs, lbl, col) in enumerate([
        ("M1_Static", "Static (CPPS+AVQI)", PAL["Static"]),
        ("M3_VTK_Only", "VTK Only (RFF+VOT+Tilt)", PAL["VTK"]),
        ("M4_Full_Static_Plus_VTK", "Static + VTK", PAL["Full"]),
    ]):
        vals = [sub[(sub["target"] == t) & (sub["feature_set"] == fs)]["oof_r2"].values[0] if len(sub[(sub["target"] == t) & (sub["feature_set"] == fs)]) else 0.0 for t in targets]
        ax1.bar(x + (idx - 1) * w, vals, w, label=lbl, color=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Strain", "Roughness", "Breathiness", "Overall\nSeverity", "Severity-Adj.\nStrain"], rotation=15)
    ax1.set_ylabel("5-Fold Speaker-Grouped Out-of-Fold $R^2$")
    ax1.set_title("A. Incremental Prediction of CAPE-V Qualities (PVQD)")
    ax1.axhline(0, color="black", lw=0.8)
    ax1.legend(frameon=False)

    if p_beta.exists():
        ax2 = axes[1]
        betas = pd.read_csv(p_beta)
        piv = betas.pivot(index="feature", columns="target", values="std_beta")
        piv = piv[[c for c in ["CAPE-V Strain", "CAPE-V Roughness", "CAPE-V Breathiness", "CAPE-V Severity"] if c in piv.columns]]
        feat_order = [
            "age", "sex_m", "cpps_cs_all", "avqi_v0301",
            "pn_off10_det_mean", "pn_on1_det_mean", "pn_on_slope_mean", "pn_on_ret",
            "on_jitter_st_mean", "vot_ms_mean", "vot_cov", "delta_tilt_db_mean", "delta_cpp_db_mean",
        ]
        feat_map = {
            "age": "Age (yr)",
            "sex_m": "Male Sex",
            "cpps_cs_all": "CPPS (Conn. Speech)",
            "avqi_v0301": "AVQI v03.01",
            "pn_off10_det_mean": "Offset RFF10 (Detrended)",
            "pn_on1_det_mean": "Onset RFF1 (Detrended)",
            "pn_on_slope_mean": "Onset Slope (ST/cycle)",
            "pn_on_ret": "Onset Cycle Retention",
            "on_jitter_st_mean": "Onset Edge Jitter (ST)",
            "vot_ms_mean": "Stop VOT (ms)",
            "vot_cov": "Stop VOT Coeff. Var.",
            "delta_tilt_db_mean": "Transition Tilt Shift (dB)",
            "delta_cpp_db_mean": "Transition CPPS Shift (dB)",
        }
        piv = piv.reindex([f for f in feat_order if f in piv.index]).rename(index=feat_map)
        sns.heatmap(piv, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax2, cbar_kws={"label": "Standardized Beta"})
        ax2.set_title("B. Standardized Multivariable Acoustic & Transition Betas")
        ax2.set_xlabel("")
        ax2.set_ylabel("")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_perceptual_incremental_prediction.png", bbox_inches="tight")
    plt.close(fig)


def fig4_pathology_and_transfer() -> None:
    p_cls = TAB_DIR / "exp4_within_corpus_classification.csv"
    p_cmp = TAB_DIR / "exp4_compact_sensitivity.csv"
    p_xf = TAB_DIR / "exp4_cross_corpus_transfer.csv"
    if not p_cls.exists():
        return
    cls = pd.read_csv(p_cls)
    cmp_df = pd.read_csv(p_cmp) if p_cmp.exists() else pd.DataFrame()
    sub = cls[(cls["model"] == "LogReg") & (cls["task"].isin(["Hyperfunctional_vs_Organic", "Hyperfunctional_vs_Organic_SevResid"]))]
    sub_cmp = cmp_df[(cmp_df["model"] == "LogReg") & (cmp_df["task"].isin(["Hyperfunctional_vs_Organic", "Hyperfunctional_vs_Organic_SevResid"]))] if len(cmp_df) else pd.DataFrame()
    has_xf = p_xf.exists() and len(pd.read_csv(p_xf)) > 0

    fig, axes = plt.subplots(1, 2 if has_xf else 1, figsize=(15.5 if has_xf else 7.0, 5.0))
    ax1 = axes[0] if has_xf else axes
    combos = sub[["corpus", "task"]].drop_duplicates().values.tolist()
    x = np.arange(len(combos))
    w = 0.20
    bars_a = [
        ("M1_Static", "Static (CPPS + AVQI)", PAL["Static"]),
        ("M3_VTK_Only", "VTK Only (Full)", PAL["VTK"]),
        ("M4_Full", "Static + VTK (Full)", PAL["Full"]),
    ]
    if len(sub_cmp):
        bars_a.append(("M4_Compact", "Static + Compact VTK", "#009E73"))
    n_b = len(bars_a)
    for idx, (fs, lbl, col) in enumerate(bars_a):
        vals = []
        for c, t in combos:
            if fs == "M4_Compact" and len(sub_cmp):
                m = sub_cmp[(sub_cmp["corpus"] == c) & (sub_cmp["task"] == t)]
                vals.append(m["auc_compact_full"].values[0] if len(m) else np.nan)
            else:
                m = sub[(sub["corpus"] == c) & (sub["task"] == t) & (sub["feature_set"] == fs)]
                vals.append(m["auroc"].values[0] if len(m) else np.nan)
        offset = (idx - (n_b - 1) / 2.0) * w
        ax1.bar(x + offset, vals, w, label=lbl, color=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{c.replace('_primary', '')}\n({'CPPS-Resid.' if 'Resid' in t else 'Unadjusted'})" for c, t in combos], fontsize=8.3)
    ax1.set_ylabel("Speaker-Grouped CV AUROC")
    ax1.set_ylim(0.35, 0.95)
    ax1.axhline(0.5, color="#888888", ls="--", lw=0.9)
    ax1.set_title("A. Hyperfunctional vs. Organic Differential Classification")
    ax1.legend(frameon=False, loc="upper right", fontsize=8.0)

    if has_xf:
        ax2 = axes[1]
        xf = pd.read_csv(p_xf)
        combos_x = xf[["train_corpus", "test_corpus", "task"]].drop_duplicates().values.tolist()
        xx = np.arange(len(combos_x))
        wx = 0.25
        for idx, (fs, lbl, col) in enumerate([
            ("M1_Static", "Static (CPPS + AVQI)", PAL["Static"]),
            ("M3_VTK_Only", "VTK Only", PAL["VTK"]),
            ("M4_Full", "Static + VTK", PAL["Full"]),
        ]):
            vals = []
            for tr, te, t in combos_x:
                m = xf[(xf["train_corpus"] == tr) & (xf["test_corpus"] == te) & (xf["task"] == t) & (xf["feature_set"] == fs)]
                vals.append(m["auroc"].values[0] if len(m) else np.nan)
            ax2.bar(xx + (idx - 1) * wx, vals, wx, label=lbl, color=col)
        ax2.set_xticks(xx)
        ax2.set_xticklabels(
            [f"{tr} -> {te}\n({'Healthy/Dys.' if 'Healthy' in t else 'Hyp./Org.'})" for tr, te, t in combos_x],
            fontsize=8.0,
            rotation=18,
            ha="right",
        )
        ax2.set_ylabel("Zero-Shot External AUROC")
        ax2.set_ylim(0.35, 0.95)
        ax2.axhline(0.5, color="#888888", ls="--", lw=0.9)
        ax2.set_title("B. Bidirectional Cross-Linguistic Zero-Shot Generalization")
        ax2.legend(frameon=False, loc="upper right", fontsize=8.0)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_pathology_and_cross_corpus_roc.png", bbox_inches="tight")
    plt.close(fig)


def fig5_snr_shortcut() -> None:
    p = TAB_DIR / "exp5_snr_shortcut_audit.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    piv = df.pivot(index="feature", columns="corpus", values="univar_auc")
    order = [f for f in ["noise_floor_dbfs", "snr_db", "cpps_cs_all", "avqi_v0301", "pn_on1_det_mean", "pn_off10_det_mean", "pn_on_ret", "delta_tilt_db_mean"] if f in piv.index]
    cols_ord = [c for c in ["PVQD", "AVFAD", "SVD_primary"] if c in piv.columns]
    piv = piv.loc[order, cols_ord].rename(columns={"SVD_primary": "SVD (Primary)"})
    label_map = {
        "noise_floor_dbfs": "Noise Floor (dBFS)",
        "snr_db": "Speech-to-Noise Ratio (dB)",
        "cpps_cs_all": "CPPS (Conn. Speech)",
        "avqi_v0301": "AVQI v03.01",
        "pn_on1_det_mean": "Detrended Onset RFF1",
        "pn_off10_det_mean": "Detrended Offset RFF10",
        "pn_on_ret": "Onset Cycle Retention",
        "delta_tilt_db_mean": "Transition Tilt Shift (dB)",
    }
    piv.plot(kind="bar", ax=ax, color=["#0072B2", "#D55E00", "#009E73"][:len(piv.columns)])
    ax.axhline(0.5, color="#888888", ls="--", lw=0.9)
    ax.set_ylabel("Univariate Pathology Detection AUROC")
    ax.set_xlabel("")
    ax.set_title("Recording-Room Noise Floor Confound vs. Acoustic & Kinematic Markers")
    ax.set_xticklabels([label_map.get(f, f) for f in order], rotation=25, ha="right")
    ax.set_ylim(0.45, 0.92)
    ax.legend(frameon=False, title="Corpus")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_snr_shortcut_audit.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fig1_retention_and_egg()
    fig2_cross_corpus_trajectories()
    fig3_perceptual_prediction()
    fig4_pathology_and_transfer()
    fig5_snr_shortcut()
    print("Generated figures in", FIG_DIR, flush=True)


if __name__ == "__main__":
    main()
