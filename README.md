# Voicing-Transition Kinematics Across Connected Speech Corpora

Code, extracted acoustic/electroglottographic feature tables, statistical evaluation outputs, and publication figures for cross-linguistic evaluation of automated **period-normalized relative fundamental frequency (`PN-RFF`)** and **voicing-transition kinematics (VTK)** across healthy, hyperfunctional, and organic dysphonia.

**No manuscript drafts, Word documents, or raw third-party clinical audio recordings are included in this repository.**

---

## Study Overview & Evaluated Corpora

12,571 connected-speech vowel-voiceless-consonant-vowel (VCV) tokens were extracted across **1,734 primary speakers** (plus 90 post-operative SVD speakers retained in physical dEGG calibration, total `N = 1,824` across all recordings) spanning three languages:

| Corpus | Language | Speakers | Primary Tokens | Reference / Source |
| :--- | :--- | ---: | ---: | :--- |
| **PVQD** | English | 296 | 1,962 | Walden (2022), `doi:10.17632/9dz247gnyb.4` |
| **AVFAD** | European Portuguese | 160 | 6,775 | Jesus et al. (2017), `doi:10.5772/intechopen.69643` |
| **SVD** | German (+ 50 kHz EGG) | 1,278 primary (1,368 total w/ post-op) | 3,834 primary (4,104 total w/ EGG) | Puetzer & Barry (2008), `doi:10.5281/zenodo.16874898` |

---

## Repository Structure

```text
voicing-transition-kinematics/
├── .gitignore                        # Excludes raw corpora, caches, and manuscript files
├── requirements.txt                  # Python dependencies
├── README.md
├── src/
│   ├── download_pvqd.py              # PVQD curation helper (requires source Box manifest & spreadsheets)
│   ├── download_avfad.py             # AVFAD curation helper (requires Mendeley manifest & A-C.xlsx)
│   ├── download_svd.py               # Selective Zenodo HTTP-Range fetcher for SVD phrase audio & EGG
│   ├── forced_aligner.py             # Multilingual torchaudio MMS_FA aligner + VCV target extraction
│   ├── stage1_align.py               # Stage 1: Silence compression and forced alignment -> JSONL
│   ├── rff_kinematics.py             # Stage 2 core: PN-RFF, aRFF-B, VOT, spectral tilt, dEGG/CQ
│   ├── static_acoustics.py           # Continuous-speech CPPS, AVQI v03.01, and SNR/noise-floor audit
│   ├── stage2_extract.py             # Stage 2 parallel runner generating speaker/token CSVs
│   ├── experiments.py                # Experiments 1-5 (bias tests, dEGG, LMM, CV, transfer, SNR audit)
│   ├── sensitivity_compact_vtk.py    # Compact 7-feature VTK dimensionality sensitivity check
│   └── make_figures.py               # Generates publication Figures 1-5 from compiled CSV tables
├── results/
│   ├── *_aligned.jsonl               # Force-aligned VCV boundary spans (PVQD, AVFAD, SVD)
│   ├── *_tokens.csv                  # Extracted token-level RFF, VTK, and EGG measurements
│   ├── *_speakers.csv                # Speaker-level aggregated VTK, static CPPS/AVQI, SNR, and labels
│   └── tables/                       # Experimental statistical output tables (Experiments 1-5)
│       ├── exp1a_pvqd_bias_audit.csv
│       ├── exp1a_pvqd_bias_tests.csv
│       ├── exp1a_retention_by_group.csv
│       ├── exp1b_egg_cq_by_group.csv
│       ├── exp1b_egg_false_rejection_audit.csv
│       ├── exp1b_egg_validation.csv
│       ├── exp2_cycle_trajectories.csv
│       ├── exp2_mixed_effects.csv
│       ├── exp3_compact_sensitivity.csv
│       ├── exp3_incremental_deltas.csv
│       ├── exp3_perceptual_cv.csv
│       ├── exp3_standardized_betas.csv
│       ├── exp4_compact_sensitivity.csv
│       ├── exp4_compact_xfer_sensitivity.csv
│       ├── exp4_cross_corpus_transfer.csv
│       ├── exp4_cross_corpus_transfer_deltas.csv
│       ├── exp4_incremental_auc_deltas.csv
│       ├── exp4_within_corpus_classification.csv
│       └── exp5_snr_shortcut_audit.csv
└── figures/
    ├── fig1_retention_and_egg.png
    ├── fig2_cross_corpus_trajectories.png
    ├── fig3_perceptual_incremental_prediction.png
    ├── fig4_pathology_and_cross_corpus_roc.png
    └── fig5_snr_shortcut_audit.png
```

---

## Reproducing Analyses & Figures

### 1. Install Dependencies

```bash
python -m venv .venv
# Activate environment, then:
pip install -r requirements.txt
```

### 2. Re-Run Statistical Experiments & Figures from Extracted Features

Because `results/` already includes the de-identified aligned token tables, speaker-level summaries, and compiled statistical outputs, Experiments 1-5 (`src/experiments.py`), the Compact 7-Feature Sensitivity Analysis (`src/sensitivity_compact_vtk.py`), and Figures 1-5 (`src/make_figures.py`) can be reproduced directly without downloading raw WAV audio:

```bash
python src/experiments.py
python src/sensitivity_compact_vtk.py
python src/make_figures.py
```

### 3. Re-Running Alignment & Extraction From Raw Audio (Optional)

Raw recordings (`data/`) and third-party clinical spreadsheets (`data_audit/`) are excluded from this repository to comply with corpus licensing and storage constraints. To rerun Stages 0-2 from scratch:

1. Obtain PVQD (`doi:10.17632/9dz247gnyb.4`), AVFAD (`doi:10.5772/intechopen.69643`), and SVD (`doi:10.5281/zenodo.16874898`) from their original public repositories. Note that `src/download_pvqd.py` and `src/download_avfad.py` expect repository metadata manifests inside `data_audit/`, whereas `src/download_svd.py` streams directly from Zenodo via `sbvoicedb`.
2. Execute alignment and feature extraction per corpus:

```bash
python src/stage1_align.py --corpus pvqd
python src/stage1_align.py --corpus avfad
python src/stage1_align.py --corpus svd

python src/stage2_extract.py --corpus pvqd
python src/stage2_extract.py --corpus avfad
python src/stage2_extract.py --corpus svd
```

---

## Key Empirical Findings Compiled in `results/tables/`

- **Experiment 1A (Sex & Severity Rejection Bias, `exp1a_pvqd_bias_tests.csv`):** Fixed thresholded `aRFF-B` (`< 100 Hz` fry cutoff + raw period variance gate) rejected male PVQD tokens below `100 Hz` at `OR = 4.173` (`p = 3.35e-25`; 24.11% male vs 7.08% female) and lowered male two-sided retention (`OR = 0.541`, `p = 1.76e-10`). `PN-RFF` removed male-versus-female two-sided retention imbalance (`44.82%` vs `47.67%`, `OR = 0.892`, `p = 0.234`) while lifting AVFAD (`37.82% -> 55.94%`) and SVD (`30.07% -> 46.30%`) yields.
- **Experiment 1B (Physical 50 kHz dEGG Validation, `exp1b_egg_validation.csv`):** `PN-RFF` recovered `737/1,279` offset and `833/1,189` onset false rejections against physical dEGG across 4,104 SVD tokens and achieved higher onset correlation (`r = 0.540`, `n = 2,200`) than `aRFF-B` (`r = 0.511`, `n = 1,504`), notably in neurogenic dysphonia (`r = 0.606` vs `0.506`).
- **Experiment 2 (Mixed-Effects Consonantal Context, `exp2_mixed_effects.csv`):** Consonantal manner and German word-initial pre-glottalization produced trajectory and devoicing-interval shifts exceeding diagnostic contrasts (`AVFAD` stop gap `-51.24 ms`; `SVD` stop `On1` `+1.312 ST` over `/s/` pre-glottalization in *es Ihnen*).
- **Experiment 3 (Perceptual Prediction, `exp3_perceptual_cv.csv`):** Static CPPS + AVQI explained `71.5%` (Overall Severity) and `71.9%` (Breathiness) out-of-fold variance in PVQD (`N = 296`), with zero incremental CV gain from VTK (`Delta R^2` spanning `-0.043` to `+0.021`).
- **Experiment 4 (Differential Classification & Cross-Corpus Transfer, `exp4_*`):** Reducing VTK from 19 features to the pre-specified compact 7-feature subset lifted AVFAD (`N = 72`) hyperfunctional-versus-organic logistic regression AUROC (`0.589 -> 0.714`, `p = 0.048`, family FDR `q = 0.362`), whereas zero-shot etiological transfer remained near chance (`0.421-0.593`) due to cross-linguistic `Delta Tilt` polarity reversal (`+1.135 dB` AVFAD vs `-0.623 dB` SVD hyperfunctional).
- **Experiment 5 (Recording SNR Shortcut Audit, `exp5_snr_shortcut_audit.csv`):** AVFAD utterance SNR (`AUROC = 0.819`) and noise floor (`0.815`) strongly confounded pathology status; partial correlations controlling for SNR and noise floor unmasked AVFAD `Delta Tilt` (`r = +0.176`, `q = 0.0428`) while preserving SVD `Delta Tilt` (`r = +0.251`) and PVQD onset retention (`r = -0.295`).
