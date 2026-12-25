# Rethinking the evaluation of SDN DDoS detectors

Code and results for the paper

> E. Algül, **"Rethinking the evaluation of SDN DDoS detectors: leakage, temporal dependence and a compact self-attentive tabular network"** (revised version).

The first version of the paper was titled *"Are near-perfect SDN intrusion detection results real? A leakage-aware evaluation of a compact self-attentive tabular network"*.

The repository contains:

- the complete experimental code, a leakage-aware evaluation framework plus 14 models including sTAB-Net;
- every result reported in the paper: per-run raw results, tables, figures and sTAB-Net predictions;
- a versioned dataset manifest with file checksums and the exact record selection.

## Contents

```
stabnet_pipeline.py      main experiments: data loading, preprocessing, protocols, all models, main tables/figures
stabnet_revision.py      additional analyses: leakage components, expanding window, purge gap, autocorrelation,
                         SD-SCADA instants and label conflicts, shared features, domain adaptation, feature shift,
                         hyperparameters, parameter-matched ablation, regularisation, importance, efficiency
DATASET_MANIFEST.md      source files, sizes, SHA-256 checksums, removed columns, selection rules, class counts
requirements.txt
results/
  main/                  output of stabnet_pipeline.py
    raw/raw_runs.csv     one row per model x dataset x protocol x fold x seed (all metrics, timings, epochs)
    raw/*.npz            sTAB-Net test predictions and training histories (blocked CV, every fold)
    tables/, figures/    tables (CSV + LaTeX) and SVG figures as written by the script
  revision/              output of stabnet_revision.py
    raw/revision_runs.csv, raw/rev_*.json
    tables/ (R1–R20), figures/
paper/
  tables/                the same results, renamed to the numbering of the paper (Table 3–7, Table S1–S18)
  figures/               Figures 2–5 and S1–S6 of the paper (SVG) and make_figs.py
```

## Datasets

| Paper name | Source | Availability |
|---|---|---|
| SD-VANET | MobileSDNnet.xlsx, Türkoğlu et al., *Expert Syst. Appl.* 203 (2022) 117500 | from the original authors on reasonable request |
| SD-SCADA | SDN_SCADAnet.xlsx (updated release, 5,652 records), Polat et al., *Expert Syst. Appl.* 197 (2022) 116748 | from the original authors on reasonable request |
| InSDN | Elsayed et al., *IEEE Access* 8 (2020) | public |
| SDN-MV | SDN-MV-Entropy (two capture sessions), Mendeley Data | public |

`DATASET_MANIFEST.md` lists, for every dataset, the file names, sizes and SHA-256 checksums of the files used, the removed columns, the selection rules and the resulting class counts. With it, anyone who obtains the files can verify that they are identical to those used in the paper.

Notes on the data:

- **SD-SCADA** is an updated release that contains 5,652 records instead of the 4,200 records described in the original publication.
- **InSDN:** only the four classes with more than 10,000 records are used (Normal, DoS, DDoS, Probe). Each class is subsampled to at most 12,000 records by taking every k-th record in time order.
- **SDN-MV:** the first session (`train_clean_csv`) is used for all within-session protocols. The second session (`test_clean_csv`) is used only as an independent test set.

Dataset paths are set in `DATASETS` at the top of `stabnet_pipeline.py`. The defaults are Kaggle input folders (`/kaggle/input/**/…`); change them to your local paths if needed.

## Evaluation protocols

All protocols are defined on the record order within each class (class-conditional), because each class of SD-VANET, SD-SCADA and InSDN was recorded in a separate session.

| Protocol | Description |
|---|---|
| Purged blocked CV (primary) | 5 contiguous blocks per class; fold *f*: test = block *f*, validation = block *f+1*, training = remaining blocks; purge gap of 2% of the class length; 2 seeds |
| Expanding window | training on blocks 0…*k*−2, validation *k*−1, test *k* (*k* = 2, 3, 4); no training data after the test block |
| Forward split | first 65% / next 15% / last 20% of each class, with 2% purge gaps; 3 seeds |
| Independent session | SDN-MV only: train on session 1 (85% / 15% validation), test on the entire session 2; 3 seeds |
| Random split | 65/15/20 stratified; reported only to quantify inflation |

**Equal data budget.** All models are fitted on the same training partition. Neural networks use the validation partition only for early stopping and learning-rate scheduling; classical models do not use it. `--classical-fit train+val` reproduces the unequal budget of the first version of the paper (Table S5).

**Statistics.** Inference is done at the fold level. The two seeds of a fold are averaged, and the corrected resampled t-test (Nadeau & Bengio, 2003) is applied with Holm correction. Wilcoxon tests on the ten runs are kept for comparison only.

## Reproducing the results

```bash
pip install -r requirements.txt

# main experiments (GPU recommended; finished runs are skipped, so runs can be resumed)
python stabnet_pipeline.py --profile full
python stabnet_pipeline.py --profile quick            # smoke test
python stabnet_pipeline.py --datasets InSDN SDNMV     # subset of datasets
python stabnet_pipeline.py --report-only              # rebuild tables/figures from results/raw

# additional analyses (uses stabnet_pipeline.py from the same folder)
python stabnet_revision.py                            # all experiments
python stabnet_revision.py --only leaksteps expanding purge
python stabnet_revision.py --report-only

# Figures 2, 3 and 5 of the paper
cd paper/figures && python make_figs.py
```

The experiments in the paper were run on Kaggle with an NVIDIA Tesla T4 GPU. Latency was measured on one CPU thread and on the T4 GPU.

## Mapping to the paper

| Paper | File in `paper/tables` | Generated by |
|---|---|---|
| Table 3 | Table3_datasets.csv | pipeline |
| Table 4 | Table4_blocked_cv_macro_f1.csv | pipeline |
| Table 5 | Table5_ranks_across_protocols.csv | ranks from Table 4, S6, S7, S8, S9a |
| Table 6 | Table6_cross_domain.csv | pipeline |
| Table 7 | Table7_ablation_efficiency.csv, Table7_param_matched_ablation.csv | pipeline, revision (R10, R17) |
| Table S1 | TableS1_leakage_components.csv | revision (R4) |
| Table S2 | TableS2_accuracy.csv | pipeline |
| Table S3 | TableS3a_fold_level_stats.csv, TableS3b_variance_folds_vs_seeds.csv | revision (R2) |
| Table S4 | TableS4_wilcoxon.csv | pipeline |
| Table S5 | TableS5_data_budget.csv | pipeline |
| Table S6 | TableS6a_expanding_window.csv, TableS6b_expanding_window_ranks.csv | revision (R9) |
| Table S7 | TableS7_deduplicated.csv | pipeline |
| Table S8 | TableS8_forward_split.csv | pipeline |
| Table S9 | TableS9a_independent_session.csv, TableS9b_sdnmv_without_entropy.csv | pipeline, revision (R12) |
| Table S10 | TableS10a_purge_sensitivity.csv, TableS10b_autocorrelation.csv | revision (R5, R16) |
| Table S11 | TableS11a_scada_instant_aligned.csv, TableS11b_conflicts_ceiling.csv | revision (R6, R15) |
| Table S12 | TableS12a_shared19.csv, TableS12b_domain_adaptation.csv | revision (R7, R8) |
| Table S13 | TableS13_feature_shift.csv | revision (R20) |
| Table S14 | TableS14_per_class_f1.csv | pipeline |
| Table S15 | TableS15_permutation_importance.csv | revision (R19) |
| Table S16 | TableS16_hyperparameters.csv | revision (R13) |
| Table S17 | TableS17_efficiency.csv, TableS17_scaling.csv | revision (R17, R18) |
| Table S18 | TableS18a_regularisation.csv, TableS18b_best_epochs.csv | revision (R11, R14) |

| Paper | File in `paper/figures` |
|---|---|
| Figure 2 | Figure2_protocols.svg |
| Figure 3 | Figure3_leakage_components.svg |
| Figure 4 | Figure4_confusion_matrices.svg |
| Figure 5 | Figure5_efficiency.svg |
| Figure S1–S6 | FigureS1_fold_scores.svg … FigureS6_training_curves.svg |

The file names in `results/main/tables` follow the numbering of the first version of the paper (for example, `table5_ablation_efficiency.csv` is Table 7 of the revised paper). Use `paper/tables` for the current numbering.

## Leakage scenario

The "original pipeline" condition (condition A in Table S1 / Figure 3) leaves the numeric label column of SD-SCADA among the input features. It is a **simulated leakage scenario**: it reproduces a preprocessing error in which only the encoded copy of the label is removed. It is used to quantify the effect of label leakage, and it makes no claim about results published by others. In all other experiments, the label is separated from the features before any processing.

## Versions

- `v2-revision` (current): code and results of the revised manuscript.
- `v1-initial-submission`: code and results of the first submission, kept for reference under *Releases*. The main differences are the equal data budget for all models, the fourth dataset (SDN-MV), fold-level statistical inference and the additional analyses requested in the review.

## Citation

If you use this code or the results, please cite the paper (citation details will be added after publication).
