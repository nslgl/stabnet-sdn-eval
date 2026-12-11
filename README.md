# sTAB-Net: leakage-aware evaluation of DDoS detectors on SDN traffic

Code and results for the paper

> **Are near-perfect SDN intrusion detection results real? A leakage-aware evaluation of a compact self-attentive tabular network**
> (authors, journal and DOI will be added after publication)

A single script (`stabnet_pipeline.py`) runs all experiments of the paper and writes every table (CSV + LaTeX) and figure (SVG):

- **Models:** sTAB-Net and five ablation variants, FT-Transformer, TabM, RealMLP, ResMLP, DeepMLP, WinTransformer, logistic regression, random forest, XGBoost, LightGBM, CatBoost
- **Protocols:** original pipeline, clean features with random split, purged blocked time-series cross-validation (primary), forward temporal split
- **Analyses:** duplicate-controlled evaluation, cross-domain transfer SD-VANET ↔ SD-SCADA, ablation, efficiency (parameters, CPU latency, training time), Wilcoxon signed-rank tests with Holm correction

## Repository contents

```
stabnet_pipeline.py     all experiments, tables and figures
kaggle_runner.ipynb     notebook used to run the pipeline on Kaggle (Tesla T4 GPU)
requirements.txt
results/
  raw/raw_runs.csv      one row per model and run (all metrics, timings, fold, seed, protocol)
  raw/*_meta.json       dataset statistics after preprocessing (features, removed columns, duplicates)
  raw/*.npz             sTAB-Net test predictions and training histories (blocked CV, seed 0)
  tables/               all tables (.csv and .tex)
  figures/              all figures (.svg)
```

## File names and numbering in the paper

| File | Paper |
|---|---|
| `figures/fig1_stabnet_architecture.svg` | Figure 1 |
| `figures/fig3_pitfalls.svg` | Figure 2 |
| `figures/fig4_confusion_matrices.svg` | Figure 3 |
| `figures/fig5_efficiency.svg` | Figure 4 |
| `figures/figS3_fold_scores.svg` | Figure S1 |
| `figures/figS1_roc.svg` | Figure S2 |
| `figures/figS4_ablation.svg` | Figure S3 |
| `figures/figS2_training_curves.svg` | Figure S4 |
| `tables/table3_datasets` | Table 3 |
| `tables/table4_main_results` | Table 4 |
| `tables/table6_cross_domain` | Table 5 |
| `tables/table5_ablation_efficiency` | Table 6 |
| `tables/tableS1_pitfalls` | Table S1 |
| `tables/tableS2_accuracy` | Table S2 |
| `tables/tableS4_significance` | Table S3 |
| `tables/tableS3_temporal` | Table S4 |
| `tables/tableS6_dedup` | Table S5 |
| `tables/tableS5_per_class` | Table S6 |

In the code and result files, SD-VANET appears as `MobileSDNnet` and SD-SCADA as `SDN_SCADAnet` (the names of the data files).

## Data

The datasets are not redistributed in this repository.

- **SD-VANET** (Türkoğlu et al., 2022, *Expert Systems with Applications* 203, 117500, doi:10.1016/j.eswa.2022.117500) and **SD-SCADA** (Polat et al., 2022, *Expert Systems with Applications* 197, 116748, doi:10.1016/j.eswa.2022.116748): available from the authors of the original publications on reasonable request. The paper uses the updated SD-SCADA release with 5,652 records.
- **InSDN** (Elsayed et al., 2020, *IEEE Access* 8, 165263–165284, doi:10.1109/ACCESS.2020.3022633): publicly available from its authors. The pipeline reads the CSV files in the folder `InSDN_DatasetCSV`.

Dataset paths are defined in the `DATASETS` dictionary at the top of `stabnet_pipeline.py` (default: Kaggle input folders, `/kaggle/input/**/`). To run elsewhere, change the `path` / `glob` entries.

## Reproducing the results

```bash
pip install -r requirements.txt
python stabnet_pipeline.py --profile quick      # smoke test (a few minutes)
python stabnet_pipeline.py --profile full       # all experiments of the paper (several hours on a T4 GPU)
python stabnet_pipeline.py --report-only        # rebuild tables and figures from results/raw/raw_runs.csv
```

All training/validation/test splits are constructed deterministically by the script from the time order of the records and the fold and seed indices stored in `raw_runs.csv`, so every split of the paper can be regenerated exactly. Finished runs are skipped, so an interrupted session can be resumed. `RealMLP` requires `pytabkit` and `CatBoost` requires `catboost`; if either package is missing, that model is skipped.

## License

Code: MIT License (see `LICENSE`). Results files may be reused with citation of the paper.
