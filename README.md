# CEP-FCC-Benchmark

Real-World Industrial Process Monitoring Benchmark for Bio-feedstock Co-processing in Fluid Catalytic Cracking Units

This repository contains the dataset, benchmark code, results, and supplementary analyses for the benchmark described in the paper submitted to *Control Engineering Practice* (manuscript CONENGPRAC-D-26-00273). The data come from a commercial FCC unit at Parkland Refining (B.C.) Ltd. and cover about three years of co-processing operation at a 10-minute sampling interval.

## Repository layout

| Path | Content |
|---|---|
| `fcc_normalized_data.csv.zip` | z-scored benchmark series: 104,000 samples, the target and 15 features |
| `code.py` | benchmark code: reads the normalized file, trains and evaluates the 30 models |
| `results/benchmark_results_27_models.csv` | train and test metrics of the 27 reported baselines |
| `results/excluded_models_negative_test_R2.csv` | the three evaluated baselines with negative test R² |
| `results/best_predictions_test.csv` | Transformer test predictions (normalized scale) |
| `analysis/round3_supplementary_analysis.py` | produces the numbers in Supplementary Sections S1 to S3 |
| `results/S1_*.csv`, `results/S2_*.csv`, `results/S3_*.csv` | outputs of the analysis script |
| `supplementary/Supplementary_Material_Round3.pdf` | Supplementary Material of the revised manuscript |

## Data

Each row is one 10-minute sample, in chronological order. Absolute timestamps are not included; the order and spacing of the samples are unchanged.

**Normalization.** Only the normalized series is released. The target and the 15 features (`Feature_01` to `Feature_15`) are z-scored with the mean and standard deviation of each variable over the full series. Refitting the linear baselines with training-period statistics changes their test R² by at most 0.0009 (`results/S1_scaling_sensitivity.csv`).

**Split.** Sliding windows of 10 steps are built first, and the resulting sequences are split 80/10/10 in time order. The test targets are rows 93,601 to 103,999 of the data files.

## Quick start

```bash
pip install -r requirements.txt
unzip fcc_normalized_data.csv.zip

# Reproduce the benchmark (the sklearn baselines run on CPU; the deep models benefit from a GPU)
python code.py                                   # reads fcc_normalized_data.csv

# Reproduce the S1, S2 and S3_14C result files (CPU, under a minute)
python analysis/round3_supplementary_analysis.py --scaling
```

On the normalized file, `code.py` reproduces the test R² of nine of the ten deterministic linear baselines in Table 6 of the paper to four decimal places; Huber stops at its iteration limit and differs by about 0.001 between environments. The `Test_MAPE` column in `results/` was computed on the un-normalized scale and cannot be reproduced from the normalized file.

## Reported and excluded baselines

`code.py` evaluates 30 models. Three of them (PassiveAggressive, RANSAC, Lars) have a negative test R², meaning that they perform worse than predicting the mean, and they are not included among the 27 baselines reported in the paper. Their metrics are released in `results/excluded_models_negative_test_R2.csv`.

## Renewable LCC

The renewable portion of LCC is computed with Eq. (8) of Cao et al. (2024), which was estimated on this dataset and checked against the four ¹⁴C measurements reported in that paper (Table 3). The model coefficients and the four measurements are written into the analysis script together with their source, and the ¹⁴C check (`results/S3_14C_*.csv`) runs from the public files.

The benchmark-window part of the analysis needs the fossil feed, the bio feed, and LCC production in physical units, which are not released. The files `results/S3_renewable_*.csv` were produced by the authors with the same script from the engineering-scale records (`--engineering-data`), and they report dimensionless quantities only.

## Citation

If you use this benchmark, please cite the paper (details will be updated on acceptance):

```
L. Cao, J. Su, L. C. Siang, Y. Wang, Y. Cao, G. Lee, J. Li, R. B. Gopaluni.
Real-World Industrial Process Monitoring Benchmark for Bio-feedstock Co-processing
in Fluid Catalytic Cracking Units. Control Engineering Practice (under review).
```

and the study from which the renewable-LCC model is taken:

```
L. Cao, J. Su, J. Saddler, Y. Cao, Y. Wang, G. Lee, L. C. Siang, R. Pinchuk, J. Li, R. B. Gopaluni.
Real-time tracking of renewable carbon content with AI-aided approaches during co-processing
of biofeedstocks. Applied Energy 360 (2024) 122815.
```
