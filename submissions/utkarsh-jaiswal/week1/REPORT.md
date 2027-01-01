
# FraudRadar – Week 1 Final Report

## 1. Project Overview
FraudRadar aims to detect fraudulent activities in temporal
transaction networks using machine learning and graph-based models.

Week 1 focused on dataset preparation, chronological splitting,
leakage prevention and baseline model evaluation.

## 2. Dataset Preparation
Four datasets were prepared:
- D1: Wikipedia
- D2: Reddit
- D3: MOOC
- D4: Synthetic fraud-ring dataset

Chronological train, validation and locked test splits were created.
The locked test datasets were not evaluated.

## 3. Leakage Prevention
- Implemented chronological data splitting.
- Generated dataset split manifests.
- Implemented LeakageGuard checks.
- All 8 available project tests passed.

## 4. Baseline Models

Three configurations were considered:

- Config A: Feature-only LightGBM
- Config B: Causal Rolling LightGBM with Optuna
- Config C: Static GraphSAGE

## 5. Experimental Results

| Dataset | Config A | Config B | Config C |
|---|---:|---:|---:|
| D1 Wikipedia | Not available | Not available | 0.01847 |
| D2 Reddit | 0.000785 | 0.000829 | 0.001144 |
| D3 MOOC | 0.015334 | 0.096510 | 0.036451 |
| D4 Synthetic | Not run | Not run | Not run |

Values represent validation PR-AUC.

## 6. Key Observations
- GraphSAGE performed best on the available D2 results.
- Causal Rolling LightGBM performed best on D3.
- Config B required more execution time due to Optuna tuning.
- Different datasets showed different model performance.

## 7. Limitations
- D1 Config A and B results were unavailable.
- D4 baseline experiments were not performed.
- Quantitative leakage inflation was not measured.
- Locked test sets were kept untouched.

## 8. Conclusion
Week 1 established the temporal data preparation pipeline,
chronological evaluation splits, leakage checks and initial
baseline comparisons.

The experiments provide a starting point for further development
of temporal graph-based fraud detection models in subsequent weeks.
