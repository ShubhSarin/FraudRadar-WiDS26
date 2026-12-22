# Week 1 Report 

## 1. Causal Evaluation and Verification

A strictly chronological 70/15/15 evaluation pipeline was implemented across Wikipedia (D1), Reddit (D2), MOOC (D3), and a synthetic fraud-ring dataset (D4). Timestamp boundary snapping prevents simultaneous interactions from crossing split boundaries. SHA-256 manifests lock the test partitions, which were excluded from model training, tuning and evaluation.

All eight contract tests passed in 1.48 seconds. The four LeakageGuard invariants were verified, including Future-Perturbation Invariance and Shuffled-Label Collapse. Shuffled-label AP was 0.001493, close to the diagnostic validation prevalence of 0.001195.

## 2. Leakage Diagnostic Results

| Experiment | PR-AUC | Inflation |
|---|---:|---:|
| Clean causal | 0.002466 | — |
| Random split | 0.007082 | +0.004616 |
| Pre-predict update | 1.000000 | +0.997534 |
| Full-timeline statistics | 0.089098 | +0.086632 |

Random splitting inflated performance by mixing past and future interactions. Pre-predict updates produced nearly perfect AP because the current event's label entered the historical state before prediction. Full-timeline statistics exposed information from future interactions, resulting in substantial inflation.

All three violations were detected by LeakageGuard. These diagnostics were conducted exclusively within the unlocked development data. The random-split comparison changes validation membership and should therefore be interpreted as a diagnostic rather than a controlled estimate.

![D1 Leakage Inflation](results/D1_leakage_inflation.png)

## 3. Validation Baseline Performance

Results represent mean PR-AUC ± sample standard deviation over seeds 42 and 123.

| Dataset | Config A | Config B | Config C |
|---|---:|---:|---:|
| D1 | 0.001203 ± 0.000000 | **0.171775 ± 0.010666** | 0.054342 ± 0.008897 |
| D2 | 0.000976 ± 0.000053 | **0.011066 ± 0.004231** | 0.007973 ± 0.007928 |
| D3 | 0.015298 ± 0.000000 | **0.107192 ± 0.002667** | 0.029690 ± 0.001996 |
| D4 | 0.011642 ± 0.000000 | **0.891725 ± 0.002434** | 0.091420 ± 0.001635 |

Config B outperformed both alternatives in overall validation AP across all four datasets. On D4, it also achieved 79.73% Recall@Top-1%.

## 4. Feature Analysis and Conclusion

Seven-day interaction counts were consistently important on Wikipedia and Reddit. On MOOC, source recency and burstiness ranked highly, indicating the relevance of changes in student activity. On D4, raw transaction features remained important, while activity surge and recency captured coordinated transaction bursts. These observations are based on LightGBM gain importance, not isolated feature ablation.

Static GraphSAGE improved overall AP relative to the raw-feature baseline but remained limited by its inability to explicitly represent interaction timing and burst patterns. However, it achieved higher unseen-node AP than Config B on Reddit.

The experiments establish a strong validation-tuned causal baseline for Week 2. All 24 baseline runs were completed without evaluating the locked test partitions.
