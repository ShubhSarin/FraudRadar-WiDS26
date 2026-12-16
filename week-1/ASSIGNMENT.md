# Week 1 Assignment: Causal Evaluation Harness & Baselines

> **Rule for Week 1:** **No neural TGN or deep temporal graph code yet.** Focus strictly on building a leakage-free evaluation pipeline and tabular/static baselines before moving to deep learning in Week 2.

---

## What You Need to Do

1. **Setup & Reading:**
   * Fork and clone [`ShubhSarin/FraudRadar-WiDS26`](https://github.com/ShubhSarin/FraudRadar-WiDS26).
   * Read `week-1/NOTES_MATH_AND_CAUSALITY.md` to understand `PR-AUC` vs. `ROC-AUC`, integer-second boundary snapping, $O(E)$ deque windowing, and Future-Perturbation Invariance.

2. **Complete the 5 Week 1 Stubs (`week-1/stubs/`):**
   * **`splits_and_metrics.py`:** Implement strict chronological `70/15/15` splits with timestamp tie-snapping ($t_{\text{train\_max}} < t_{\text{val\_min}} < t_{\text{test\_min}}$), SHA-256 split manifests for **D1–D4** (never touch the 15% test split), `PR-AUC`, `Recall@Top-1%`, and Seen vs. Unseen node metrics.
   * **`synth_fraud_ring.py`:** Build the `D4` synthetic fraud-ring stream (~150k edges, ~5k accounts, ~1% fraud rate) with burst smurfing rings and a mid-stream regime shift.
   * **`leakage_guard.py`:** Implement the 4 deterministic causal checks (including bit-for-bit Future-Perturbation Invariance and Shuffled-Label Collapse) and catch 3 planted leakage traps on `D1` (`wikipedia`): random split, pre-predict state update, and full-timeline graph stats.
   * **`causal_features.py`:** Build the single-pass $O(E)$ `collections.deque` extractor for strictly causal ($t' < t$) **1h, 24h, and 7d** rolling features.
   * **`baselines.py`:** Train and evaluate **Config A** (raw feature LightGBM), **Config B** (Causal Rolling LightGBM + Optuna), and **Config C** (Static GraphSAGE on train-only edges) across **D1–D4** (seeds `42` & `123`).

3. **Verify Everything Passes:**
   * Run `pytest week-1/tests/ -v` and make sure all contract tests pass with zero errors.

---

## End-of-Week Deliverables (Push to Your Repo & Share Link)

- [ ] **Completed Code:** All 5 stubs implemented with `pytest week-1/tests/ -v` passing.
- [ ] **Split Manifests:** Locked SHA-256 `70/15/15` split manifests for **D1–D4**.
- [ ] **D1 Leakage Bar Chart:** Plot showing `PR-AUC` inflation across the 3 planted leakage traps vs. your clean causal pipeline.
- [ ] **Validation Leaderboard:** Table comparing **Configs A, B, and C** across **D1–D4** (`PR-AUC`, `Recall@Top-1%`, `Seen/Unseen PR-AUC`, and runtime), confirming **Config B** beats **Config A**.
- [ ] **1-Page Report (`week-1/REPORT.md` or `.pdf`):** Briefly explain why each leakage trap inflated scores, which causal features helped Config B most, and where Static GraphSAGE (Config C) falls short.
