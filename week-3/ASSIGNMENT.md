# Week 3 Assignment: Two-Stage Hard-Negative TGN (`Config E`) & Hybrid Defense (`Config F`)

> **Rule for Week 3:** **Zero stretch features until Checkpoint 3 is complete.** Never touch the locked 15% chronological test split—all ablations this week run strictly on the validation window (`val_data`).

---

## What You Need to Do

1. **Reading:**
   * Read [`NOTES_PRETRAINING_AND_DEFENSES.md`](./NOTES_PRETRAINING_AND_DEFENSES.md) and the curated Week 3 papers in [`README.md`](./README.md) (Poursafaei et al. hard negatives, Focal Loss, CARE-GNN).

2. **Complete the 4 Week 3 Stubs (`week-3/stubs/`):**
   * **`hard_negatives.py`:** Implement strictly causal historical/inductive negative sampling (`50%` historical/recent-active hard negatives + `50%` random negatives, zero collision with current batch positives).
   * **`losses.py`:** Implement `build_torch_focal_loss` ($\gamma \in \{1, 2\}$) and Stage 2 combined loss (`compute_stage2_loss`: `focal_loss + aux_link_weight * link_loss`).
   * **`defenses.py`:** Wire `prune_neighbors_by_similarity` + `DualTimescaleMemoryTracker` into `build_hybrid_tgn_components` alongside Week 1's causal rolling features.
   * **`run_week3_configs.py`:** Implement Stage 1 link-prediction pretraining (`train_data` only), Stage 2 fine-tuning (**Config E — Full TGN**), and **Config F — Hybrid TGN + Defense** across **D1–D4** (`seeds = 42, 123`; cap `D2` `reddit` at `15 epochs` if needed to stay $\le 10$ min/run on T4).

3. **Verify Causality:**
   * Run `pytest week-1/tests/ week-2/tests/ -v` to ensure prior causality and execution-order contracts remain green.
   * Confirm `LeakageGuard` still passes **4/4 invariants** (including bit-for-bit Future-Perturbation Invariance) on both `Config E` and `Config F`.

---

## End-of-Week Deliverables (Push to Your Repo & Share Link)

- [ ] **Completed Code:** All 4 Week 3 stubs implemented and pushed cleanly to your repo.
- [ ] **Full Validation Ablation Table (`Configs A–F`, `D1–D4`, Seeds `42` & `123`):** Reports Validation `PR-AUC` (mean $\pm$ seed spread), `Recall@Top-1% Alerts`, `Seen (Transductive) PR-AUC`, `Unseen (Inductive) PR-AUC`, and training minutes.
- [ ] **Precision–Recall Curves:** Side-by-side PR curves across `D1–D4` comparing `Config B (Causal LightGBM)`, `Config D (Vanilla TGN)`, `Config E (Full TGN)`, and `Config F (Hybrid TGN + Defense)`.
- [ ] **Seen vs. Unseen Breakdown & Diagnosis (`week-3/REPORT.md` or `.pdf`):** Explain how much Stage 1 hard-negative pretraining + Focal Loss improved `Config E` over `Config D`, whether `Config F` improves over `Config B` on weak-feature `D3 (MOOC)` and bursty `D4 (Fraud Rings)`, and where `Causal LightGBM` still wins.
