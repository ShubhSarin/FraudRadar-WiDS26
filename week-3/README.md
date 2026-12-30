# Week 3: Two-Stage Hard-Negative Pretraining (`Config E`) & Hybrid Defense TGN (`Config F`)

> **Week 3 Rule:** **No stretch work before passing Checkpoint 3.** Cure `Vanilla TGN`'s gradient starvation using self-supervised dynamic link-prediction pretraining with historical & inductive hard negatives + Focal Loss (`Config E`), then build camouflage-resistant defenses (`Config F`). *(If Colab compute runs tight, cap `D2` `reddit` at 15 epochs—or temporarily defer `D2`—before ever cutting `LeakageGuard` or Week 4 Camouflage.)*

---

## 1. Learning Objectives

By the end of Week 3, you will be able to:
1. Build **Stage 1 Self-Supervised Link-Prediction Pretraining** for `TGNMemory` + `TransformerConv` using **50% historical/inductive hard negatives + 50% random negatives** (Poursafaei et al., NeurIPS 2022) strictly from prior timestamps ($t' < t_{\text{batch}}$).
2. Fine-tune **Config E (`Full TGN`)** in Stage 2 with numerically stable **Focal Loss** ($\gamma \in \{1, 2\}$), differential learning rates (`0.1×` on pretrained backbone), explicit **time-decay features** ($\log(1 + \Delta t_{\text{src}}), \log(1 + \Delta t_{\text{dst}})$), and optional auxiliary link-prediction loss.
3. Engineer **Config F (`Hybrid TGN + Defense`)** combining TGN embeddings with Week 1's normalized causal rolling features plus **two adversarial defenses**:
   - **Similarity / Attention-Gated Neighbor Pruning** (`CARE-GNN` inspired) inside `TransformerConv` to filter camouflaged hub edges.
   - **Dual-Timescale Memory-Drift & Burst-Ratio Features** ($\|\mathbf{s}_{\text{short}} - \mathbf{s}_{\text{long}}\|_2$ and `count_1h / (count_24h / 24 + 1)`) to catch sleeper-cell fraudsters who pad benign history before acting.
4. Produce the complete **Configs A–F Validation Ablation Table**, **Precision–Recall Curves**, and **Seen (Transductive) vs. Unseen (Inductive) `PR-AUC` Breakdown** across `D1–D4`—without touching the locked 15% test split.

---

## 2. Day-by-Day Execution Plan

| Days | Milestone | Key Files to Implement |
| :--- | :--- | :--- |
| **Days 1–2** | Read [`NOTES_PRETRAINING_AND_DEFENSES.md`](./NOTES_PRETRAINING_AND_DEFENSES.md) + core Week 3 papers. Implement strictly causal historical/inductive hard-negative sampling and Stage 1 link-prediction pretraining on `train_data`. | [`stubs/hard_negatives.py`](./stubs/hard_negatives.py)<br>[`stubs/run_week3_configs.py`](./stubs/run_week3_configs.py) |
| **Days 3–4** | Implement numerically stable Focal Loss ($\gamma \in \{1, 2\}$), Stage 2 fine-tuning with differential LRs + time-decay features, and run **Config E (`Full TGN`)** across `D1–D4` (`seeds = 42, 123`). | [`stubs/losses.py`](./stubs/losses.py)<br>[`stubs/run_week3_configs.py`](./stubs/run_week3_configs.py) |
| **Days 5–6** | Implement similarity-gated neighbor pruning, dual-timescale EMA memory drift, and hybrid feature fusion; run **Config F (`Hybrid TGN + Defense`)** across `D1–D4` (`seeds = 42, 123`). | [`stubs/defenses.py`](./stubs/defenses.py)<br>[`stubs/run_week3_configs.py`](./stubs/run_week3_configs.py) |
| **Day 7** | Compile the full **Validation Ablation Table (`Configs A–F`)**, plot **PR Curves**, and analyze the **Seen vs. Unseen Node `PR-AUC` Breakdown**. | Checkpoint 3 PR / Submission |

---

## 3. Curated Week 3 Reading List

Read these in order (~80 minutes total):

1. **[Pretraining, Focal Loss & Camouflage Defense Notes (`NOTES_PRETRAINING_AND_DEFENSES.md`)](./NOTES_PRETRAINING_AND_DEFENSES.md)** *(20 mins — Start Here!)*
   - Derives causal hard-negative sampling, log-space Focal Loss stability, differential backbone LRs, cosine-gated neighbor pruning, and dual-timescale EMA memory drift.
2. **[Towards Better Evaluation for Dynamic Link Prediction](https://arxiv.org/abs/2207.10128)** — *Poursafaei et al. (NeurIPS 2022)* *(25 mins)*
   - **Focus:** Why uniformly random negative destinations make link prediction trivially easy, and how **historical** & **inductive** hard negatives force `TGNMemory` to learn sharp temporal dynamics.
3. **[Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002)** — *Lin et al. (ICCV 2017)* *(15 mins)*
   - **Focus:** Equations (3)–(5) ($\gamma \in \{1, 2\}$) and base-rate bias initialization $b_0 = \log(\pi / (1 - \pi))$ for extreme class imbalance.
4. **[CARE-GNN: Enhancing Graph Neural Network-based Fraud Detectors against Camouflaged Fraudsters](https://arxiv.org/abs/2008.08692)** — *Dou et al. (CIKM 2020)* + **[Official Repo](https://github.com/YingtongDou/CARE-GNN)** *(20 mins)*
   - **Focus:** How fraudsters dilute GNN neighborhood aggregation via **edge/relation camouflage** and **feature mimicry**, and how similarity-based neighbor filtering neutralizes hub-edge padding.

---

## 4. Week 3 Deliverable Checklist (Checkpoint 3 Gate)

Before unlocking Week 4 (`Adversarial Camouflage Stress-Test & Locked Test Eval`), verify every box below:

- [ ] **Causality Preserved:** `LeakageGuard` passes **4/4 invariants** (including bit-for-bit Future-Perturbation Invariance) on both Configs E & F, and `pytest week-1/tests/ week-2/tests/ -v` remains green.
- [ ] **Stage 1 Pretraining Verified:** `TGNMemory` + `TransformerConv` pretrained strictly on `train_data` with 50% causal historical/inductive hard negatives + 50% random negatives (zero future destination leakage!).
- [ ] **Config E (`Full TGN`) Completed (`D1–D4`, Seeds `42` & `123`):** Fine-tuned with Focal Loss ($\gamma \in \{1, 2\}$), time-decay features, low-LR backbone, and optional auxiliary link-pred loss—demonstrating clear gains over Week 2's `Config D (Vanilla TGN)`.
- [ ] **Config F (`Hybrid TGN + Defense`) Completed (`D1–D4`, Seeds `42` & `123`):** Combines TGN embeddings + causal rolling stats + similarity-gated neighbor pruning + dual-timescale memory-drift features.
- [ ] **Validation Ablation Table (`A–F`) + PR Curves + Seen/Unseen Breakdown:** Compares all 6 configs across `D1–D4` on validation `PR-AUC` (mean $\pm$ seed spread), `Recall@Top-1% Alerts`, `Seen PR-AUC`, and `Unseen PR-AUC`. *(Never touch the locked 15% test split!)*
