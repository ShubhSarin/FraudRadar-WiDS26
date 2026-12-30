# Week 3 Notes: Hard-Negative Pretraining, Focal Loss & Camouflage Defenses

> *In Week 2 you saw `Config D (Vanilla TGN)` struggle with gradient starvation under 0.05%–0.14% anomaly rates. This week we fix representation learning with Stage 1 hard-negative pretraining, fix supervision with Focal Loss, and armor the GNN against Week 4's camouflage attacks.*

---

## 1. Stage 1: Self-Supervised Link Prediction with Causal Hard Negatives

Under 1-step truncated BPTT (`memory.detach()`), supervised BCE on `y` only sends meaningful anomaly gradients to `TGNMemory`'s GRU on the ~0.05%–1% of edges with `y = 1`. **Stage 1 pretraining** gives dense gradients on **100% of training edges** by predicting which destination `dst` a source `src` will interact with at timestamp $t$.

### Why Uniform Random Negatives Are Too Easy (Poursafaei et al., NeurIPS 2022)
On a 10,000-node graph, sampling a uniformly random destination $v_{\text{neg}} \sim \text{Uniform}(\mathcal{V}_{\text{dst}})$ almost always picks an inactive or unrelated node. A model can achieve `0.95+` link-prediction accuracy simply by learning static node popularity—ignoring *when* and *how* node states evolve.

### Strictly Causal 50 / 50 Hard-Negative Mix
For each positive event $(u_i, v_i, t_i)$ inside training batch $b$:
1. **50% Historical / Recent-Active Hard Negatives (Strictly $t' < t_{\text{batch}}$):**
   - Draw $v_{\text{neg}}$ from node $u_i$'s **prior** interaction history $\mathcal{H}_{< t_{\text{batch}}}(u_i) \setminus \{v_i\}$ (destinations $u_i$ interacted with before, but is *not* interacting with right now!).
   - If $u_i$ has no prior destinations other than $v_i$ (cold-start / inductive node), fall back to the **recently active destination pool** observed strictly before batch $b$ (excluding current batch positives for $u_i$).
2. **50% Uniform Random Negatives:**
   - Draw $v_{\text{neg}}$ uniformly from the valid destination node range (for bipartite `D1–D3`, destination IDs only; for unipartite `D4`, any account $\ne u_i$), excluding current batch positives.

**Causality Rule:** Never build the historical negative lookup table over the full `train_data` upfront! Populate `CausalHistoryIndex` **incrementally after each batch** (just like `LastNeighborLoader.insert`), and reset it at the start of every pretraining epoch.

---

## 2. Stage 2: Numerically Stable Focal Loss & Differential Fine-Tuning (`Config E`)

Once Stage 1 finishes (`5–10` epochs on `train_data` are usually plenty on T4!), load the pretrained `memory` and `gnn` weights for Stage 2 supervised anomaly detection.

### Log-Space Binary Focal Loss ($\gamma \in \{1, 2\}$)
For raw model logit $z \in \mathbb{R}$ and binary label $y \in \{0, 1\}$, compute standard stable binary cross-entropy first:

$$\text{bce}(z, y) = \text{BCEWithLogits}(z, y) = -\log(p_t)$$

Because $p_t = \exp(-\text{bce}(z, y)) \in (0, 1]$, the modulating factor $(1 - p_t)^\gamma$ is completely overflow-safe even at extreme logits ($|z| = 30$):

$$\mathcal{L}_{\text{Focal}}(z, y) = \alpha_t \cdot \big(1 - \exp(-\text{bce}(z, y))\big)^\gamma \cdot \text{bce}(z, y)$$

where $\alpha_t = \alpha$ if $y = 1$ else $1 - \alpha$ (typically $\alpha \in [0.5, 0.85]$ when paired with calibrated bias initialization $b_0 = \log(\pi / (1 - \pi))$).

### Protecting Pretrained Representations in Stage 2
1. **Differential Learning Rates:** Use `lr_head = 1e-3` on `anomaly_head` and `lr_backbone = 1e-4` (`0.1×`) on pretrained `memory` + `gnn` so noisy gradients from rare positives don't erase Stage 1 temporal representations.
2. **Explicit Time-Decay Inputs:** Concatenate $[\mathbf{z}_u, \mathbf{z}_v, \mathbf{m}_{uv}, \log(1 + \Delta t_u), \log(1 + \Delta t_v)]$ into `anomaly_head` so the classifier directly sees whether a dormant account just woke up.
3. **Optional Auxiliary Link-Pred Loss:** Adding $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Focal}} + \lambda_{\text{aux}} \mathcal{L}_{\text{link}}$ ($\lambda_{\text{aux}} \approx 0.1$) keeps `TGNMemory`'s GRU anchored to clean graph dynamics throughout Stage 2.

---

## 3. Camouflage-Resistant Defenses (`Config F — Hybrid TGN + Defense`)

In Week 4, adversaries will try to fool your detector using **edge camouflage** (adding $k$ benign hub edges right before committing fraud) and **feature mimicry** (interpolating anomalous edge features toward benign neighbors). Config F combines TGN embeddings with Week 1's causal rolling features and adds **two structural defenses**:

### Defense 1: Similarity-Gated Neighbor Pruning (`CARE-GNN` Inspired)
When a fraudster adds $k$ fake benign edges to high-degree hubs, standard neighborhood aggregation averages the fraudster's representation with benign hubs—washing out the anomaly signal.

For each target node $u$ with state $\mathbf{h}_u$ and $k$ past neighbors $\{v_1, \dots, v_k\}$ from `LastNeighborLoader(size=10)`:
1. Compute normalized cosine similarity $s(u, v_j) = \frac{\mathbf{h}_u^\top \mathbf{h}_{v_j}}{\|\mathbf{h}_u\|_2 \|\mathbf{h}_{v_j}\|_2 + \epsilon}$ (or a learned attention gate).
2. Drop the bottom $q\%$ most dissimilar neighbors (`prune_ratio` $q \in [0.2, 0.4]$), **always keeping at least 1 neighbor** when $k \ge 1$ so active nodes never degenerate into isolated zero-message states.
3. Pass only the surviving neighborhood edges into `TransformerConv`.

### Defense 2: Dual-Timescale EMA Memory Drift & Burst Ratios
Sleeper-cell fraudsters behave normally for days, then suddenly pivot into a rapid smurfing burst. A single GRU hidden state blends past and present together; tracking **two causal exponential moving averages** of each node's state exposes sudden behavioral regime shifts immediately:

$$\mathbf{s}_{u}^{\text{short}}(t) = (1 - \beta_{\text{short}})\,\mathbf{s}_{u}^{\text{short}}(t^-) + \beta_{\text{short}}\,\mathbf{s}_u(t), \qquad \beta_{\text{short}} = 0.5$$

$$\mathbf{s}_{u}^{\text{long}}(t) = (1 - \beta_{\text{long}})\,\mathbf{s}_{u}^{\text{long}}(t^-) + \beta_{\text{long}}\,\mathbf{s}_u(t), \qquad \beta_{\text{long}} = 0.05$$

Before predicting the next event for node $u$, compute two strictly causal drift scalars:
* **L2 Memory Drift:** $d_{\text{L2}}(u) = \|\mathbf{s}_u^{\text{short}}(t^-) - \mathbf{s}_u^{\text{long}}(t^-)\|_2$
* **Cosine Memory Drift:** $d_{\cos}(u) = 1 - \cos\big(\mathbf{s}_u^{\text{short}}(t^-),\; \mathbf{s}_u^{\text{long}}(t^-)\big) \in [0, 2]$

Paired with the causal `1h / 24h` surge ratio (`count_1h / (count_24h / 24 + 1.0)`), a sleeper account that suddenly switches from slow benign hub edges to rapid fraud rings triggers a sharp spike in both $d_{\text{L2}}$ and surge ratio!

---

## 4. Reading Your Seen vs. Unseen (`Inductive`) Breakdown

When a brand-new node $u \notin \mathcal{V}_{\text{train}}$ appears for the very first time in validation, its own `TGNMemory` vector is **zero** ($\mathbf{s}_u(t^-) = \mathbf{0}$). Ask yourself when analyzing your Week 3 table:
* **Where does TGN's inductive signal come from?** From the *destination* node's memory $\mathbf{s}_v(t^-)$, the 1-hop `TransformerConv` neighborhood around $v$, the raw edge vector $\mathbf{m}_{uv}$, and (in `Config F`) the counterparty's causal rolling burstiness!
* Comparing `Seen PR-AUC` vs. `Unseen PR-AUC` across Configs `A–F` reveals whether your TGN is genuinely learning dynamic interaction patterns or merely memorizing recurring bad users.
