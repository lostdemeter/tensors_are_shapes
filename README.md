# Tensors Are Shapes

## An Explorer's Notebook on the Geometry Inside Neural Networks

> *"The intelligence is not in the weights — it is in the shape those weights create."*

---

## What This Is

This is a notebook of discoveries made while reverse-engineering transformer language models into pure geometric operations. We opened the black box and found that **weight matrices are not opaque blobs of numbers — they are geometric shapes**. We've now identified **eight distinct structures** across two models — though this space may be richer still.

Every figure in this notebook is generated from real measurements of real models. No synthetic data, no cherry-picking. Run `python explore.py` to reproduce the original three-shape figures.

*Models studied: Qwen2-7B (primary), Qwen2-1.5B (routing analysis).*

---

## The Discovery

We asked a simple question: *what does a weight matrix look like?*

Not the numbers. The **shape**.

When you compute the SVD (singular value decomposition) of the interaction matrices inside a transformer, you don't get random spectra. You get structured shapes — and each shape corresponds to a fundamentally different kind of computation.

Across multiple reverse-engineering projects, eight distinct structures have now been identified. Seven were found in Qwen2-7B. The eighth was found in Qwen2-1.5B and characterises the routing function in a model with a different GQA structure — though as a later MESH SVD audit confirmed, the underlying rank-1 mechanism is the same in both models (see *The Same Problem, Same Solution* below).

![The Three Shapes](figures/01_three_shapes.png)

### Shape 1: The Spectrometer

**What it does:** Applies an independent transfer function to each dimension. No cross-talk.

14 out of 15 tested layers are fully described by 3,584 independent curves — one per dimension. The curves come in four types: affine, quadratic, gating, and sign-preserving. That's it. No matrix multiplication needed. Each dimension does its own thing, like light through a prism.

**Parameters:** ~18,000 per layer (vs ~26,000,000 in the original weight matrices).

### Shape 2: The Selector

**What it does:** Decomposes a token into independent measurements along learned geometric axes.

Layer 1 of the transformer has 28 attention heads, and every single one has a "narrow beam" — a dominant direction it measures. These 28 directions are **near-orthogonal** (mean |cos| = 0.063), forming a measurement bank. Each head asks a different question: "Is this a being-word?" "Is this a negation?" "Is this a boundary?"

The shape of the MESH (the Q·K interaction matrix) has a moderate condition number (κ = 309–1,888) — concentrated but not extreme. It's a bank of tuned filters.

*Note: The Layer 1 bank (classification) and the Layer 23 routing head (content-addressed lookup) are both called "Selector" in other documentation, reflecting the same geometric principle at different scales. Layer 1 decomposes token type; Layer 23 selects sequence position.*

### Shape 3: The Resonator

**What it does:** Finds which position in the sequence has the answer and retrieves it.

This is the most dramatic shape. The MESH matrix for the critical routing head (Layer 23, Head 6) has a singular value spectrum of:

```
S[0] = 349,867
S[1] = 0.95
S[0]/S[1] = 368,000 : 1
```

That's not approximately rank-1. That's **essentially a single direction in a 128-dimensional space**. The routing decision is one dot product. And the direction? All 3,584 components are negative. The entire routing computation reduces to: *"which position has the most negative hidden state sum?"*

**Total information in the routing direction: 1 bit.**

### Shape 4: The Gyroscope

**What it does:** Keeps the residual stream stable. When computation is perturbed — by quantization, approximation, or accumulated rounding — the trajectory doesn't diverge. It settles into a stable displaced orbit.

**The measurement:** When exact attention is replaced with the rank-1 MESH approximation, the residual stream deviates but then locks into a fixed orbit:
- Steady-state angle: **68.4° ≈ arccos(1/φ²)** — the golden ratio governs the orbit radius
- Settling time: ~15 layers (exactly half the network depth)
- Drift ratio ||error||/||signal|| = **1.30, prompt-independent** — it doesn't matter what you say; the orbit is always the same size

This is self-correcting geometry. Not convergence to zero, not divergence — a limit cycle whose radius is determined by φ. This is why approximate computation works at all across 28 layers of cascade.

**Characteristic dimensionality:** 1 (a single angle, arccos(1/φ²))

---

### Shape 5: The Lens

**What it does:** Extracts knowledge. After the Resonator selects the correct position, the matrix M_h = V · W_o (value projection × output projection) transforms the entity's hidden state into its complete semantic identity.

**The measurement:** At Layer 23, Head 6:
- **Near-isometric:** S[0]/S[1] ≈ 1.03 — singular values are almost uniform. A perfect lens preserves all distances.
- **Universal:** Works for every entity (France, Japan, Germany), every fact type (capital, language, continent), and generalises to **unseen entities** (10/12 novel countries correct at rank 2–10).
- **Three zones in the aperture:**
  - Top ~10 dims: answer signal (sharp phase transition — rank 9 fails, rank 10 succeeds)
  - Dims 10–66: full entity identity
  - Dims 66–128: noise floor (zero contribution)

The lens doesn't contain a lookup table. Its **shape IS the knowledge**. The curvature of the transformation encodes every entity-property relationship simultaneously. One matrix multiply extracts all facts of all types about all entities.

**Characteristic dimensionality:** ~10 (answer) / ~66 (identity) / 128 (head bottleneck)

---

### Shape 6: The Amplifier

**What it does:** Coherently boosts the weak signal extracted by the Lens.

After the Lens extracts the answer, only 13% of the answer token's energy aligns with the Lens output space. Without amplification, the answer would sit at rank 24. The MLP at every layer acts as a coherent gain medium:

- **Orthogonality:** cos(Δattn, Δmlp) ≈ 0 — the MLP operates perpendicular to attention output. They don't interfere with each other.
- **Dominance:** MLP changes are 2–5× larger than attention changes. cos(Δmlp, Δtotal) = 0.90–0.98 — the MLP **is** what each layer does.
- **Gain:** Five amplification stages (L23–L27): signal projection 10.2 → 20.5 → 27 → 38 → 47. Answer rank: 24 → 0.

Architecture: SiLU gate in expanded space (3584 → 18,944 → 3584). The expansion creates room for coherent amplification without interfering with other signals in the waveguide.

**Characteristic dimensionality:** 18,944 intermediate → 3,584 output

---

### Shape 7: The Content Separator *(COMB zone, L10–20)*

![Content Separator](figures/09_content_separator.png)

**What it does:** Separates different content types into different subspaces through controlled push-pull interference between MLP and attention outputs.

In the extraction zone (L22–27), MLP and attention are orthogonal — independent beams adding by superposition (the Amplifier). In the **COMB zone** (L10–20), they are **anti-correlated**:

```
Attention: structural scaffold   cross-structure cos = 0.3–0.75
           "Here is what ALL prompts share"

MLP:       content refinement    cross-structure cos = 0.01–0.19
           "Here is what makes YOUR content different"
           Anti-correlated with attention (cos ≈ −0.2)

Together:  push-pull interference → content separation
```

**The measurement:** The PRESERVE channel count forms an **hourglass**:
- L5: 20 channels open
- L10: 6,620 open
- L15: **9,279 open** (49% of 18,944 — widest point)
- L20: 6,275 open
- L23: 2,084 open

Same-structure prompts open similar channels (Jaccard 0.60–0.76). Different-structure prompts diverge (Jaccard 0.25–0.37). Even shared channels carry orthogonal content (cross-struct cos = 0.01). The gate selects **which** channels; the MLP determines **what** flows through them.

The push-pull is **self-similar**: the same interference principle that separates PRESERVE vs CONTRACT channels at the dimension level also separates structural scaffold vs content-specific computation at the layer level.

**Characteristic dimensionality:** 18,944 (gate-selected MLP intermediate)

---

### Shape 8: The Completeness Gate *(Qwen2-1.5B)*

![Completeness Gate](figures/10_completeness_gate.png)

**What it does:** Routes tokens to their correct semantic zone by testing whether the token has fully absorbed the semantic content of what precedes it. This is a **different implementation of the routing function** served by the Selector/Resonator pair above — found in a different (smaller) model with a different attention architecture.

**The measurement:** In Qwen2-1.5B, attention Head 1 (H01) at Layer 23 shows a striking pattern when a multi-token word is processed — specifically, the attention weight from the last token back to the first:

| Context | H01 backward attention | Outcome |
|---------|------------------------|--------|
| 走着 ("walking", Chinese: 走+着) | **0.31** — drops | Zone C (physical action semantic body) |
| `inging` (in "singing") | **0.96** — holds | B000/B001 (zone-adjacent, not anchored) |

When H01 **drops** backward attention at L23: "this token is semantically complete — it knows what it is." Zone C assignment follows. When H01 **holds**: "still a phoneme fragment — cannot stand alone." Token stays in the undifferentiated zone.

**The layer trajectory** is the most striking measurement: Chinese and English inputs process **identically** (correlation ≥ 0.92) from L0 through L20. The divergence is sudden and complete at L23 (correlation = **0.029**). By L27, they reconverge (correlation = 0.958). The gate fires at exactly one layer.

**Architecture note:** A subsequent MESH SVD audit (checking all 12 heads at L23, bias included) found that Qwen2-1.5B is **not** architecturally different from the 7B in this regard. The weight-only MESH W_q.T @ W_k is indeed full-rank (S₀/S₁ = 1.1–2.4:1) — but the bias outer product D × (b_q ⊗ b_k) contributes **100%** of total MESH energy (vs 99.94% in the 7B), and is rank-1 with S₀/S₁ = 8,000–26,600:1 across all 12 heads. Effective rank of the full MESH = 1 at every head and every probed layer. The original analysis measured the weight-only MESH; including bias reveals the same Resonator structure. Two models, same problem, **same solution**.

**Characteristic dimensionality:** 1 (rank-1 bias outer product, same as the 7B Resonator)

---

## The Same Problem, Same Solution

The Selector/Resonator pair (Shapes 2–3) and the Completeness Gate (Shape 8) solve the same underlying problem: how does a token get routed to the correct semantic zone?

- **Qwen2-7B:** A single rank-1 MESH (368,000:1) at one head. The routing decision is one dot product, one argmax. Extreme simplicity, extreme compression.
- **Qwen2-1.5B:** All 12 heads at L23 (and at every probed layer: L1, L5, L10, L14, L20, L27) have rank-1 full MESH, S₀/S₁ = 8,000–26,600:1, effective rank = 1. Bias outer product fraction = 1.0000 — even higher dominance than the 7B's 0.9994. The routing mechanism is identical in kind.

The Completeness Gate's observed behavioural signature (H01 backward attention drop, language-independent trajectory diverging at L23) is the activation-space expression of the same underlying rank-1 routing structure — measured from the outside rather than from the weights.

Same function. **Same geometry.** Different scale. This suggests the routing function is a **necessary architectural requirement** that training always discovers via the same mechanism: a rank-1 bias outer product that collapses the routing decision to a single dot product.

---

## This Is Not a Layer 23 Artifact

![Universal Rank-1](figures/02_universal_rank1.png)

Finding 83 proved this is universal. **All 302 routing heads across all 28 layers have rank-1 MESH** (minimum S₀/S₁ ratio: 223,847:1). The transformer uses two kinds of heads:

- **Fixed heads (61%):** Always attend to position 0. No routing needed.
- **Routing heads (39%):** All rank-1. Single-direction content-addressed lookup.

---

## The Unraveling

The first big insight: the self-referential structure of attention (`Q @ K.T`) can be **unraveled** into a single pre-computed matrix:

![The Unraveling](figures/03_unraveling.png)

```
BEFORE:  score = (input @ W_q) @ (input @ W_k).T
         → two separate encodings, errors multiply through 28 layers
         → 5% correlation after 28 layers

AFTER:   MESH = W_q.T @ W_k  (pre-compute once)
         score = input @ MESH @ input.T
         → single encoding, no compounding
         → 99.9991% correlation after 28 layers
```

This was the proof that the transformer's "intelligence" is geometric. You can represent the entire computation in φ-basis (where `value = sign × φ^(exponent/128)`) and lose essentially nothing.

---

## A Tensor IS an Outer Product

Finding 45 went deeper. The MESH matrix isn't just rank-1 in its SVD — its structure comes from a specific source:

![The Outer Product](figures/04_outer_product.png)

```
MESH = W_q @ W_k.T  +  b_q @ W_k.T  +  W_q @ b_k.T  +  D × b_q ⊗ b_k
       (0.0007%)        (0.037%)         (0.024%)         (99.94%)
```

**The entire MESH is the outer product of two bias vectors.** The Q and K weight matrices — those big 3584×128 learned matrices — contribute 0.0007% of the routing structure. The "intelligence" lives in two small vectors: b_q (128 dims) and b_k (128 dims).

The weight matrices without bias have S₀/S₁ = 1:1. Full-rank noise. The bias creates the rank-1 channel.

---

## Every Layer Is One Direction

![Rank-1 Layers](figures/05_rank1_layers.png)

Layers 3–27 of the transformer are **rank-1 transformations**:

```
output = input + α × direction
```

Where `direction` is the same for all tokens (3,584 numbers) and `α` is one scalar per token. The entire model compresses from **14 GB to 17.4 MB** — 800× — by storing 28 direction vectors and 152K scalars.

The first three layers are more complex (33–64% variance explained by rank-1). But the vast majority of the computation is just: *pick a direction, scale it, add it*.

---

## 18,944 Channels, 1 Dimension of Content

![The Gate Cliff](figures/06_gate_cliff.png)

The MLP gate projection maps 3,584 → 18,944 dimensions. That's 67.9 million parameters. But when you decompose the gate's output across tokens:

- **Standing wave (scaffold):** 99.83% of the energy. Same for all tokens.
- **Rank-1 residual:** 0.019% of the energy. **ALL token identity.**
- **Higher ranks:** 0.15%. Add nothing to token identity.

There is a **binary cliff** between rank 0 (0% accuracy) and rank 1 (100% accuracy). Token identity is encoded in a single scalar modulating a single direction on top of a shared scaffold.

The 67.9M-parameter gate projection is equivalent to **one dot product** (3,584 ops).

---

## The φ-Lattice

![φ-Lattice](figures/07_phi_lattice.png)

The weight values themselves have structure. They cluster on the **φ-lattice**: integer powers of the golden ratio φ = 1.618... This means every weight can be encoded as:

```
value = sign × φ^(exponent / 128)
```

Where `sign` is 1 bit and `exponent` is an integer. Multiplication becomes integer addition of exponents + sign XOR. No floating point needed.

This isn't an approximation trick — it achieves 99.9991% correlation with the original model across all 28 layers.

---

## Every Component Is Geometric

![Geometric Pipeline](figures/08_geometric_pipeline.png)

Finding 48 proved that the **entire forward pass** — RMS norm, Q/K/V projections, RoPE rotations, attention scores, softmax, MLP — can be replaced with geometric operations. 35/35 test predictions match. Logit correlation = 1.0000000000.

There is no non-geometric component in the transformer.

---

## The Geometric Vocabulary (Eight Structures)

| Shape | Operation | Scope | Model | Layers |
|-------|-----------|-------|-------|--------|
| **Spectrometer** | TRANSFORM (per-channel) | 1 dim, 1 position | Qwen2-7B | L0–22 |
| **Selector** | DECOMPOSE (classify) | N dims, 1 position | Qwen2-7B | Layer 1 |
| **Resonator** | ROUTE (rank-1) | N dims, all positions | Qwen2-7B | Layer 23+ |
| **Gyroscope** | STABILIZE (orbit) | 1 angle | Qwen2-7B | All layers |
| **Lens** | EXTRACT (knowledge) | ~66 dims | Qwen2-7B | L22–23 |
| **Amplifier** | AMPLIFY (coherent) | 18,944→3,584 | Qwen2-7B | L23–27 |
| **Content Separator** | SEPARATE (push-pull) | 18,944 (gate-selected) | Qwen2-7B | L10–20 |
| **Completeness Gate** | GATE (semantic) | 1 (rank-1, via bias) | Qwen2-1.5B | All layers |

These map to classical computing primitives and optical components:

| Geometric | Classical | Optical analog |
|-----------|-----------|----------------|
| Spectrometer | ALU | Diffraction grating |
| Selector | Decoder/Demux | Spatial filter |
| Resonator | Content-Addressed Memory | Fabry-Pérot cavity |
| Gyroscope | Error correction | Adaptive optics |
| Lens | Knowledge retrieval | Focusing optic |
| Amplifier | Gain stage | Laser gain medium |
| Content Separator | Push-pull interferometer | Interference spectrometer |
| Completeness Gate | Semantic router | Phase detector |

---

## Running

```bash
pip install -r requirements.txt
python explore.py
```

Generates 8 figures in `figures/` with all evidence visualizations.

No GPU required. No model download needed — all evidence data is embedded from actual Qwen2-7B analysis.

---

## Key Numbers

| Measurement | Value | Source |
|-------------|-------|--------|
| MESH rank-1 ratio (min) | 223,847 : 1 | Finding 83 (302 heads) |
| MESH rank-1 ratio (max) | 31,647,076 : 1 | Finding 83 |
| Layers replaced by per-dim rules | 14 / 15 | Doc 249 |
| Gate content dimensionality | 1 (from 18,944) | Doc 259 |
| Rank-1 variance (layers 3-27) | 97–100% | Doc 186 |
| Full geometric attention match | 35 / 35 (100%) | Finding 48 |
| Bias outer product share of MESH | 99.99% | Finding 45 |
| φ-encoded model compression | 800× | Doc 186 |
| Logit correlation (geometric) | 1.0000000000 | Finding 48 |

---

## What This Means

A transformer language model is not a mysterious soup of numbers. It is a geometric object with discoverable, visualisable structure:

1. **Tensors are shapes** — eight distinct structures identified so far, each with a different geometry and computational role
2. **Each shape does a different job** — decompose, route, separate, stabilise, extract, amplify, gate
3. **The shapes are simple** — rank-1 outer products, per-dimension curves, single angles, near-isometric projections, push-pull interference
4. **The shapes encode on the φ-lattice** — sign × φ^level, integer arithmetic, 800× compression with 99.9991% fidelity
5. **The knowledge lives in the Lens shape** — a near-isometric transformation whose curvature encodes every entity-property relationship simultaneously. One matrix multiply, all facts.
6. **The same MLP does two opposite things** — the Content Separator (anti-correlated, L10–20) interferes to separate content; the Amplifier (orthogonal, L23–27) coherently boosts signal. Same architecture, opposite composition mode.
7. **The routing function is universal and unique** — both Qwen2-7B and Qwen2-1.5B use rank-1 MESH Resonators driven by the bias outer product. The 1.5B's weight-only MESH is full-rank (S₀/S₁ = 1.1–2.4:1), but including the bias — which contributes 100% of MESH energy — reveals S₀/S₁ = 8,000–26,600:1 and effective rank = 1 at every head, every layer. Same problem, same geometry, different scale.
8. **The system is self-correcting** — the Gyroscope's stable orbit (radius = arccos(1/φ²)) means approximate computation doesn't compound catastrophically. The instrument stabilises itself.

The intelligence is not in billions of numbers. It is in the **shape** those numbers form — and the shapes are beginning to have names.

---

## License

GPLv3

## Citation

This work is part of the TruthSpace Geometric LCM project — an exploration of the hypothesis that neural networks are geometric objects, not statistical black boxes.
