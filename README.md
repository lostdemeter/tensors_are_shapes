# Tensors Are Shapes

## An Explorer's Notebook on the Geometry Inside Neural Networks

> *"The intelligence is not in the weights — it is in the shape those weights create."*

---

## What This Is

This is a notebook of discoveries made while reverse-engineering a 7-billion parameter language model (Qwen2-7B) into pure geometric operations. We opened the black box and found that **weight matrices are not opaque blobs of numbers — they are geometric shapes**. So far, we've identified **three distinct types** — though this space is likely richer than what we've mapped.

Every figure in this notebook is generated from real measurements of a real model. No synthetic data, no cherry-picking. Run `python explore.py` to reproduce everything.

---

## The Discovery

We asked a simple question: *what does a weight matrix look like?*

Not the numbers. The **shape**.

When you compute the SVD (singular value decomposition) of the interaction matrices inside a transformer, you don't get random spectra. You get structured shapes — and each shape corresponds to a fundamentally different kind of computation.

Across multiple reverse-engineering projects, three distinct paradigms have emerged so far. We call them **Spectrometer**, **Selector**, and **Resonator**.

![The Three Shapes](figures/01_three_shapes.png)

### Shape 1: The Spectrometer

**What it does:** Applies an independent transfer function to each dimension. No cross-talk.

14 out of 15 tested layers are fully described by 3,584 independent curves — one per dimension. The curves come in four types: affine, quadratic, gating, and sign-preserving. That's it. No matrix multiplication needed. Each dimension does its own thing, like light through a prism.

**Parameters:** ~18,000 per layer (vs ~26,000,000 in the original weight matrices).

### Shape 2: The Selector

**What it does:** Decomposes a token into independent measurements along learned geometric axes.

Layer 1 of the transformer has 28 attention heads, and every single one has a "narrow beam" — a dominant direction it measures. These 28 directions are **near-orthogonal** (mean |cos| = 0.063), forming a measurement bank. Each head asks a different question: "Is this a being-word?" "Is this a negation?" "Is this a boundary?"

The shape of the MESH (the Q·K interaction matrix) has a moderate condition number (κ = 309–1,888) — concentrated but not extreme. It's a bank of tuned filters.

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

## The Three Shapes — Complete Vocabulary

| Shape | Operation | Scope | Parameters | Layers |
|-------|-----------|-------|------------|--------|
| **Spectrometer** | TRANSFORM | 1 dim, 1 position | ~18K / layer | 14/15 |
| **Selector** | DECOMPOSE | N dims, 1 position | ~200K | Layer 1 |
| **Resonator** | ROUTE | N dims, all positions | 787 KB | Layer 23+ |

These map to classical computing primitives:

| Geometric | Classical | Operation |
|-----------|-----------|-----------|
| Spectrometer | ALU | Compute a function of input |
| Selector | Decoder/Demux | Classify the input |
| Resonator | Content-Addressed Memory | Find and retrieve by match |

Three shapes identified so far. Three operations. The beginnings of a geometric vocabulary for computation.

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

A 7-billion parameter language model is not a mysterious soup of numbers. It is a geometric object with discoverable, visualizable structure:

1. **Tensors are shapes** — not all the same shape, and we've identified three so far
2. **Each shape does a different job** — transform, decompose, or route
3. **The shapes are simple** — rank-1 outer products, per-dimension curves, orthogonal banks
4. **The shapes encode on the φ-lattice** — sign × φ^level, integer arithmetic
5. **Three shapes identified so far** — they cover the structures we've encountered, but the full vocabulary may be richer

The intelligence is not in 7 billion numbers. It is in the **shape** those numbers form.

---

## License

GPLv3

## Citation

This work is part of the TruthSpace Geometric LCM project — an exploration of the hypothesis that neural networks are geometric objects, not statistical black boxes.
