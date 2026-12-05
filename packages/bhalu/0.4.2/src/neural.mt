// neural.mt — a character-level decoder-only transformer (a "GPT"), trained
// from scratch with hand-written backpropagation.
//
// Why hand-written
//   Spid3r has no autograd and `landlord` ships no attention layer, so the
//   forward *and* backward pass of multi-head causal self-attention are derived
//   here explicitly. Everything else is reused from `landlord.nn`: `Dense`,
//   `LayerNorm`, `ReLU`, `Adam`, gradient clipping and the cross-entropy that
//   also returns its own gradient. That split is deliberate — the primitives are
//   well tested, and the part that is easy to get wrong (softmax-through-mask)
//   is small enough to verify by finite differences, which `tests/test_neural.mt`
//   does on every parameter of a tiny model.
//
// Architecture (pre-norm, GPT-2 style)
//
//   ids -> token_emb + pos_emb
//       -> [ x = x + Attn(LN1(x));  x = x + MLP(LN2(x)) ] x n_layers
//       -> LN_f -> logits = x @ token_emb^T          (weights tied)
//
//   Attn(x) = concat_h( softmax(mask(Q_h K_h^T / sqrt(d_head))) V_h ) W_o
//   MLP(h)  = ReLU(h W_1) W_2
//
// Scale
//   The interpreter runs at roughly 1.1M multiply-adds/second, measured. That
//   caps this model at tens of thousands of parameters: a 16-dimensional model
//   with one block and a 24-token context takes about a quarter of a second per
//   optimisation step. It learns a small corpus well enough to generate
//   character sequences that resemble it. It is not, and cannot be, a fluent
//   language model. See documentation/limitations.md.
//
// Catalogue
//   1. CharTokenizer           character <-> id mapping learned from a corpus
//   2. CausalSelfAttention     multi-head causal attention + backward
//   3. GPTBlock                pre-norm transformer block
//   4. GPT                     the language model: fit, generate, score

import "landlord/lib" as ll;
import { NDArray } from "landlord/core";
import { Dense, LayerNorm, ReLU, Adam } from "landlord/nn";
import "utils" as u;
import { RandomState } from "utils";
import "core" as core;
import { BaseEstimator } from "core";

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// A (rows, cols) float array built from a flat list in row-major order.
fn gpt_arr(rows: int, cols: int, data: list) -> any {
    return new NDArray(list(rows, cols), data, "float");
}

/// Copy the first `n` rows of a 2-D array.
fn gpt_first_rows(a, n: int) -> any {
    let d = a.shape[1];
    let data = list();
    let i = 0;
    while i < n * d {
        data.push(a.data[i]);
        i += 1;
    }
    return gpt_arr(n, d, data);
}

/// 0 on and below the diagonal, a large negative number above it.
fn gpt_causal_mask(t: int) -> any {
    let data = list();
    let i = 0;
    while i < t {
        let j = 0;
        while j < t {
            if j > i {
                data.push(-1.0e9);
            } else {
                data.push(0.0);
            }
            j += 1;
        }
        i += 1;
    }
    return gpt_arr(t, t, data);
}

/// Interleave per-head outputs (t, d_head) into one (t, n_heads * d_head).
fn gpt_concat_heads(heads: list, t: int, d_head: int, n_heads: int) -> any {
    let data = list();
    let i = 0;
    while i < t {
        let h = 0;
        while h < n_heads {
            let j = 0;
            while j < d_head {
                data.push(heads[h].data[i * d_head + j]);
                j += 1;
            }
            h += 1;
        }
        i += 1;
    }
    return gpt_arr(t, n_heads * d_head, data);
}

/// Split a (t, n_heads * d_head) gradient back into per-head (t, d_head) pieces.
fn gpt_split_heads(grad, t: int, d_head: int, n_heads: int) -> list {
    let width = n_heads * d_head;
    let out = list();
    let h = 0;
    while h < n_heads {
        let data = list();
        let i = 0;
        while i < t {
            let j = 0;
            while j < d_head {
                data.push(grad.data[i * width + h * d_head + j]);
                j += 1;
            }
            i += 1;
        }
        out.push(gpt_arr(t, d_head, data));
        h += 1;
    }
    return out;
}

/// Append every element of `src` to `dst` and return `dst`.
fn gpt_absorb(dst: list, src: list) -> list {
    let i = 0;
    while i < len(src) {
        dst.push(src[i]);
        i += 1;
    }
    return dst;
}

/// Append a Dense layer's two parameters under `name`.
fn gpt_dense_params(out: list, name: string, d) -> list {
    out.push(map("name", name + ".W", "value", d.W));
    out.push(map("name", name + ".b", "value", d.b));
    return out;
}

/// Append a Dense layer's two gradients in the same order.
fn gpt_dense_grads(out: list, d) -> list {
    out.push(d.dW);
    out.push(d.db);
    return out;
}

/// Append a LayerNorm layer's two parameters under `name`.
fn gpt_ln_params(out: list, name: string, ln) -> list {
    out.push(map("name", name + ".gamma", "value", ln.gamma));
    out.push(map("name", name + ".beta", "value", ln.beta));
    return out;
}

/// Append a LayerNorm layer's two gradients in the same order.
fn gpt_ln_grads(out: list, ln) -> list {
    out.push(ln.dgamma);
    out.push(ln.dbeta);
    return out;
}

/// Scalar exponential. `ll.exp` is a ufunc and returns an NDArray even for a
/// single value, so scalar code goes through a one-element array.
fn gpt_exp_scalar(x: float) -> float {
    return ll.exp(gpt_arr(1, 1, list(x))).data[0];
}

/// Numerically stable softmax of a 1-D list of scores.
fn gpt_softmax1(scores: list, temperature: float) -> list {
    let n = len(scores);
    let t = temperature;
    if t <= 0.0 {
        t = 1.0;
    }
    let mx = scores[0] / t;
    let i = 1;
    while i < n {
        let v = scores[i] / t;
        if v > mx {
            mx = v;
        }
        i += 1;
    }
    let ex = list();
    let total = 0.0;
    i = 0;
    while i < n {
        let e = gpt_exp_scalar(scores[i] / t - mx);
        ex.push(e);
        total += e;
        i += 1;
    }
    let out = list();
    i = 0;
    while i < n {
        out.push(ex[i] / total);
        i += 1;
    }
    return out;
}

/// Sample one index from a probability list.
fn gpt_sample(probs: list, rng) -> int {
    let r = rng.next_float();
    let acc = 0.0;
    let i = 0;
    while i < len(probs) {
        acc += probs[i];
        if r <= acc {
            return i;
        }
        i += 1;
    }
    return len(probs) - 1;
}

/// Keep only the `k` largest entries of a probability list, renormalised.
fn gpt_top_k(probs: list, k: int) -> list {
    if k <= 0 or k >= len(probs) {
        return probs;
    }
    // Selection sort of the indices by descending probability, k passes only.
    let idx = list();
    let i = 0;
    while i < len(probs) {
        idx.push(i);
        i += 1;
    }
    let a = 0;
    while a < k {
        let best = a;
        let b = a + 1;
        while b < len(idx) {
            if probs[idx[b]] > probs[idx[best]] {
                best = b;
            }
            b += 1;
        }
        let tmp = idx[a];
        idx[a] = idx[best];
        idx[best] = tmp;
        a += 1;
    }
    let out = list();
    i = 0;
    while i < len(probs) {
        out.push(0.0);
        i += 1;
    }
    let total = 0.0;
    i = 0;
    while i < k {
        out[idx[i]] = probs[idx[i]];
        total += probs[idx[i]];
        i += 1;
    }
    if total > 0.0 {
        i = 0;
        while i < len(out) {
            out[i] = out[i] / total;
            i += 1;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// CharTokenizer
// ---------------------------------------------------------------------------

/// Character-level tokeniser. The vocabulary is exactly the set of characters
/// that occur in the training corpus, in first-seen order, so ids are stable for
/// a given corpus and the mapping is small enough to read.
///
///   let tok = CharTokenizer();
///   tok.fit("hello world");
///   tok.encode("hello");     // -> [0, 1, 2, 2, 3]
///   tok.decode([0, 1, 2]);   // -> "hel"
///
/// Ids are positional, not semantic: `itos[0]` is the corpus's first character,
/// so a character the corpus never contained encodes to id 0 (it aliases that
/// first character). Feed the model text from the same alphabet as the corpus.
public class CharTokenizer {
    /// id -> character
    public let itos: list;
    /// character -> id
    public let stoi: map;
    /// Reserved for an explicit unknown token; `encode` currently falls back to
    /// id 0 instead, because adding an `unk` id would shift every corpus id.
    public let unk: string;

    fn new(unk: string = "?") {
        self.itos = list();
        self.stoi = map();
        self.unk = unk;
    }

    /// Build the vocabulary from `text`, keeping first-seen order.
    public fn fit(self, text: string) -> any {
        self.itos = list();
        self.stoi = map();
        let i = 0;
        while i < len(text) {
            let ch = text[i];
            if not self.stoi.has(ch) {
                self.stoi[ch] = len(self.itos);
                self.itos.push(ch);
            }
            i += 1;
        }
        return self;
    }

    /// Vocabulary size.
    public fn size(self) -> int {
        return len(self.itos);
    }

    /// String -> list of ids. Unknown characters become id 0 when the vocabulary
    /// is non-empty, so a prompt may contain characters the corpus did not.
    public fn encode(self, text: string) -> list {
        let out = list();
        let i = 0;
        while i < len(text) {
            let ch = text[i];
            if self.stoi.has(ch) {
                out.push(self.stoi[ch]);
            } else {
                out.push(0);
            }
            i += 1;
        }
        return out;
    }

    /// List of ids -> string.
    public fn decode(self, ids: list) -> string {
        let out = "";
        let i = 0;
        while i < len(ids) {
            let id = ids[i];
            if id >= 0 and id < len(self.itos) {
                out = out + self.itos[id];
            }
            i += 1;
        }
        return out;
    }
}

// ---------------------------------------------------------------------------
// CausalSelfAttention
// ---------------------------------------------------------------------------

/// Multi-head causal self-attention with an explicit backward pass.
///
/// Each head has its own Q, K, V projections; head outputs are concatenated and
/// mixed by `W_o`. Causal masking is additive: a large negative constant above
/// the diagonal, so `softmax` gives it exactly zero weight and the gradient
/// through masked positions is zero as well (`dS = P * (...)` and `P` is zero
/// there), which is why no extra mask is needed in the backward pass.
public class CausalSelfAttention {
    /// Input and output width.
    public let d_model: int;
    /// Number of attention heads.
    public let n_heads: int;
    /// Per-head width (`d_model / n_heads`).
    public let d_head: int;
    /// Per-head query projections.
    public let wq: list;
    /// Per-head key projections.
    public let wk: list;
    /// Per-head value projections.
    public let wv: list;
    /// Output projection.
    public let wo: any;
    /// Cached queries from the last forward.
    public let q_cache: list;
    /// Cached keys from the last forward.
    public let k_cache: list;
    /// Cached values from the last forward.
    public let v_cache: list;
    /// Cached attention probabilities from the last forward.
    public let p_cache: list;

    fn new(d_model: int, n_heads: int, seed: int = 0) {
        if d_model < 1 or n_heads < 1 or d_model % n_heads != 0 {
            throw "CausalSelfAttention: d_model must be a positive multiple of n_heads";
        }
        self.d_model = d_model;
        self.n_heads = n_heads;
        self.d_head = d_model / n_heads;
        self.wq = list();
        self.wk = list();
        self.wv = list();
        let h = 0;
        while h < n_heads {
            self.wq.push(Dense(d_model, self.d_head, seed + 3 * h));
            self.wk.push(Dense(d_model, self.d_head, seed + 3 * h + 1));
            self.wv.push(Dense(d_model, self.d_head, seed + 3 * h + 2));
            h += 1;
        }
        self.wo = Dense(d_model, d_model, seed + 97);
        self.q_cache = list();
        self.k_cache = list();
        self.v_cache = list();
        self.p_cache = list();
    }

    /// (t, d_model) -> (t, d_model), attending only to positions <= the current one.
    public fn forward(self, x) {
        let t = x.shape[0];
        let scale = 1.0 / u.pow_scalar(float(self.d_head), 0.5);
        let mask = gpt_causal_mask(t);
        let heads = list();
        self.q_cache = list();
        self.k_cache = list();
        self.v_cache = list();
        self.p_cache = list();
        let h = 0;
        while h < self.n_heads {
            let q = self.wq[h].forward(x);
            let k = self.wk[h].forward(x);
            let v = self.wv[h].forward(x);
            let kt = ll.transpose_axes(k, list(1, 0));
            let s = ll.multiply(ll.matmul(q, kt), scale);
            s = ll.add(s, mask);
            let p = ll.softmax_rows(s);
            let a = ll.matmul(p, v);
            heads.push(a);
            self.q_cache.push(q);
            self.k_cache.push(k);
            self.v_cache.push(v);
            self.p_cache.push(p);
            h += 1;
        }
        let cat = gpt_concat_heads(heads, t, self.d_head, self.n_heads);
        return self.wo.forward(cat);
    }

    /// Gradient of the loss with respect to this layer's input.
    ///
    /// With `dA` the gradient of the concatenated head outputs:
    ///   dP   = dA V^T
    ///   dV   = P^T dA
    ///   dS   = P * (dP - rowsum(dP * P))        (softmax Jacobian, row-wise)
    ///   dQ   = dS K / sqrt(d_head)
    ///   dK   = dS^T Q / sqrt(d_head)
    public fn backward(self, grad) {
        let t = grad.shape[0];
        let scale = 1.0 / u.pow_scalar(float(self.d_head), 0.5);
        let dcat = self.wo.backward(grad);
        let dheads = gpt_split_heads(dcat, t, self.d_head, self.n_heads);
        let dx = null;
        let h = 0;
        while h < self.n_heads {
            let da = dheads[h];
            let q = self.q_cache[h];
            let k = self.k_cache[h];
            let v = self.v_cache[h];
            let p = self.p_cache[h];
            let dp = ll.matmul(da, ll.transpose_axes(v, list(1, 0)));
            let dv = ll.matmul(ll.transpose_axes(p, list(1, 0)), da);
            let rs = ll.sum(ll.multiply(dp, p), 1, true);
            let ds = ll.multiply(p, ll.subtract(dp, rs));
            let dq = ll.multiply(ll.matmul(ds, k), scale);
            let dk = ll.multiply(ll.matmul(ll.transpose_axes(ds, list(1, 0)), q), scale);
            let gx = ll.add(self.wq[h].backward(dq), self.wk[h].backward(dk));
            gx = ll.add(gx, self.wv[h].backward(dv));
            if dx == null {
                dx = gx;
            } else {
                dx = ll.add(dx, gx);
            }
            h += 1;
        }
        return dx;
    }

    /// Parameters in a fixed order (queries, keys, values per head, then output).
    public fn params(self, prefix: string = "") -> list {
        let out = list();
        let h = 0;
        while h < self.n_heads {
            out = gpt_dense_params(out, prefix + ".wq" + string(h), self.wq[h]);
            out = gpt_dense_params(out, prefix + ".wk" + string(h), self.wk[h]);
            out = gpt_dense_params(out, prefix + ".wv" + string(h), self.wv[h]);
            h += 1;
        }
        return gpt_dense_params(out, prefix + ".wo", self.wo);
    }

    /// Gradients in exactly the order produced by `params`.
    public fn grads(self) -> list {
        let out = list();
        let h = 0;
        while h < self.n_heads {
            out = gpt_dense_grads(out, self.wq[h]);
            out = gpt_dense_grads(out, self.wk[h]);
            out = gpt_dense_grads(out, self.wv[h]);
            h += 1;
        }
        return gpt_dense_grads(out, self.wo);
    }
}

// ---------------------------------------------------------------------------
// GPTBlock
// ---------------------------------------------------------------------------

/// One pre-norm transformer block: attention and a two-layer MLP, each behind
/// its own LayerNorm and wrapped in a residual connection.
///
///   x = x + Attn(LN1(x))
///   x = x + MLP(LN2(x))
public class GPTBlock {
    /// LayerNorm before attention.
    public let ln1: any;
    /// Causal self-attention.
    public let attn: any;
    /// LayerNorm before the MLP.
    public let ln2: any;
    /// First MLP projection (d_model -> 4 * d_model).
    public let fc1: any;
    /// Activation.
    public let relu: any;
    /// Second MLP projection (4 * d_model -> d_model).
    public let fc2: any;

    fn new(d_model: int, n_heads: int, seed: int = 0) {
        self.ln1 = LayerNorm(d_model);
        self.attn = CausalSelfAttention(d_model, n_heads, seed);
        self.ln2 = LayerNorm(d_model);
        self.fc1 = Dense(d_model, 4 * d_model, seed + 11);
        self.relu = ReLU();
        self.fc2 = Dense(4 * d_model, d_model, seed + 13);
    }

    /// (t, d_model) -> (t, d_model).
    public fn forward(self, x) {
        let h1 = self.ln1.forward(x);
        let a = self.attn.forward(h1);
        let x1 = ll.add(x, a);
        let h2 = self.ln2.forward(x1);
        let m = self.fc1.forward(h2);
        let r = self.relu.forward(m);
        let y = self.fc2.forward(r);
        return ll.add(x1, y);
    }

    /// Gradient of the loss with respect to this block's input.
    public fn backward(self, grad) {
        // out = x1 + fc2(relu(fc1(ln2(x1)))) and x1 = x + attn(ln1(x))
        let dr = self.fc2.backward(grad);
        let dm = self.relu.backward(dr);
        let dh2 = self.fc1.backward(dm);
        let dx1 = ll.add(grad, self.ln2.backward(dh2));
        let dh1 = self.attn.backward(dx1);
        return ll.add(dx1, self.ln1.backward(dh1));
    }

    /// Parameters in a fixed order.
    public fn params(self, prefix: string = "") -> list {
        let out = list();
        out = gpt_ln_params(out, prefix + ".ln1", self.ln1);
        out = gpt_absorb(out, self.attn.params(prefix + ".attn"));
        out = gpt_ln_params(out, prefix + ".ln2", self.ln2);
        out = gpt_dense_params(out, prefix + ".fc1", self.fc1);
        out = gpt_dense_params(out, prefix + ".fc2", self.fc2);
        return out;
    }

    /// Gradients in exactly the order produced by `params`.
    public fn grads(self) -> list {
        let out = list();
        out = gpt_ln_grads(out, self.ln1);
        out = gpt_absorb(out, self.attn.grads());
        out = gpt_ln_grads(out, self.ln2);
        out = gpt_dense_grads(out, self.fc1);
        out = gpt_dense_grads(out, self.fc2);
        return out;
    }
}

// ---------------------------------------------------------------------------
// GPT
// ---------------------------------------------------------------------------

/// A character-level decoder-only transformer.
///
/// `fit(text)` learns the vocabulary from `text` and trains the model on sliding
/// windows of it. `generate(prompt, n)` samples a continuation; `score(text)`
/// returns the mean per-character log-likelihood (higher is better, `0.0` would
/// be a model that assigns probability 1 to every character).
///
/// The defaults are deliberately small — they are what the interpreter can train
/// in about a minute. Raise `d_model`, `n_layers` and `max_len` and expect the
/// cost to grow quadratically in `max_len` and linearly in `d_model` per layer.
///
///   let gpt = GPT(16, 2, 1, 24, 0.02, 240);
///   gpt.fit(corpus);
///   println(gpt.generate("the ", 60));
public class GPT extends BaseEstimator {
    /// Model width.
    public let d_model: int;
    /// Number of attention heads.
    public let n_heads: int;
    /// Number of transformer blocks.
    public let n_layers: int;
    /// Context length in characters.
    public let max_len: int;
    /// Adam learning rate.
    public let lr: float;
    /// Optimisation steps performed by `fit`.
    public let steps: int;
    /// Seed for initialisation and window sampling.
    public let seed: int;
    /// Gradient-norm clip applied before each step (0 disables it).
    public let clip: float;

    /// Token embedding matrix, (vocab_size, d_model).
    public let token_emb: any;
    /// Positional embedding matrix, (max_len, d_model).
    public let pos_emb: any;
    /// The transformer blocks.
    public let blocks: list;
    /// Final LayerNorm.
    public let ln_f: any;
    /// The tokeniser learned by `fit`.
    public let tokenizer: any;
    /// Loss after each optimisation step.
    public let loss_history: list;
    /// Vocabulary size discovered by `fit`.
    public let vocab_size_: int;
    /// Gradient of the token embedding from the last backward pass.
    public let _d_token: any;
    /// Gradient of the positional embedding from the last backward pass.
    public let _d_pos: any;

    fn new(d_model: int = 32, n_heads: int = 4, n_layers: int = 2, max_len: int = 32,
           lr: float = 0.01, steps: int = 300, seed: int = 0, clip: float = 1.0) {
        if d_model < 1 or n_heads < 1 or d_model % n_heads != 0 {
            throw "GPT: d_model must be a positive multiple of n_heads";
        }
        if n_layers < 1 or max_len < 2 {
            throw "GPT: n_layers must be >= 1 and max_len >= 2";
        }
        self._init("GPT");
        self._family = "language_model";
        self.d_model = d_model;
        self.n_heads = n_heads;
        self.n_layers = n_layers;
        self.max_len = max_len;
        self.lr = lr;
        self.steps = steps;
        self.seed = seed;
        self.clip = clip;
        self._params = map("d_model", d_model, "n_heads", n_heads, "n_layers", n_layers,
                           "max_len", max_len, "lr", lr, "steps", steps, "seed", seed,
                           "clip", clip);
        self.token_emb = null;
        self.pos_emb = null;
        self.blocks = list();
        self.ln_f = null;
        self.tokenizer = null;
        self.loss_history = list();
        self.vocab_size_ = 0;
        self._d_token = null;
        self._d_pos = null;
    }

    /// Fresh estimator with the same hyper-parameters (unfitted).
    public fn clone(self) {
        return self._inherit_params(GPT(self.d_model, self.n_heads, self.n_layers,
                                        self.max_len, self.lr, self.steps, self.seed,
                                        self.clip));
    }

    /// True when the weights exist.
    public fn is_fitted(self) -> bool {
        return self._fitted;
    }

    // --- parameter plumbing -------------------------------------------------

    /// Every parameter, in a fixed order, with its name.
    public fn params(self) -> list {
        let out = list();
        out.push(map("name", "token_emb", "value", self.token_emb));
        out.push(map("name", "pos_emb", "value", self.pos_emb));
        let i = 0;
        while i < len(self.blocks) {
            out = gpt_absorb(out, self.blocks[i].params("block" + string(i)));
            i += 1;
        }
        return gpt_ln_params(out, "ln_f", self.ln_f);
    }

    /// Every gradient, in exactly the order produced by `params`. Only valid
    /// after `compute_grads` / `fit_step`.
    public fn grads(self) -> list {
        let out = list();
        out.push(self._d_token);
        out.push(self._d_pos);
        let i = 0;
        while i < len(self.blocks) {
            out = gpt_absorb(out, self.blocks[i].grads());
            i += 1;
        }
        return gpt_ln_grads(out, self.ln_f);
    }

    /// Number of trainable scalars.
    public fn n_parameters(self) -> int {
        if not self._fitted and self.token_emb == null {
            return 0;
        }
        let ps = self.params();
        let total = 0;
        let i = 0;
        while i < len(ps) {
            total += len(ps[i]["value"].data);
            i += 1;
        }
        return total;
    }

    // --- forward ------------------------------------------------------------

    /// Embedding lookup plus positional embedding: ids -> (t, d_model).
    fn embed(self, ids: list) -> any {
        let t = len(ids);
        let d = self.d_model;
        let data = list();
        let i = 0;
        while i < t {
            let id = ids[i];
            let j = 0;
            while j < d {
                data.push(self.token_emb.data[id * d + j] + self.pos_emb.data[i * d + j]);
                j += 1;
            }
            i += 1;
        }
        return gpt_arr(t, d, data);
    }

    /// Full forward pass. Returns the logits and caches what `backward` needs.
    fn forward_all(self, ids: list) -> map {
        let x = self.embed(ids);
        let i = 0;
        while i < len(self.blocks) {
            x = self.blocks[i].forward(x);
            i += 1;
        }
        let xf = self.ln_f.forward(x);
        let wt = ll.transpose_axes(self.token_emb, list(1, 0));
        return map("logits", ll.matmul(xf, wt), "xf", xf, "x", x);
    }

    /// Logits for a sequence of ids: (t, vocab_size).
    public fn logits(self, ids: list) -> any {
        if not self._fitted {
            throw "GPT.logits: call fit first";
        }
        if len(ids) < 1 {
            throw "GPT.logits: empty sequence";
        }
        return self.forward_all(ids)["logits"];
    }

    /// Mean cross-entropy of `targets` given `inputs`, without touching gradients.
    public fn batch_loss(self, inputs: list, targets: list) -> float {
        let out = self.forward_all(inputs);
        let logits = out["logits"];
        let t = new NDArray(list(len(targets)), targets, "int");
        return ll.loss_cross_entropy(t, logits)["loss"];
    }

    /// Forward and backward for one window. Returns the loss and leaves the
    /// gradients in the layers, ready for `params()` + an optimiser.
    public fn compute_grads(self, inputs: list, targets: list) -> float {
        let out = self.forward_all(inputs);
        let logits = out["logits"];
        let xf = out["xf"];
        let t = new NDArray(list(len(targets)), targets, "int");
        let res = ll.loss_cross_entropy(t, logits);
        let dlogits = res["grad"];

        // logits = xf @ token_emb^T  (tied weights)
        let dxf = ll.matmul(dlogits, self.token_emb);
        let d_tok = ll.matmul(ll.transpose_axes(dlogits, list(1, 0)), xf);

        let dx = self.ln_f.backward(dxf);
        let i = len(self.blocks) - 1;
        while i >= 0 {
            dx = self.blocks[i].backward(dx);
            i -= 1;
        }

        // dx is (t, d_model): scatter rows into the token table, copy into pos.
        let d = self.d_model;
        let tt = len(inputs);
        let j = 0;
        while j < tt {
            let id = inputs[j];
            let c = 0;
            while c < d {
                d_tok.data[id * d + c] = d_tok.data[id * d + c] + dx.data[j * d + c];
                c += 1;
            }
            j += 1;
        }
        let dpos = ll.zeros(list(self.max_len, d));
        j = 0;
        while j < tt {
            let c = 0;
            while c < d {
                dpos.data[j * d + c] = dx.data[j * d + c];
                c += 1;
            }
            j += 1;
        }
        self._d_token = d_tok;
        self._d_pos = dpos;
        return res["loss"];
    }

    /// One optimisation step on a window. Returns the loss before the update.
    public fn fit_step(self, inputs: list, targets: list, opt) -> float {
        let loss = self.compute_grads(inputs, targets);
        let ps = self.params();
        let gs = self.grads();
        let packed = list();
        let i = 0;
        while i < len(ps) {
            packed.push(map("name", ps[i]["name"], "value", ps[i]["value"], "grad", gs[i]));
            i += 1;
        }
        if self.clip > 0.0 {
            ll.clip_grad_norm(packed, self.clip);
        }
        opt.step(packed);
        return loss;
    }

    // --- public API ---------------------------------------------------------

    /// Learn the vocabulary from `text` and initialise the weights, without
    /// training. `fit` calls this; it is public so that a test can build a model
    /// and inspect gradients before any update has been applied.
    public fn init_weights(self, text: string) -> any {
        if len(text) < self.max_len + 2 {
            throw "GPT.init_weights: corpus must be longer than max_len + 1 characters (" +
                  string(len(text)) + " given, need at least " + string(self.max_len + 2) + ")";
        }
        let tok = CharTokenizer();
        tok.fit(text);
        self.tokenizer = tok;
        self.vocab_size_ = tok.size();
        self.token_emb = ll.init_normal(list(self.vocab_size_, self.d_model), 0.0, 0.02, self.seed);
        self.pos_emb = ll.init_normal(list(self.max_len, self.d_model), 0.0, 0.02, self.seed + 1);
        self.blocks = list();
        let b = 0;
        while b < self.n_layers {
            self.blocks.push(GPTBlock(self.d_model, self.n_heads, self.seed + 7 * b + 3));
            b += 1;
        }
        self.ln_f = LayerNorm(self.d_model);
        self.loss_history = list();
        self.n_features_in_ = self.vocab_size_;
        self._fitted = true;
        return self;
    }

    /// Train on `text`. Learns the vocabulary, initialises the weights and runs
    /// `steps` Adam updates on randomly sampled windows of `max_len + 1`
    /// characters.
    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let text = X;
        self.init_weights(text);
        let ids = self.tokenizer.encode(text);

        let rng = RandomState(self.seed);
        let opt = Adam(self.params(), self.lr, 0.9, 0.999, 1.0e-8, 0.0, false, false);
        let span = len(ids) - self.max_len - 1;
        let s = 0;
        while s < self.steps {
            let start = rng.randint(span);
            let inputs = list();
            let targets = list();
            let i = 0;
            while i < self.max_len {
                inputs.push(ids[start + i]);
                targets.push(ids[start + i + 1]);
                i += 1;
            }
            let loss = self.fit_step(inputs, targets, opt);
            self.loss_history.push(loss);
            s += 1;
        }

        self.n_iter_ = self.steps;
        self.converged_ = true;
        self._fitted = true;
        if len(self.loss_history) > 0 {
            self.set_metadata("initial_loss", self.loss_history[0]);
            self.set_metadata("final_loss", self.loss_history[len(self.loss_history) - 1]);
        }
        self.set_metadata("n_parameters", self.n_parameters());
        return self;
    }

    /// Mean per-character log-likelihood of `text` under the model. Higher is
    /// better; `0.0` is a model that is certain and always right, `-ln(V)` is a
    /// model that guesses uniformly.
    public fn score(self, X, y = null) {
        let _ = y;
        let text = X;
        if not self._fitted {
            throw "GPT.score: call fit first";
        }
        let ids = self.tokenizer.encode(text);
        if len(ids) < 2 {
            throw "GPT.score: need at least two characters";
        }
        let total = 0.0;
        let count = 0;
        let start = 0;
        while start < len(ids) - 1 {
            let stop = start + self.max_len + 1;
            if stop > len(ids) {
                stop = len(ids);
            }
            let inputs = list();
            let targets = list();
            let i = start;
            while i < stop - 1 {
                inputs.push(ids[i]);
                targets.push(ids[i + 1]);
                i += 1;
            }
            if len(inputs) > 0 {
                let loss = self.batch_loss(inputs, targets);
                total += loss * float(len(inputs));
                count += len(inputs);
            }
            start = stop - 1;
        }
        return -total / float(count);
    }

    /// Perplexity on `text`: `exp(-score)`. Lower is better.
    public fn perplexity(self, text: string) -> float {
        return gpt_exp_scalar(-self.score(text));
    }

    /// Sample a continuation of `prompt`.
    ///
    ///   temperature  < 1 sharpens the distribution, > 1 flattens it
    ///   top_k        keep only the k most likely characters (0 = all)
    public fn generate(self, prompt: string, n_tokens: int = 40, temperature: float = 0.8,
                       top_k: int = 0, seed: int = 0) -> string {
        if not self._fitted {
            throw "GPT.generate: call fit first";
        }
        let ids = self.tokenizer.encode(prompt);
        if len(ids) < 1 {
            throw "GPT.generate: prompt must contain at least one character";
        }
        let rng = RandomState(seed + 12345);
        let step = 0;
        while step < n_tokens {
            let start = 0;
            if len(ids) > self.max_len {
                start = len(ids) - self.max_len;
            }
            let ctx = list();
            let i = start;
            while i < len(ids) {
                ctx.push(ids[i]);
                i += 1;
            }
            let logits = self.logits(ctx);
            let vocab = logits.shape[1];
            let last = (len(ctx) - 1) * vocab;
            let row = list();
            let c = 0;
            while c < vocab {
                row.push(logits.data[last + c]);
                c += 1;
            }
            let probs = gpt_softmax1(row, temperature);
            probs = gpt_top_k(probs, top_k);
            ids.push(gpt_sample(probs, rng));
            step += 1;
        }
        return self.tokenizer.decode(ids);
    }

    /// Alias of `generate`, so the estimator protocol's `predict` works too.
    public fn predict(self, X, n_tokens: int = 40, temperature: float = 0.8, top_k: int = 0) {
        return self.generate(X, n_tokens, temperature, top_k, 0);
    }

    /// Transformer weights are not serialisable in this version — the native
    /// model format has no tensor tag and no layer tag, so a GPT would be
    /// written as an empty shell. Failing loudly beats a file that loads into a
    /// model that predicts noise.
    public fn get_state(self) -> map {
        throw "GPT.get_state: transformer weights are not serialisable in this version. " +
              "Persist the corpus and hyper-parameters instead, and re-fit.";
    }

    /// See `get_state`.
    public fn set_state(self, m: map) {
        let _ = m;
        throw "GPT.set_state: transformer weights are not serialisable in this version.";
    }
}
