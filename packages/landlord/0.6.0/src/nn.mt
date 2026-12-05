// nn.mt — neural-network building blocks on top of landlord's numerics.
//
// This module fills the gap between "a numerical array library" and "an ML
// framework": parameter initialisers, differentiable layers with an explicit
// backward pass, losses that return their gradient, optimisers with state,
// learning-rate schedules, a batched data loader, extra classification
// metrics and JSON model checkpoints.
//
// Design notes:
//   * No autograd. Every layer exposes forward(x) and backward(grad); the
//     training loop calls them in reverse order. This is the pre-autograd
//     framework model (Caffe / tiny-dnn) and it is the only design the
//     Spid3r runtime supports today, because operators do not dispatch to
//     classes (LB-32).
//   * Tensors are 2-D (rows = batch, columns = features) except Embedding
//     input, which is a 1-D int array of token ids.
//   * Parameters live in NDArray values. Optimisers mutate value.data in
//     place, exactly once per step.
//   * Everything is deterministic for a fixed seed; randomness restores the
//     caller's PRNG state.
//
// Example:
//   let net = new Sequential(list(
//       new Dense(4, 16, 1), new ReLU(),
//       new Dense(16, 3, 2)
//   ));
//   let out = net.forward(X);                 // (n, 3) logits
//   let l   = loss_cross_entropy(y, out);     // map("loss","grad")
//   let d   = net.backward(l["grad"]);
//   let opt = new Adam(net.params(), 0.01);
//   opt.step(net.params());

import "core" as core;
import { NDArray } from "core";
import "ops" as op;
import "manip" as mn;
import "linalg" as la;
import "stats" as st;
import "indexing" as ix;
import "rand" as rnd;
import "mathf" as mf;
import "dataframe" as dfm;

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------

/// Product of a shape vector.
fn nn_prod(shape: list) -> int {
    let n = 1;
    let i = 0;
    while i < len(shape) {
        n *= shape[i];
        i += 1;
    }
    return n;
}

/// Flat float copy of an array's data.
fn nn_flat(a) -> list {
    let out = list();
    let i = 0;
    while i < len(a.data) {
        out.push(core.to_float_safe(a.data[i]));
        i += 1;
    }
    return out;
}

/// Zero-filled float array of a given shape.
public fn nn_zeros(shape: list) {
    let n = nn_prod(shape);
    let d = list();
    let i = 0;
    while i < n {
        d.push(0.0);
        i += 1;
    }
    return new NDArray(core.copy_list(shape), d, "float");
}

/// One-filled float array of a given shape.
public fn nn_ones(shape: list) {
    let n = nn_prod(shape);
    let d = list();
    let i = 0;
    while i < n {
        d.push(1.0);
        i += 1;
    }
    return new NDArray(core.copy_list(shape), d, "float");
}

/// Copy src's values into dst's existing buffer (keeps dst's identity, so a
/// params() list captured before training stays valid after backward()).
fn nn_copy_into(dst, src) {
    if len(dst.data) != len(src.data) {
        throw "nn_copy_into: size mismatch " + string(len(dst.data)) + " vs " + string(len(src.data));
    }
    let i = 0;
    while i < len(dst.data) {
        dst.data[i] = core.to_float_safe(src.data[i]);
        i += 1;
    }
}

fn nn_check_2d(who: string, a) {
    core.check_array_pub(who, a);
    if len(a.shape) != 2 {
        throw who + ": expected a 2-D array, got " + core.shape_str(a.shape);
    }
}

fn nn_check_same(who: string, a, b) {
    core.check_array_pub(who, a);
    core.check_array_pub(who, b);
    if a.size() != b.size() {
        throw who + ": size mismatch " + string(a.size()) + " vs " + string(b.size()) + " (shapes " + core.shape_str(a.shape) + " vs " + core.shape_str(b.shape) + ")";
    }
}

/// Numerically stable softmax over each row of a 2-D array.
public fn softmax_rows(a) {
    nn_check_2d("softmax_rows", a);
    let n = a.shape[0];
    let k = a.shape[1];
    let out = list();
    let i = 0;
    while i < n {
        let base = i * k;
        let mx = core.to_float_safe(a.data[base]);
        let j = 1;
        while j < k {
            let v = core.to_float_safe(a.data[base + j]);
            if v > mx {
                mx = v;
            }
            j += 1;
        }
        let tot = 0.0;
        let e = list();
        j = 0;
        while j < k {
            let ex = mf.m_exp(core.to_float_safe(a.data[base + j]) - mx);
            e.push(ex);
            tot += ex;
            j += 1;
        }
        j = 0;
        while j < k {
            out.push(e[j] / tot);
            j += 1;
        }
        i += 1;
    }
    return new NDArray(list(n, k), out, "float");
}

/// Row-wise log-softmax (stable).
public fn log_softmax_rows(a) {
    nn_check_2d("log_softmax_rows", a);
    let n = a.shape[0];
    let k = a.shape[1];
    let out = list();
    let i = 0;
    while i < n {
        let base = i * k;
        let mx = core.to_float_safe(a.data[base]);
        let j = 1;
        while j < k {
            let v = core.to_float_safe(a.data[base + j]);
            if v > mx {
                mx = v;
            }
            j += 1;
        }
        let tot = 0.0;
        j = 0;
        while j < k {
            tot += mf.m_exp(core.to_float_safe(a.data[base + j]) - mx);
            j += 1;
        }
        let lse = mx + mf.m_ln(tot);
        j = 0;
        while j < k {
            out.push(core.to_float_safe(a.data[base + j]) - lse);
            j += 1;
        }
        i += 1;
    }
    return new NDArray(list(n, k), out, "float");
}

// ---------------------------------------------------------------------------
// initialisers
// ---------------------------------------------------------------------------

/// All zeros.
public fn init_zeros(shape: list) {
    return nn_zeros(shape);
}

/// All ones.
public fn init_ones(shape: list) {
    return nn_ones(shape);
}

/// Normal(mean, std) drawn from a seeded stream.
public fn init_normal(shape: list, mean: float = 0.0, std: float = 1.0, seed: int = 0) {
    let saved = rnd.get_state();
    rnd.set_seed(seed);
    let z = rnd.normal_array(shape);
    rnd.set_state(saved);
    let d = list();
    let i = 0;
    while i < len(z.data) {
        d.push(mean + std * z.data[i]);
        i += 1;
    }
    return new NDArray(core.copy_list(shape), d, "float");
}

/// Uniform(lo, hi) drawn from a seeded stream.
public fn init_uniform(shape: list, lo: float = -1.0, hi: float = 1.0, seed: int = 0) {
    let saved = rnd.get_state();
    rnd.set_seed(seed);
    let z = rnd.uniform_array(shape, lo, hi);
    rnd.set_state(saved);
    return z;
}

/// Glorot/Xavier uniform: limit = sqrt(6 / (fan_in + fan_out)).
public fn init_xavier_uniform(shape: list, seed: int = 0) {
    let fi = shape[0];
    let fo = shape[1];
    let limit = mf.m_sqrt(6.0 / float(fi + fo));
    return init_uniform(shape, -limit, limit, seed);
}

/// Glorot/Xavier normal: std = sqrt(2 / (fan_in + fan_out)).
public fn init_xavier_normal(shape: list, seed: int = 0) {
    let fi = shape[0];
    let fo = shape[1];
    let sd = mf.m_sqrt(2.0 / float(fi + fo));
    return init_normal(shape, 0.0, sd, seed);
}

/// He/Kaiming normal: std = sqrt(2 / fan_in) — the right default for ReLU.
public fn init_he_normal(shape: list, seed: int = 0) {
    let fi = shape[0];
    let sd = mf.m_sqrt(2.0 / float(fi));
    return init_normal(shape, 0.0, sd, seed);
}

/// He/Kaiming uniform: limit = sqrt(6 / fan_in).
public fn init_he_uniform(shape: list, seed: int = 0) {
    let fi = shape[0];
    let limit = mf.m_sqrt(6.0 / float(fi));
    return init_uniform(shape, -limit, limit, seed);
}

/// Orthogonal initialiser via QR of a Gaussian matrix, scaled by gain.
/// Works for any (rows, cols); the orthonormal block is taken from the
/// smaller dimension and padded.
public fn init_orthogonal(shape: list, gain: float = 1.0, seed: int = 0) {
    let rows = shape[0];
    let cols = shape[1];
    let k = rows;
    if cols < rows {
        k = cols;
    }
    let g = init_normal(list(k, k), 0.0, 1.0, seed);
    let qr = la.qr(g).unwrap();
    let q = qr["q"];
    let out = nn_zeros(list(rows, cols));
    let i = 0;
    while i < rows {
        let j = 0;
        while j < cols {
            let v = 0.0;
            if i < k and j < k {
                v = q.data[i * k + j] * gain;
            }
            out.data[i * cols + j] = v;
            j += 1;
        }
        i += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// activations — functional forms and layer classes
// ---------------------------------------------------------------------------

/// Elementwise ReLU.
public fn act_relu(a) {
    return op.maximum(a, core.full(a.shape, 0.0));
}

/// Elementwise sigmoid.
public fn act_sigmoid(a) {
    let d = list();
    let i = 0;
    while i < len(a.data) {
        let v = core.to_float_safe(a.data[i]);
        d.push(1.0 / (1.0 + mf.m_exp(-v)));
        i += 1;
    }
    return new NDArray(core.copy_list(a.shape), d, "float");
}

/// Elementwise tanh.
public fn act_tanh(a) {
    let d = list();
    let i = 0;
    while i < len(a.data) {
        let v = core.to_float_safe(a.data[i]);
        let e2 = mf.m_exp(2.0 * v);
        d.push((e2 - 1.0) / (e2 + 1.0));
        i += 1;
    }
    return new NDArray(core.copy_list(a.shape), d, "float");
}

/// Elementwise leaky ReLU.
public fn act_leaky_relu(a, alpha: float = 0.01) {
    let d = list();
    let i = 0;
    while i < len(a.data) {
        let v = core.to_float_safe(a.data[i]);
        if v > 0.0 {
            d.push(v);
        } else {
            d.push(alpha * v);
        }
        i += 1;
    }
    return new NDArray(core.copy_list(a.shape), d, "float");
}

/// Identity activation layer.
public class Identity {
    fn new() {}
    public fn forward(self, x) {
        return x;
    }
    public fn backward(self, grad) {
        return grad;
    }
    public fn params(self) -> list {
        return list();
    }
}

/// Rectified linear unit layer.
public class ReLU {
    public let last_x;
    fn new() {
        self.last_x = null;
    }
    public fn forward(self, x) {
        self.last_x = x;
        return act_relu(x);
    }
    public fn backward(self, grad) {
        let d = list();
        let i = 0;
        while i < len(grad.data) {
            if core.to_float_safe(self.last_x.data[i]) > 0.0 {
                d.push(core.to_float_safe(grad.data[i]));
            } else {
                d.push(0.0);
            }
            i += 1;
        }
        return new NDArray(core.copy_list(grad.shape), d, "float");
    }
    public fn params(self) -> list {
        return list();
    }
}

/// Leaky ReLU layer.
public class LeakyReLU {
    public let alpha: float;
    public let last_x;
    fn new(alpha: float = 0.01) {
        self.alpha = alpha;
        self.last_x = null;
    }
    public fn forward(self, x) {
        self.last_x = x;
        return act_leaky_relu(x, self.alpha);
    }
    public fn backward(self, grad) {
        let d = list();
        let i = 0;
        while i < len(grad.data) {
            let xv = core.to_float_safe(self.last_x.data[i]);
            if xv > 0.0 {
                d.push(core.to_float_safe(grad.data[i]));
            } else {
                d.push(self.alpha * core.to_float_safe(grad.data[i]));
            }
            i += 1;
        }
        return new NDArray(core.copy_list(grad.shape), d, "float");
    }
    public fn params(self) -> list {
        return list();
    }
}

/// Sigmoid layer.
public class Sigmoid {
    public let last_y;
    fn new() {
        self.last_y = null;
    }
    public fn forward(self, x) {
        let y = act_sigmoid(x);
        self.last_y = y;
        return y;
    }
    public fn backward(self, grad) {
        let d = list();
        let i = 0;
        while i < len(grad.data) {
            let s = core.to_float_safe(self.last_y.data[i]);
            d.push(core.to_float_safe(grad.data[i]) * s * (1.0 - s));
            i += 1;
        }
        return new NDArray(core.copy_list(grad.shape), d, "float");
    }
    public fn params(self) -> list {
        return list();
    }
}

/// Tanh layer.
public class Tanh {
    public let last_y;
    fn new() {
        self.last_y = null;
    }
    public fn forward(self, x) {
        let y = act_tanh(x);
        self.last_y = y;
        return y;
    }
    public fn backward(self, grad) {
        let d = list();
        let i = 0;
        while i < len(grad.data) {
            let t = core.to_float_safe(self.last_y.data[i]);
            d.push(core.to_float_safe(grad.data[i]) * (1.0 - t * t));
            i += 1;
        }
        return new NDArray(core.copy_list(grad.shape), d, "float");
    }
    public fn params(self) -> list {
        return list();
    }
}

/// Softmax over each row (for multi-class output).
public class Softmax {
    public let last_y;
    fn new() {
        self.last_y = null;
    }
    public fn forward(self, x) {
        let y = softmax_rows(x);
        self.last_y = y;
        return y;
    }
    public fn backward(self, grad) {
        let y = self.last_y;
        let n = y.shape[0];
        let k = y.shape[1];
        let out = list();
        let i = 0;
        while i < n {
            let base = i * k;
            let dot = 0.0;
            let j = 0;
            while j < k {
                dot += core.to_float_safe(grad.data[base + j]) * core.to_float_safe(y.data[base + j]);
                j += 1;
            }
            j = 0;
            while j < k {
                let sj = core.to_float_safe(y.data[base + j]);
                out.push(sj * (core.to_float_safe(grad.data[base + j]) - dot));
                j += 1;
            }
            i += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }
    public fn params(self) -> list {
        return list();
    }
}

// ---------------------------------------------------------------------------
// losses — each returns map("loss", scalar, "grad", dL/dPrediction)
// ---------------------------------------------------------------------------

/// Mean squared error. grad is dL/dPred.
public fn loss_mse(y_true, y_pred) {
    nn_check_same("loss_mse", y_true, y_pred);
    let n = len(y_true.data);
    let acc = 0.0;
    let g = list();
    let i = 0;
    while i < n {
        let diff = core.to_float_safe(y_pred.data[i]) - core.to_float_safe(y_true.data[i]);
        acc += diff * diff;
        g.push(2.0 * diff / float(n));
        i += 1;
    }
    return map("loss", acc / float(n), "grad", new NDArray(core.copy_list(y_pred.shape), g, "float"));
}

/// Mean absolute error. grad is dL/dPred.
public fn loss_mae(y_true, y_pred) {
    nn_check_same("loss_mae", y_true, y_pred);
    let n = len(y_true.data);
    let acc = 0.0;
    let g = list();
    let i = 0;
    while i < n {
        let diff = core.to_float_safe(y_pred.data[i]) - core.to_float_safe(y_true.data[i]);
        acc += mf.m_abs(diff);
        if diff > 0.0 {
            g.push(1.0 / float(n));
        } else if diff < 0.0 {
            g.push(-1.0 / float(n));
        } else {
            g.push(0.0);
        }
        i += 1;
    }
    return map("loss", acc / float(n), "grad", new NDArray(core.copy_list(y_pred.shape), g, "float"));
}

/// Softmax cross-entropy on raw logits (fused and stable).
/// y_true is a 1-D int array of class indices; logits is (n, classes).
public fn loss_cross_entropy(y_true, logits) {
    nn_check_2d("loss_cross_entropy", logits);
    let n = logits.shape[0];
    let k = logits.shape[1];
    if len(y_true.data) != n {
        throw "loss_cross_entropy: y_true has " + string(len(y_true.data)) + " labels for " + string(n) + " rows";
    }
    let probs = softmax_rows(logits);
    let acc = 0.0;
    let i = 0;
    while i < n {
        let cls = int(y_true.data[i]);
        if cls < 0 or cls >= k {
            throw "loss_cross_entropy: label " + string(cls) + " out of range [0, " + string(k) + ")";
        }
        acc -= mf.m_ln(core.to_float_safe(probs.data[i * k + cls]) + 1.0e-12);
        i += 1;
    }
    let g = list();
    i = 0;
    while i < n {
        let cls = int(y_true.data[i]);
        let j = 0;
        while j < k {
            let p = core.to_float_safe(probs.data[i * k + j]);
            let target = 0.0;
            if j == cls {
                target = 1.0;
            }
            g.push((p - target) / float(n));
            j += 1;
        }
        i += 1;
    }
    return map("loss", acc / float(n), "grad", new NDArray(list(n, k), g, "float"));
}

/// Binary cross-entropy from probabilities (clamped for stability).
public fn loss_bce(y_true, y_prob) {
    nn_check_same("loss_bce", y_true, y_prob);
    let n = len(y_true.data);
    let acc = 0.0;
    let g = list();
    let eps = 1.0e-7;
    let i = 0;
    while i < n {
        let y = core.to_float_safe(y_true.data[i]);
        let p = core.to_float_safe(y_prob.data[i]);
        if p < eps {
            p = eps;
        }
        if p > 1.0 - eps {
            p = 1.0 - eps;
        }
        acc -= y * mf.m_ln(p) + (1.0 - y) * mf.m_ln(1.0 - p);
        g.push((p - y) / (p * (1.0 - p) * float(n)));
        i += 1;
    }
    return map("loss", acc / float(n), "grad", new NDArray(core.copy_list(y_prob.shape), g, "float"));
}

/// Binary cross-entropy from logits (fused, stable). grad is dL/dLogit.
public fn loss_bce_logits(y_true, logits) {
    nn_check_same("loss_bce_logits", y_true, logits);
    let n = len(y_true.data);
    let acc = 0.0;
    let g = list();
    let i = 0;
    while i < n {
        let y = core.to_float_safe(y_true.data[i]);
        let z = core.to_float_safe(logits.data[i]);
        let maxz = z;
        if 0.0 > maxz {
            maxz = 0.0;
        }
        acc += maxz - z * y + mf.m_ln(1.0 + mf.m_exp(-mf.m_abs(z)));
        let p = 1.0 / (1.0 + mf.m_exp(-z));
        g.push((p - y) / float(n));
        i += 1;
    }
    return map("loss", acc / float(n), "grad", new NDArray(core.copy_list(logits.shape), g, "float"));
}

/// Hinge loss for ±1 labels.
public fn loss_hinge(y_pm1, scores) {
    nn_check_same("loss_hinge", y_pm1, scores);
    let n = len(y_pm1.data);
    let acc = 0.0;
    let g = list();
    let i = 0;
    while i < n {
        let y = core.to_float_safe(y_pm1.data[i]);
        let s = core.to_float_safe(scores.data[i]);
        let margin = 1.0 - y * s;
        if margin > 0.0 {
            acc += margin;
            g.push(-y / float(n));
        } else {
            g.push(0.0);
        }
        i += 1;
    }
    return map("loss", acc / float(n), "grad", new NDArray(core.copy_list(scores.shape), g, "float"));
}

/// KL divergence D(p || q) for two probability vectors.
public fn loss_kl(p, q) {
    nn_check_same("loss_kl", p, q);
    let n = len(p.data);
    let acc = 0.0;
    let g = list();
    let eps = 1.0e-12;
    let i = 0;
    while i < n {
        let pi = core.to_float_safe(p.data[i]);
        let qi = core.to_float_safe(q.data[i]);
        if qi < eps {
            qi = eps;
        }
        if pi > 0.0 {
            acc += pi * mf.m_ln(pi / qi);
        }
        g.push(-pi / qi);
        i += 1;
    }
    return map("loss", acc, "grad", new NDArray(core.copy_list(q.shape), g, "float"));
}

// ---------------------------------------------------------------------------
// layers
// ---------------------------------------------------------------------------

/// Fully-connected layer: y = x @ W + b.
public class Dense {
    public let W;
    public let b;
    public let dW;
    public let db;
    public let last_x;

    fn new(in_features: int, out_features: int, seed: int = 0, init: string = "he") {
        if in_features < 1 or out_features < 1 {
            throw "Dense: features must be positive";
        }
        if init == "xavier" {
            self.W = init_xavier_uniform(list(in_features, out_features), seed);
        } else if init == "xavier_normal" {
            self.W = init_xavier_normal(list(in_features, out_features), seed);
        } else if init == "orthogonal" {
            self.W = init_orthogonal(list(in_features, out_features), 1.0, seed);
        } else if init == "normal" {
            self.W = init_normal(list(in_features, out_features), 0.0, 0.05, seed);
        } else {
            self.W = init_he_normal(list(in_features, out_features), seed);
        }
        self.b = nn_zeros(list(1, out_features));
        self.dW = nn_zeros(list(in_features, out_features));
        self.db = nn_zeros(list(1, out_features));
        self.last_x = null;
    }

    public fn forward(self, x) {
        nn_check_2d("Dense.forward", x);
        if x.shape[1] != self.W.shape[0] {
            throw "Dense.forward: expected " + string(self.W.shape[0]) + " features, got " + string(x.shape[1]);
        }
        self.last_x = x;
        return op.add(la.matmul(x, self.W), self.b);
    }

    public fn backward(self, grad) {
        nn_check_2d("Dense.backward", grad);
        let xt = mn.transpose_axes(self.last_x, list(1, 0));
        nn_copy_into(self.dW, la.matmul(xt, grad));
        nn_copy_into(self.db, st.sum(grad, 0, true));
        let wt = mn.transpose_axes(self.W, list(1, 0));
        return la.matmul(grad, wt);
    }

    public fn params(self) -> list {
        return list(
            map("name", "W", "value", self.W, "grad", self.dW),
            map("name", "b", "value", self.b, "grad", self.db)
        );
    }
}

/// Inverted dropout. `training` must be switched off for inference.
public class Dropout {
    public let p: float;
    public let seed: int;
    public let training: bool;
    public let mask;

    fn new(p: float = 0.5, seed: int = 0) {
        if p < 0.0 or p >= 1.0 {
            throw "Dropout: p must be in [0, 1)";
        }
        self.p = p;
        self.seed = seed;
        self.training = true;
        self.mask = null;
    }

    public fn set_training(self, on: bool) {
        self.training = on;
    }

    public fn forward(self, x) {
        if not self.training or self.p == 0.0 {
            self.mask = null;
            return x;
        }
        let n = x.shape[0];
        let f = x.shape[1];
        let saved = rnd.get_state();
        rnd.set_seed(self.seed);
        let u = rnd.uniform_array(list(n, f), 0.0, 1.0);
        rnd.set_state(saved);
        let scale = 1.0 / (1.0 - self.p);
        let m = list();
        let out = list();
        let i = 0;
        while i < n * f {
            if u.data[i] >= self.p {
                m.push(1.0);
                out.push(core.to_float_safe(x.data[i]) * scale);
            } else {
                m.push(0.0);
                out.push(0.0);
            }
            i += 1;
        }
        self.mask = new NDArray(list(n, f), m, "float");
        return new NDArray(list(n, f), out, "float");
    }

    public fn backward(self, grad) {
        if self.mask == null {
            return grad;
        }
        let d = list();
        let i = 0;
        while i < len(grad.data) {
            d.push(core.to_float_safe(grad.data[i]) * self.mask.data[i]);
            i += 1;
        }
        return new NDArray(core.copy_list(grad.shape), d, "float");
    }

    public fn params(self) -> list {
        return list();
    }
}

/// Batch normalisation over the feature axis (2-D input).
public class BatchNorm {
    public let gamma;
    public let beta;
    public let dgamma;
    public let dbeta;
    public let running_mean;
    public let running_var;
    public let momentum: float;
    public let eps: float;
    public let training: bool;
    public let last_xhat;
    public let last_var;

    fn new(features: int, momentum: float = 0.1, eps: float = 1.0e-5) {
        self.gamma = nn_ones(list(1, features));
        self.beta = nn_zeros(list(1, features));
        self.dgamma = nn_zeros(list(1, features));
        self.dbeta = nn_zeros(list(1, features));
        self.running_mean = nn_zeros(list(1, features));
        self.running_var = nn_ones(list(1, features));
        self.momentum = momentum;
        self.eps = eps;
        self.training = true;
        self.last_xhat = null;
        self.last_var = null;
    }

    public fn set_training(self, on: bool) {
        self.training = on;
    }

    public fn forward(self, x) {
        nn_check_2d("BatchNorm.forward", x);
        let n = x.shape[0];
        let f = x.shape[1];
        let mean = list();
        let variance = list();
        let j = 0;
        while j < f {
            let s = 0.0;
            let i = 0;
            while i < n {
                s += core.to_float_safe(x.data[i * f + j]);
                i += 1;
            }
            let mu = s / float(n);
            let q = 0.0;
            i = 0;
            while i < n {
                let dv = core.to_float_safe(x.data[i * f + j]) - mu;
                q += dv * dv;
                i += 1;
            }
            mean.push(mu);
            variance.push(q / float(n));
            j += 1;
        }
        let xhat = list();
        let out = list();
        let i = 0;
        while i < n {
            j = 0;
            while j < f {
                let xh = (core.to_float_safe(x.data[i * f + j]) - mean[j]) / mf.m_sqrt(variance[j] + self.eps);
                xhat.push(xh);
                out.push(self.gamma.data[j] * xh + self.beta.data[j]);
                j += 1;
            }
            i += 1;
        }
        if self.training {
            j = 0;
            while j < f {
                self.running_mean.data[j] = (1.0 - self.momentum) * self.running_mean.data[j] + self.momentum * mean[j];
                self.running_var.data[j] = (1.0 - self.momentum) * self.running_var.data[j] + self.momentum * variance[j];
                j += 1;
            }
            self.last_xhat = new NDArray(list(n, f), xhat, "float");
            self.last_var = variance;
        } else {
            self.last_xhat = null;
            self.last_var = null;
        }
        return new NDArray(list(n, f), out, "float");
    }

    public fn backward(self, grad) {
        if self.last_xhat == null {
            throw "BatchNorm.backward: call forward in training mode first";
        }
        let n = grad.shape[0];
        let f = grad.shape[1];
        let xhat = self.last_xhat;
        let dg = list();
        let db = list();
        let sum_dxh = list();
        let sum_dxh_xh = list();
        let j = 0;
        while j < f {
            let sg = 0.0;
            let sgx = 0.0;
            let sdx = 0.0;
            let sdx_x = 0.0;
            let i = 0;
            while i < n {
                let g = core.to_float_safe(grad.data[i * f + j]);
                let xh = core.to_float_safe(xhat.data[i * f + j]);
                sg += g;
                sgx += g * xh;
                let dxh = g * self.gamma.data[j];
                sdx += dxh;
                sdx_x += dxh * xh;
                i += 1;
            }
            dg.push(sgx);
            db.push(sg);
            sum_dxh.push(sdx);
            sum_dxh_xh.push(sdx_x);
            j += 1;
        }
        nn_copy_into(self.dgamma, new NDArray(list(1, f), dg, "float"));
        nn_copy_into(self.dbeta, new NDArray(list(1, f), db, "float"));
        let dx = list();
        let i = 0;
        while i < n {
            j = 0;
            while j < f {
                let xh = core.to_float_safe(xhat.data[i * f + j]);
                let dxh = core.to_float_safe(grad.data[i * f + j]) * self.gamma.data[j];
                let v = self.last_var[j];
                let term = (float(n) * dxh - sum_dxh[j] - xh * sum_dxh_xh[j]) / (float(n) * mf.m_sqrt(v + self.eps));
                dx.push(term);
                j += 1;
            }
            i += 1;
        }
        return new NDArray(list(n, f), dx, "float");
    }

    public fn params(self) -> list {
        return list(
            map("name", "gamma", "value", self.gamma, "grad", self.dgamma),
            map("name", "beta", "value", self.beta, "grad", self.dbeta)
        );
    }
}

/// Layer normalisation over the feature axis, per sample.
public class LayerNorm {
    public let gamma;
    public let beta;
    public let dgamma;
    public let dbeta;
    public let eps: float;
    public let last_xhat;
    public let last_var;

    fn new(features: int, eps: float = 1.0e-5) {
        self.gamma = nn_ones(list(1, features));
        self.beta = nn_zeros(list(1, features));
        self.dgamma = nn_zeros(list(1, features));
        self.dbeta = nn_zeros(list(1, features));
        self.eps = eps;
        self.last_xhat = null;
        self.last_var = null;
    }

    public fn forward(self, x) {
        nn_check_2d("LayerNorm.forward", x);
        let n = x.shape[0];
        let f = x.shape[1];
        let xhat = list();
        let out = list();
        let variance = list();
        let i = 0;
        while i < n {
            let s = 0.0;
            let j = 0;
            while j < f {
                s += core.to_float_safe(x.data[i * f + j]);
                j += 1;
            }
            let mu = s / float(f);
            let q = 0.0;
            j = 0;
            while j < f {
                let dv = core.to_float_safe(x.data[i * f + j]) - mu;
                q += dv * dv;
                j += 1;
            }
            let v = q / float(f);
            variance.push(v);
            j = 0;
            while j < f {
                let xh = (core.to_float_safe(x.data[i * f + j]) - mu) / mf.m_sqrt(v + self.eps);
                xhat.push(xh);
                out.push(self.gamma.data[j] * xh + self.beta.data[j]);
                j += 1;
            }
            i += 1;
        }
        self.last_xhat = new NDArray(list(n, f), xhat, "float");
        self.last_var = variance;
        return new NDArray(list(n, f), out, "float");
    }

    public fn backward(self, grad) {
        let n = grad.shape[0];
        let f = grad.shape[1];
        let xhat = self.last_xhat;
        let dg = list();
        let db = list();
        let j = 0;
        while j < f {
            let sgx = 0.0;
            let sg = 0.0;
            let i = 0;
            while i < n {
                let g = core.to_float_safe(grad.data[i * f + j]);
                sg += g;
                sgx += g * core.to_float_safe(xhat.data[i * f + j]);
                i += 1;
            }
            dg.push(sgx);
            db.push(sg);
            j += 1;
        }
        nn_copy_into(self.dgamma, new NDArray(list(1, f), dg, "float"));
        nn_copy_into(self.dbeta, new NDArray(list(1, f), db, "float"));
        let dx = list();
        let i = 0;
        while i < n {
            let row_sg = 0.0;
            let row_sgx = 0.0;
            j = 0;
            while j < f {
                let g = core.to_float_safe(grad.data[i * f + j]);
                row_sg += g * self.gamma.data[j];
                row_sgx += g * self.gamma.data[j] * core.to_float_safe(xhat.data[i * f + j]);
                j += 1;
            }
            let v = self.last_var[i];
            j = 0;
            while j < f {
                let xh = core.to_float_safe(xhat.data[i * f + j]);
                let dxh = core.to_float_safe(grad.data[i * f + j]) * self.gamma.data[j];
                dx.push((float(f) * dxh - row_sg - xh * row_sgx) / (float(f) * mf.m_sqrt(v + self.eps)));
                j += 1;
            }
            i += 1;
        }
        return new NDArray(list(n, f), dx, "float");
    }

    public fn params(self) -> list {
        return list(
            map("name", "gamma", "value", self.gamma, "grad", self.dgamma),
            map("name", "beta", "value", self.beta, "grad", self.dbeta)
        );
    }
}

/// Lookup-table embedding. Input is a 1-D int array of token ids.
public class Embedding {
    public let W;
    public let dW;
    public let vocab: int;
    public let dim: int;
    public let last_idx;

    fn new(vocab: int, dim: int, seed: int = 0) {
        self.vocab = vocab;
        self.dim = dim;
        self.W = init_normal(list(vocab, dim), 0.0, 0.02, seed);
        self.dW = nn_zeros(list(vocab, dim));
        self.last_idx = null;
    }

    public fn forward(self, x) {
        if len(x.shape) != 1 {
            throw "Embedding.forward: expected a 1-D int array of token ids";
        }
        let n = x.shape[0];
        let out = list();
        let i = 0;
        while i < n {
            let id = int(x.data[i]);
            if id < 0 or id >= self.vocab {
                throw "Embedding.forward: id " + string(id) + " out of range [0, " + string(self.vocab) + ")";
            }
            let j = 0;
            while j < self.dim {
                out.push(self.W.data[id * self.dim + j]);
                j += 1;
            }
            i += 1;
        }
        self.last_idx = x;
        return new NDArray(list(n, self.dim), out, "float");
    }

    public fn backward(self, grad) {
        let n = grad.shape[0];
        let dw = nn_zeros(list(self.vocab, self.dim));
        let i = 0;
        while i < n {
            let id = int(self.last_idx.data[i]);
            let j = 0;
            while j < self.dim {
                dw.data[id * self.dim + j] = dw.data[id * self.dim + j] + core.to_float_safe(grad.data[i * self.dim + j]);
                j += 1;
            }
            i += 1;
        }
        nn_copy_into(self.dW, dw);
        return null;
    }

    public fn params(self) -> list {
        return list(map("name", "W", "value", self.W, "grad", self.dW));
    }
}

/// Flattens trailing dimensions into one feature axis.
public class Flatten {
    public let in_shape;
    fn new() {
        self.in_shape = null;
    }
    public fn forward(self, x) {
        let n = x.shape[0];
        let f = x.size() / n;
        self.in_shape = core.copy_list(x.shape);
        return x.reshape(list(n, f));
    }
    public fn backward(self, grad) {
        return grad.reshape(core.copy_list(self.in_shape));
    }
    public fn params(self) -> list {
        return list();
    }
}

/// Runs a list of layers in order and backpropagates in reverse.
public class Sequential {
    public let layers: list;
    fn new(layers: list) {
        self.layers = layers;
    }
    public fn forward(self, x) {
        let y = x;
        let i = 0;
        while i < len(self.layers) {
            y = self.layers[i].forward(y);
            i += 1;
        }
        return y;
    }
    public fn backward(self, grad) {
        let g = grad;
        let i = len(self.layers) - 1;
        while i >= 0 {
            g = self.layers[i].backward(g);
            i -= 1;
        }
        return g;
    }
    public fn params(self) -> list {
        let out = list();
        let i = 0;
        while i < len(self.layers) {
            let ps = self.layers[i].params();
            let j = 0;
            while j < len(ps) {
                out.push(ps[j]);
                j += 1;
            }
            i += 1;
        }
        return out;
    }
    public fn set_training(self, on: bool) {
        let i = 0;
        while i < len(self.layers) {
            let l = self.layers[i];
            // duck-typed: layers without set_training simply ignore the call
            try {
                l.set_training(on);
            } catch (_e) {
                let noop = 0;
            }
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// gradient utilities
// ---------------------------------------------------------------------------

/// Global L2 norm of all gradients.
public fn grad_norm(params: list) -> float {
    let acc = 0.0;
    let i = 0;
    while i < len(params) {
        let g = params[i]["grad"];
        if g != null {
            let j = 0;
            while j < len(g.data) {
                let v = core.to_float_safe(g.data[j]);
                acc += v * v;
                j += 1;
            }
        }
        i += 1;
    }
    return mf.m_sqrt(acc);
}

/// Scale every gradient so the global norm is at most max_norm (in place).
public fn clip_grad_norm(params: list, max_norm: float) -> float {
    let norm = grad_norm(params);
    if norm > max_norm and norm > 0.0 {
        let scale = max_norm / norm;
        let i = 0;
        while i < len(params) {
            let g = params[i]["grad"];
            if g != null {
                let j = 0;
                while j < len(g.data) {
                    g.data[j] = core.to_float_safe(g.data[j]) * scale;
                    j += 1;
                }
            }
            i += 1;
        }
    }
    return norm;
}

/// Clamp each gradient element to [-clip, clip] (in place).
public fn clip_grad_value(params: list, clip: float) {
    let i = 0;
    while i < len(params) {
        let g = params[i]["grad"];
        if g != null {
            let j = 0;
            while j < len(g.data) {
                let v = core.to_float_safe(g.data[j]);
                if v > clip {
                    g.data[j] = clip;
                } else if v < -clip {
                    g.data[j] = -clip;
                }
                j += 1;
            }
        }
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// optimisers — each mutates params[i]["value"].data in place
// ---------------------------------------------------------------------------

/// Stochastic gradient descent with optional momentum, Nesterov and L2.
public class SGD {
    public let lr: float;
    public let momentum: float;
    public let weight_decay: float;
    public let nesterov: bool;
    public let velocity: list;

    fn new(params: list, lr: float = 0.01, momentum: float = 0.0, weight_decay: float = 0.0, nesterov: bool = false) {
        self.lr = lr;
        self.momentum = momentum;
        self.weight_decay = weight_decay;
        self.nesterov = nesterov;
        self.velocity = list();
        let i = 0;
        while i < len(params) {
            self.velocity.push(nn_zeros(params[i]["value"].shape));
            i += 1;
        }
    }

    public fn step(self, params: list) {
        let i = 0;
        while i < len(params) {
            let p = params[i];
            let v = p["value"];
            let g = p["grad"];
            if g != null {
                let j = 0;
                while j < len(v.data) {
                    let gv = core.to_float_safe(g.data[j]) + self.weight_decay * core.to_float_safe(v.data[j]);
                    if self.momentum > 0.0 {
                        let mv = self.momentum * core.to_float_safe(self.velocity[i].data[j]) + gv;
                        self.velocity[i].data[j] = mv;
                        if self.nesterov {
                            gv = gv + self.momentum * mv;
                        } else {
                            gv = mv;
                        }
                    }
                    v.data[j] = core.to_float_safe(v.data[j]) - self.lr * gv;
                    j += 1;
                }
            }
            i += 1;
        }
    }
}

/// Adam with optional decoupled weight decay (AdamW) and AMSGrad.
public class Adam {
    public let lr: float;
    public let beta1: float;
    public let beta2: float;
    public let eps: float;
    public let weight_decay: float;
    public let decoupled: bool;
    public let amsgrad: bool;
    public let m: list;
    public let v: list;
    public let vmax: list;
    public let t: int;

    fn new(params: list, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1.0e-8, weight_decay: float = 0.0, decoupled: bool = false, amsgrad: bool = false) {
        self.lr = lr;
        self.beta1 = beta1;
        self.beta2 = beta2;
        self.eps = eps;
        self.weight_decay = weight_decay;
        self.decoupled = decoupled;
        self.amsgrad = amsgrad;
        self.m = list();
        self.v = list();
        self.vmax = list();
        self.t = 0;
        let i = 0;
        while i < len(params) {
            self.m.push(nn_zeros(params[i]["value"].shape));
            self.v.push(nn_zeros(params[i]["value"].shape));
            self.vmax.push(nn_zeros(params[i]["value"].shape));
            i += 1;
        }
    }

    public fn step(self, params: list) {
        self.t += 1;
        let b1t = 1.0 - mf.m_pow(self.beta1, float(self.t));
        let b2t = 1.0 - mf.m_pow(self.beta2, float(self.t));
        let i = 0;
        while i < len(params) {
            let p = params[i];
            let w = p["value"];
            let g = p["grad"];
            if g != null {
                let j = 0;
                while j < len(w.data) {
                    let gv = core.to_float_safe(g.data[j]);
                    if self.weight_decay > 0.0 and self.decoupled {
                        w.data[j] = core.to_float_safe(w.data[j]) * (1.0 - self.lr * self.weight_decay);
                    }
                    let g2 = gv;
                    if self.weight_decay > 0.0 and not self.decoupled {
                        g2 = gv + self.weight_decay * core.to_float_safe(w.data[j]);
                    }
                    let mm = self.beta1 * core.to_float_safe(self.m[i].data[j]) + (1.0 - self.beta1) * g2;
                    let vv = self.beta2 * core.to_float_safe(self.v[i].data[j]) + (1.0 - self.beta2) * g2 * g2;
                    self.m[i].data[j] = mm;
                    self.v[i].data[j] = vv;
                    let mhat = mm / b1t;
                    let vhat = vv / b2t;
                    if self.amsgrad {
                        let vm = core.to_float_safe(self.vmax[i].data[j]);
                        if vhat > vm {
                            vm = vhat;
                            self.vmax[i].data[j] = vm;
                        }
                        vhat = vm;
                    }
                    w.data[j] = core.to_float_safe(w.data[j]) - self.lr * mhat / (mf.m_sqrt(vhat) + self.eps);
                    j += 1;
                }
            }
            i += 1;
        }
    }
}

/// RMSProp.
public class RMSProp {
    public let lr: float;
    public let alpha: float;
    public let eps: float;
    public let weight_decay: float;
    public let acc: list;

    fn new(params: list, lr: float = 0.01, alpha: float = 0.99, eps: float = 1.0e-8, weight_decay: float = 0.0) {
        self.lr = lr;
        self.alpha = alpha;
        self.eps = eps;
        self.weight_decay = weight_decay;
        self.acc = list();
        let i = 0;
        while i < len(params) {
            self.acc.push(nn_zeros(params[i]["value"].shape));
            i += 1;
        }
    }

    public fn step(self, params: list) {
        let i = 0;
        while i < len(params) {
            let p = params[i];
            let w = p["value"];
            let g = p["grad"];
            if g != null {
                let j = 0;
                while j < len(w.data) {
                    let gv = core.to_float_safe(g.data[j]) + self.weight_decay * core.to_float_safe(w.data[j]);
                    let a = self.alpha * core.to_float_safe(self.acc[i].data[j]) + (1.0 - self.alpha) * gv * gv;
                    self.acc[i].data[j] = a;
                    w.data[j] = core.to_float_safe(w.data[j]) - self.lr * gv / (mf.m_sqrt(a) + self.eps);
                    j += 1;
                }
            }
            i += 1;
        }
    }
}

/// Adagrad.
public class Adagrad {
    public let lr: float;
    public let eps: float;
    public let weight_decay: float;
    public let acc: list;

    fn new(params: list, lr: float = 0.01, eps: float = 1.0e-8, weight_decay: float = 0.0) {
        self.lr = lr;
        self.eps = eps;
        self.weight_decay = weight_decay;
        self.acc = list();
        let i = 0;
        while i < len(params) {
            self.acc.push(nn_zeros(params[i]["value"].shape));
            i += 1;
        }
    }

    public fn step(self, params: list) {
        let i = 0;
        while i < len(params) {
            let p = params[i];
            let w = p["value"];
            let g = p["grad"];
            if g != null {
                let j = 0;
                while j < len(w.data) {
                    let gv = core.to_float_safe(g.data[j]) + self.weight_decay * core.to_float_safe(w.data[j]);
                    let a = core.to_float_safe(self.acc[i].data[j]) + gv * gv;
                    self.acc[i].data[j] = a;
                    w.data[j] = core.to_float_safe(w.data[j]) - self.lr * gv / (mf.m_sqrt(a) + self.eps);
                    j += 1;
                }
            }
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// learning-rate schedules — pure functions of the step index
// ---------------------------------------------------------------------------

/// Constant learning rate.
public fn lr_constant(step: int, base: float) -> float {
    return base;
}

/// Multiply by gamma every `every` steps.
public fn lr_step(step: int, base: float, gamma: float, every: int) -> float {
    if every < 1 {
        throw "lr_step: every must be >= 1";
    }
    let k = step / every;
    return base * mf.m_pow(gamma, float(k));
}

/// Exponential decay: base * gamma^step.
public fn lr_exponential(step: int, base: float, gamma: float) -> float {
    return base * mf.m_pow(gamma, float(step));
}

/// Cosine decay with linear warm-up.
public fn lr_cosine(step: int, base: float, min_lr: float = 0.0, total: int = 1000, warmup: int = 0) -> float {
    if total < 1 {
        throw "lr_cosine: total must be >= 1";
    }
    if step < warmup and warmup > 0 {
        return base * float(step + 1) / float(warmup);
    }
    let t = step - warmup;
    let span = total - warmup;
    if span < 1 {
        return min_lr;
    }
    let frac = float(t) / float(span);
    if frac > 1.0 {
        frac = 1.0;
    }
    return min_lr + 0.5 * (base - min_lr) * (1.0 + mf.m_cos(3.141592653589793 * frac));
}

/// Linear warm-up to base, then constant.
public fn lr_linear_warmup(step: int, base: float, warmup: int) -> float {
    if warmup < 1 or step >= warmup {
        return base;
    }
    return base * float(step + 1) / float(warmup);
}

// ---------------------------------------------------------------------------
// data loading
// ---------------------------------------------------------------------------

/// Batched, optionally shuffled iterator over (X, y).
public class DataLoader {
    public let X;
    public let y;
    public let batch_size: int;
    public let shuffle: bool;
    public let seed: int;
    public let n: int;

    fn new(X, y, batch_size: int = 32, shuffle: bool = true, seed: int = 0) {
        nn_check_2d("DataLoader", X);
        if batch_size < 1 {
            throw "DataLoader: batch_size must be >= 1";
        }
        self.X = X;
        self.y = y;
        self.batch_size = batch_size;
        self.shuffle = shuffle;
        self.seed = seed;
        self.n = X.shape[0];
        if y != null {
            if len(y.data) != self.n {
                throw "DataLoader: y has " + string(len(y.data)) + " rows for " + string(self.n) + " X rows";
            }
        }
    }

    public fn num_batches(self) -> int {
        return (self.n + self.batch_size - 1) / self.batch_size;
    }

    /// Row order for a given epoch (shuffled deterministically from seed+epoch).
    public fn order(self, epoch: int) -> list {
        let out = list();
        let i = 0;
        while i < self.n {
            out.push(i);
            i += 1;
        }
        if self.shuffle {
            let saved = rnd.get_state();
            rnd.set_seed(self.seed + epoch);
            let perm = rnd.permutation(self.n);
            rnd.set_state(saved);
            out = core.copy_list(perm.data);
        }
        return out;
    }

    /// All batches for an epoch: list of map("X", .., "y", ..).
    public fn batches(self, epoch: int = 0) -> list {
        let ord = self.order(epoch);
        let out = list();
        let start = 0;
        while start < self.n {
            let stop = start + self.batch_size;
            if stop > self.n {
                stop = self.n;
            }
            let idx = list();
            let i = start;
            while i < stop {
                idx.push(ord[i]);
                i += 1;
            }
            let bx = ix.select_rows(self.X, idx);
            let by = null;
            if self.y != null {
                by = ix.select_rows(self.y, idx);
            }
            out.push(map("X", bx, "y", by, "start", start, "size", stop - start));
            start = stop;
        }
        return out;
    }
}

/// Convenience constructor for a DataLoader.
public fn make_loader(X, y, batch_size: int = 32, shuffle: bool = true, seed: int = 0) {
    return new DataLoader(X, y, batch_size, shuffle, seed);
}

// ---------------------------------------------------------------------------
// extra classification metrics
// ---------------------------------------------------------------------------

/// Binary ROC AUC (Mann-Whitney U with average ranks for ties).
public fn roc_auc(y_true, y_score) {
    nn_check_same("roc_auc", y_true, y_score);
    let n = len(y_true.data);
    if n < 2 {
        return err("roc_auc: need at least two observations");
    }
    let npos = 0;
    let i = 0;
    while i < n {
        let v = int(y_true.data[i]);
        if v == 1 {
            npos += 1;
        } else if v != 0 {
            return err("roc_auc: y_true must contain only 0/1");
        }
        i += 1;
    }
    if npos == 0 or npos == n {
        return err("roc_auc: y_true must contain both classes");
    }
    let nneg = n - npos;
    let ord = mn.argsort(y_score, false, null);
    let ranks = list();
    i = 0;
    while i < n {
        ranks.push(0.0);
        i += 1;
    }
    // average ranks over ties, ranks are 1-based
    let start = 0;
    while start < n {
        let stop = start + 1;
        let sv = core.to_float_safe(y_score.data[int(ord.data[start])]);
        while stop < n {
            let nv = core.to_float_safe(y_score.data[int(ord.data[stop])]);
            if nv != sv {
                break;
            }
            stop += 1;
        }
        let avg = (float(start) + float(stop - 1)) / 2.0 + 1.0;
        let k = start;
        while k < stop {
            ranks[int(ord.data[k])] = avg;
            k += 1;
        }
        start = stop;
    }
    let rsum = 0.0;
    i = 0;
    while i < n {
        if int(y_true.data[i]) == 1 {
            rsum += ranks[i];
        }
        i += 1;
    }
    let auc = (rsum - float(npos) * float(npos + 1) / 2.0) / (float(npos) * float(nneg));
    return ok(auc);
}

/// ROC curve: returns map("fpr","tpr","thresholds") as 1-D arrays.
public fn roc_curve(y_true, y_score) {
    nn_check_same("roc_curve", y_true, y_score);
    let n = len(y_true.data);
    let npos = 0;
    let i = 0;
    while i < n {
        if int(y_true.data[i]) == 1 {
            npos += 1;
        }
        i += 1;
    }
    if npos == 0 or npos == n {
        return err("roc_curve: y_true must contain both classes");
    }
    let nneg = n - npos;
    let ord = mn.argsort(y_score, true, null); // descending
    let fpr = list();
    let tpr = list();
    let thr = list();
    let tp = 0;
    let fp = 0;
    fpr.push(0.0);
    tpr.push(0.0);
    thr.push(core.to_float_safe(y_score.data[int(ord.data[0])]) + 1.0);
    i = 0;
    while i < n {
        let idx = int(ord.data[i]);
        if int(y_true.data[idx]) == 1 {
            tp += 1;
        } else {
            fp += 1;
        }
        let last = i == n - 1;
        let next_diff = false;
        if not last {
            let nv = core.to_float_safe(y_score.data[int(ord.data[i + 1])]);
            let cv = core.to_float_safe(y_score.data[idx]);
            if nv != cv {
                next_diff = true;
            }
        }
        if last or next_diff {
            fpr.push(float(fp) / float(nneg));
            tpr.push(float(tp) / float(npos));
            thr.push(core.to_float_safe(y_score.data[idx]));
        }
        i += 1;
    }
    return ok(map(
        "fpr", new NDArray(list(len(fpr)), fpr, "float"),
        "tpr", new NDArray(list(len(tpr)), tpr, "float"),
        "thresholds", new NDArray(list(len(thr)), thr, "float")
    ));
}

/// Precision-recall curve: map("precision","recall","thresholds").
public fn precision_recall_curve(y_true, y_score) {
    nn_check_same("precision_recall_curve", y_true, y_score);
    let n = len(y_true.data);
    let npos = 0;
    let i = 0;
    while i < n {
        if int(y_true.data[i]) == 1 {
            npos += 1;
        }
        i += 1;
    }
    if npos == 0 {
        return err("precision_recall_curve: y_true has no positives");
    }
    let ord = mn.argsort(y_score, true, null);
    let prec = list();
    let rec = list();
    let thr = list();
    let tp = 0;
    let fp = 0;
    i = 0;
    while i < n {
        let idx = int(ord.data[i]);
        if int(y_true.data[idx]) == 1 {
            tp += 1;
        } else {
            fp += 1;
        }
        let last = i == n - 1;
        let next_diff = false;
        if not last {
            let nv = core.to_float_safe(y_score.data[int(ord.data[i + 1])]);
            let cv = core.to_float_safe(y_score.data[idx]);
            if nv != cv {
                next_diff = true;
            }
        }
        if last or next_diff {
            prec.push(float(tp) / float(tp + fp));
            rec.push(float(tp) / float(npos));
            thr.push(core.to_float_safe(y_score.data[idx]));
        }
        i += 1;
    }
    return ok(map(
        "precision", new NDArray(list(len(prec)), prec, "float"),
        "recall", new NDArray(list(len(rec)), rec, "float"),
        "thresholds", new NDArray(list(len(thr)), thr, "float")
    ));
}

/// Average precision (area under the PR curve, step sum).
public fn average_precision(y_true, y_score) {
    let res = precision_recall_curve(y_true, y_score);
    if res.is_err() {
        return res;
    }
    let c = res.unwrap();
    let prec = c["precision"];
    let rec = c["recall"];
    let acc = 0.0;
    let prev = 0.0;
    let i = 0;
    while i < len(rec.data) {
        acc += (rec.data[i] - prev) * prec.data[i];
        prev = rec.data[i];
        i += 1;
    }
    return ok(acc);
}

/// Mean binary log-loss from probabilities.
public fn log_loss(y_true, y_prob) {
    nn_check_same("log_loss", y_true, y_prob);
    let n = len(y_true.data);
    let eps = 1.0e-15;
    let acc = 0.0;
    let i = 0;
    while i < n {
        let y = core.to_float_safe(y_true.data[i]);
        let p = core.to_float_safe(y_prob.data[i]);
        if p < eps {
            p = eps;
        }
        if p > 1.0 - eps {
            p = 1.0 - eps;
        }
        acc -= y * mf.m_ln(p) + (1.0 - y) * mf.m_ln(1.0 - p);
        i += 1;
    }
    return acc / float(n);
}

/// Fraction of rows whose true class is among the top-k scores.
public fn top_k_accuracy(y_true, scores, k: int = 1) {
    nn_check_2d("top_k_accuracy", scores);
    let n = scores.shape[0];
    let c = scores.shape[1];
    if len(y_true.data) != n {
        return err("top_k_accuracy: label count does not match score rows");
    }
    if k < 1 or k > c {
        return err("top_k_accuracy: k must be in [1, " + string(c) + "]");
    }
    let hits = 0;
    let i = 0;
    while i < n {
        let cls = int(y_true.data[i]);
        let row = scores.data.slice(i * c, i * c + c);
        let ord = mn.argsort(new NDArray(list(c), core.copy_list(row), "float"), true, null);
        let j = 0;
        let found = false;
        while j < k {
            if int(ord.data[j]) == cls {
                found = true;
            }
            j += 1;
        }
        if found {
            hits += 1;
        }
        i += 1;
    }
    return ok(float(hits) / float(n));
}

/// Matthews correlation coefficient (binary).
public fn matthews_corrcoef(y_true, y_pred) {
    nn_check_same("matthews_corrcoef", y_true, y_pred);
    let n = len(y_true.data);
    let tp = 0;
    let tn = 0;
    let fp = 0;
    let fneg = 0;
    let i = 0;
    while i < n {
        let a = int(y_true.data[i]);
        let b = int(y_pred.data[i]);
        if a == 1 and b == 1 {
            tp += 1;
        } else if a == 0 and b == 0 {
            tn += 1;
        } else if a == 0 and b == 1 {
            fp += 1;
        } else if a == 1 and b == 0 {
            fneg += 1;
        } else {
            return err("matthews_corrcoef: labels must be 0/1");
        }
        i += 1;
    }
    let den = mf.m_sqrt(float(tp + fp) * float(tp + fneg) * float(tn + fp) * float(tn + fneg));
    if den == 0.0 {
        return ok(0.0);
    }
    return ok((float(tp) * float(tn) - float(fp) * float(fneg)) / den);
}

/// Mean of per-class recall (robust to class imbalance).
public fn balanced_accuracy(y_true, y_pred) {
    nn_check_same("balanced_accuracy", y_true, y_pred);
    let n = len(y_true.data);
    let classes = list();
    let i = 0;
    while i < n {
        let c = int(y_true.data[i]);
        if not classes.contains(c) {
            classes.push(c);
        }
        i += 1;
    }
    if len(classes) == 0 {
        return err("balanced_accuracy: empty input");
    }
    let acc = 0.0;
    let k = 0;
    while k < len(classes) {
        let cls = classes[k];
        let total = 0;
        let hit = 0;
        i = 0;
        while i < n {
            if int(y_true.data[i]) == cls {
                total += 1;
                if int(y_pred.data[i]) == cls {
                    hit += 1;
                }
            }
            i += 1;
        }
        acc += float(hit) / float(total);
        k += 1;
    }
    return ok(acc / float(len(classes)));
}

// ---------------------------------------------------------------------------
// model persistence (JSON; binary formats are blocked by LB-37)
// ---------------------------------------------------------------------------

/// Serialise a params() list to a JSON checkpoint at `path`.
public fn save_model(path: string, params: list, meta) {
    let items = list();
    let i = 0;
    while i < len(params) {
        let p = params[i];
        items.push(map(
            "name", p["name"],
            "shape", core.copy_list(p["value"].shape),
            "data", nn_flat(p["value"])
        ));
        i += 1;
    }
    let payload = map("format", "landlord-nn", "version", 1, "meta", meta, "params", items);
    let res = write_file(path, dfm.json_stringify(payload));
    if res.is_err() {
        return err("save_model: cannot write " + path + ": " + string(res.unwrap_err()));
    }
    return ok(true);
}

/// Load a checkpoint written by save_model.
/// Returns ok(map("params", list-of-maps, "meta", value)).
public fn load_model(path: string) {
    let res = read_file(path);
    if res.is_err() {
        return err("load_model: cannot read " + path);
    }
    let text = string(res.unwrap());
    let data = json_parse(text);
    if not data.has("params") {
        return err("load_model: missing 'params'");
    }
    let items = data["params"];
    let out = list();
    let i = 0;
    while i < len(items) {
        let it = items[i];
        let shape = list();
        let j = 0;
        while j < len(it["shape"]) {
            shape.push(int(it["shape"][j]));
            j += 1;
        }
        let d = list();
        j = 0;
        while j < len(it["data"]) {
            d.push(core.to_float_safe(it["data"][j]));
            j += 1;
        }
        out.push(map("name", it["name"], "value", new NDArray(shape, d, "float")));
        i += 1;
    }
    let meta = null;
    if data.has("meta") {
        meta = data["meta"];
    }
    return ok(map("params", out, "meta", meta));
}

// ---------------------------------------------------------------------------
// convolution (im2col) and attention
// ---------------------------------------------------------------------------

/// 2-D convolution over (N, C, H, W) input, "same-ish" via explicit pad.
public class Conv2D {
    public let W;
    public let b;
    public let dW;
    public let db;
    public let in_channels: int;
    public let out_channels: int;
    public let k: int;
    public let stride: int;
    public let pad: int;
    public let last_cols;
    public let last_shape;

    fn new(in_channels: int, out_channels: int, kernel: int, stride: int = 1, pad: int = 0, seed: int = 0) {
        if in_channels < 1 or out_channels < 1 or kernel < 1 {
            throw "Conv2D: channels and kernel must be positive";
        }
        self.in_channels = in_channels;
        self.out_channels = out_channels;
        self.k = kernel;
        self.stride = stride;
        self.pad = pad;
        let kk = in_channels * kernel * kernel;
        let fan_in = kk;
        let sd = mf.m_sqrt(2.0 / float(fan_in));
        self.W = init_normal(list(kk, out_channels), 0.0, sd, seed);
        self.b = nn_zeros(list(1, out_channels));
        self.dW = nn_zeros(list(kk, out_channels));
        self.db = nn_zeros(list(1, out_channels));
        self.last_cols = null;
        self.last_shape = null;
    }

    public fn forward(self, x) {
        if len(x.shape) != 4 {
            throw "Conv2D.forward: expected (N, C, H, W), got " + core.shape_str(x.shape);
        }
        let N = x.shape[0];
        let C = x.shape[1];
        let H = x.shape[2];
        let Wd = x.shape[3];
        if C != self.in_channels {
            throw "Conv2D.forward: expected " + string(self.in_channels) + " channels, got " + string(C);
        }
        let oh = (H + 2 * self.pad - self.k) / self.stride + 1;
        let ow = (Wd + 2 * self.pad - self.k) / self.stride + 1;
        let kk = C * self.k * self.k;
        let rows = N * oh * ow;
        let cols = list();
        let r = 0;
        while r < rows {
            let n = r / (oh * ow);
            let rem = r % (oh * ow);
            let oy = rem / ow;
            let ox = rem % ow;
            let ci = 0;
            while ci < C {
                let ky = 0;
                while ky < self.k {
                    let kx = 0;
                    while kx < self.k {
                        let iy = oy * self.stride - self.pad + ky;
                        let ix = ox * self.stride - self.pad + kx;
                        let v = 0.0;
                        if iy >= 0 and iy < H and ix >= 0 and ix < Wd {
                            v = core.to_float_safe(x.data[((n * C + ci) * H + iy) * Wd + ix]);
                        }
                        cols.push(v);
                        kx += 1;
                    }
                    ky += 1;
                }
                ci += 1;
            }
            r += 1;
        }
        let colarr = new NDArray(list(rows, kk), cols, "float");
        self.last_cols = colarr;
        self.last_shape = list(N, C, H, Wd, oh, ow);
        let out2 = op.add(la.matmul(colarr, self.W), self.b);
        let oc = self.out_channels;
        let res = list();
        let n2 = 0;
        while n2 < N {
            let c2 = 0;
            while c2 < oc {
                let oy = 0;
                while oy < oh {
                    let ox = 0;
                    while ox < ow {
                        let src = ((n2 * oh + oy) * ow + ox) * oc + c2;
                        res.push(core.to_float_safe(out2.data[src]));
                        ox += 1;
                    }
                    oy += 1;
                }
                c2 += 1;
            }
            n2 += 1;
        }
        return new NDArray(list(N, oc, oh, ow), res, "float");
    }

    public fn backward(self, grad) {
        if self.last_cols == null {
            throw "Conv2D.backward: call forward first";
        }
        let sh = self.last_shape;
        let N = sh[0];
        let C = sh[1];
        let H = sh[2];
        let Wd = sh[3];
        let oh = sh[4];
        let ow = sh[5];
        let oc = self.out_channels;
        let kk = C * self.k * self.k;
        let rows = N * oh * ow;
        let g2 = list();
        let n2 = 0;
        while n2 < N {
            let oy = 0;
            while oy < oh {
                let ox = 0;
                while ox < ow {
                    let c2 = 0;
                    while c2 < oc {
                        let src = ((n2 * oc + c2) * oh + oy) * ow + ox;
                        g2.push(core.to_float_safe(grad.data[src]));
                        c2 += 1;
                    }
                    ox += 1;
                }
                oy += 1;
            }
            n2 += 1;
        }
        let garr = new NDArray(list(rows, oc), g2, "float");
        let colsT = mn.transpose_axes(self.last_cols, list(1, 0));
        nn_copy_into(self.dW, la.matmul(colsT, garr));
        nn_copy_into(self.db, st.sum(garr, 0, true));
        let wT = mn.transpose_axes(self.W, list(1, 0));
        let dcols = la.matmul(garr, wT); // (rows, kk)
        let dx = nn_zeros(list(N, C, H, Wd));
        let r = 0;
        while r < rows {
            let n = r / (oh * ow);
            let rem = r % (oh * ow);
            let oy = rem / ow;
            let ox = rem % ow;
            let ci = 0;
            while ci < C {
                let ky = 0;
                while ky < self.k {
                    let kx = 0;
                    while kx < self.k {
                        let iy = oy * self.stride - self.pad + ky;
                        let ix = ox * self.stride - self.pad + kx;
                        if iy >= 0 and iy < H and ix >= 0 and ix < Wd {
                            let cidx = (ci * self.k + ky) * self.k + kx;
                            let di = ((n * C + ci) * H + iy) * Wd + ix;
                            dx.data[di] = dx.data[di] + dcols.data[r * kk + cidx];
                        }
                        kx += 1;
                    }
                    ky += 1;
                }
                ci += 1;
            }
            r += 1;
        }
        return dx;
    }

    public fn params(self) -> list {
        return list(
            map("name", "W", "value", self.W, "grad", self.dW),
            map("name", "b", "value", self.b, "grad", self.db)
        );
    }
}

/// Single-head scaled dot-product self-attention over a sequence (n, d).
public class Attention {
    public let Wq;
    public let Wk;
    public let Wv;
    public let dWq;
    public let dWk;
    public let dWv;
    public let d: int;
    public let last_x;
    public let last_q;
    public let last_k;
    public let last_v;
    public let last_a;
    public let last_out;

    fn new(dim: int, seed: int = 0) {
        self.d = dim;
        self.Wq = init_xavier_uniform(list(dim, dim), seed);
        self.Wk = init_xavier_uniform(list(dim, dim), seed + 1);
        self.Wv = init_xavier_uniform(list(dim, dim), seed + 2);
        self.dWq = nn_zeros(list(dim, dim));
        self.dWk = nn_zeros(list(dim, dim));
        self.dWv = nn_zeros(list(dim, dim));
        self.last_x = null;
        self.last_q = null;
        self.last_k = null;
        self.last_v = null;
        self.last_a = null;
        self.last_out = null;
    }

    public fn forward(self, x) {
        nn_check_2d("Attention.forward", x);
        if x.shape[1] != self.d {
            throw "Attention.forward: expected dim " + string(self.d) + ", got " + string(x.shape[1]);
        }
        let q = la.matmul(x, self.Wq);
        let k = la.matmul(x, self.Wk);
        let v = la.matmul(x, self.Wv);
        let kt = mn.transpose_axes(k, list(1, 0));
        let scores = la.matmul(q, kt);
        let scale = 1.0 / mf.m_sqrt(float(self.d));
        let sd = list();
        let i = 0;
        while i < len(scores.data) {
            sd.push(core.to_float_safe(scores.data[i]) * scale);
            i += 1;
        }
        let scaled = new NDArray(core.copy_list(scores.shape), sd, "float");
        let a = softmax_rows(scaled);
        let out = la.matmul(a, v);
        self.last_x = x;
        self.last_q = q;
        self.last_k = k;
        self.last_v = v;
        self.last_a = a;
        self.last_out = out;
        return out;
    }

    public fn backward(self, grad) {
        if self.last_a == null {
            throw "Attention.backward: call forward first";
        }
        let a = self.last_a;
        let n = a.shape[0];
        let scale = 1.0 / mf.m_sqrt(float(self.d));
        // dV = A^T dOut ; dA = dOut V^T
        let at = mn.transpose_axes(a, list(1, 0));
        let dv = la.matmul(at, grad);
        let vt = mn.transpose_axes(self.last_v, list(1, 0));
        let da = la.matmul(grad, vt);
        // softmax backward per row -> dScores (then scale)
        let ds = list();
        let i = 0;
        while i < n {
            let row_dot = 0.0;
            let j = 0;
            while j < n {
                row_dot += core.to_float_safe(da.data[i * n + j]) * core.to_float_safe(a.data[i * n + j]);
                j += 1;
            }
            j = 0;
            while j < n {
                let aj = core.to_float_safe(a.data[i * n + j]);
                ds.push(aj * (core.to_float_safe(da.data[i * n + j]) - row_dot) * scale);
                j += 1;
            }
            i += 1;
        }
        let dsarr = new NDArray(list(n, n), ds, "float");
        let dq = la.matmul(dsarr, self.last_k);
        let dst = mn.transpose_axes(dsarr, list(1, 0));
        let dk = la.matmul(dst, self.last_q);
        let xt = mn.transpose_axes(self.last_x, list(1, 0));
        nn_copy_into(self.dWq, la.matmul(xt, dq));
        nn_copy_into(self.dWk, la.matmul(xt, dk));
        nn_copy_into(self.dWv, la.matmul(xt, dv));
        let wqt = mn.transpose_axes(self.Wq, list(1, 0));
        let wkt = mn.transpose_axes(self.Wk, list(1, 0));
        let wvt = mn.transpose_axes(self.Wv, list(1, 0));
        let dx = op.add(op.add(la.matmul(dq, wqt), la.matmul(dk, wkt)), la.matmul(dv, wvt));
        return dx;
    }

    public fn params(self) -> list {
        return list(
            map("name", "Wq", "value", self.Wq, "grad", self.dWq),
            map("name", "Wk", "value", self.Wk, "grad", self.dWk),
            map("name", "Wv", "value", self.Wv, "grad", self.dWv)
        );
    }
}

/// Copy loaded values into an existing params() list, by position.
public fn load_into(params: list, loaded: list) {
    if len(params) != len(loaded) {
        throw "load_into: checkpoint has " + string(len(loaded)) + " tensors, model has " + string(len(params));
    }
    let i = 0;
    while i < len(params) {
        nn_copy_into(params[i]["value"], loaded[i]["value"]);
        i += 1;
    }
}
