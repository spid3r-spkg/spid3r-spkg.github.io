// classification.mt — 23 classifiers plus multi-output / one-vs-rest
// wrappers and probability calibration.
//
// All classifiers expose `classes_` (sorted labels), `predict`, `predict_proba`
// and `score` (accuracy). `predict_proba` returns an (n_samples, n_classes)
// array whose columns follow `classes_`.

import "landlord/lib" as ll;
import { NDArray } from "landlord/core";
import "utils" as u;
import { RandomState } from "utils";
import "core" as core;
import "tree" as tr;
import { IsotonicRegression } from "regression";
import { Sequential, Dense, ReLU, Tanh, Sigmoid, Adam, loss_mse, loss_bce_logits, loss_cross_entropy } from "landlord/nn";
import { BaseClassifier } from "core";

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------

/// Integer class index per sample, using a class->index map.
public fn class_indices(y: list, idx: map) -> list {
    let out = list();
    let i = 0;
    while i < len(y) {
        out.push(u.class_index_of(idx, y[i]));
        i += 1;
    }
    return out;
}

/// Argmax per row of an (n, k) score matrix, mapped back to class labels.
public fn argmax_rows(S, classes: list) {
    let n = S.shape[0];
    let k = S.shape[1];
    let out = list();
    let r = 0;
    while r < n {
        let best = 0;
        let bv = S.data[r * k];
        let c = 1;
        while c < k {
            if S.data[r * k + c] > bv {
                bv = S.data[r * k + c];
                best = c;
            }
            c += 1;
        }
        out.push(classes[best]);
        r += 1;
    }
    return u.from_list(out);
}

/// Row-wise softmax of a score matrix.
public fn softmax_matrix(S) {
    let n = S.shape[0];
    let k = S.shape[1];
    let out = list();
    let r = 0;
    while r < n {
        let row = list();
        let c = 0;
        while c < k {
            row.push(S.data[r * k + c]);
            c += 1;
        }
        let p = u.softmax_list(row);
        c = 0;
        while c < k {
            out.push(p[c]);
            c += 1;
        }
        r += 1;
    }
    return new NDArray(list(n, k), out, "float");
}

/// Row-wise logistic of a single score column into two probability columns.
fn sigmoid_matrix(S) {
    let n = S.shape[0];
    let out = list();
    let r = 0;
    while r < n {
        let p = u.sigmoid_scalar(S.data[r]);
        out.push(1.0 - p);
        out.push(p);
        r += 1;
    }
    return new NDArray(list(n, 2), out, "float");
}

/// Class list from a target vector.
public fn classes_of(y) -> list {
    let vals = list();
    let i = 0;
    while i < len(y.data) {
        vals.push(ll.to_float_safe(y.data[i]));
        i += 1;
    }
    return u.unique_floats(vals);
}

// ===========================================================================
// 1. logistic regression
// ===========================================================================

/// L2/L1-regularised logistic regression.
///
/// Binary problems use Newton-Raphson (IRLS) on the penalised log-likelihood;
/// multiclass problems use the multinomial softmax loss minimised by gradient
/// descent with an Armijo backtracking line search. Both are convex, so the
/// result is the global optimum.
public class LogisticRegression extends BaseClassifier {
    public let coef_: list;
    public let intercept_: list;

    fn new(C: float = 1.0, penalty: string = "l2", fit_intercept: bool = true, max_iter: int = 200, tol: float = 1.0e-6, class_weight = null, multi_class: string = "auto") {
        self._init_clf("LogisticRegression");
        self._params = map(
            "C", C, "penalty", penalty, "fit_intercept", fit_intercept,
            "max_iter", max_iter, "tol", tol, "class_weight", class_weight,
            "multi_class", multi_class
        );
        self.coef_ = list();
        self.intercept_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("LogisticRegression.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        self._set_classes(ya);
        let k = self.n_classes_;
        if k < 2 {
            throw "LogisticRegression.fit: need at least two classes, got " + string(k);
        }
        let cw = u.resolve_class_weight(self._params["class_weight"], list_of(ya), self.classes_);
        let sw = core.weights_or_ones("LogisticRegression.fit", sample_weight, n);
        let w = list();
        let i = 0;
        while i < n {
            w.push(sw[i] * cw[u.class_index_of(u.build_class_index(self.classes_), ya.data[i])]);
            i += 1;
        }
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(list_of(ya), idxmap);
        let C = float(self._params["C"]);
        let lam = 0.0;
        if C > 0.0 {
            lam = 1.0 / C;
        }
        let add_i = self._params["fit_intercept"];
        let width = d;
        if add_i {
            width = d + 1;
        }
        let coefs = list();
        let intercepts = list();
        if k == 2 {
            let beta = fit_binary_logistic(Xa, yi, w, lam, add_i, int(self._params["max_iter"]), float(self._params["tol"]), self._params["penalty"]);
            let row = list();
            let c = 0;
            while c < d {
                row.push(beta[c]);
                c += 1;
            }
            coefs.push(row);
            let ic = 0.0;
            if add_i {
                ic = beta[d];
            }
            intercepts.push(ic);
        } else {
            let B = fit_softmax(Xa, yi, k, w, lam, add_i, int(self._params["max_iter"]), float(self._params["tol"]));
            let c2 = 0;
            while c2 < k {
                let row2 = list();
                let j = 0;
                while j < d {
                    row2.push(B[c2 * width + j]);
                    j += 1;
                }
                coefs.push(row2);
                let ic2 = 0.0;
                if add_i {
                    ic2 = B[c2 * width + d];
                }
                intercepts.push(ic2);
                c2 += 1;
            }
        }
        self.coef_ = coefs;
        self.intercept_ = intercepts;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    /// Decision scores: (n, 1) for binary, (n, k) otherwise.
    public fn decision_function(self, X) {
        let Xa = core.check_X("LogisticRegression.decision_function", X);
        core.check_n_features("LogisticRegression.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = len(self.coef_);
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < k {
                let coef = self.coef_[c];
                let s = self.intercept_[c];
                let j = 0;
                while j < d {
                    s += coef[j] * Xa.data[r * d + j];
                    j += 1;
                }
                out.push(s);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict_proba(self, X) {
        let S = self.decision_function(X);
        if self.n_classes_ == 2 {
            return sigmoid_matrix(S);
        }
        return softmax_matrix(S);
    }

    public fn predict(self, X) {
        let P = self.predict_proba(X);
        return argmax_rows(P, self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new LogisticRegression());
    }
}

fn list_of(a) -> list {
    let out = list();
    let i = 0;
    while i < len(a.data) {
        out.push(ll.to_float_safe(a.data[i]));
        i += 1;
    }
    return out;
}

/// Newton-Raphson for binary logistic regression with an L2 (or L1 via
/// smoothing) penalty. Returns [beta_1..beta_d, intercept?].
fn fit_binary_logistic(X, yi: list, w: list, lam: float, add_i: bool, max_iter: int, tol: float, penalty: string) -> list {
    let n = X.shape[0];
    let d = X.shape[1];
    let width = d;
    if add_i {
        width = d + 1;
    }
    let beta = list();
    let i = 0;
    while i < width {
        beta.push(0.0);
        i += 1;
    }
    let it = 0;
    let converged = false;
    while it < max_iter and not converged {
        // p_i and gradient
        let g = list();
        let j0 = 0;
        while j0 < width {
            g.push(0.0);
            j0 += 1;
        }
        let H = list();
        let m = 0;
        while m < width * width {
            H.push(0.0);
            m += 1;
        }
        let r = 0;
        while r < n {
            let base = r * d;
            let z = 0.0;
            let c = 0;
            while c < d {
                z += beta[c] * X.data[base + c];
                c += 1;
            }
            if add_i {
                z += beta[d];
            }
            let p = u.sigmoid_scalar(z);
            let yv = 0.0;
            if yi[r] == 1 {
                yv = 1.0;
            }
            let diff = w[r] * (p - yv);
            let wt = w[r] * p * (1.0 - p);
            let a = 0;
            while a < width {
                let xa = 1.0;
                if a < d {
                    xa = X.data[base + a];
                }
                g[a] += diff * xa;
                let b = 0;
                while b < width {
                    let xb = 1.0;
                    if b < d {
                        xb = X.data[base + b];
                    }
                    H[a * width + b] += wt * xa * xb;
                    b += 1;
                }
                a += 1;
            }
            r += 1;
        }
        // penalty (intercept excluded)
        let p2 = 0;
        while p2 < d {
            if penalty == "l1" {
                // smooth L1: derivative of sqrt(beta^2 + eps)
                let eps = 1.0e-8;
                g[p2] += lam * beta[p2] / sqrt(beta[p2] * beta[p2] + eps);
                H[p2 * width + p2] += lam * eps / u.pow_scalar(beta[p2] * beta[p2] + eps, 1.5);
            } else if penalty != "none" {
                g[p2] += lam * beta[p2];
                H[p2 * width + p2] += lam;
            }
            p2 += 1;
        }
        // Newton step with a small ridge for numerical safety
        let q = 0;
        while q < width {
            H[q * width + q] += 1.0e-10;
            q += 1;
        }
        let step = null;
        try {
            step = list_of(ll.solve(new NDArray(list(width, width), H, "float"), u.from_list(g)));
        } catch (_e) {
            step = null;
        }
        if step == null {
            converged = true;
        } else {
            let delta = 0.0;
            let s = 0;
            while s < width {
                beta[s] -= step[s];
                if abs(step[s]) > delta {
                    delta = abs(step[s]);
                }
                s += 1;
            }
            it += 1;
            if delta < tol {
                converged = true;
            }
        }
    }
    return beta;
}

/// Multinomial logistic regression by gradient descent with backtracking.
/// Returns a flat k * width coefficient matrix.
fn fit_softmax(X, yi: list, k: int, w: list, lam: float, add_i: bool, max_iter: int, tol: float) -> list {
    let n = X.shape[0];
    let d = X.shape[1];
    let width = d;
    if add_i {
        width = d + 1;
    }
    let B = list();
    let i = 0;
    while i < k * width {
        B.push(0.0);
        i += 1;
    }
    let sw = 0.0;
    i = 0;
    while i < n {
        sw += w[i];
        i += 1;
    }
    if sw <= 0.0 {
        sw = 1.0;
    }
    let it = 0;
    let converged = false;
    let step0 = 0.5;
    while it < max_iter and not converged {
        // gradient
        let G = list();
        let g0 = 0;
        while g0 < k * width {
            G.push(0.0);
            g0 += 1;
        }
        let loss = 0.0;
        let r = 0;
        while r < n {
            let base = r * d;
            let scores = list();
            let c = 0;
            while c < k {
                let s = B[c * width + d];
                let j = 0;
                while j < d {
                    s += B[c * width + j] * X.data[base + j];
                    j += 1;
                }
                scores.push(s);
                c += 1;
            }
            let mx = scores[0];
            c = 1;
            while c < k {
                if scores[c] > mx {
                    mx = scores[c];
                }
                c += 1;
            }
            let ex = list();
            let sum = 0.0;
            c = 0;
            while c < k {
                let e = exp(scores[c] - mx);
                ex.push(e);
                sum += e;
                c += 1;
            }
            let target = yi[r];
            loss -= w[r] * (scores[target] - mx - ln(sum));
            c = 0;
            while c < k {
                let p = ex[c] / sum;
                let delta = 0.0;
                if c == target {
                    delta = w[r] * (p - 1.0);
                } else {
                    delta = w[r] * p;
                }
                let j2 = 0;
                while j2 < d {
                    G[c * width + j2] += delta * X.data[base + j2];
                    j2 += 1;
                }
                G[c * width + d] += delta;
                c += 1;
            }
            r += 1;
        }
        let loss_reg = loss / sw;
        let gnorm = 0.0;
        let q = 0;
        while q < k * width {
            if q % width != d {
                G[q] += lam * B[q];
                loss_reg += 0.5 * lam * B[q] * B[q] / sw;
            }
            gnorm += G[q] * G[q];
            q += 1;
        }
        gnorm = sqrt(gnorm);
        if gnorm / sw < tol {
            converged = true;
        } else {
            // backtracking line search on the penalised objective
            let step = step0;
            let trial = 0;
            let accepted = false;
            while trial < 30 and not accepted {
                let Bt = list();
                let t0 = 0;
                while t0 < k * width {
                    Bt.push(B[t0] - step * G[t0] / sw);
                    t0 += 1;
                }
                let newloss = softmax_loss(X, yi, k, w, lam, Bt, width, d, sw);
                if newloss <= loss_reg + 1.0e-4 * step * gnorm * gnorm / sw {
                    let t1 = 0;
                    while t1 < k * width {
                        B[t1] = Bt[t1];
                        t1 += 1;
                    }
                    accepted = true;
                    step0 = step * 1.2;
                } else {
                    step = step * 0.5;
                    trial += 1;
                }
            }
            if not accepted {
                converged = true;
            }
            it += 1;
        }
    }
    return B;
}

fn softmax_loss(X, yi: list, k: int, w: list, lam: float, B: list, width: int, d: int, sw: float) -> float {
    let n = X.shape[0];
    let loss = 0.0;
    let r = 0;
    while r < n {
        let base = r * d;
        let scores = list();
        let c = 0;
        while c < k {
            let s = B[c * width + d];
            let j = 0;
            while j < d {
                s += B[c * width + j] * X.data[base + j];
                j += 1;
            }
            scores.push(s);
            c += 1;
        }
        let mx = scores[0];
        c = 1;
        while c < k {
            if scores[c] > mx {
                mx = scores[c];
            }
            c += 1;
        }
        let sum = 0.0;
        c = 0;
        while c < k {
            sum += exp(scores[c] - mx);
            c += 1;
        }
        loss -= w[r] * (scores[yi[r]] - mx - ln(sum));
        r += 1;
    }
    let out = loss / sw;
    let q = 0;
    while q < k * width {
        if q % width != d {
            out += 0.5 * lam * B[q] * B[q] / sw;
        }
        q += 1;
    }
    return out;
}

// ===========================================================================
// 2. least-squares & margin classifiers
// ===========================================================================

/// Ridge classifier: least squares on the one-hot target matrix.
public class RidgeClassifier extends BaseClassifier {
    public let coef_: list;
    public let intercept_: list;

    fn new(alpha: float = 1.0, fit_intercept: bool = true, class_weight = null) {
        self._init_clf("RidgeClassifier");
        self._params = map("alpha", alpha, "fit_intercept", fit_intercept, "class_weight", class_weight);
        self.coef_ = list();
        self.intercept_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("RidgeClassifier.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        self._set_classes(ya);
        let k = self.n_classes_;
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(list_of(ya), idxmap);
        let cw = u.resolve_class_weight(self._params["class_weight"], list_of(ya), self.classes_);
        let sw = core.weights_or_ones("RidgeClassifier.fit", sample_weight, n);
        let w = list();
        let i = 0;
        while i < n {
            w.push(sw[i] * cw[yi[i]]);
            i += 1;
        }
        let add_i = self._params["fit_intercept"];
        let alpha = float(self._params["alpha"]);
        let coefs = list();
        let intercepts = list();
        let c = 0;
        while c < k {
            let target = list();
            let r = 0;
            while r < n {
                if yi[r] == c {
                    target.push(1.0);
                } else {
                    target.push(-1.0);
                }
                r += 1;
            }
            let beta = ridge_solve(Xa, target, w, alpha, add_i);
            let row = list();
            let j = 0;
            while j < d {
                row.push(beta[j]);
                j += 1;
            }
            coefs.push(row);
            let ic = 0.0;
            if add_i {
                ic = beta[d];
            }
            intercepts.push(ic);
            c += 1;
        }
        self.coef_ = coefs;
        self.intercept_ = intercepts;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("RidgeClassifier.decision_function", X);
        core.check_n_features("RidgeClassifier.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = len(self.coef_);
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < k {
                let coef = self.coef_[c];
                let s = self.intercept_[c];
                let j = 0;
                while j < d {
                    s += coef[j] * Xa.data[r * d + j];
                    j += 1;
                }
                out.push(s);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict(self, X) {
        return argmax_rows(self.decision_function(X), self.classes_);
    }

    public fn predict_proba(self, X) {
        return softmax_matrix(self.decision_function(X));
    }

    public fn clone(self) {
        return self._inherit_params(new RidgeClassifier());
    }
}

/// Weighted ridge solve with an unpenalised intercept.
fn ridge_solve(X, target: list, w: list, alpha: float, add_i: bool) -> list {
    let n = X.shape[0];
    let d = X.shape[1];
    let width = d;
    if add_i {
        width = d + 1;
    }
    let M = list();
    let i = 0;
    while i < width * width {
        M.push(0.0);
        i += 1;
    }
    let b = list();
    let c0 = 0;
    while c0 < width {
        b.push(0.0);
        c0 += 1;
    }
    let r = 0;
    while r < n {
        let base = r * d;
        let a = 0;
        while a < width {
            let xa = 1.0;
            if a < d {
                xa = X.data[base + a];
            }
            b[a] += w[r] * xa * target[r];
            let bb = 0;
            while bb < width {
                let xb = 1.0;
                if bb < d {
                    xb = X.data[base + bb];
                }
                M[a * width + bb] += w[r] * xa * xb;
                bb += 1;
            }
            a += 1;
        }
        r += 1;
    }
    let t = 0;
    while t < d {
        M[t * width + t] += alpha;
        t += 1;
    }
    M[0] += 1.0e-10;
    try {
        return list_of(ll.solve(new NDArray(list(width, width), M, "float"), u.from_list(b)));
    } catch (_e) {
        let t2 = 0;
        while t2 < width {
            M[t2 * width + t2] += 1.0e-6;
            t2 += 1;
        }
        return list_of(ll.solve(new NDArray(list(width, width), M, "float"), u.from_list(b)));
    }
    return list();
}

/// Classical perceptron (Rosenblatt).
public class Perceptron extends BaseClassifier {
    public let coef_: list;
    public let intercept_: list;

    fn new(alpha: float = 0.0001, max_iter: int = 1000, tol: float = 1.0e-3, shuffle: bool = true, random_state = null, fit_intercept: bool = true, class_weight = null) {
        self._init_clf("Perceptron");
        self._params = map(
            "alpha", alpha, "max_iter", max_iter, "tol", tol, "shuffle", shuffle,
            "random_state", random_state, "fit_intercept", fit_intercept,
            "class_weight", class_weight
        );
        self.coef_ = list();
        self.intercept_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("Perceptron.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        self._set_classes(ya);
        let k = self.n_classes_;
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(list_of(ya), idxmap);
        let cw = u.resolve_class_weight(self._params["class_weight"], list_of(ya), self.classes_);
        let sw = core.weights_or_ones("Perceptron.fit", sample_weight, n);
        let wts = list();
        let i = 0;
        while i < n {
            wts.push(sw[i] * cw[yi[i]]);
            i += 1;
        }
        let rng = new RandomState(self._params["random_state"]);
        let W = list();
        let c0 = 0;
        while c0 < k * d {
            W.push(0.0);
            c0 += 1;
        }
        let B = list();
        c0 = 0;
        while c0 < k {
            B.push(0.0);
            c0 += 1;
        }
        let it = 0;
        let converged = false;
        let order = list();
        c0 = 0;
        while c0 < n {
            order.push(c0);
            c0 += 1;
        }
        while it < int(self._params["max_iter"]) and not converged {
            if self._params["shuffle"] {
                order = rng.permutation(n);
            }
            let errors = 0;
            let s = 0;
            while s < n {
                let i2 = order[s];
                let base = i2 * d;
                let scores = list();
                let c = 0;
                while c < k {
                    let sc = B[c];
                    let j = 0;
                    while j < d {
                        sc += W[c * d + j] * Xa.data[base + j];
                        j += 1;
                    }
                    scores.push(sc);
                    c += 1;
                }
                let best = core.argmax_list(scores);
                if best != yi[i2] {
                    errors += 1;
                    let lr = float(self._params["alpha"]) * wts[i2];
                    let j2 = 0;
                    while j2 < d {
                        let xv = Xa.data[base + j2];
                        W[yi[i2] * d + j2] += lr * xv;
                        W[best * d + j2] -= lr * xv;
                        j2 += 1;
                    }
                    if self._params["fit_intercept"] {
                        B[yi[i2]] += lr;
                        B[best] -= lr;
                    }
                }
                s += 1;
            }
            it += 1;
            if errors <= int(float(n) * float(self._params["tol"])) {
                converged = true;
            }
        }
        let coefs = list();
        let intercepts = list();
        let c2 = 0;
        while c2 < k {
            let row = list();
            let j3 = 0;
            while j3 < d {
                row.push(W[c2 * d + j3]);
                j3 += 1;
            }
            coefs.push(row);
            intercepts.push(B[c2]);
            c2 += 1;
        }
        self.coef_ = coefs;
        self.intercept_ = intercepts;
        self.n_iter_ = it;
        self.converged_ = converged;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("Perceptron.decision_function", X);
        core.check_n_features("Perceptron.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = len(self.coef_);
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < k {
                let coef = self.coef_[c];
                let s = self.intercept_[c];
                let j = 0;
                while j < d {
                    s += coef[j] * Xa.data[r * d + j];
                    j += 1;
                }
                out.push(s);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict(self, X) {
        return argmax_rows(self.decision_function(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new Perceptron());
    }
}

/// Linear classifier trained by stochastic gradient descent on a chosen loss,
/// one-vs-rest for multiclass problems.
public class SGDClassifier extends BaseClassifier {
    public let coef_: list;
    public let intercept_: list;

    fn new(loss: string = "log_loss", penalty: string = "l2", alpha: float = 1.0e-4, eta0: float = 0.01, learning_rate: string = "invscaling", power_t: float = 0.25, max_iter: int = 1000, tol: float = 1.0e-3, shuffle: bool = true, random_state = null, fit_intercept: bool = true, class_weight = null) {
        self._init_clf("SGDClassifier");
        self._params = map(
            "loss", loss, "penalty", penalty, "alpha", alpha, "eta0", eta0,
            "learning_rate", learning_rate, "power_t", power_t,
            "max_iter", max_iter, "tol", tol, "shuffle", shuffle,
            "random_state", random_state, "fit_intercept", fit_intercept,
            "class_weight", class_weight
        );
        self.coef_ = list();
        self.intercept_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("SGDClassifier.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        self._set_classes(ya);
        let k = self.n_classes_;
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(list_of(ya), idxmap);
        let cw = u.resolve_class_weight(self._params["class_weight"], list_of(ya), self.classes_);
        let sw = core.weights_or_ones("SGDClassifier.fit", sample_weight, n);
        let wts = list();
        let i = 0;
        while i < n {
            wts.push(sw[i] * cw[yi[i]]);
            i += 1;
        }
        let rng = new RandomState(self._params["random_state"]);
        let coefs = list();
        let intercepts = list();
        // one binary problem per class (for k == 2 a single column suffices)
        let n_models = k;
        let c = 0;
        while c < n_models {
            let target = list();
            let r = 0;
            while r < n {
                if yi[r] == c {
                    target.push(1.0);
                } else {
                    target.push(-1.0);
                }
                r += 1;
            }
            let res = sgd_binary(Xa, target, wts, self._params, rng);
            let row = list();
            let j = 0;
            while j < d {
                row.push(res["coef"][j]);
                j += 1;
            }
            coefs.push(row);
            intercepts.push(res["intercept"]);
            c += 1;
        }
        self.coef_ = coefs;
        self.intercept_ = intercepts;
        self.n_iter_ = n_models;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("SGDClassifier.decision_function", X);
        core.check_n_features("SGDClassifier.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = len(self.coef_);
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < k {
                let coef = self.coef_[c];
                let s = self.intercept_[c];
                let j = 0;
                while j < d {
                    s += coef[j] * Xa.data[r * d + j];
                    j += 1;
                }
                out.push(s);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict_proba(self, X) {
        let S = self.decision_function(X);
        let loss = self._params["loss"];
        if loss == "log_loss" {
            if len(self.coef_) == 2 {
                return sigmoid_matrix(S);
            }
            return softmax_matrix(S);
        }
        // hinge / modified_huber: squash the one-vs-rest scores
        let n = S.shape[0];
        let k = S.shape[1];
        let out = list();
        let r = 0;
        while r < n {
            let row = list();
            let c = 0;
            while c < k {
                row.push(S.data[r * k + c]);
                c += 1;
            }
            let p = u.softmax_list(row);
            c = 0;
            while c < k {
                out.push(p[c]);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict(self, X) {
        return argmax_rows(self.decision_function(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new SGDClassifier());
    }
}

/// Binary SGD core shared by SGDClassifier / PassiveAggressive.
fn sgd_binary(X, target: list, w: list, p: map, rng) -> map {
    let n = X.shape[0];
    let d = X.shape[1];
    let beta = list();
    let i = 0;
    while i < d {
        beta.push(0.0);
        i += 1;
    }
    let icpt = 0.0;
    let alpha = float(p["alpha"]);
    let eta0 = float(p["eta0"]);
    let power_t = float(p["power_t"]);
    let lr_kind = p["learning_rate"];
    let loss = p["loss"];
    let penalty = p["penalty"];
    let t = 0;
    let it = 0;
    let converged = false;
    let prev = inf();
    let order = list();
    i = 0;
    while i < n {
        order.push(i);
        i += 1;
    }
    while it < int(p["max_iter"]) and not converged {
        if p["shuffle"] {
            order = rng.permutation(n);
        }
        let cost = 0.0;
        let s = 0;
        while s < n {
            let i2 = order[s];
            let base = i2 * d;
            let z = icpt;
            let c = 0;
            while c < d {
                z += beta[c] * X.data[base + c];
                c += 1;
            }
            let yv = target[i2];
            t += 1;
            let lr = eta0;
            if lr_kind == "invscaling" {
                lr = eta0 / u.pow_scalar(float(t), power_t);
            } else if lr_kind == "optimal" {
                lr = eta0 / (1.0 + alpha * eta0 * float(t));
            }
            let g = 0.0;
            let gy = 0.0;
            if loss == "log_loss" {
                let pr = u.sigmoid_scalar(z);
                let yy = 0.5 * (yv + 1.0);
                g = w[i2] * (pr - yy);
                gy = g;
                cost += w[i2] * (u.log_sigmoid(0.0 - z) * (1.0 - yy) - u.log_sigmoid(z) * yy) * -1.0;
            } else if loss == "hinge" {
                let margin = yv * z;
                if margin < 1.0 {
                    g = 0.0 - w[i2] * yv;
                    gy = g;
                    cost += w[i2] * (1.0 - margin);
                }
            } else {
                // modified_huber
                let margin = yv * z;
                if margin < 1.0 {
                    let q = 2.0 * (1.0 - margin);
                    g = 0.0 - w[i2] * yv * 2.0 * (1.0 - margin);
                    gy = g;
                    cost += w[i2] * min(1.0, q * q);
                }
            }
            let c2 = 0;
            while c2 < d {
                let gr = g * X.data[base + c2];
                if penalty == "l2" {
                    beta[c2] -= lr * (gr + alpha * beta[c2]);
                } else if penalty == "l1" {
                    beta[c2] -= lr * (gr + alpha * sign_val(beta[c2]));
                } else if penalty == "elasticnet" {
                    beta[c2] -= lr * (gr + alpha * (0.5 * sign_val(beta[c2]) + 0.5 * beta[c2]));
                } else {
                    beta[c2] -= lr * gr;
                }
                c2 += 1;
            }
            icpt -= lr * gy;
            s += 1;
        }
        it += 1;
        cost = cost / float(n);
        if abs(prev - cost) < float(p["tol"]) {
            converged = true;
        }
        prev = cost;
    }
    return map("coef", beta, "intercept", icpt, "n_iter", it, "converged", converged);
}

fn sign_val(v: float) -> float {
    if v > 0.0 {
        return 1.0;
    }
    if v < 0.0 {
        return -1.0;
    }
    return 0.0;
}

/// Passive-aggressive online learner (PA-II update rule).
public class PassiveAggressiveClassifier extends BaseClassifier {
    public let coef_: list;
    public let intercept_: list;

    fn new(C: float = 1.0, max_iter: int = 1000, tol: float = 1.0e-3, shuffle: bool = true, random_state = null, fit_intercept: bool = true, loss: string = "hinge", average: bool = false) {
        self._init_clf("PassiveAggressiveClassifier");
        self._params = map(
            "C", C, "max_iter", max_iter, "tol", tol, "shuffle", shuffle,
            "random_state", random_state, "fit_intercept", fit_intercept,
            "loss", loss, "average", average
        );
        self.coef_ = list();
        self.intercept_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("PassiveAggressiveClassifier.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        self._set_classes(ya);
        let k = self.n_classes_;
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(list_of(ya), idxmap);
        let rng = new RandomState(self._params["random_state"]);
        let C = float(self._params["C"]);
        let coefs = list();
        let intercepts = list();
        let c0 = 0;
        while c0 < k {
            let target = list();
            let r = 0;
            while r < n {
                if yi[r] == c0 {
                    target.push(1.0);
                } else {
                    target.push(-1.0);
                }
                r += 1;
            }
            let beta = list();
            let i = 0;
            while i < d {
                beta.push(0.0);
                i += 1;
            }
            let icpt = 0.0;
            let order = list();
            i = 0;
            while i < n {
                order.push(i);
                i += 1;
            }
            let it = 0;
            while it < int(self._params["max_iter"]) {
                if self._params["shuffle"] {
                    order = rng.permutation(n);
                }
                let errors = 0;
                let s = 0;
                while s < n {
                    let i2 = order[s];
                    let base = i2 * d;
                    let z = icpt;
                    let c = 0;
                    while c < d {
                        z += beta[c] * Xa.data[base + c];
                        c += 1;
                    }
                    let yv = target[i2];
                    let margin = yv * z;
                    let loss_v = 0.0;
                    if self._params["loss"] == "squared_hinge" {
                        loss_v = 1.0 - margin;
                        if loss_v > 0.0 {
                            loss_v = loss_v * loss_v;
                        } else {
                            loss_v = 0.0;
                        }
                    } else {
                        if margin < 1.0 {
                            loss_v = 1.0 - margin;
                        }
                    }
                    if loss_v > 0.0 {
                        errors += 1;
                        let norm = 0.0;
                        let j = 0;
                        while j < d {
                            let xv = Xa.data[base + j];
                            norm += xv * xv;
                            j += 1;
                        }
                        if self._params["fit_intercept"] {
                            norm += 1.0;
                        }
                        if norm > 0.0 {
                            let tau = loss_v / norm;
                            if tau > C {
                                tau = C;
                            }
                            j = 0;
                            while j < d {
                                beta[j] += tau * yv * Xa.data[base + j];
                                j += 1;
                            }
                            if self._params["fit_intercept"] {
                                icpt += tau * yv;
                            }
                        }
                    }
                    s += 1;
                }
                it += 1;
                if errors <= int(float(n) * float(self._params["tol"])) {
                    it = int(self._params["max_iter"]);
                }
            }
            coefs.push(beta);
            intercepts.push(icpt);
            c0 += 1;
        }
        self.coef_ = coefs;
        self.intercept_ = intercepts;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("PassiveAggressiveClassifier.decision_function", X);
        core.check_n_features("PassiveAggressiveClassifier.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = len(self.coef_);
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < k {
                let coef = self.coef_[c];
                let s = self.intercept_[c];
                let j = 0;
                while j < d {
                    s += coef[j] * Xa.data[r * d + j];
                    j += 1;
                }
                out.push(s);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict(self, X) {
        return argmax_rows(self.decision_function(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new PassiveAggressiveClassifier());
    }
}

// ===========================================================================
// 3. trees
// ===========================================================================

/// CART classification tree.
public class DecisionTreeClassifier extends BaseClassifier {
    public let tree_: map;
    public let feature_importances_: list;
    public let depth_: int;
    public let n_leaves_: int;

    fn new(max_depth = null, min_samples_split: int = 2, min_samples_leaf: int = 1, max_features = null, criterion: string = "gini", splitter: string = "best", class_weight = null, random_state = null) {
        self._init_clf("DecisionTreeClassifier");
        self._params = map(
            "max_depth", max_depth, "min_samples_split", min_samples_split,
            "min_samples_leaf", min_samples_leaf, "max_features", max_features,
            "criterion", criterion, "splitter", splitter,
            "class_weight", class_weight, "random_state", random_state
        );
        self.tree_ = map();
        self.feature_importances_ = list();
        self.depth_ = 0;
        self.n_leaves_ = 0;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("DecisionTreeClassifier.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        self._set_classes(ya);
        let k = self.n_classes_;
        let idxmap = u.build_class_index(self.classes_);
        let yv = list_of(ya);
        let yi = class_indices(yv, idxmap);
        let cw = u.resolve_class_weight(self._params["class_weight"], yv, self.classes_);
        let sw = core.weights_or_ones("DecisionTreeClassifier.fit", sample_weight, n);
        let w = list();
        let i = 0;
        while i < n {
            w.push(sw[i] * cw[yi[i]]);
            i += 1;
        }
        let rng = new RandomState(self._params["random_state"]);
        let p = clf_tree_params(self._params);
        let fk = resolve_max_feat(self._params["max_features"], d);
        let rows = list();
        i = 0;
        while i < n {
            rows.push(i);
            i += 1;
        }
        let arena = tr.build_classification_tree(Xa, yi, k, w, rows, p, rng, fk);
        self.tree_ = arena;
        self.feature_importances_ = tr.tree_importances_weighted(arena, Xa, yi, w, k, true, self._params["criterion"]);
        self.depth_ = tr.tree_depth(arena);
        self.n_leaves_ = tr.tree_n_leaves(arena);
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict_proba(self, X) {
        let Xa = core.check_X("DecisionTreeClassifier.predict_proba", X);
        core.check_n_features("DecisionTreeClassifier.predict_proba", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_classes_;
        let proba = self.tree_["proba"];
        let out = list();
        let r = 0;
        while r < n {
            let leaf = tr.tree_apply_row(self.tree_, u.row_list(Xa, r, d));
            let pr = proba[leaf];
            let c = 0;
            while c < k {
                out.push(pr[c]);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict(self, X) {
        let Xa = core.check_X("DecisionTreeClassifier.predict", X);
        core.check_n_features("DecisionTreeClassifier.predict", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let val = self.tree_["val"];
        let out = list();
        let r = 0;
        while r < n {
            let leaf = tr.tree_apply_row(self.tree_, u.row_list(Xa, r, d));
            out.push(self.classes_[int(val[leaf])]);
            r += 1;
        }
        return u.from_list(out);
    }

    public fn apply(self, X) {
        let Xa = core.check_X("DecisionTreeClassifier.apply", X);
        let d = Xa.shape[1];
        let out = list();
        let r = 0;
        while r < Xa.shape[0] {
            out.push(float(tr.tree_apply_row(self.tree_, u.row_list(Xa, r, d))));
            r += 1;
        }
        return u.from_list(out);
    }

    public fn get_depth(self) -> int {
        return self.depth_;
    }

    public fn clone(self) {
        return self._inherit_params(new DecisionTreeClassifier());
    }
}

/// Parameter pack for the classification tree builder.
fn clf_tree_params(p: map) -> map {
    let depth = 1000000;
    if p.has("max_depth") {
        if p["max_depth"] != null {
            depth = int(p["max_depth"]);
        }
    }
    let min_split = 2;
    if p.has("min_samples_split") {
        min_split = p["min_samples_split"];
    }
    let min_leaf = 1;
    if p.has("min_samples_leaf") {
        min_leaf = p["min_samples_leaf"];
    }
    let max_feat = null;
    if p.has("max_features") {
        max_feat = p["max_features"];
    }
    let crit = "gini";
    if p.has("criterion") {
        if p["criterion"] != null {
            crit = p["criterion"];
        }
    }
    let splitter = "best";
    if p.has("splitter") {
        if p["splitter"] != null {
            splitter = p["splitter"];
        }
    }
    return map(
        "max_depth", depth,
        "min_samples_split", min_split,
        "min_samples_leaf", min_leaf,
        "max_features", max_feat,
        "criterion", crit,
        "splitter", splitter,
        "max_thresholds", 64
    );
}

/// Resolve max_features into a count (null means "all").
fn resolve_max_feat(spec, d: int) {
    if spec == null {
        return null;
    }
    if type_of(spec) == "string" {
        if spec == "sqrt" {
            let k = int(sqrt(float(d)));
            if k < 1 {
                k = 1;
            }
            return k;
        }
        if spec == "log2" {
            let k2 = int(ln(float(d)) / ln(2.0));
            if k2 < 1 {
                k2 = 1;
            }
            return k2;
        }
        return null;
    }
    let v = float(spec);
    if v <= 0.0 {
        return null;
    }
    if v <= 1.0 {
        let k3 = int(v * float(d));
        if k3 < 1 {
            k3 = 1;
        }
        return k3;
    }
    return int(v);
}

/// Random forest for classification.
public class RandomForestClassifier extends BaseClassifier {
    public let estimators_: list;
    public let feature_importances_: list;

    fn new(n_estimators: int = 100, max_depth = null, min_samples_split: int = 2, min_samples_leaf: int = 1, max_features = "sqrt", bootstrap: bool = true, criterion: string = "gini", class_weight = null, random_state = null, warm_start: bool = false) {
        self._init_clf("RandomForestClassifier");
        self._params = map(
            "n_estimators", n_estimators, "max_depth", max_depth,
            "min_samples_split", min_samples_split, "min_samples_leaf", min_samples_leaf,
            "max_features", max_features, "bootstrap", bootstrap,
            "criterion", criterion, "class_weight", class_weight,
            "random_state", random_state, "warm_start", warm_start
        );
        self.estimators_ = list();
        self.feature_importances_ = list();
        self.importance_sums_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("RandomForestClassifier.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let warm = core.should_warm_start(self, d);
        let start = 0;
        if warm {
            start = len(self.estimators_);
        }
        self._set_classes(ya);
        let k = self.n_classes_;
        let yv = list_of(ya);
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(yv, idxmap);
        let cw = u.resolve_class_weight(self._params["class_weight"], yv, self.classes_);
        let sw = core.weights_or_ones("RandomForestClassifier.fit", sample_weight, n);
        let w = list();
        let i = 0;
        while i < n {
            w.push(sw[i] * cw[yi[i]]);
            i += 1;
        }
        let rng = new RandomState(core.warm_seed(self._params["random_state"], start));
        let p = clf_tree_params(self._params);
        let fk = resolve_max_feat(self._params["max_features"], d);
        let arenas = list();
        let importances = list();
        let c0 = 0;
        while c0 < d {
            importances.push(0.0);
            c0 += 1;
        }
        if warm {
            arenas = self.estimators_;
            let q0 = 0;
            while q0 < len(self.importance_sums_) {
                importances[q0] = self.importance_sums_[q0];
                q0 += 1;
            }
        }
        let t = start;
        while t < int(self._params["n_estimators"]) {
            let rows = list();
            let ww = list();
            if self._params["bootstrap"] {
                let idx = u.bootstrap_indices(n, rng);
                let q = 0;
                while q < n {
                    rows.push(idx[q]);
                    ww.push(w[idx[q]]);
                    q += 1;
                }
            } else {
                let q2 = 0;
                while q2 < n {
                    rows.push(q2);
                    ww.push(w[q2]);
                    q2 += 1;
                }
            }
            let arena = tr.build_classification_tree(Xa, yi, k, ww, rows, p, rng, fk);
            arenas.push(arena);
            let imp = tr.tree_importances_weighted(arena, Xa, yi, ww, k, true, self._params["criterion"]);
            let c1 = 0;
            while c1 < d {
                importances[c1] += imp[c1];
                c1 += 1;
            }
            t += 1;
        }
        let raw = list();
        let q1 = 0;
        while q1 < len(importances) {
            raw.push(importances[q1]);
            q1 += 1;
        }
        self.importance_sums_ = raw;
        let total = 0.0;
        let c2 = 0;
        while c2 < d {
            total += importances[c2];
            c2 += 1;
        }
        if total > 0.0 {
            c2 = 0;
            while c2 < d {
                importances[c2] = importances[c2] / total;
                c2 += 1;
            }
        }
        self.estimators_ = arenas;
        self.feature_importances_ = importances;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict_proba(self, X) {
        let Xa = core.check_X("RandomForestClassifier.predict_proba", X);
        core.check_n_features("RandomForestClassifier.predict_proba", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_classes_;
        let nt = len(self.estimators_);
        let acc = list();
        let i = 0;
        while i < n * k {
            acc.push(0.0);
            i += 1;
        }
        let t = 0;
        while t < nt {
            let arena = self.estimators_[t];
            let proba = arena["proba"];
            let r = 0;
            while r < n {
                let leaf = tr.tree_apply_row(arena, u.row_list(Xa, r, d));
                let pr = proba[leaf];
                let c = 0;
                while c < k {
                    acc[r * k + c] += pr[c];
                    c += 1;
                }
                r += 1;
            }
            t += 1;
        }
        if nt > 0 {
            let i2 = 0;
            while i2 < n * k {
                acc[i2] = acc[i2] / float(nt);
                i2 += 1;
            }
        }
        return new NDArray(list(n, k), acc, "float");
    }

    public fn predict(self, X) {
        return argmax_rows(self.predict_proba(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new RandomForestClassifier());
    }
}

/// Extremely randomised tree ensemble for classification.
public class ExtraTreesClassifier extends BaseClassifier {
    public let estimators_: list;
    public let feature_importances_: list;

    fn new(n_estimators: int = 100, max_depth = null, min_samples_split: int = 2, min_samples_leaf: int = 1, max_features = "sqrt", bootstrap: bool = false, class_weight = null, random_state = null, warm_start: bool = false) {
        self._init_clf("ExtraTreesClassifier");
        self._params = map(
            "n_estimators", n_estimators, "max_depth", max_depth,
            "min_samples_split", min_samples_split, "min_samples_leaf", min_samples_leaf,
            "max_features", max_features, "bootstrap", bootstrap,
            "class_weight", class_weight, "random_state", random_state,
            "warm_start", warm_start
        );
        self.estimators_ = list();
        self.feature_importances_ = list();
        self.importance_sums_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("ExtraTreesClassifier.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let warm = core.should_warm_start(self, d);
        let start = 0;
        if warm {
            start = len(self.estimators_);
        }
        self._set_classes(ya);
        let k = self.n_classes_;
        let yv = list_of(ya);
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(yv, idxmap);
        let cw = u.resolve_class_weight(self._params["class_weight"], yv, self.classes_);
        let sw = core.weights_or_ones("ExtraTreesClassifier.fit", sample_weight, n);
        let w = list();
        let i = 0;
        while i < n {
            w.push(sw[i] * cw[yi[i]]);
            i += 1;
        }
        let rng = new RandomState(core.warm_seed(self._params["random_state"], start));
        let p = clf_tree_params(self._params);
        p["splitter"] = "random";
        let fk = resolve_max_feat(self._params["max_features"], d);
        let arenas = list();
        let importances = list();
        let c0 = 0;
        while c0 < d {
            importances.push(0.0);
            c0 += 1;
        }
        if warm {
            arenas = self.estimators_;
            let q0 = 0;
            while q0 < len(self.importance_sums_) {
                importances[q0] = self.importance_sums_[q0];
                q0 += 1;
            }
        }
        let t = start;
        while t < int(self._params["n_estimators"]) {
            let rows = list();
            let ww = list();
            if self._params["bootstrap"] {
                let idx = u.bootstrap_indices(n, rng);
                let q = 0;
                while q < n {
                    rows.push(idx[q]);
                    ww.push(w[idx[q]]);
                    q += 1;
                }
            } else {
                let q2 = 0;
                while q2 < n {
                    rows.push(q2);
                    ww.push(w[q2]);
                    q2 += 1;
                }
            }
            let arena = tr.build_classification_tree(Xa, yi, k, ww, rows, p, rng, fk);
            arenas.push(arena);
            let imp = tr.tree_importances_weighted(arena, Xa, yi, ww, k, true, "gini");
            let c1 = 0;
            while c1 < d {
                importances[c1] += imp[c1];
                c1 += 1;
            }
            t += 1;
        }
        let raw = list();
        let q1 = 0;
        while q1 < len(importances) {
            raw.push(importances[q1]);
            q1 += 1;
        }
        self.importance_sums_ = raw;
        let total = 0.0;
        let c2 = 0;
        while c2 < d {
            total += importances[c2];
            c2 += 1;
        }
        if total > 0.0 {
            c2 = 0;
            while c2 < d {
                importances[c2] = importances[c2] / total;
                c2 += 1;
            }
        }
        self.estimators_ = arenas;
        self.feature_importances_ = importances;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict_proba(self, X) {
        let Xa = core.check_X("ExtraTreesClassifier.predict_proba", X);
        core.check_n_features("ExtraTreesClassifier.predict_proba", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_classes_;
        let nt = len(self.estimators_);
        let acc = list();
        let i = 0;
        while i < n * k {
            acc.push(0.0);
            i += 1;
        }
        let t = 0;
        while t < nt {
            let arena = self.estimators_[t];
            let proba = arena["proba"];
            let r = 0;
            while r < n {
                let leaf = tr.tree_apply_row(arena, u.row_list(Xa, r, d));
                let pr = proba[leaf];
                let c = 0;
                while c < k {
                    acc[r * k + c] += pr[c];
                    c += 1;
                }
                r += 1;
            }
            t += 1;
        }
        if nt > 0 {
            let i2 = 0;
            while i2 < n * k {
                acc[i2] = acc[i2] / float(nt);
                i2 += 1;
            }
        }
        return new NDArray(list(n, k), acc, "float");
    }

    public fn predict(self, X) {
        return argmax_rows(self.predict_proba(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new ExtraTreesClassifier());
    }
}

// ===========================================================================
// 4. boosting
// ===========================================================================

/// Gradient boosting for classification with multinomial deviance.
public class GradientBoostingClassifier extends BaseClassifier {
    public let estimators_: list;
    public let init_scores_: list;
    public let feature_importances_: list;
    public let train_loss_: list;

    fn new(n_estimators: int = 100, learning_rate: float = 0.1, max_depth: int = 3, min_samples_split: int = 2, min_samples_leaf: int = 1, subsample: float = 1.0, max_features = null, random_state = null, warm_start: bool = false) {
        self._init_clf("GradientBoostingClassifier");
        self._params = map(
            "n_estimators", n_estimators, "learning_rate", learning_rate,
            "max_depth", max_depth, "min_samples_split", min_samples_split,
            "min_samples_leaf", min_samples_leaf, "subsample", subsample,
            "max_features", max_features, "random_state", random_state,
            "warm_start", warm_start
        );
        self.estimators_ = list();
        self.init_scores_ = list();
        self.feature_importances_ = list();
        self.train_loss_ = list();
        self.importance_sums_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("GradientBoostingClassifier.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let warm = core.should_warm_start(self, d);
        let start = 0;
        if warm {
            start = len(self.estimators_);
        }
        self._set_classes(ya);
        let k = self.n_classes_;
        if k < 2 {
            throw "GradientBoostingClassifier.fit: need at least two classes";
        }
        let yv = list_of(ya);
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(yv, idxmap);
        let w = core.weights_or_ones("GradientBoostingClassifier.fit", sample_weight, n);
        let rng = new RandomState(core.warm_seed(self._params["random_state"], start));
        let lr = float(self._params["learning_rate"]);
        let sub = float(self._params["subsample"]);
        let p = map(
            "max_depth", int(self._params["max_depth"]),
            "min_samples_split", self._params["min_samples_split"],
            "min_samples_leaf", self._params["min_samples_leaf"],
            "max_features", self._params["max_features"],
            "criterion", "squared_error",
            "splitter", "best",
            "max_thresholds", 64
        );
        let fk = resolve_max_feat(self._params["max_features"], d);
        // initial scores from the class priors
        let counts = list();
        let c0 = 0;
        while c0 < k {
            counts.push(0.0);
            c0 += 1;
        }
        let i = 0;
        while i < n {
            counts[yi[i]] += w[i];
            i += 1;
        }
        let sw = 0.0;
        c0 = 0;
        while c0 < k {
            sw += counts[c0];
            c0 += 1;
        }
        let init = list();
        c0 = 0;
        while c0 < k {
            let pr = u.safe_div(counts[c0], sw, 1.0 / float(k));
            if pr <= 0.0 {
                pr = 1.0e-9;
            }
            init.push(ln(pr));
            c0 += 1;
        }
        if warm {
            init = self.init_scores_;
        }
        self.init_scores_ = init;
        let scores = list();
        let r0 = 0;
        while r0 < n * k {
            scores.push(init[r0 % k]);
            r0 += 1;
        }
        if warm {
            // replay the kept rounds so residuals continue where they stopped
            let rr = 0;
            while rr < len(self.estimators_) {
                let old_round = self.estimators_[rr];
                let q = 0;
                while q < n {
                    let c6 = 0;
                    while c6 < k {
                        let ar = old_round[c6];
                        scores[q * k + c6] += lr * ar["val"][tr.tree_apply_row(ar, u.row_list(Xa, q, d))];
                        c6 += 1;
                    }
                    q += 1;
                }
                rr += 1;
            }
        }
        let arenas = list();
        let importances = list();
        c0 = 0;
        while c0 < d {
            importances.push(0.0);
            c0 += 1;
        }
        let losses = list();
        if warm {
            arenas = self.estimators_;
            let q0 = 0;
            while q0 < len(self.importance_sums_) {
                importances[q0] = self.importance_sums_[q0];
                q0 += 1;
            }
            let l0 = 0;
            while l0 < len(self.train_loss_) {
                losses.push(self.train_loss_[l0]);
                l0 += 1;
            }
        }
        let all_rows = list();
        i = 0;
        while i < n {
            all_rows.push(i);
            i += 1;
        }
        let t = start;
        let ntrees = int(self._params["n_estimators"]);
        while t < ntrees {
            // probabilities from the current scores
            let P = list();
            r0 = 0;
            while r0 < n {
                let row = list();
                let c1 = 0;
                while c1 < k {
                    row.push(scores[r0 * k + c1]);
                    c1 += 1;
                }
                let pr = u.softmax_list(row);
                c1 = 0;
                while c1 < k {
                    P.push(pr[c1]);
                    c1 += 1;
                }
                r0 += 1;
            }
            let round_trees = list();
            let c2 = 0;
            while c2 < k {
                let resid = list();
                r0 = 0;
                while r0 < n {
                    let yv2 = 0.0;
                    if yi[r0] == c2 {
                        yv2 = 1.0;
                    }
                    resid.push(yv2 - P[r0 * k + c2]);
                    r0 += 1;
                }
                let rows = all_rows;
                let ww = w;
                if sub < 1.0 {
                    let m = int(float(n) * sub);
                    if m < 1 {
                        m = 1;
                    }
                    rows = rng.sample_indices(n, m);
                    ww = list();
                    let q = 0;
                    while q < len(rows) {
                        ww.push(w[rows[q]]);
                        q += 1;
                    }
                }
                let arena = tr.build_regression_tree(Xa, resid, ww, rows, p, rng, fk);
                let val = arena["val"];
                let feat = arena["feat"];
                let sums = list();
                let denoms = list();
                let node = 0;
                while node < len(feat) {
                    sums.push(0.0);
                    denoms.push(0.0);
                    node += 1;
                }
                r0 = 0;
                while r0 < n {
                    let leaf = tr.tree_apply_row(arena, u.row_list(Xa, r0, d));
                    let pc = P[r0 * k + c2];
                    sums[leaf] += w[r0] * resid[r0];
                    denoms[leaf] += w[r0] * pc * (1.0 - pc);
                    r0 += 1;
                }
                node = 0;
                while node < len(feat) {
                    if feat[node] < 0 {
                        let den = denoms[node];
                        if den > 1.0e-12 {
                            val[node] = sums[node] / den;
                        } else {
                            val[node] = 0.0;
                        }
                    }
                    node += 1;
                }
                round_trees.push(arena);
                let imp = tr.tree_importances_weighted(arena, Xa, resid, w, 0, false, "squared_error");
                let c3 = 0;
                while c3 < d {
                    importances[c3] += imp[c3];
                    c3 += 1;
                }
                c2 += 1;
            }
            arenas.push(round_trees);
            // update the scores
            r0 = 0;
            while r0 < n {
                let c4 = 0;
                while c4 < k {
                    let arena2 = round_trees[c4];
                    let leaf = tr.tree_apply_row(arena2, u.row_list(Xa, r0, d));
                    scores[r0 * k + c4] += lr * arena2["val"][leaf];
                    c4 += 1;
                }
                r0 += 1;
            }
            losses.push(multiclass_logloss(yi, scores, k, n, w));
            t += 1;
        }
        let raw = list();
        let q1 = 0;
        while q1 < len(importances) {
            raw.push(importances[q1]);
            q1 += 1;
        }
        self.importance_sums_ = raw;
        let total = 0.0;
        let c5 = 0;
        while c5 < d {
            total += importances[c5];
            c5 += 1;
        }
        if total > 0.0 {
            c5 = 0;
            while c5 < d {
                importances[c5] = importances[c5] / total;
                c5 += 1;
            }
        }
        self.estimators_ = arenas;
        self.feature_importances_ = importances;
        self.train_loss_ = losses;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("GradientBoostingClassifier.decision_function", X);
        core.check_n_features("GradientBoostingClassifier.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_classes_;
        let lr = float(self._params["learning_rate"]);
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < k {
                out.push(self.init_scores_[c]);
                c += 1;
            }
            r += 1;
        }
        let t = 0;
        while t < len(self.estimators_) {
            let round_trees = self.estimators_[t];
            let r2 = 0;
            while r2 < n {
                let row = u.row_list(Xa, r2, d);
                let c2 = 0;
                while c2 < k {
                    let arena = round_trees[c2];
                    out[r2 * k + c2] += lr * arena["val"][tr.tree_apply_row(arena, row)];
                    c2 += 1;
                }
                r2 += 1;
            }
            t += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict_proba(self, X) {
        return softmax_matrix(self.decision_function(X));
    }

    public fn predict(self, X) {
        return argmax_rows(self.predict_proba(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new GradientBoostingClassifier());
    }
}

fn multiclass_logloss(yi: list, scores: list, k: int, n: int, w: list) -> float {
    let s = 0.0;
    let sw = 0.0;
    let i = 0;
    while i < n {
        let row = list();
        let c = 0;
        while c < k {
            row.push(scores[i * k + c]);
            c += 1;
        }
        let lse = u.log_sum_exp(row);
        s -= w[i] * (scores[i * k + yi[i]] - lse);
        sw += w[i];
        i += 1;
    }
    return u.safe_div(s, sw);
}

/// AdaBoost with the SAMME multi-class rule and decision stumps.
public class AdaBoostClassifier extends BaseClassifier {
    public let estimators_: list;
    public let estimator_weights_: list;
    public let feature_importances_: list;

    fn new(n_estimators: int = 50, learning_rate: float = 1.0, max_depth: int = 1, algorithm: string = "SAMME", random_state = null) {
        self._init_clf("AdaBoostClassifier");
        self._params = map(
            "n_estimators", n_estimators, "learning_rate", learning_rate,
            "max_depth", max_depth, "algorithm", algorithm, "random_state", random_state
        );
        self.estimators_ = list();
        self.estimator_weights_ = list();
        self.feature_importances_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("AdaBoostClassifier.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        self._set_classes(ya);
        let k = self.n_classes_;
        if k < 2 {
            throw "AdaBoostClassifier.fit: need at least two classes";
        }
        let yv = list_of(ya);
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(yv, idxmap);
        let sw0 = core.weights_or_ones("AdaBoostClassifier.fit", sample_weight, n);
        let w = list();
        let tot0 = 0.0;
        let i = 0;
        while i < n {
            tot0 += sw0[i];
            i += 1;
        }
        i = 0;
        while i < n {
            w.push(sw0[i] / tot0);
            i += 1;
        }
        let rng = new RandomState(self._params["random_state"]);
        let p = map(
            "max_depth", int(self._params["max_depth"]),
            "min_samples_split", 2,
            "min_samples_leaf", 1,
            "max_features", null,
            "criterion", "gini",
            "splitter", "best",
            "max_thresholds", 64
        );
        let rows = list();
        i = 0;
        while i < n {
            rows.push(i);
            i += 1;
        }
        let arenas = list();
        let weights = list();
        let importances = list();
        let c0 = 0;
        while c0 < d {
            importances.push(0.0);
            c0 += 1;
        }
        let lr = float(self._params["learning_rate"]);
        let t = 0;
        while t < int(self._params["n_estimators"]) {
            let arena = tr.build_classification_tree(Xa, yi, k, w, rows, p, rng, null);
            let val = arena["val"];
            let err = 0.0;
            i = 0;
            while i < n {
                let leaf = tr.tree_apply_row(arena, u.row_list(Xa, i, d));
                if int(val[leaf]) != yi[i] {
                    err += w[i];
                }
                i += 1;
            }
            if err >= 1.0 - 1.0 / float(k) {
                err = 1.0 - 1.0 / float(k) - 1.0e-9;
            }
            if err <= 1.0e-12 {
                err = 1.0e-12;
            }
            let alpha = lr * (ln((1.0 - err) / err) + ln(float(k - 1)));
            arenas.push(arena);
            weights.push(alpha);
            let imp = tr.tree_importances_weighted(arena, Xa, yi, w, k, true, "gini");
            let c1 = 0;
            while c1 < d {
                importances[c1] += imp[c1] * alpha;
                c1 += 1;
            }
            let neww = list();
            let total = 0.0;
            i = 0;
            while i < n {
                let leaf = tr.tree_apply_row(arena, u.row_list(Xa, i, d));
                let nv = w[i];
                if int(val[leaf]) != yi[i] {
                    nv = w[i] * exp(alpha);
                }
                neww.push(nv);
                total += nv;
                i += 1;
            }
            if total > 0.0 {
                i = 0;
                while i < n {
                    w[i] = neww[i] / total;
                    i += 1;
                }
            }
            t += 1;
            if err <= 1.0e-12 {
                t = int(self._params["n_estimators"]);
            }
        }
        let total_imp = 0.0;
        let c2 = 0;
        while c2 < d {
            total_imp += importances[c2];
            c2 += 1;
        }
        if total_imp > 0.0 {
            c2 = 0;
            while c2 < d {
                importances[c2] = importances[c2] / total_imp;
                c2 += 1;
            }
        }
        self.estimators_ = arenas;
        self.estimator_weights_ = weights;
        self.feature_importances_ = importances;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("AdaBoostClassifier.decision_function", X);
        core.check_n_features("AdaBoostClassifier.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_classes_;
        let out = list();
        let i = 0;
        while i < n * k {
            out.push(0.0);
            i += 1;
        }
        let t = 0;
        while t < len(self.estimators_) {
            let arena = self.estimators_[t];
            let val = arena["val"];
            let a = self.estimator_weights_[t];
            let r = 0;
            while r < n {
                let leaf = tr.tree_apply_row(arena, u.row_list(Xa, r, d));
                out[r * k + int(val[leaf])] += a;
                r += 1;
            }
            t += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict_proba(self, X) {
        return softmax_matrix(self.decision_function(X));
    }

    public fn predict(self, X) {
        return argmax_rows(self.decision_function(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new AdaBoostClassifier());
    }
}

/// Histogram gradient boosting for classification.
public class HistGradientBoostingClassifier extends BaseClassifier {
    public let estimators_: list;
    public let bin_edges_: list;
    public let init_scores_: list;
    public let feature_importances_: list;

    fn new(max_iter: int = 100, learning_rate: float = 0.1, max_depth = null, min_samples_leaf: int = 20, l2_regularization: float = 0.0, max_bins: int = 255, early_stopping: bool = false, validation_fraction: float = 0.1, n_iter_no_change: int = 10, random_state = null) {
        self._init_clf("HistGradientBoostingClassifier");
        self._params = map(
            "max_iter", max_iter, "learning_rate", learning_rate,
            "max_depth", max_depth, "min_samples_leaf", min_samples_leaf,
            "l2_regularization", l2_regularization, "max_bins", max_bins,
            "early_stopping", early_stopping, "validation_fraction", validation_fraction,
            "n_iter_no_change", n_iter_no_change, "random_state", random_state
        );
        self.estimators_ = list();
        self.bin_edges_ = list();
        self.init_scores_ = list();
        self.feature_importances_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("HistGradientBoostingClassifier.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        self._set_classes(ya);
        let k = self.n_classes_;
        let yv = list_of(ya);
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(yv, idxmap);
        let w = core.weights_or_ones("HistGradientBoostingClassifier.fit", sample_weight, n);
        let rng = new RandomState(self._params["random_state"]);
        // bin
        let nbins = int(self._params["max_bins"]);
        let edges_all = list();
        let flat = list();
        let i0 = 0;
        while i0 < n * d {
            flat.push(0.0);
            i0 += 1;
        }
        let c = 0;
        while c < d {
            let col = list();
            let r = 0;
            while r < n {
                col.push(Xa.data[r * d + c]);
                r += 1;
            }
            let sorted = u.sort_floats(col);
            let uniq = u.unique_floats(sorted);
            let edges = list();
            if len(uniq) <= nbins {
                let q = 0;
                while q < len(uniq) {
                    edges.push(uniq[q]);
                    q += 1;
                }
            } else {
                let q2 = 0;
                while q2 < nbins {
                    edges.push(quantile_sorted(sorted, 100.0 * float(q2) / float(nbins - 1)));
                    q2 += 1;
                }
            }
            edges_all.push(edges);
            r = 0;
            while r < n {
                flat[r * d + c] = float(bin_pos(edges, col[r]));
                r += 1;
            }
            c += 1;
        }
        let Xb = new NDArray(list(n, d), flat, "float");
        self.bin_edges_ = edges_all;
        let counts = list();
        let c0 = 0;
        while c0 < k {
            counts.push(0.0);
            c0 += 1;
        }
        let i = 0;
        while i < n {
            counts[yi[i]] += w[i];
            i += 1;
        }
        let sw = 0.0;
        c0 = 0;
        while c0 < k {
            sw += counts[c0];
            c0 += 1;
        }
        let init = list();
        c0 = 0;
        while c0 < k {
            let pr = u.safe_div(counts[c0], sw, 1.0 / float(k));
            if pr <= 0.0 {
                pr = 1.0e-9;
            }
            init.push(ln(pr));
            c0 += 1;
        }
        self.init_scores_ = init;
        let scores = list();
        let r0 = 0;
        while r0 < n * k {
            scores.push(init[r0 % k]);
            r0 += 1;
        }
        let max_depth = self._params["max_depth"];
        if max_depth == null {
            max_depth = 8;
        }
        let p = map(
            "max_depth", int(max_depth),
            "min_samples_split", 2,
            "min_samples_leaf", self._params["min_samples_leaf"],
            "max_features", null,
            "criterion", "squared_error",
            "splitter", "best",
            "max_thresholds", 64
        );
        let rows = list();
        i = 0;
        while i < n {
            rows.push(i);
            i += 1;
        }
        let arenas = list();
        let importances = list();
        c0 = 0;
        while c0 < d {
            importances.push(0.0);
            c0 += 1;
        }
        let lr = float(self._params["learning_rate"]);
        let l2 = float(self._params["l2_regularization"]);
        let t = 0;
        while t < int(self._params["max_iter"]) {
            let P = list();
            r0 = 0;
            while r0 < n {
                let row = list();
                let c1 = 0;
                while c1 < k {
                    row.push(scores[r0 * k + c1]);
                    c1 += 1;
                }
                let pr = u.softmax_list(row);
                c1 = 0;
                while c1 < k {
                    P.push(pr[c1]);
                    c1 += 1;
                }
                r0 += 1;
            }
            let round_trees = list();
            let c2 = 0;
            while c2 < k {
                let resid = list();
                r0 = 0;
                while r0 < n {
                    let target = 0.0;
                    if yi[r0] == c2 {
                        target = 1.0;
                    }
                    resid.push(target - P[r0 * k + c2]);
                    r0 += 1;
                }
                let arena = tr.build_regression_tree(Xb, resid, w, rows, p, rng, null);
                let val = arena["val"];
                let feat = arena["feat"];
                let sums = list();
                let denoms = list();
                let node = 0;
                while node < len(feat) {
                    sums.push(0.0);
                    denoms.push(0.0);
                    node += 1;
                }
                r0 = 0;
                while r0 < n {
                    let leaf = tr.tree_apply_row(arena, u.row_list(Xb, r0, d));
                    let pc = P[r0 * k + c2];
                    sums[leaf] += w[r0] * resid[r0];
                    denoms[leaf] += w[r0] * pc * (1.0 - pc);
                    r0 += 1;
                }
                node = 0;
                while node < len(feat) {
                    if feat[node] < 0 {
                        let den = denoms[node] + l2;
                        if den > 1.0e-12 {
                            val[node] = sums[node] / den;
                        } else {
                            val[node] = 0.0;
                        }
                    }
                    node += 1;
                }
                round_trees.push(arena);
                let imp = tr.tree_importances_weighted(arena, Xb, resid, w, 0, false, "squared_error");
                let c3 = 0;
                while c3 < d {
                    importances[c3] += imp[c3];
                    c3 += 1;
                }
                c2 += 1;
            }
            arenas.push(round_trees);
            r0 = 0;
            while r0 < n {
                let row = u.row_list(Xb, r0, d);
                let c4 = 0;
                while c4 < k {
                    let arena2 = round_trees[c4];
                    scores[r0 * k + c4] += lr * arena2["val"][tr.tree_apply_row(arena2, row)];
                    c4 += 1;
                }
                r0 += 1;
            }
            t += 1;
        }
        let total = 0.0;
        let c5 = 0;
        while c5 < d {
            total += importances[c5];
            c5 += 1;
        }
        if total > 0.0 {
            c5 = 0;
            while c5 < d {
                importances[c5] = importances[c5] / total;
                c5 += 1;
            }
        }
        self.estimators_ = arenas;
        self.feature_importances_ = importances;
        self.n_iter_ = t;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("HistGradientBoostingClassifier.decision_function", X);
        core.check_n_features("HistGradientBoostingClassifier.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_classes_;
        let lr = float(self._params["learning_rate"]);
        let binned = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < d {
                binned.push(float(bin_pos(self.bin_edges_[c], Xa.data[r * d + c])));
                c += 1;
            }
            r += 1;
        }
        let Xb = new NDArray(list(n, d), binned, "float");
        let out = list();
        r = 0;
        while r < n {
            let c2 = 0;
            while c2 < k {
                out.push(self.init_scores_[c2]);
                c2 += 1;
            }
            r += 1;
        }
        let t = 0;
        while t < len(self.estimators_) {
            let round_trees = self.estimators_[t];
            let r2 = 0;
            while r2 < n {
                let row = u.row_list(Xb, r2, d);
                let c3 = 0;
                while c3 < k {
                    let arena = round_trees[c3];
                    out[r2 * k + c3] += lr * arena["val"][tr.tree_apply_row(arena, row)];
                    c3 += 1;
                }
                r2 += 1;
            }
            t += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict_proba(self, X) {
        return softmax_matrix(self.decision_function(X));
    }

    public fn predict(self, X) {
        return argmax_rows(self.predict_proba(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new HistGradientBoostingClassifier());
    }
}

fn quantile_sorted(sorted: list, q: float) -> float {
    let n = len(sorted);
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = (q / 100.0) * float(n - 1);
    let lo = int(pos);
    if lo >= n - 1 {
        return sorted[n - 1];
    }
    return sorted[lo] + (pos - float(lo)) * (sorted[lo + 1] - sorted[lo]);
}

fn bin_pos(edges: list, v: float) -> int {
    let hi = len(edges) - 1;
    if hi < 0 {
        return 0;
    }
    if v <= edges[0] {
        return 0;
    }
    if v >= edges[hi] {
        return hi;
    }
    let lo = 0;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if edges[mid] <= v {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// ===========================================================================
// 5. nearest neighbours
// ===========================================================================

/// k-nearest-neighbour classifier.
public class KNeighborsClassifier extends BaseClassifier {
    public let X_train_: NDArray;
    public let y_train_: list;

    fn new(n_neighbors: int = 5, weights: string = "uniform", metric: string = "euclidean", p: float = 2.0) {
        self._init_clf("KNeighborsClassifier");
        self._params = map("n_neighbors", n_neighbors, "weights", weights, "metric", metric, "p", p);
        self.X_train_ = null;
        self.y_train_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("KNeighborsClassifier.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        self._set_classes(ya);
        self.X_train_ = u.clone_array(Xa);
        let idxmap = u.build_class_index(self.classes_);
        self.y_train_ = class_indices(list_of(ya), idxmap);
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn predict_proba(self, X) {
        let Xa = core.check_X("KNeighborsClassifier.predict_proba", X);
        core.check_n_features("KNeighborsClassifier.predict_proba", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_classes_;
        let nn = int(self._params["n_neighbors"]);
        let weighted = self._params["weights"] == "distance";
        let metric = self._params["metric"];
        let pval = float(self._params["p"]);
        let m = len(self.y_train_);
        let out = list();
        let i = 0;
        while i < n * k {
            out.push(0.0);
            i += 1;
        }
        let r = 0;
        while r < n {
            let row = u.row_list(Xa, r, d);
            let dist = list();
            let j = 0;
            while j < m {
                dist.push(neighbor_distance(row, u.row_list(self.X_train_, j, d), metric, pval));
                j += 1;
            }
            let order = u.argsort_floats(dist, false);
            let wsum = 0.0;
            let t = 0;
            while t < nn and t < m {
                let jj = order[t];
                let w = 1.0;
                if weighted {
                    let dv = dist[jj];
                    if dv > 0.0 {
                        w = 1.0 / dv;
                    } else {
                        w = 1.0e12;
                    }
                }
                out[r * k + self.y_train_[jj]] += w;
                wsum += w;
                t += 1;
            }
            if wsum > 0.0 {
                let c = 0;
                while c < k {
                    out[r * k + c] = out[r * k + c] / wsum;
                    c += 1;
                }
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict(self, X) {
        return argmax_rows(self.predict_proba(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new KNeighborsClassifier());
    }
}

fn neighbor_distance(a: list, b: list, metric: string, p: float) -> float {
    if metric == "euclidean" {
        return u.euclidean(a, b);
    }
    if metric == "manhattan" {
        return u.manhattan(a, b);
    }
    if metric == "chebyshev" {
        return u.chebyshev(a, b);
    }
    if metric == "cosine" {
        return u.cosine_distance(a, b);
    }
    if metric == "minkowski" {
        return u.minkowski(a, b, p);
    }
    return u.distance(a, b, metric);
}

// ===========================================================================
// 6. support vector machines
// ===========================================================================

/// C-support vector classifier with a kernel, solved by SMO (one-vs-rest for
/// more than two classes).
public class SVC extends BaseClassifier {
    public let X_train_: NDArray;
    public let support_indices_: list;
    public let dual_coef_: list;
    public let intercept_: list;
    public let n_support_: list;
    public let _gamma: float;

    fn new(C: float = 1.0, kernel: string = "rbf", degree: int = 3, gamma = "scale", coef0: float = 0.0, tol: float = 1.0e-3, max_iter: int = -1, probability: bool = true, class_weight = null, random_state = null) {
        self._init_clf("SVC");
        self._params = map(
            "C", C, "kernel", kernel, "degree", degree, "gamma", gamma,
            "coef0", coef0, "tol", tol, "max_iter", max_iter,
            "probability", probability, "class_weight", class_weight,
            "random_state", random_state
        );
        self.X_train_ = null;
        self.support_indices_ = list();
        self.dual_coef_ = list();
        self.intercept_ = list();
        self.n_support_ = list();
        self._gamma = 1.0;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("SVC.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        self._set_classes(ya);
        let k = self.n_classes_;
        if k < 2 {
            throw "SVC.fit: need at least two classes";
        }
        let yv = list_of(ya);
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(yv, idxmap);
        let gamma = self._params["gamma"];
        let g = 0.0;
        if gamma == "scale" {
            g = u.compute_gamma_scale(Xa);
        } else if gamma == "auto" {
            g = 1.0 / float(d);
        } else {
            g = float(gamma);
        }
        self._gamma = g;
        let kind = self._params["kernel"];
        let K = u.kernel_matrix(Xa, null, kind, g, float(self._params["coef0"]), int(self._params["degree"]));
        let C = float(self._params["C"]);
        let cw = u.resolve_class_weight(self._params["class_weight"], yv, self.classes_);
        let sw = core.weights_or_ones("SVC.fit", sample_weight, n);
        let wts = list();
        let i = 0;
        while i < n {
            wts.push(sw[i] * cw[yi[i]]);
            i += 1;
        }
        let all_coef = list();
        let all_b = list();
        let all_sv = list();
        // one-vs-rest binary problems
        let c = 0;
        while c < k {
            let t = list();
            let r = 0;
            while r < n {
                if yi[r] == c {
                    t.push(1.0);
                } else {
                    t.push(-1.0);
                }
                r += 1;
            }
            let res = smo_binary(K, t, wts, C, float(self._params["tol"]), int(self._params["max_iter"]));
            all_coef.push(res["alpha"]);
            all_b.push(res["b"]);
            all_sv.push(res["sv"]);
            c += 1;
        }
        self.dual_coef_ = all_coef;
        self.intercept_ = all_b;
        self.support_indices_ = all_sv;
        self.X_train_ = u.clone_array(Xa);
        let ns = list();
        c = 0;
        while c < k {
            ns.push(float(len(all_sv[c])));
            c += 1;
        }
        self.n_support_ = ns;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("SVC.decision_function", X);
        core.check_n_features("SVC.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_classes_;
        let kind = self._params["kernel"];
        let g = self._gamma;
        let out = list();
        let i = 0;
        while i < n * k {
            out.push(0.0);
            i += 1;
        }
        let r = 0;
        while r < n {
            let row = u.row_list(Xa, r, d);
            let c = 0;
            while c < k {
                let coefs = self.dual_coef_[c];
                let svidx = self.support_indices_[c];
                let s = self.intercept_[c];
                let t = 0;
                while t < len(svidx) {
                    let svrow = u.row_list(self.X_train_, svidx[t], d);
                    s += coefs[t] * u.kernel(row, svrow, kind, g, float(self._params["coef0"]), int(self._params["degree"]));
                    t += 1;
                }
                out[r * k + c] = s;
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict_proba(self, X) {
        return softmax_matrix(self.decision_function(X));
    }

    public fn predict(self, X) {
        return argmax_rows(self.decision_function(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new SVC());
    }
}

/// SMO for the binary C-SVC dual (Platt's sequential minimal optimisation).
fn smo_binary(K, t: list, w: list, C: float, tol: float, max_iter: int) -> map {
    let _ = w;
    let n = len(t);
    let alpha = list();
    let i = 0;
    while i < n {
        alpha.push(0.0);
        i += 1;
    }
    let b = 0.0;
    let _iters = 0;
    if max_iter < 0 {
        max_iter = 100;
    }
    let passes = 0;
    let it = 0;
    while passes < 3 and it < max_iter * n {
        let changed = 0;
        let i1 = 0;
        while i1 < n {
            let E1 = smo_error(K, alpha, t, b, i1, n) - t[i1];
            let r1 = t[i1] * E1;
            let viol = false;
            if r1 < -tol {
                if alpha[i1] < C {
                    viol = true;
                }
            } else if r1 > tol {
                if alpha[i1] > 0.0 {
                    viol = true;
                }
            }
            if viol {
                // pick the partner with the largest |E1 - E2|
                let i2 = -1;
                let maxdiff = -1.0;
                let j = 0;
                while j < n {
                    if j != i1 {
                        let E2 = smo_error(K, alpha, t, b, j, n) - t[j];
                        let diff = abs(E1 - E2);
                        if diff > maxdiff {
                            maxdiff = diff;
                            i2 = j;
                        }
                    }
                    j += 1;
                }
                if i2 >= 0 {
                    let E2 = smo_error(K, alpha, t, b, i2, n) - t[i2];
                    let a1_old = alpha[i1];
                    let a2_old = alpha[i2];
                    let y1 = t[i1];
                    let y2 = t[i2];
                    let _s = y1 * y2;
                    let k11 = K.data[i1 * n + i1];
                    let k22 = K.data[i2 * n + i2];
                    let k12 = K.data[i1 * n + i2];
                    let eta = k11 + k22 - 2.0 * k12;
                    if eta > 0.0 {
                        let mut_a2 = a2_old + y2 * (E1 - E2) / eta;
                        let lo = 0.0;
                        let hi = 0.0;
                        if y1 != y2 {
                            lo = max_f(0.0, a2_old - a1_old);
                            hi = min_f(C, C + a2_old - a1_old);
                        } else {
                            lo = max_f(0.0, a2_old + a1_old - C);
                            hi = min_f(C, a2_old + a1_old);
                        }
                        if mut_a2 > hi {
                            mut_a2 = hi;
                        }
                        if mut_a2 < lo {
                            mut_a2 = lo;
                        }
                        if abs(mut_a2 - a2_old) > 1.0e-10 {
                            alpha[i2] = mut_a2;
                            alpha[i1] = a1_old + y1 * y2 * (a2_old - mut_a2);
                            let b1 = b - E1 - y1 * (alpha[i1] - a1_old) * k11 - y2 * (alpha[i2] - a2_old) * k12;
                            let b2 = b - E2 - y1 * (alpha[i1] - a1_old) * k12 - y2 * (alpha[i2] - a2_old) * k22;
                            if alpha[i1] > 0.0 and alpha[i1] < C {
                                b = b1;
                            } else if alpha[i2] > 0.0 and alpha[i2] < C {
                                b = b2;
                            } else {
                                b = 0.5 * (b1 + b2);
                            }
                            changed += 1;
                        }
                    }
                }
            }
            i1 += 1;
        }
        it += 1;
        if changed == 0 {
            passes += 1;
        } else {
            passes = 0;
        }
    }
    let sv = list();
    let coefs = list();
    i = 0;
    while i < n {
        if alpha[i] > 1.0e-8 {
            sv.push(i);
            coefs.push(alpha[i] * t[i]);
        }
        i += 1;
    }
    return map("alpha", coefs, "b", b, "sv", sv, "n_iter", it);
}

fn smo_error(K, alpha: list, t: list, b: float, i: int, n: int) -> float {
    let s = b;
    let j = 0;
    while j < n {
        if alpha[j] != 0.0 {
            s += alpha[j] * t[j] * K.data[i * n + j];
        }
        j += 1;
    }
    return s;
}

fn max_f(a: float, b: float) -> float {
    if a > b {
        return a;
    }
    return b;
}

fn min_f(a: float, b: float) -> float {
    if a < b {
        return a;
    }
    return b;
}

/// Linear support vector machine (hinge loss + L2, trained with Pegasos).
public class LinearSVC extends BaseClassifier {
    public let coef_: list;
    public let intercept_: list;

    fn new(C: float = 1.0, loss: string = "hinge", penalty: string = "l2", max_iter: int = 1000, tol: float = 1.0e-4, fit_intercept: bool = true, class_weight = null, random_state = null) {
        self._init_clf("LinearSVC");
        self._params = map(
            "C", C, "loss", loss, "penalty", penalty, "max_iter", max_iter,
            "tol", tol, "fit_intercept", fit_intercept,
            "class_weight", class_weight, "random_state", random_state
        );
        self.coef_ = list();
        self.intercept_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("LinearSVC.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        self._set_classes(ya);
        let k = self.n_classes_;
        let yv = list_of(ya);
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(yv, idxmap);
        let cw = u.resolve_class_weight(self._params["class_weight"], yv, self.classes_);
        let sw = core.weights_or_ones("LinearSVC.fit", sample_weight, n);
        let wts = list();
        let i = 0;
        while i < n {
            wts.push(sw[i] * cw[yi[i]]);
            i += 1;
        }
        let rng = new RandomState(self._params["random_state"]);
        let C = float(self._params["C"]);
        let lam = 0.0;
        if C > 0.0 {
            lam = 1.0 / (C * float(n));
        }
        let coefs = list();
        let intercepts = list();
        let c0 = 0;
        while c0 < k {
            let target = list();
            let r = 0;
            while r < n {
                if yi[r] == c0 {
                    target.push(1.0);
                } else {
                    target.push(-1.0);
                }
                r += 1;
            }
            // Pegasos with averaging
            let beta = list();
            let j = 0;
            while j < d {
                beta.push(0.0);
                j += 1;
            }
            let icpt = 0.0;
            let t = 0;
            let it = 0;
            let order = list();
            j = 0;
            while j < n {
                order.push(j);
                j += 1;
            }
            let prev = inf();
            while it < int(self._params["max_iter"]) {
                order = rng.permutation(n);
                let s = 0;
                while s < n {
                    let i2 = order[s];
                    t += 1;
                    let eta = 1.0 / (lam * float(t));
                    let base = i2 * d;
                    let z = icpt;
                    let j2 = 0;
                    while j2 < d {
                        z += beta[j2] * Xa.data[base + j2];
                        j2 += 1;
                    }
                    let scale = 1.0 - 1.0 / float(t);
                    j2 = 0;
                    while j2 < d {
                        beta[j2] = beta[j2] * scale;
                        j2 += 1;
                    }
                    if target[i2] * z < 1.0 {
                        let step = eta * wts[i2] * target[i2];
                        j2 = 0;
                        while j2 < d {
                            beta[j2] += step * Xa.data[base + j2];
                            j2 += 1;
                        }
                        if self._params["fit_intercept"] {
                            icpt += step;
                        }
                    }
                    s += 1;
                }
                // objective
                let obj = 0.0;
                j = 0;
                while j < d {
                    obj += beta[j] * beta[j];
                    j += 1;
                }
                obj = 0.5 * lam * obj;
                let r2 = 0;
                while r2 < n {
                    let base2 = r2 * d;
                    let z2 = icpt;
                    let j3 = 0;
                    while j3 < d {
                        z2 += beta[j3] * Xa.data[base2 + j3];
                        j3 += 1;
                    }
                    let m = target[r2] * z2;
                    if m < 1.0 {
                        obj += wts[r2] * (1.0 - m) / float(n);
                    }
                    r2 += 1;
                }
                it += 1;
                if abs(prev - obj) < float(self._params["tol"]) {
                    it = int(self._params["max_iter"]);
                }
                prev = obj;
            }
            coefs.push(beta);
            intercepts.push(icpt);
            c0 += 1;
        }
        self.coef_ = coefs;
        self.intercept_ = intercepts;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("LinearSVC.decision_function", X);
        core.check_n_features("LinearSVC.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = len(self.coef_);
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < k {
                let coef = self.coef_[c];
                let s = self.intercept_[c];
                let j = 0;
                while j < d {
                    s += coef[j] * Xa.data[r * d + j];
                    j += 1;
                }
                out.push(s);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict(self, X) {
        return argmax_rows(self.decision_function(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new LinearSVC());
    }
}

/// Kernel SVM with a configurable kernel — the same solver as SVC, exposed
/// under the explicit "kernel SVM" name with an RBF default.
public class KernelSVM extends BaseClassifier {
    public let svc_: SVC;

    fn new(C: float = 1.0, kernel: string = "rbf", degree: int = 3, gamma = "scale", coef0: float = 0.0, tol: float = 1.0e-3, max_iter: int = -1, class_weight = null, random_state = null) {
        self._init_clf("KernelSVM");
        self._params = map(
            "C", C, "kernel", kernel, "degree", degree, "gamma", gamma,
            "coef0", coef0, "tol", tol, "max_iter", max_iter,
            "class_weight", class_weight, "random_state", random_state
        );
        self.svc_ = null;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let m = new SVC(
            float(self._params["C"]), self._params["kernel"],
            int(self._params["degree"]), self._params["gamma"],
            float(self._params["coef0"]), float(self._params["tol"]),
            int(self._params["max_iter"]), false, self._params["class_weight"],
            self._params["random_state"]
        );
        m.fit(X, y, sample_weight);
        self.svc_ = m;
        self.classes_ = m.classes_;
        self.n_classes_ = m.n_classes_;
        self.n_features_in_ = m.n_features_in_;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        return self.svc_.decision_function(X);
    }

    public fn predict_proba(self, X) {
        return self.svc_.predict_proba(X);
    }

    public fn predict(self, X) {
        return self.svc_.predict(X);
    }

    public fn clone(self) {
        return self._inherit_params(new KernelSVM());
    }
}

// ===========================================================================
// 7. naive Bayes
// ===========================================================================

/// Gaussian naive Bayes.
public class GaussianNB extends BaseClassifier {
    public let theta_: list;
    public let var_: list;
    public let class_prior_: list;

    fn new(var_smoothing: float = 1.0e-9, priors = null) {
        self._init_clf("GaussianNB");
        self._params = map("var_smoothing", var_smoothing, "priors", priors);
        self.theta_ = list();
        self.var_ = list();
        self.class_prior_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("GaussianNB.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        self._set_classes(ya);
        let k = self.n_classes_;
        let yv = list_of(ya);
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(yv, idxmap);
        let w = core.weights_or_ones("GaussianNB.fit", sample_weight, n);
        let theta = list();
        let variance = list();
        let priors = list();
        // global variance for the smoothing term
        let gvar = 0.0;
        let mu_all = u.col_means(Xa);
        let i = 0;
        while i < n {
            let base = i * d;
            let c = 0;
            while c < d {
                let dv = Xa.data[base + c] - mu_all[c];
                gvar += dv * dv;
                c += 1;
            }
            i += 1;
        }
        gvar = u.safe_div(gvar, float(n * d));
        let smooth = float(self._params["var_smoothing"]) * gvar;
        let c0 = 0;
        while c0 < k {
            let sw = 0.0;
            let mean = list();
            let c1 = 0;
            while c1 < d {
                mean.push(0.0);
                c1 += 1;
            }
            i = 0;
            while i < n {
                if yi[i] == c0 {
                    sw += w[i];
                    let base = i * d;
                    let c2 = 0;
                    while c2 < d {
                        mean[c2] += w[i] * Xa.data[base + c2];
                        c2 += 1;
                    }
                }
                i += 1;
            }
            if sw <= 0.0 {
                sw = 1.0;
            }
            c1 = 0;
            while c1 < d {
                mean[c1] = mean[c1] / sw;
                c1 += 1;
            }
            let var = list();
            c1 = 0;
            while c1 < d {
                var.push(smooth);
                c1 += 1;
            }
            i = 0;
            while i < n {
                if yi[i] == c0 {
                    let base = i * d;
                    let c3 = 0;
                    while c3 < d {
                        let dv = Xa.data[base + c3] - mean[c3];
                        var[c3] += w[i] * dv * dv;
                        c3 += 1;
                    }
                }
                i += 1;
            }
            c1 = 0;
            while c1 < d {
                var[c1] = var[c1] / sw;
                if var[c1] <= 0.0 {
                    var[c1] = smooth;
                }
                c1 += 1;
            }
            theta.push(mean);
            variance.push(var);
            priors.push(sw);
            c0 += 1;
        }
        let tot = 0.0;
        c0 = 0;
        while c0 < k {
            tot += priors[c0];
            c0 += 1;
        }
        c0 = 0;
        while c0 < k {
            priors[c0] = u.safe_div(priors[c0], tot, 1.0 / float(k));
            c0 += 1;
        }
        let user_priors = self._params["priors"];
        if user_priors != null {
            c0 = 0;
            while c0 < k and c0 < len(user_priors) {
                priors[c0] = float(user_priors[c0]);
                c0 += 1;
            }
        }
        self.theta_ = theta;
        self.var_ = variance;
        self.class_prior_ = priors;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    /// Joint log likelihood per class.
    public fn joint_log_likelihood(self, X) {
        let Xa = core.check_X("GaussianNB.joint_log_likelihood", X);
        core.check_n_features("GaussianNB.joint_log_likelihood", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_classes_;
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < k {
                let mean = self.theta_[c];
                let var = self.var_[c];
                let ll = ln(max_f(self.class_prior_[c], 1.0e-300));
                let s = ll;
                let j = 0;
                while j < d {
                    let dv = Xa.data[r * d + j] - mean[j];
                    s += -0.5 * (ln(6.283185307179586 * var[j]) + dv * dv / var[j]);
                    j += 1;
                }
                out.push(s);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict_proba(self, X) {
        let J = self.joint_log_likelihood(X);
        let n = J.shape[0];
        let k = J.shape[1];
        let out = list();
        let r = 0;
        while r < n {
            let row = list();
            let c = 0;
            while c < k {
                row.push(J.data[r * k + c]);
                c += 1;
            }
            let p = u.softmax_list(row);
            c = 0;
            while c < k {
                out.push(p[c]);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict(self, X) {
        return argmax_rows(self.joint_log_likelihood(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new GaussianNB());
    }
}

/// Multinomial naive Bayes for non-negative (count-like) features.
public class MultinomialNB extends BaseClassifier {
    public let feature_log_prob_: list;
    public let class_log_prior_: list;

    fn new(alpha: float = 1.0, fit_prior: bool = true, class_prior = null) {
        self._init_clf("MultinomialNB");
        self._params = map("alpha", alpha, "fit_prior", fit_prior, "class_prior", class_prior);
        self.feature_log_prob_ = list();
        self.class_log_prior_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("MultinomialNB.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        self._set_classes(ya);
        let k = self.n_classes_;
        let yv = list_of(ya);
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(yv, idxmap);
        let w = core.weights_or_ones("MultinomialNB.fit", sample_weight, n);
        let alpha = float(self._params["alpha"]);
        let counts = list();
        let c0 = 0;
        while c0 < k * d {
            counts.push(0.0);
            c0 += 1;
        }
        let cw = list();
        c0 = 0;
        while c0 < k {
            cw.push(0.0);
            c0 += 1;
        }
        let i = 0;
        while i < n {
            let base = i * d;
            let c = yi[i];
            cw[c] += w[i];
            let j = 0;
            while j < d {
                let v = Xa.data[base + j];
                if v < 0.0 {
                    throw "MultinomialNB.fit: negative feature value at row " + string(i) + " column " + string(j) +
                        " (multinomial NB needs counts)";
                }
                counts[c * d + j] += w[i] * v;
                j += 1;
            }
            i += 1;
        }
        let flp = list();
        c0 = 0;
        while c0 < k {
            let total = 0.0;
            let j2 = 0;
            while j2 < d {
                total += counts[c0 * d + j2];
                j2 += 1;
            }
            let denom = total + alpha * float(d);
            j2 = 0;
            while j2 < d {
                flp.push(ln((counts[c0 * d + j2] + alpha) / denom));
                j2 += 1;
            }
            c0 += 1;
        }
        let clp = list();
        let tot = 0.0;
        c0 = 0;
        while c0 < k {
            tot += cw[c0];
            c0 += 1;
        }
        let cp = self._params["class_prior"];
        c0 = 0;
        while c0 < k {
            let pr = u.safe_div(cw[c0], tot, 1.0 / float(k));
            if cp != null and c0 < len(cp) {
                pr = float(cp[c0]);
            }
            if not self._params["fit_prior"] {
                pr = 1.0 / float(k);
            }
            clp.push(ln(max_f(pr, 1.0e-300)));
            c0 += 1;
        }
        self.feature_log_prob_ = flp;
        self.class_log_prior_ = clp;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn joint_log_likelihood(self, X) {
        let Xa = core.check_X("MultinomialNB.joint_log_likelihood", X);
        core.check_n_features("MultinomialNB.joint_log_likelihood", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_classes_;
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < k {
                let s = self.class_log_prior_[c];
                let j = 0;
                while j < d {
                    s += Xa.data[r * d + j] * self.feature_log_prob_[c * d + j];
                    j += 1;
                }
                out.push(s);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict_proba(self, X) {
        return softmax_matrix(self.joint_log_likelihood(X));
    }

    public fn predict(self, X) {
        return argmax_rows(self.joint_log_likelihood(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new MultinomialNB());
    }
}

/// Bernoulli naive Bayes for binary features.
public class BernoulliNB extends BaseClassifier {
    public let feature_log_prob_: list;
    public let class_log_prior_: list;

    fn new(alpha: float = 1.0, binarize: float = 0.0, fit_prior: bool = true) {
        self._init_clf("BernoulliNB");
        self._params = map("alpha", alpha, "binarize", binarize, "fit_prior", fit_prior);
        self.feature_log_prob_ = list();
        self.class_log_prior_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("BernoulliNB.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        self._set_classes(ya);
        let k = self.n_classes_;
        let yv = list_of(ya);
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(yv, idxmap);
        let w = core.weights_or_ones("BernoulliNB.fit", sample_weight, n);
        let alpha = float(self._params["alpha"]);
        let thr = self._params["binarize"];
        let counts = list();
        let c0 = 0;
        while c0 < k * d {
            counts.push(0.0);
            c0 += 1;
        }
        let cw = list();
        c0 = 0;
        while c0 < k {
            cw.push(0.0);
            c0 += 1;
        }
        let i = 0;
        while i < n {
            let base = i * d;
            let c = yi[i];
            cw[c] += w[i];
            let j = 0;
            while j < d {
                let v = Xa.data[base + j];
                let on = v > 0.0;
                if thr != null {
                    on = v > float(thr);
                }
                if on {
                    counts[c * d + j] += w[i];
                }
                j += 1;
            }
            i += 1;
        }
        let flp = list();
        c0 = 0;
        while c0 < k {
            let denom = cw[c0] + 2.0 * alpha;
            let j2 = 0;
            while j2 < d {
                flp.push(ln((counts[c0 * d + j2] + alpha) / max_f(denom, 1.0e-300)));
                j2 += 1;
            }
            c0 += 1;
        }
        let clp = list();
        let tot = 0.0;
        c0 = 0;
        while c0 < k {
            tot += cw[c0];
            c0 += 1;
        }
        c0 = 0;
        while c0 < k {
            let pr = 1.0 / float(k);
            if self._params["fit_prior"] {
                pr = u.safe_div(cw[c0], tot, 1.0 / float(k));
            }
            clp.push(ln(max_f(pr, 1.0e-300)));
            c0 += 1;
        }
        self.feature_log_prob_ = flp;
        self.class_log_prior_ = clp;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn joint_log_likelihood(self, X) {
        let Xa = core.check_X("BernoulliNB.joint_log_likelihood", X);
        core.check_n_features("BernoulliNB.joint_log_likelihood", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_classes_;
        let thr = self._params["binarize"];
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < k {
                let s = self.class_log_prior_[c];
                let j = 0;
                while j < d {
                    let v = Xa.data[r * d + j];
                    let on = v > 0.0;
                    if thr != null {
                        on = v > float(thr);
                    }
                    let lp = self.feature_log_prob_[c * d + j];
                    if on {
                        s += lp;
                    } else {
                        s += ln(max_f(1.0 - exp(lp), 1.0e-300));
                    }
                    j += 1;
                }
                out.push(s);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict_proba(self, X) {
        return softmax_matrix(self.joint_log_likelihood(X));
    }

    public fn predict(self, X) {
        return argmax_rows(self.joint_log_likelihood(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new BernoulliNB());
    }
}

/// Complement naive Bayes — well suited to imbalanced text data.
public class ComplementNB extends BaseClassifier {
    public let feature_log_prob_: list;
    public let class_log_prior_: list;

    fn new(alpha: float = 1.0, norm: bool = false, fit_prior: bool = true) {
        self._init_clf("ComplementNB");
        self._params = map("alpha", alpha, "norm", norm, "fit_prior", fit_prior);
        self.feature_log_prob_ = list();
        self.class_log_prior_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("ComplementNB.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        self._set_classes(ya);
        let k = self.n_classes_;
        let yv = list_of(ya);
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(yv, idxmap);
        let w = core.weights_or_ones("ComplementNB.fit", sample_weight, n);
        let alpha = float(self._params["alpha"]);
        let counts = list();
        let c0 = 0;
        while c0 < k * d {
            counts.push(0.0);
            c0 += 1;
        }
        let cw = list();
        c0 = 0;
        while c0 < k {
            cw.push(0.0);
            c0 += 1;
        }
        let i = 0;
        while i < n {
            let base = i * d;
            let c = yi[i];
            cw[c] += w[i];
            let j = 0;
            while j < d {
                let v = Xa.data[base + j];
                if v < 0.0 {
                    throw "ComplementNB.fit: negative feature value (counts required)";
                }
                counts[c * d + j] += w[i] * v;
                j += 1;
            }
            i += 1;
        }
        let flp = list();
        c0 = 0;
        while c0 < k {
            // complement counts: totals of all OTHER classes
            let comp = list();
            let total = 0.0;
            let j2 = 0;
            while j2 < d {
                let other = 0.0;
                let c1 = 0;
                while c1 < k {
                    if c1 != c0 {
                        other += counts[c1 * d + j2];
                    }
                    c1 += 1;
                }
                comp.push(other);
                total += other;
                j2 += 1;
            }
            let denom = total + alpha * float(d);
            j2 = 0;
            while j2 < d {
                flp.push(ln((comp[j2] + alpha) / max_f(denom, 1.0e-300)));
                j2 += 1;
            }
            c0 += 1;
        }
        if self._params["norm"] {
            c0 = 0;
            while c0 < k {
                let s = 0.0;
                let j3 = 0;
                while j3 < d {
                    s += flp[c0 * d + j3];
                    j3 += 1;
                }
                j3 = 0;
                while j3 < d {
                    flp[c0 * d + j3] = flp[c0 * d + j3] / abs(s) * 1.0;
                    j3 += 1;
                }
                c0 += 1;
            }
        }
        let clp = list();
        let tot = 0.0;
        c0 = 0;
        while c0 < k {
            tot += cw[c0];
            c0 += 1;
        }
        c0 = 0;
        while c0 < k {
            let pr = 1.0 / float(k);
            if self._params["fit_prior"] {
                pr = u.safe_div(cw[c0], tot, 1.0 / float(k));
            }
            clp.push(ln(max_f(pr, 1.0e-300)));
            c0 += 1;
        }
        self.feature_log_prob_ = flp;
        self.class_log_prior_ = clp;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn joint_log_likelihood(self, X) {
        let Xa = core.check_X("ComplementNB.joint_log_likelihood", X);
        core.check_n_features("ComplementNB.joint_log_likelihood", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_classes_;
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < k {
                let s = self.class_log_prior_[c];
                let j = 0;
                while j < d {
                    // Complement NB ranks a class by how *unlike* its
                    // complement the sample is, so the complement log
                    // probability enters with a minus sign. Adding it instead
                    // ranks every class backwards — the model then predicts the
                    // single worst label for every row. sklearn subtracts too.
                    s -= Xa.data[r * d + j] * self.feature_log_prob_[c * d + j];
                    j += 1;
                }
                out.push(s);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict_proba(self, X) {
        return softmax_matrix(self.joint_log_likelihood(X));
    }

    public fn predict(self, X) {
        return argmax_rows(self.joint_log_likelihood(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new ComplementNB());
    }
}

/// Categorical naive Bayes for integer-coded categorical features.
public class CategoricalNB extends BaseClassifier {
    public let category_count_: list;
    public let feature_log_prob_: list;
    public let class_log_prior_: list;

    fn new(alpha: float = 1.0, fit_prior: bool = true, min_categories = null) {
        self._init_clf("CategoricalNB");
        self._params = map("alpha", alpha, "fit_prior", fit_prior, "min_categories", min_categories);
        self.category_count_ = list();
        self.feature_log_prob_ = list();
        self.class_log_prior_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("CategoricalNB.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        self._set_classes(ya);
        let k = self.n_classes_;
        let yv = list_of(ya);
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(yv, idxmap);
        let w = core.weights_or_ones("CategoricalNB.fit", sample_weight, n);
        let alpha = float(self._params["alpha"]);
        // number of categories per feature
        let ncat = list();
        let j0 = 0;
        while j0 < d {
            let mx = 0;
            let i0 = 0;
            while i0 < n {
                let v = int(Xa.data[i0 * d + j0]);
                if v < 0 {
                    throw "CategoricalNB.fit: negative category in column " + string(j0);
                }
                if v > mx {
                    mx = v;
                }
                i0 += 1;
            }
            ncat.push(mx + 1);
            j0 += 1;
        }
        let counts = list();
        // counts[c][j][v]
        let c0 = 0;
        while c0 < k {
            let per_feature = list();
            let j1 = 0;
            while j1 < d {
                let per_cat = list();
                let v0 = 0;
                while v0 < ncat[j1] {
                    per_cat.push(0.0);
                    v0 += 1;
                }
                per_feature.push(per_cat);
                j1 += 1;
            }
            counts.push(per_feature);
            c0 += 1;
        }
        let cw = list();
        c0 = 0;
        while c0 < k {
            cw.push(0.0);
            c0 += 1;
        }
        let i = 0;
        while i < n {
            let c = yi[i];
            cw[c] += w[i];
            let j = 0;
            while j < d {
                let v = int(Xa.data[i * d + j]);
                counts[c][j][v] += w[i];
                j += 1;
            }
            i += 1;
        }
        let flp = list();
        c0 = 0;
        while c0 < k {
            let per_feature2 = list();
            let j2 = 0;
            while j2 < d {
                let per_cat2 = list();
                let denom = cw[c0] + alpha * float(ncat[j2]);
                let v2 = 0;
                while v2 < ncat[j2] {
                    per_cat2.push(ln((counts[c0][j2][v2] + alpha) / max_f(denom, 1.0e-300)));
                    v2 += 1;
                }
                per_feature2.push(per_cat2);
                j2 += 1;
            }
            flp.push(per_feature2);
            c0 += 1;
        }
        let clp = list();
        let tot = 0.0;
        c0 = 0;
        while c0 < k {
            tot += cw[c0];
            c0 += 1;
        }
        c0 = 0;
        while c0 < k {
            let pr = 1.0 / float(k);
            if self._params["fit_prior"] {
                pr = u.safe_div(cw[c0], tot, 1.0 / float(k));
            }
            clp.push(ln(max_f(pr, 1.0e-300)));
            c0 += 1;
        }
        self.category_count_ = ncat;
        self.feature_log_prob_ = flp;
        self.class_log_prior_ = clp;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn joint_log_likelihood(self, X) {
        let Xa = core.check_X("CategoricalNB.joint_log_likelihood", X);
        core.check_n_features("CategoricalNB.joint_log_likelihood", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_classes_;
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < k {
                let s = self.class_log_prior_[c];
                let j = 0;
                while j < d {
                    let v = int(Xa.data[r * d + j]);
                    let lp = self.feature_log_prob_[c][j];
                    if v >= 0 and v < len(lp) {
                        s += lp[v];
                    } else {
                        s += ln(1.0e-300);
                    }
                    j += 1;
                }
                out.push(s);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict_proba(self, X) {
        return softmax_matrix(self.joint_log_likelihood(X));
    }

    public fn predict(self, X) {
        return argmax_rows(self.joint_log_likelihood(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new CategoricalNB());
    }
}

// ===========================================================================
// 8. discriminant analysis
// ===========================================================================

/// Linear discriminant analysis (Fisher): a shared covariance Gaussian
/// classifier, equivalent to a linear decision boundary.
public class LinearDiscriminantAnalysis extends BaseClassifier {
    public let means_: list;
    public let priors_: list;
    public let scalings_: list;
    public let coef_: list;
    public let intercept_: list;
    public let explained_variance_ratio_: list;

    fn new(n_components = null, priors = null) {
        self._init_clf("LinearDiscriminantAnalysis");
        self._params = map("n_components", n_components, "priors", priors);
        self.means_ = list();
        self.priors_ = list();
        self.scalings_ = list();
        self.coef_ = list();
        self.intercept_ = list();
        self.explained_variance_ratio_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("LinearDiscriminantAnalysis.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        self._set_classes(ya);
        let k = self.n_classes_;
        let yv = list_of(ya);
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(yv, idxmap);
        let w = core.weights_or_ones("LinearDiscriminantAnalysis.fit", sample_weight, n);
        let means = list();
        let priors = list();
        let c0 = 0;
        while c0 < k {
            let sw = 0.0;
            let mean = list();
            let j0 = 0;
            while j0 < d {
                mean.push(0.0);
                j0 += 1;
            }
            let i = 0;
            while i < n {
                if yi[i] == c0 {
                    sw += w[i];
                    let base = i * d;
                    let j = 0;
                    while j < d {
                        mean[j] += w[i] * Xa.data[base + j];
                        j += 1;
                    }
                }
                i += 1;
            }
            if sw <= 0.0 {
                sw = 1.0;
            }
            let j2 = 0;
            while j2 < d {
                mean[j2] = mean[j2] / sw;
                j2 += 1;
            }
            means.push(mean);
            priors.push(sw);
            c0 += 1;
        }
        let tot = 0.0;
        c0 = 0;
        while c0 < k {
            tot += priors[c0];
            c0 += 1;
        }
        let user_priors = self._params["priors"];
        c0 = 0;
        while c0 < k {
            priors[c0] = u.safe_div(priors[c0], tot, 1.0 / float(k));
            if user_priors != null and c0 < len(user_priors) {
                priors[c0] = float(user_priors[c0]);
            }
            c0 += 1;
        }
        // pooled within-class covariance
        let S = list();
        let m0 = 0;
        while m0 < d * d {
            S.push(0.0);
            m0 += 1;
        }
        let swtot = 0.0;
        let i2 = 0;
        while i2 < n {
            let c = yi[i2];
            let base = i2 * d;
            let ww = w[i2];
            swtot += ww;
            let a = 0;
            while a < d {
                let da = Xa.data[base + a] - means[c][a];
                let b = 0;
                while b < d {
                    S[a * d + b] += ww * da * (Xa.data[base + b] - means[c][b]);
                    b += 1;
                }
                a += 1;
            }
            i2 += 1;
        }
        let denom = max_f(swtot - float(k), 1.0);
        m0 = 0;
        while m0 < d * d {
            S[m0] = S[m0] / denom;
            m0 += 1;
        }
        // shrink toward the diagonal for numerical stability
        let tr = 0.0;
        let a2 = 0;
        while a2 < d {
            tr += S[a2 * d + a2];
            a2 += 1;
        }
        let shrink = 1.0e-6 * tr / float(d);
        a2 = 0;
        while a2 < d {
            S[a2 * d + a2] += shrink;
            a2 += 1;
        }
        let Sinv = null;
        try {
            Sinv = ll.inv(new NDArray(list(d, d), S, "float"));
        } catch (_e) {
            a2 = 0;
            while a2 < d {
                S[a2 * d + a2] += 1.0e-6 * (1.0 + abs(S[a2 * d + a2]));
                a2 += 1;
            }
            Sinv = ll.inv(new NDArray(list(d, d), S, "float"));
        }
        let coefs = list();
        let intercepts = list();
        c0 = 0;
        while c0 < k {
            let coef = list();
            let j3 = 0;
            while j3 < d {
                let s = 0.0;
                let b2 = 0;
                while b2 < d {
                    s += Sinv.data[j3 * d + b2] * means[c0][b2];
                    b2 += 1;
                }
                coef.push(s);
                j3 += 1;
            }
            coefs.push(coef);
            // intercept = -0.5 * mu' S^-1 mu + log prior
            let quad = 0.0;
            j3 = 0;
            while j3 < d {
                quad += coef[j3] * means[c0][j3];
                j3 += 1;
            }
            intercepts.push(-0.5 * quad + ln(max_f(priors[c0], 1.0e-300)));
            c0 += 1;
        }
        self.means_ = means;
        self.priors_ = priors;
        self.coef_ = coefs;
        self.intercept_ = intercepts;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("LinearDiscriminantAnalysis.decision_function", X);
        core.check_n_features("LinearDiscriminantAnalysis.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_classes_;
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < k {
                let coef = self.coef_[c];
                let s = self.intercept_[c];
                let j = 0;
                while j < d {
                    s += coef[j] * Xa.data[r * d + j];
                    j += 1;
                }
                out.push(s);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict_proba(self, X) {
        return softmax_matrix(self.decision_function(X));
    }

    public fn predict(self, X) {
        return argmax_rows(self.decision_function(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new LinearDiscriminantAnalysis());
    }
}

/// Quadratic discriminant analysis: one covariance matrix per class.
public class QuadraticDiscriminantAnalysis extends BaseClassifier {
    public let means_: list;
    public let priors_: list;
    public let rotations_: list;

    fn new(reg_param: float = 0.0, priors = null) {
        self._init_clf("QuadraticDiscriminantAnalysis");
        self._params = map("reg_param", reg_param, "priors", priors);
        self.means_ = list();
        self.priors_ = list();
        self.rotations_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("QuadraticDiscriminantAnalysis.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        self._set_classes(ya);
        let k = self.n_classes_;
        let yv = list_of(ya);
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(yv, idxmap);
        let w = core.weights_or_ones("QuadraticDiscriminantAnalysis.fit", sample_weight, n);
        let means = list();
        let priors = list();
        let covs = list();
        let reg = float(self._params["reg_param"]);
        let c0 = 0;
        while c0 < k {
            let sw = 0.0;
            let mean = list();
            let j0 = 0;
            while j0 < d {
                mean.push(0.0);
                j0 += 1;
            }
            let i = 0;
            while i < n {
                if yi[i] == c0 {
                    sw += w[i];
                    let base = i * d;
                    let j = 0;
                    while j < d {
                        mean[j] += w[i] * Xa.data[base + j];
                        j += 1;
                    }
                }
                i += 1;
            }
            if sw <= 0.0 {
                sw = 1.0;
            }
            let j1 = 0;
            while j1 < d {
                mean[j1] = mean[j1] / sw;
                j1 += 1;
            }
            let S = list();
            let m0 = 0;
            while m0 < d * d {
                S.push(0.0);
                m0 += 1;
            }
            i = 0;
            while i < n {
                if yi[i] == c0 {
                    let base = i * d;
                    let a = 0;
                    while a < d {
                        let da = Xa.data[base + a] - mean[a];
                        let b = 0;
                        while b < d {
                            S[a * d + b] += w[i] * da * (Xa.data[base + b] - mean[b]);
                            b += 1;
                        }
                        a += 1;
                    }
                }
                i += 1;
            }
            let denom = max_f(sw - 1.0, 1.0);
            m0 = 0;
            while m0 < d * d {
                S[m0] = S[m0] / denom;
                m0 += 1;
            }
            // regularise: (1-reg) * S + reg * I
            let tr = 0.0;
            let a2 = 0;
            while a2 < d {
                tr += S[a2 * d + a2];
                a2 += 1;
            }
            let diag = u.safe_div(tr, float(d));
            a2 = 0;
            while a2 < d {
                S[a2 * d + a2] = (1.0 - reg) * S[a2 * d + a2] + reg * diag + 1.0e-9 * (1.0 + diag);
                a2 += 1;
            }
            let Sinv = null;
            try {
                Sinv = ll.inv(new NDArray(list(d, d), S, "float"));
            } catch (_e) {
                a2 = 0;
                while a2 < d {
                    S[a2 * d + a2] += 1.0e-6 * (1.0 + abs(S[a2 * d + a2]));
                    a2 += 1;
                }
                Sinv = ll.inv(new NDArray(list(d, d), S, "float"));
            }
            means.push(mean);
            priors.push(sw);
            covs.push(Sinv);
            c0 += 1;
        }
        let tot = 0.0;
        c0 = 0;
        while c0 < k {
            tot += priors[c0];
            c0 += 1;
        }
        let user_priors = self._params["priors"];
        c0 = 0;
        while c0 < k {
            priors[c0] = u.safe_div(priors[c0], tot, 1.0 / float(k));
            if user_priors != null and c0 < len(user_priors) {
                priors[c0] = float(user_priors[c0]);
            }
            c0 += 1;
        }
        self.means_ = means;
        self.priors_ = priors;
        self.rotations_ = covs;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("QuadraticDiscriminantAnalysis.decision_function", X);
        core.check_n_features("QuadraticDiscriminantAnalysis.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_classes_;
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < k {
                let mean = self.means_[c];
                let Sinv = self.rotations_[c];
                let diff = list();
                let j = 0;
                while j < d {
                    diff.push(Xa.data[r * d + j] - mean[j]);
                    j += 1;
                }
                let quad = 0.0;
                let a = 0;
                while a < d {
                    let s = 0.0;
                    let b = 0;
                    while b < d {
                        s += Sinv.data[a * d + b] * diff[b];
                        b += 1;
                    }
                    quad += diff[a] * s;
                    a += 1;
                }
                let logdet = 0.0;
                a = 0;
                while a < d {
                    logdet += ln(max_f(abs(Sinv.data[a * d + a]), 1.0e-300));
                    a += 1;
                }
                // score = -0.5*quad - 0.5*log|Sigma| + log prior
                out.push(-0.5 * quad + 0.5 * logdet + ln(max_f(self.priors_[c], 1.0e-300)));
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict_proba(self, X) {
        return softmax_matrix(self.decision_function(X));
    }

    public fn predict(self, X) {
        return argmax_rows(self.decision_function(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new QuadraticDiscriminantAnalysis());
    }
}

// ===========================================================================
// 9. Gaussian process classifier
// ===========================================================================

/// Gaussian process classifier with a Laplace approximation of the logistic
/// likelihood (one-vs-rest for multiclass problems).
public class GaussianProcessClassifier extends BaseClassifier {
    public let X_train_: NDArray;
    public let f_star_: list;
    public let length_scale_: float;
    public let coef_: list;

    fn new(kernel: string = "rbf", length_scale: float = 1.0, alpha: float = 1.0e-6, optimizer: bool = true, max_iter: int = 50, random_state = null) {
        self._init_clf("GaussianProcessClassifier");
        self._params = map(
            "kernel", kernel, "length_scale", length_scale, "alpha", alpha,
            "optimizer", optimizer, "max_iter", max_iter, "random_state", random_state
        );
        self.X_train_ = null;
        self.f_star_ = list();
        self.length_scale_ = 1.0;
        self.coef_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("GaussianProcessClassifier.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        self._set_classes(ya);
        let k = self.n_classes_;
        let yv = list_of(ya);
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(yv, idxmap);
        let ls = float(self._params["length_scale"]);
        self.length_scale_ = ls;
        let kind = self._params["kernel"];
        let K = gp_kernel_xy(Xa, Xa, kind, ls);
        let alpha = float(self._params["alpha"]);
        let i0 = 0;
        while i0 < n {
            K.data[i0 * n + i0] += alpha;
            i0 += 1;
        }
        let all_f = list();
        let all_coef = list();
        let c = 0;
        while c < k {
            let t = list();
            let r = 0;
            while r < n {
                if yi[r] == c {
                    t.push(1.0);
                } else {
                    t.push(-1.0);
                }
                r += 1;
            }
            let res = laplace_gp_binary(K, t, n, int(self._params["max_iter"]));
            all_f.push(res["f"]);
            all_coef.push(res["coef"]);
            c += 1;
        }
        self.X_train_ = u.clone_array(Xa);
        self.f_star_ = all_f;
        self.coef_ = all_coef;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("GaussianProcessClassifier.decision_function", X);
        core.check_n_features("GaussianProcessClassifier.decision_function", self, Xa);
        let n = Xa.shape[0];
        let _d = Xa.shape[1];
        let k = self.n_classes_;
        let kind = self._params["kernel"];
        let Ks = gp_kernel_xy(Xa, self.X_train_, kind, self.length_scale_);
        let m = self.X_train_.shape[0];
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < k {
                let coef = self.coef_[c];
                let s = 0.0;
                let j = 0;
                while j < m {
                    s += Ks.data[r * m + j] * coef[j];
                    j += 1;
                }
                out.push(s);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict_proba(self, X) {
        return softmax_matrix(self.decision_function(X));
    }

    public fn predict(self, X) {
        return argmax_rows(self.decision_function(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new GaussianProcessClassifier());
    }
}

fn gp_kernel_xy(A, B, kind: string, ls: float) {
    let _ = kind;
    let n = A.shape[0];
    let da = A.shape[1];
    let m = B.shape[0];
    let out = list();
    let i = 0;
    while i < n {
        let arow = u.row_list(A, i, da);
        let j = 0;
        while j < m {
            let brow = u.row_list(B, j, da);
            let sq = 0.0;
            let c = 0;
            while c < da {
                let dv = (arow[c] - brow[c]) / ls;
                sq += dv * dv;
                c += 1;
            }
            out.push(exp(0.0 - 0.5 * sq));
            j += 1;
        }
        i += 1;
    }
    return new NDArray(list(n, m), out, "float");
}

/// Laplace approximation for a binary GP classifier. Returns the mode `f` and
/// the vector used for prediction (K^-1 f).
fn laplace_gp_binary(K, t: list, n: int, max_iter: int) -> map {
    let f = list();
    let i = 0;
    while i < n {
        f.push(0.0);
        i += 1;
    }
    let it = 0;
    let converged = false;
    while it < max_iter and not converged {
        let pi = list();
        let W = list();
        i = 0;
        while i < n {
            let p = u.sigmoid_scalar(f[i]);
            pi.push(p);
            let wv = p * (1.0 - p);
            if wv < 1.0e-12 {
                wv = 1.0e-12;
            }
            W.push(wv);
            i += 1;
        }
        // b = W f + (t - pi)/2 ... use the standard form: b = W f + y - pi
        let b = list();
        i = 0;
        while i < n {
            let yv = 0.5 * (t[i] + 1.0);
            b.push(W[i] * f[i] + (yv - pi[i]));
            i += 1;
        }
        // B = I + W^1/2 K W^1/2
        let sw = list();
        i = 0;
        while i < n {
            sw.push(sqrt(W[i]));
            i += 1;
        }
        let B = list();
        let r = 0;
        while r < n * n {
            B.push(0.0);
            r += 1;
        }
        r = 0;
        while r < n {
            let c = 0;
            while c < n {
                let v = K.data[r * n + c] * sw[r] * sw[c];
                if r == c {
                    v += 1.0;
                }
                B[r * n + c] = v;
                c += 1;
            }
            r += 1;
        }
        let L = null;
        try {
            L = ll.cholesky(new NDArray(list(n, n), B, "float"));
        } catch (_e) {
            L = null;
        }
        if L == null {
            converged = true;
        } else {
            let Lt = L.transpose();
            // a = b - W^1/2 L^-T L^-1 W^1/2 K b
            let bw = list();
            i = 0;
            while i < n {
                bw.push(b[i] * sw[i]);
                i += 1;
            }
            let z = ll.solve_triangular(L, u.from_list(bw), true);
            let _y2 = ll.solve_triangular(Lt, z, false);
            // Kb
            let Kb = list();
            r = 0;
            while r < n {
                let s = 0.0;
                let c = 0;
                while c < n {
                    s += K.data[r * n + c] * b[c];
                    c += 1;
                }
                Kb.push(s);
                r += 1;
            }
            let Kbw = list();
            i = 0;
            while i < n {
                Kbw.push(Kb[i] * sw[i]);
                i += 1;
            }
            let z2 = ll.solve_triangular(L, u.from_list(Kbw), true);
            let y3 = ll.solve_triangular(Lt, z2, false);
            let newf = list();
            i = 0;
            while i < n {
                newf.push(Kb[i] - sw[i] * y3.data[i]);
                i += 1;
            }
            let delta = 0.0;
            i = 0;
            while i < n {
                let dv = newf[i] - f[i];
                if abs(dv) > delta {
                    delta = abs(dv);
                }
                f[i] = newf[i];
                i += 1;
            }
            it += 1;
            if delta < 1.0e-6 {
                converged = true;
            }
        }
    }
    // K^-1 f for prediction
    let coef = list();
    let r2 = 0;
    while r2 < n {
        coef.push(0.0);
        r2 += 1;
    }
    let sol = null;
    try {
        sol = ll.solve(K, u.from_list(f));
    } catch (_e) {
        sol = null;
    }
    if sol != null {
        r2 = 0;
        while r2 < n {
            coef[r2] = sol.data[r2];
            r2 += 1;
        }
    }
    return map("f", f, "coef", coef, "n_iter", it);
}

// ===========================================================================
// 10. multi-output and one-vs-rest wrappers
// ===========================================================================

/// Train one independent classifier per output column.
public class MultiOutputClassifier extends BaseClassifier {
    public let estimators_: list;
    public let _base: BaseClassifier;

    fn new(estimator = null) {
        self._init_clf("MultiOutputClassifier");
        self._params = map("estimator", estimator);
        self.estimators_ = list();
        self._base = estimator;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let Xa = core.check_X("MultiOutputClassifier.fit", X);
        if y == null {
            throw "MultiOutputClassifier.fit: y is required";
        }
        let Y = core.to_2d(y, "MultiOutputClassifier.fit");
        if Y.shape[0] != Xa.shape[0] {
            throw "MultiOutputClassifier.fit: X and y have different sample counts";
        }
        let base = self._params["estimator"];
        if base == null {
            throw "MultiOutputClassifier.fit: estimator is required (e.g. new DecisionTreeClassifier())";
        }
        let n_out = Y.shape[1];
        let n = Y.shape[0];
        let models = list();
        let c = 0;
        while c < n_out {
            let col = list();
            let i = 0;
            while i < n {
                col.push(Y.data[i * n_out + c]);
                i += 1;
            }
            let m = base.clone();
            m.fit(Xa, u.from_list(col), sample_weight);
            models.push(m);
            c += 1;
        }
        self.estimators_ = models;
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("MultiOutputClassifier.predict", X);
        let n = Xa.shape[0];
        let k = len(self.estimators_);
        let out = list();
        let c = 0;
        while c < k {
            let p = self.estimators_[c].predict(Xa);
            let i = 0;
            while i < n {
                out.push(p.data[i]);
                i += 1;
            }
            c += 1;
        }
        // transpose into (n, k)
        let res = list();
        let r = 0;
        while r < n {
            let c2 = 0;
            while c2 < k {
                res.push(out[c2 * n + r]);
                c2 += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), res, "float");
    }

    public fn predict_proba(self, X) {
        let Xa = core.check_X("MultiOutputClassifier.predict_proba", X);
        let n = Xa.shape[0];
        let k = len(self.estimators_);
        let out = list();
        let c = 0;
        while c < k {
            let P = self.estimators_[c].predict_proba(Xa);
            let kk = P.shape[1];
            let i = 0;
            while i < n * kk {
                out.push(P.data[i]);
                i += 1;
            }
            c += 1;
        }
        return out;
    }

    public fn score(self, X, y) -> float {
        let Y = core.to_2d(y, "MultiOutputClassifier.score");
        let P = self.predict(X);
        let n = Y.shape[0];
        let k = Y.shape[1];
        let acc = 0.0;
        let c = 0;
        while c < k {
            let hit = 0;
            let i = 0;
            while i < n {
                if Y.data[i * k + c] == P.data[i * k + c] {
                    hit += 1;
                }
                i += 1;
            }
            acc += float(hit) / float(n);
            c += 1;
        }
        return acc / float(k);
    }

    public fn clone(self) {
        return self._inherit_params(new MultiOutputClassifier());
    }
}

/// One-vs-rest wrapper: trains a binary model per class.
public class OneVsRestClassifier extends BaseClassifier {
    public let estimators_: list;

    fn new(estimator = null) {
        self._init_clf("OneVsRestClassifier");
        self._params = map("estimator", estimator);
        self.estimators_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("OneVsRestClassifier.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        self._set_classes(ya);
        let k = self.n_classes_;
        let base = self._params["estimator"];
        if base == null {
            throw "OneVsRestClassifier.fit: estimator is required";
        }
        let yv = list_of(ya);
        let idxmap = u.build_class_index(self.classes_);
        let models = list();
        let c = 0;
        while c < k {
            let target = list();
            let i = 0;
            while i < len(yv) {
                if u.class_index_of(idxmap, yv[i]) == c {
                    target.push(1.0);
                } else {
                    target.push(0.0);
                }
                i += 1;
            }
            let m = base.clone();
            m.fit(Xa, u.from_list(target), sample_weight);
            models.push(m);
            c += 1;
        }
        self.estimators_ = models;
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn predict_proba(self, X) {
        let Xa = core.check_X("OneVsRestClassifier.predict_proba", X);
        let n = Xa.shape[0];
        let k = len(self.estimators_);
        let out = list();
        let i = 0;
        while i < n * k {
            out.push(0.0);
            i += 1;
        }
        let c = 0;
        while c < k {
            let m = self.estimators_[c];
            let P = null;
            try {
                P = m.predict_proba(Xa);
            } catch (_e) {
                P = null;
            }
            let r = 0;
            while r < n {
                if P != null {
                    out[r * k + c] = P.data[r * P.shape[1] + P.shape[1] - 1];
                } else {
                    let s = m.decision_function(Xa);
                    out[r * k + c] = u.sigmoid_scalar(s.data[r * s.shape[1] + s.shape[1] - 1]);
                }
                r += 1;
            }
            c += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict(self, X) {
        return argmax_rows(self.predict_proba(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new OneVsRestClassifier());
    }
}

// ===========================================================================
// 11. probability calibration
// ===========================================================================

/// Calibrate a classifier's probabilities with Platt scaling, fitted on
/// out-of-fold predictions from an internal stratified K-fold split.
/// A flat list as an (n, 1) NDArray (calibration scores).
fn rows_of_col(xs: list) {
    let rows = list();
    let i = 0;
    while i < len(xs) {
        rows.push(list(xs[i]));
        i += 1;
    }
    return rows;
}

public class CalibratedClassifierCV extends BaseClassifier {
    public let calibrators_: list;
    public let base_: BaseClassifier;

    fn new(estimator = null, method: string = "sigmoid", cv: int = 3, random_state = null) {
        self._init_clf("CalibratedClassifierCV");
        self._params = map("estimator", estimator, "method", method, "cv", cv, "random_state", random_state);
        self.calibrators_ = list();
        self.base_ = null;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("CalibratedClassifierCV.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        self._set_classes(ya);
        let k = self.n_classes_;
        let base = self._params["estimator"];
        if base == null {
            throw "CalibratedClassifierCV.fit: estimator is required";
        }
        let method = self._params["method"];
        if method != "sigmoid" and method != "isotonic" {
            throw "CalibratedClassifierCV.fit: method must be 'sigmoid' or 'isotonic'";
        }
        let folds = int(self._params["cv"]);
        if folds < 2 {
            folds = 2;
        }
        let rng = new RandomState(self._params["random_state"]);
        let yv = list_of(ya);
        let idxmap = u.build_class_index(self.classes_);
        let yi = class_indices(yv, idxmap);
        // stratified fold assignment
        let fold_of = list();
        let i = 0;
        while i < n {
            fold_of.push(0);
            i += 1;
        }
        let c0 = 0;
        while c0 < k {
            let members = list();
            i = 0;
            while i < n {
                if yi[i] == c0 {
                    members.push(i);
                }
                i += 1;
            }
            let shuffled = rng.shuffle(members);
            let f = 0;
            while f < len(shuffled) {
                fold_of[shuffled[f]] = f % folds;
                f += 1;
            }
            c0 += 1;
        }
        // out-of-fold scores per class
        let oof = list();
        i = 0;
        while i < n * k {
            oof.push(0.0);
            i += 1;
        }
        let f2 = 0;
        while f2 < folds {
            let tr = list();
            let te = list();
            i = 0;
            while i < n {
                if fold_of[i] == f2 {
                    te.push(i);
                } else {
                    tr.push(i);
                }
                i += 1;
            }
            if len(te) > 0 and len(tr) > 0 {
                let m = base.clone();
                m.fit(u.take_rows(Xa, tr), u.from_list(gather(yv, tr)), null);
                let Xte = u.take_rows(Xa, te);
                let P = m.predict_proba(Xte);
                let t = 0;
                while t < len(te) {
                    let cls = self.classes_;
                    let c1 = 0;
                    while c1 < len(cls) {
                        oof[te[t] * k + c1] = P.data[t * P.shape[1] + c1];
                        c1 += 1;
                    }
                    t += 1;
                }
            }
            f2 += 1;
        }
        // fit one calibrator per class
        let cals = list();
        let c2 = 0;
        while c2 < k {
            let scores = list();
            let labels = list();
            i = 0;
            while i < n {
                scores.push(oof[i * k + c2]);
                if yi[i] == c2 {
                    labels.push(1.0);
                } else {
                    labels.push(0.0);
                }
                i += 1;
            }
            if self._params["method"] == "isotonic" {
                // monotone map from the OOF scores onto {0, 1}, clamped
                let iso = IsotonicRegression(true, "clip", 0.0, 1.0);
                iso.fit(u.from_rows(rows_of_col(scores), 1), u.from_list(labels));
                cals.push(iso);
            } else {
                cals.push(fit_platt(scores, labels));
            }
            c2 += 1;
        }
        // final model on all data
        let final = base.clone();
        final.fit(Xa, ya, sample_weight);
        self.base_ = final;
        self.calibrators_ = cals;
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn predict_proba(self, X) {
        let Xa = core.check_X("CalibratedClassifierCV.predict_proba", X);
        let P = self.base_.predict_proba(Xa);
        let n = P.shape[0];
        let k = len(self.calibrators_);
        let out = list();
        let r = 0;
        while r < n {
            let row = list();
            let c = 0;
            while c < k {
                let cal = self.calibrators_[c];
                let s = P.data[r * P.shape[1] + c];
                let v = 0.0;
                if self._params["method"] == "isotonic" {
                    v = cal.predict(u.from_rows(list(list(s)), 1)).data[0];
                } else {
                    v = u.sigmoid_scalar(cal["a"] * u.logit(s) + cal["b"]);
                }
                row.push(v);
                c += 1;
            }
            // renormalise
            let sum = 0.0;
            c = 0;
            while c < k {
                sum += row[c];
                c += 1;
            }
            if sum <= 0.0 {
                sum = 1.0;
            }
            c = 0;
            while c < k {
                out.push(row[c] / sum);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict(self, X) {
        return argmax_rows(self.predict_proba(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new CalibratedClassifierCV());
    }
}

fn gather(xs: list, idx: list) -> list {
    let out = list();
    let i = 0;
    while i < len(idx) {
        out.push(xs[idx[i]]);
        i += 1;
    }
    return out;
}

/// Platt scaling: fit p = sigmoid(a * logit(s) + b) by Newton's method on the
/// log-likelihood with Platt's smoothed targets.
fn fit_platt(scores: list, labels: list) -> map {
    let n = len(scores);
    let a = 1.0;
    let b = 0.0;
    let i = 0;
    let n_pos = 0.0;
    while i < n {
        n_pos += labels[i];
        i += 1;
    }
    let n_neg = float(n) - n_pos;
    if n_pos <= 0.0 or n_neg <= 0.0 {
        return map("a", 0.0, "b", 0.0);
    }
    let hi = (n_pos + 1.0) / (n_pos + 2.0);
    let lo = 1.0 / (n_neg + 2.0);
    let t = list();
    i = 0;
    while i < n {
        if labels[i] > 0.5 {
            t.push(hi);
        } else {
            t.push(lo);
        }
        i += 1;
    }
    let z = list();
    i = 0;
    while i < n {
        z.push(u.logit(scores[i]));
        i += 1;
    }
    let it = 0;
    while it < 100 {
        let g1 = 0.0;
        let g2 = 0.0;
        let h11 = 0.0;
        let h22 = 0.0;
        let h12 = 0.0;
        i = 0;
        while i < n {
            let p = u.sigmoid_scalar(a * z[i] + b);
            let d = p - t[i];
            let wv = p * (1.0 - p);
            g1 += d * z[i];
            g2 += d;
            h11 += wv * z[i] * z[i];
            h22 += wv;
            h12 += wv * z[i];
            i += 1;
        }
        h11 += 1.0e-9;
        h22 += 1.0e-9;
        let det = h11 * h22 - h12 * h12;
        if abs(det) < 1.0e-15 {
            it = 100;
        } else {
            let da = (h22 * g1 - h12 * g2) / det;
            let db = (h11 * g2 - h12 * g1) / det;
            a -= da;
            b -= db;
            it += 1;
            if abs(da) + abs(db) < 1.0e-9 {
                it = 100;
            }
        }
    }
    return map("a", a, "b", b);
}

// ---------------------------------------------------------------------------
// phase-4 addition: MLP classifier (sklearn-style wrapper over landlord nn)
// ---------------------------------------------------------------------------

/// Build the layer stack for the MLP wrappers. Hidden activations come from
/// `activation`; the OUTPUT layer is always raw logits (the losses are fused:
/// bce-with-logits / softmax-cross-entropy), so callers apply the transfer
/// themselves in predict_proba.
fn mlp_build_layers(d: int, hidden: list, activation: string, out_dim: int, rng) -> map {
    let layers = list();
    let denses = list();
    let prev = d;
    let h = 0;
    while h < len(hidden) {
        let units = int(hidden[h]);
        if units < 1 {
            throw "MLP: hidden layer sizes must be >= 1";
        }
        let dense = Dense(prev, units, rng.randint(2147483647), "he");
        denses.push(dense);
        layers.push(dense);
        if activation == "relu" {
            layers.push(ReLU());
        } else if activation == "tanh" {
            layers.push(Tanh());
        } else if activation == "sigmoid" {
            layers.push(Sigmoid());
        } else {
            throw "MLP: activation must be 'relu', 'tanh' or 'sigmoid'";
        }
        prev = units;
        h += 1;
    }
    let out = Dense(prev, out_dim, rng.randint(2147483647), "he");
    denses.push(out);
    layers.push(out);
    return map("net", Sequential(layers), "denses", denses);
}

/// Collect [W0, b0, W1, b1, ...] from the Dense layers.
fn mlp_weights_of(denses: list) -> list {
    let out = list();
    let i = 0;
    while i < len(denses) {
        out.push(denses[i].W);
        out.push(denses[i].b);
        i += 1;
    }
    return out;
}

/// Rebuild the Dense layers from a saved weights list and return the net.
/// The layer stack mirrors mlp_build_layers (hidden activations then raw
/// output); only the Dense weights matter for prediction, activations are
/// stateless.
fn mlp_restore_net(d: int, hidden: list, activation: string, out_dim: int, weights: list) -> map {
    let fresh = mlp_build_layers(d, hidden, activation, out_dim, u.random_state(0));
    let denses = fresh["denses"];
    if len(weights) != 2 * len(denses) {
        throw "MLP set_state: weights list does not match the architecture";
    }
    let i = 0;
    while i < len(denses) {
        denses[i].W = weights[2 * i];
        denses[i].b = weights[2 * i + 1];
        i += 1;
    }
    return fresh;
}

/// Runs one training pass over a batch and applies an Adam step. Returns the
/// batch loss. `loss_fn(targets, logits)` -> map("loss", "grad").
fn mlp_train_batch(net, opt, Xb, targets, loss_fn) -> float {
    let pred = net.forward(Xb);
    let out = loss_fn(targets, pred);
    net.backward(out["grad"]);
    opt.step(net.params());
    return out["loss"];
}

/// Multilayer perceptron classifier trained with mini-batch Adam.
///
/// Wraps landlord's `nn` layer stack (the training loop lives HERE — landlord
/// only provides forward/backward). Binary problems use a single logit with
/// binary cross-entropy; multiclass uses raw logits with fused softmax
/// cross-entropy. `sample_weight` is accepted and ignored (documented).
/// Honest limits, in limitations.md: plain Adam (no schedules), no early
/// stopping on a validation split, full-batch gradients per mini-batch step.
public class MLPClassifier extends BaseClassifier {
    public let n_iter_: int;
    public let train_loss_: float;
    public let history_: list;
    public let weights_: list;
    /// Live layer stack (rebuilt on load; never serialised directly).
    public let net_: any;
    /// Output width: 1 for binary (single logit), n_classes_ for multiclass.
    public let out_dim_: int;

    fn new(hidden_layer_sizes = list(64), activation: string = "relu",
           solver: string = "adam", learning_rate_init: float = 0.001,
           max_iter: int = 200, batch_size: int = 32, tol: float = 1.0e-4,
           patience: int = 10, random_state = null) {
        self._init_clf("MLPClassifier");
        self._params = map(
            "hidden_layer_sizes", hidden_layer_sizes,
            "activation", activation,
            "solver", solver,
            "learning_rate_init", learning_rate_init,
            "max_iter", max_iter,
            "batch_size", batch_size,
            "tol", tol,
            "patience", patience,
            "random_state", random_state
        );
        self.n_iter_ = 0;
        self.train_loss_ = 0.0;
        self.history_ = list();
        self.weights_ = list();
        self.net_ = null;
        self.out_dim_ = 1;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("MLPClassifier.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        self._set_classes(ya);
        let k = self.n_classes_;
        let rng = u.random_state(self._params["random_state"]);
        // binary -> single logit; multiclass -> one logit per class
        let out_dim = 1;
        if k > 2 {
            out_dim = k;
        }
        self.out_dim_ = out_dim;
        let built = mlp_build_layers(d, self._params["hidden_layer_sizes"],
                                     self._params["activation"], out_dim, rng);
        let net = built["net"];
        let opt = Adam(net.params(), float(self._params["learning_rate_init"]));
        // targets: 1-D class indices for multiclass CE; 0/1 for binary BCE
        let idxmap = u.build_class_index(self.classes_);
        let yv = class_indices(list_of(ya), idxmap);
        let _targets = u.from_list(yv);
        if k == 2 {
            // BCE wants 0/1 in a (n, 1) array to match the (n, 1) logits
            let t = list();
            let i = 0;
            while i < n {
                t.push(yv[i]);
                i += 1;
            }
            _targets = u.from_rows(rows_of_col(t), 1);
        }
        let bs = int(self._params["batch_size"]);
        if bs < 1 {
            bs = n;
        }
        if bs > n {
            bs = n;
        }
        let max_iter = int(self._params["max_iter"]);
        let tol = float(self._params["tol"]);
        let patience = int(self._params["patience"]);
        let history = list();
        let prev_loss = 1.0e18;
        let stagnant = 0;
        let ep = 0;
        let final_loss = 0.0;
        while ep < max_iter {
            let order = rng.permutation(n);
            let loss_sum = 0.0;
            let seen = 0;
            let start = 0;
            while start < n {
                let bsz = bs;
                if start + bsz > n {
                    bsz = n - start;
                }
                let bidx = list();
                let q = 0;
                while q < bsz {
                    bidx.push(order[start + q]);
                    q += 1;
                }
                let Xb = u.take_rows(Xa, bidx);
                let tb = null;
                if k == 2 {
                    let tb_list = list();
                    let q = 0;
                    while q < bsz {
                        tb_list.push(yv[bidx[q]]);
                        q += 1;
                    }
                    tb = u.from_rows(rows_of_col(tb_list), 1);
                } else {
                    let tb_list = list();
                    let q = 0;
                    while q < bsz {
                        tb_list.push(yv[bidx[q]]);
                        q += 1;
                    }
                    tb = u.from_list(tb_list);
                }
                let loss_fn = loss_mse;
                if k == 2 {
                    loss_fn = loss_bce_logits;
                } else {
                    loss_fn = loss_cross_entropy;
                }
                loss_sum += mlp_train_batch(net, opt, Xb, tb, loss_fn) * float(bsz);
                seen += bsz;
                start += bsz;
            }
            let loss = u.safe_div(loss_sum, float(seen));
            history.push(loss);
            final_loss = loss;
            ep += 1;
            if abs(prev_loss - loss) < tol {
                stagnant += 1;
                if stagnant >= patience {
                    break;
                }
            } else {
                stagnant = 0;
            }
            prev_loss = loss;
        }
        self.net_ = net;
        self.weights_ = mlp_weights_of(built["denses"]);
        self.n_iter_ = ep;
        self.train_loss_ = final_loss;
        self.history_ = history;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    /// Class probabilities: sigmoid of the logit (binary) or softmax over
    /// logits (multiclass).
    public fn predict_proba(self, X) {
        let Xa = core.check_X("MLPClassifier.predict_proba", X);
        core.check_n_features("MLPClassifier.predict_proba", self, Xa);
        let logits = self.net_.forward(Xa);
        let n = logits.shape[0];
        let k = self.n_classes_;
        let rows = list();
        let r = 0;
        while r < n {
            let row = list();
            if k == 2 {
                let z = logits.data[r];
                let p = 1.0 / (1.0 + exp(-z));
                row.push(1.0 - p);
                row.push(p);
            } else {
                let lr = list();
                let c = 0;
                while c < k {
                    lr.push(logits.data[r * k + c]);
                    c += 1;
                }
                row = u.softmax_list(lr);
            }
            rows.push(row);
            r += 1;
        }
        return u.from_rows(rows, k);
    }

    public fn predict(self, X) {
        let P = self.predict_proba(X);
        return argmax_rows(P, self.classes_);
    }

    /// Plain-data snapshot: the weight arrays plus the shapes needed to
    /// rebuild the layer stack.
    public fn get_state(self) -> map {
        return map("weights_", self.weights_,
                   "n_features_in_", self.n_features_in_,
                   "n_classes_", self.n_classes_,
                   "classes_", self.classes_,
                   "out_dim_", self.out_dim_,
                   "n_iter_", self.n_iter_,
                   "train_loss_", self.train_loss_,
                   "_fitted", self._fitted);
    }

    public fn set_state(self, m: map) {
        if m.has("weights_") {
            self.weights_ = m["weights_"];
        }
        if m.has("n_classes_") {
            self.n_classes_ = m["n_classes_"];
        }
        if m.has("classes_") {
            self.classes_ = m["classes_"];
        }
        if m.has("out_dim_") {
            self.out_dim_ = m["out_dim_"];
        }
        if m.has("n_iter_") {
            self.n_iter_ = m["n_iter_"];
        }
        if m.has("train_loss_") {
            self.train_loss_ = m["train_loss_"];
        }
        if m.has("n_features_in_") {
            self.n_features_in_ = m["n_features_in_"];
        }
        if m.has("_fitted") {
            self._fitted = m["_fitted"];
        }
        if self._fitted and m.has("weights_") {
            let hidden = self._params["hidden_layer_sizes"];
            let act = self._params["activation"];
            let fresh = mlp_restore_net(self.n_features_in_, hidden, act,
                                        self.out_dim_, self.weights_);
            self.net_ = fresh["net"];
        }
        return self;
    }

    public fn clone(self) {
        return self._inherit_params(new MLPClassifier());
    }
}
