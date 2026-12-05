// anomaly.mt — unsupervised outlier detection.
//
// Catalogue
//   1. IsolationForest     6. COPOD
//   2. LocalOutlierFactor  7. ECOD
//   3. OneClassSVM         8. MahalanobisDetector
//   4. EllipticEnvelope    9. KNNOutlierDetector
//   5. HBOS
//
// Convention: `decision_function` returns a signed score where **larger means
// more normal** and zero is the decision boundary; `predict` returns +1 for
// inliers and -1 for outliers. The boundary is the `contamination` quantile of
// the training scores.

import "landlord/lib" as ll;
import { NDArray } from "landlord/core";
import "utils" as u;
import "core" as core;
import { BaseOutlierDetector } from "core";

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------

/// Linear-interpolated quantile of an already sorted list.
public fn quantile_sorted(sorted: list, q: float) -> float {
    let n = len(sorted);
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = q * float(n - 1);
    if pos <= 0.0 {
        return sorted[0];
    }
    if pos >= float(n - 1) {
        return sorted[n - 1];
    }
    let lo = int(pos);
    let frac = pos - float(lo);
    return sorted[lo] * (1.0 - frac) + sorted[lo + 1] * frac;
}

/// Quantile of an unsorted list (copies before sorting).
public fn quantile(xs: list, q: float) -> float {
    return quantile_sorted(u.sort_floats(xs), q);
}

/// The `contamination` quantile of a score list.
public fn contamination_threshold(scores: list, contamination: float) -> float {
    let c = contamination;
    if c <= 0.0 {
        c = 0.01;
    }
    if c >= 0.5 {
        c = 0.5;
    }
    return quantile_sorted(u.sort_floats(scores), 1.0 - c);
}

/// Cut point for scores where **larger means more normal**.
///
/// Returns the `contamination` quantile measured from the bottom, so that
/// `contamination` of the training samples fall below it.  This is the mirror
/// image of [`contamination_threshold`], which is for scores where larger means
/// more anomalous.
public fn contamination_threshold_low(scores: list, contamination: float) -> float {
    let c = contamination;
    if c <= 0.0 {
        c = 0.01;
    }
    if c >= 0.5 {
        c = 0.5;
    }
    return quantile_sorted(u.sort_floats(scores), c);
}

/// Third standardised moment of a list.
public fn skewness(xs: list) -> float {
    let n = len(xs);
    if n < 3 {
        return 0.0;
    }
    let m = 0.0;
    let i = 0;
    while i < n {
        m += xs[i];
        i += 1;
    }
    m = m / float(n);
    let s2 = 0.0;
    let s3 = 0.0;
    i = 0;
    while i < n {
        let dv = xs[i] - m;
        s2 += dv * dv;
        s3 += dv * dv * dv;
        i += 1;
    }
    s2 = s2 / float(n);
    if s2 <= 0.0 {
        return 0.0;
    }
    return (s3 / float(n)) / (s2 * sqrt(s2));
}

/// Empirical CDF of a sorted column, evaluated at `v`.
public fn ecdf(sorted: list, v: float) -> float {
    let n = len(sorted);
    if n == 0 {
        return 0.5;
    }
    // binary search for the insertion point
    let lo = 0;
    let hi = n;
    while lo < hi {
        let mid = (lo + hi) / 2;
        if sorted[mid] < v {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return (float(lo) + 0.5) / float(n);
}

// ---------------------------------------------------------------------------
// 1. IsolationForest
// ---------------------------------------------------------------------------

/// Isolation forest: anomalies are isolated by fewer random splits.
public class IsolationForest extends BaseOutlierDetector {
    public let estimators_: list;
    public let threshold_: float;
    public let offset_: float;
    public let max_samples_: int;
    public let n_estimators_: int;

    fn new(n_estimators: int = 100, max_samples = null, contamination = 0.1,
           random_state = null) {
        self._init_od("IsolationForest");
        self._params = map(
            "n_estimators", n_estimators,
            "max_samples", max_samples,
            "contamination", contamination,
            "random_state", random_state
        );
        self.estimators_ = list();
        self.threshold_ = 0.0;
        self.offset_ = 0.0;
        self.max_samples_ = 0;
        self.n_estimators_ = 0;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("IsolationForest.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let m = int(self._params["n_estimators"]);
        let psi = self._params["max_samples"];
        if psi == null {
            psi = n;
            if psi > 256 {
                psi = 256;
            }
        }
        let sample = int(psi);
        if sample > n {
            sample = n;
        }
        if sample < 2 {
            sample = 2;
        }
        let limit = int(ceil(ln(float(sample)) / ln(2.0)));
        if limit < 1 {
            limit = 1;
        }
        let rng = u.random_state(self._params["random_state"]);
        let trees = list();
        let t = 0;
        while t < m {
            let idx = rng.sample_indices(n, sample);
            let sub = u.take_rows(Xa, idx);
            trees.push(itree_build(sub, limit, rng));
            t += 1;
        }
        let raw = list();
        let i = 0;
        while i < n {
            let row = u.row_list(Xa, i, d);
            let acc = 0.0;
            let q = 0;
            while q < len(trees) {
                acc += itree_path(trees[q], row, 0);
                q += 1;
            }
            let h = acc / float(len(trees));
            let c = average_path_length(sample);
            let s = u.pow_scalar(2.0, -u.safe_div(h, c, 0.0));
            raw.push(s);
            i += 1;
        }
        let thr = contamination_threshold(raw, float(self._params["contamination"]));
        let signed = list();
        i = 0;
        while i < n {
            signed.push(thr - raw[i]);
            i += 1;
        }
        let labels = list();
        i = 0;
        while i < n {
            if signed[i] < 0.0 {
                labels.push(-1.0);
            } else {
                labels.push(1.0);
            }
            i += 1;
        }
        self.estimators_ = trees;
        self.threshold_ = thr;
        self.offset_ = thr;
        self.max_samples_ = sample;
        self.n_estimators_ = m;
        self.decision_scores_ = signed;
        self.labels_ = labels;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("IsolationForest.decision_function", X);
        core.check_n_features("IsolationForest.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let c = average_path_length(self.max_samples_);
        let out = list();
        let i = 0;
        while i < n {
            let row = u.row_list(Xa, i, d);
            let acc = 0.0;
            let q = 0;
            while q < len(self.estimators_) {
                acc += itree_path(self.estimators_[q], row, 0);
                q += 1;
            }
            let h = acc / float(len(self.estimators_));
            let s = u.pow_scalar(2.0, -u.safe_div(h, c, 0.0));
            out.push(self.offset_ - s);
            i += 1;
        }
        return u.from_list(out);
    }

    /// Anomaly score in `(0, 1]` where values above 0.5 are suspicious.
    public fn score_samples(self, X) {
        let Xa = core.check_X("IsolationForest.score_samples", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let c = average_path_length(self.max_samples_);
        let out = list();
        let i = 0;
        while i < n {
            let row = u.row_list(Xa, i, d);
            let acc = 0.0;
            let q = 0;
            while q < len(self.estimators_) {
                acc += itree_path(self.estimators_[q], row, 0);
                q += 1;
            }
            let h = acc / float(len(self.estimators_));
            out.push(u.pow_scalar(2.0, -u.safe_div(h, c, 0.0)));
            i += 1;
        }
        return u.from_list(out);
    }

    public fn clone(self) {
        return self._inherit_params(new IsolationForest());
    }
}

/// Build one isolation tree over `X`.
public fn itree_build(X, limit: int, rng) {
    let n = X.shape[0];
    let d = X.shape[1];
    if n <= 1 or limit <= 0 {
        return map("leaf", true, "size", n);
    }
    // pick a feature with a non-zero range
    let f = -1;
    let lo = 0.0;
    let hi = 0.0;
    let tries = 0;
    while tries < d {
        let cand = rng.randint(d);
        let mn = X.data[cand];
        let mx = X.data[cand];
        let i = 1;
        while i < n {
            let v = X.data[i * d + cand];
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
            i += 1;
        }
        if mx > mn {
            f = cand;
            lo = mn;
            hi = mx;
            break;
        }
        tries += 1;
    }
    if f < 0 {
        return map("leaf", true, "size", n);
    }
    let split = rng.uniform(lo, hi);
    let lidx = list();
    let ridx = list();
    let i2 = 0;
    while i2 < n {
        if X.data[i2 * d + f] < split {
            lidx.push(i2);
        } else {
            ridx.push(i2);
        }
        i2 += 1;
    }
    if len(lidx) == 0 or len(ridx) == 0 {
        return map("leaf", true, "size", n);
    }
    return map(
        "leaf", false,
        "feat", f,
        "split", split,
        "size", n,
        "left", itree_build(u.take_rows(X, lidx), limit - 1, rng),
        "right", itree_build(u.take_rows(X, ridx), limit - 1, rng)
    );
}

/// Path length of one point in an isolation tree.
public fn itree_path(node: map, row: list, depth: int) -> float {
    if node["leaf"] {
        return float(depth) + average_path_length(int(node["size"]));
    }
    if row[int(node["feat"])] < node["split"] {
        return itree_path(node["left"], row, depth + 1);
    }
    return itree_path(node["right"], row, depth + 1);
}

/// `c(n)`: the average path length of an unsuccessful BST search.
public fn average_path_length(n: int) -> float {
    if n <= 1 {
        return 0.0;
    }
    if n == 2 {
        return 1.0;
    }
    // 2 * H(n - 1) - 2 * (n - 1) / n, with H(k) ~ ln(k) + gamma
    let hn = ln(float(n - 1)) + 0.5772156649015329;
    return 2.0 * hn - 2.0 * float(n - 1) / float(n);
}

// ---------------------------------------------------------------------------
// 2. LocalOutlierFactor
// ---------------------------------------------------------------------------

/// Local outlier factor: the ratio of a point's local density to its
/// neighbours' densities.
public class LocalOutlierFactor extends BaseOutlierDetector {
    public let negative_outlier_factor_: list;
    public let threshold_: float;
    public let offset_: float;

    fn new(n_neighbors: int = 20, contamination = 0.1, metric: string = "euclidean") {
        self._init_od("LocalOutlierFactor");
        self._params = map(
            "n_neighbors", n_neighbors,
            "contamination", contamination,
            "metric", metric
        );
        self.negative_outlier_factor_ = list();
        self.threshold_ = 0.0;
        self.offset_ = 0.0;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("LocalOutlierFactor.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = int(self._params["n_neighbors"]);
        if k > n - 1 {
            k = n - 1;
        }
        if k < 1 {
            throw "LocalOutlierFactor: n_neighbors must be >= 1 and less than n_samples";
        }
        let D = u.pairwise_distances(Xa, null, self._params["metric"]);
        // k-distance and neighbour lists
        let kdist = list();
        let nbrs = list();
        let i = 0;
        while i < n {
            let order = u.kneighbors_rows(D, i, k + 1, true);
            let take = list();
            let q = 0;
            while q < k and q < len(order) {
                take.push(order[q]);
                q += 1;
            }
            nbrs.push(take);
            let last = take[len(take) - 1];
            kdist.push(D.data[i * n + last]);
            i += 1;
        }
        // local reachability density
        let lrd = list();
        i = 0;
        while i < n {
            let acc = 0.0;
            let q = 0;
            while q < len(nbrs[i]) {
                let o = nbrs[i][q];
                let reach = D.data[i * n + o];
                if kdist[o] > reach {
                    reach = kdist[o];
                }
                acc += reach;
                q += 1;
            }
            let mean = u.safe_div(acc, float(len(nbrs[i])), 1.0);
            if mean <= 0.0 {
                mean = 1.0e-12;
            }
            lrd.push(1.0 / mean);
            i += 1;
        }
        let lof = list();
        i = 0;
        while i < n {
            let acc = 0.0;
            let q = 0;
            while q < len(nbrs[i]) {
                acc += lrd[nbrs[i][q]];
                q += 1;
            }
            let mean = u.safe_div(acc, float(len(nbrs[i])), 0.0);
            lof.push(u.safe_div(mean, lrd[i], 1.0));
            i += 1;
        }
        // LOF > 1 means less dense than its neighbourhood
        let thr = contamination_threshold(lof, float(self._params["contamination"]));
        let signed = list();
        i = 0;
        while i < n {
            signed.push(thr - lof[i]);
            i += 1;
        }
        let labels = list();
        i = 0;
        while i < n {
            if signed[i] < 0.0 {
                labels.push(-1.0);
            } else {
                labels.push(1.0);
            }
            i += 1;
        }
        self.negative_outlier_factor_ = signed;
        self.threshold_ = thr;
        self.offset_ = thr;
        self.decision_scores_ = signed;
        self.labels_ = labels;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let _ = X;
        throw "LocalOutlierFactor has no out-of-sample decision_function (the factor is defined on the training neighbourhoods). Use fit then labels_, or KNNOutlierDetector for induction.";
    }

    public fn clone(self) {
        return self._inherit_params(new LocalOutlierFactor());
    }
}

// ---------------------------------------------------------------------------
// 3. OneClassSVM
// ---------------------------------------------------------------------------

/// One-class SVM with an RBF kernel, solved by SMO on the dual.
public class OneClassSVM extends BaseOutlierDetector {
    public let support_vectors_: NDArray;
    public let support_indices_: list;
    public let dual_coef_: list;
    public let offset_: float;
    public let threshold_: float;
    public let gamma_: float;
    public let n_iter_: int;

    fn new(nu: float = 0.5, kernel: string = "rbf", gamma = null,
           degree: int = 3, coef0: float = 0.0, tol: float = 1.0e-3,
           max_iter: int = 200, contamination = 0.1, random_state = null) {
        self._init_od("OneClassSVM");
        self._params = map(
            "nu", nu,
            "kernel", kernel,
            "gamma", gamma,
            "degree", degree,
            "coef0", coef0,
            "tol", tol,
            "max_iter", max_iter,
            "contamination", contamination,
            "random_state", random_state
        );
        self.support_vectors_ = null;
        self.support_indices_ = list();
        self.dual_coef_ = list();
        self.offset_ = 0.0;
        self.threshold_ = 0.0;
        self.gamma_ = 1.0;
        self.n_iter_ = 0;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("OneClassSVM.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let nu = float(self._params["nu"]);
        if nu <= 0.0 or nu > 1.0 {
            throw "OneClassSVM: nu must be in (0, 1]";
        }
        let g = self._params["gamma"];
        if g == null {
            g = u.compute_gamma_scale(Xa);
        }
        self.gamma_ = float(g);
        let K = u.kernel_matrix(Xa, null, self._params["kernel"], self.gamma_,
                                float(self._params["coef0"]), int(self._params["degree"]));
        // Dual:  min 0.5 a' K a   s.t.  0 <= a_i <= 1/(nu n),  sum a = 1.
        // Solved with pairwise SMO: a single equality-constrained QP step has a
        // closed form, so the solver converges in tens of iterations instead of
        // taking one unit of mass at a time.
        let cap = 1.0 / (nu * float(n));
        let a = list();
        let i = 0;
        while i < n {
            a.push(1.0 / float(n));
            i += 1;
        }
        // G = K a, maintained incrementally: every SMO move is O(n).
        let G = list();
        i = 0;
        while i < n {
            let s = 0.0;
            let q = 0;
            while q < n {
                s += K.data[i * n + q] * a[q];
                q += 1;
            }
            G.push(s);
            i += 1;
        }
        let max_iter = int(self._params["max_iter"]);
        let tol = float(self._params["tol"]);
        let iter = 0;
        while iter < max_iter {
            // i* = argmin G over {a_i < cap}  (can grow)
            // j* = argmax G over {a_j > 0}    (can shrink)
            let up_i = -1;
            let up_v = 1.0e18;
            let low_i = -1;
            let low_v = -1.0e18;
            i = 0;
            while i < n {
                if a[i] < cap - 1.0e-12 and G[i] < up_v {
                    up_v = G[i];
                    up_i = i;
                }
                if a[i] > 1.0e-12 and G[i] > low_v {
                    low_v = G[i];
                    low_i = i;
                }
                i += 1;
            }
            if up_i < 0 or low_i < 0 {
                break;
            }
            // KKT violation gap
            if low_v - up_v < tol {
                break;
            }
            let quad = K.data[up_i * n + up_i] + K.data[low_i * n + low_i]
                       - 2.0 * K.data[up_i * n + low_i];
            if quad <= 1.0e-12 {
                quad = 1.0e-12;
            }
            let delta = (low_v - up_v) / quad;
            let room = cap - a[up_i];
            if a[low_i] < room {
                room = a[low_i];
            }
            if delta > room {
                delta = room;
            }
            if delta <= 1.0e-15 {
                break;
            }
            a[up_i] = a[up_i] + delta;
            a[low_i] = a[low_i] - delta;
            // G <- G + delta * (K[:, up] - K[:, low])
            let colu = up_i;
            let coll = low_i;
            i = 0;
            while i < n {
                G[i] = G[i] + delta * (K.data[i * n + colu] - K.data[i * n + coll]);
                i += 1;
            }
            iter += 1;
        }
        // rho from the free support vectors (0 < a < cap)
        let rho = 0.0;
        let cnt = 0;
        i = 0;
        while i < n {
            if a[i] > 1.0e-9 and a[i] < cap - 1.0e-9 {
                rho += G[i];
                cnt += 1;
            }
            i += 1;
        }
        if cnt > 0 {
            rho = rho / float(cnt);
        } else {
            let mx = -1.0e18;
            let mn = 1.0e18;
            i = 0;
            while i < n {
                if a[i] > 1.0e-9 and G[i] > mx {
                    mx = G[i];
                }
                if a[i] < cap - 1.0e-9 and G[i] < mn {
                    mn = G[i];
                }
                i += 1;
            }
            if mx > -1.0e17 and mn < 1.0e17 {
                rho = 0.5 * (mx + mn);
            }
        }
        let _sv = list();
        let sv_idx = list();
        let duals = list();
        i = 0;
        while i < n {
            if a[i] > 1.0e-9 {
                sv_idx.push(i);
                duals.push(a[i]);
            }
            i += 1;
        }
        // `G - rho` is the usual one-class SVM decision value: LARGER means more
        // normal, so the boundary sits at the *lower* contamination quantile
        // (this mirrors scikit-learn's `offset_ = -intercept - quantile(dec, c)`).
        let raw = list();
        i = 0;
        while i < n {
            raw.push(G[i] - rho);
            i += 1;
        }
        let thr = contamination_threshold_low(raw, float(self._params["contamination"]));
        let signed = list();
        i = 0;
        while i < n {
            signed.push(raw[i] - thr);
            i += 1;
        }
        let labels = list();
        i = 0;
        while i < n {
            if signed[i] < 0.0 {
                labels.push(-1.0);
            } else {
                labels.push(1.0);
            }
            i += 1;
        }
        self.support_vectors_ = u.take_rows(Xa, sv_idx);
        self.support_indices_ = sv_idx;
        self.dual_coef_ = duals;
        self.offset_ = rho;
        self.threshold_ = thr;
        self.n_iter_ = iter;
        self.decision_scores_ = signed;
        self.labels_ = labels;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("OneClassSVM.decision_function", X);
        core.check_n_features("OneClassSVM.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let m = len(self.support_indices_);
        let out = list();
        let i = 0;
        while i < n {
            let row = u.row_list(Xa, i, d);
            let s = 0.0;
            let q = 0;
            while q < m {
                let sv = u.row_list(self.support_vectors_, q, d);
                s += self.dual_coef_[q] * u.kernel(row, sv, self._params["kernel"],
                                                  self.gamma_, float(self._params["coef0"]),
                                                  int(self._params["degree"]));
                q += 1;
            }
            out.push(s - self.offset_ - self.threshold_);
            i += 1;
        }
        return u.from_list(out);
    }

    public fn clone(self) {
        return self._inherit_params(new OneClassSVM());
    }
}

// ---------------------------------------------------------------------------
// 4. EllipticEnvelope
// ---------------------------------------------------------------------------

/// Robust Gaussian envelope estimated with a FAST-MCD style concentration step.
public class EllipticEnvelope extends BaseOutlierDetector {
    public let location_: NDArray;
    public let covariance_: NDArray;
    public let precision_: NDArray;
    public let support_: list;
    public let offset_: float;
    public let threshold_: float;

    fn new(contamination = 0.1, support_fraction = null, random_state = null) {
        self._init_od("EllipticEnvelope");
        self._params = map(
            "contamination", contamination,
            "support_fraction", support_fraction,
            "random_state", random_state
        );
        self.location_ = null;
        self.covariance_ = null;
        self.precision_ = null;
        self.support_ = list();
        self.offset_ = 0.0;
        self.threshold_ = 0.0;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("EllipticEnvelope.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let sf = self._params["support_fraction"];
        let h = 0;
        if sf == null {
            h = (n + d + 1) / 2;
        } else {
            h = int(float(n) * float(sf));
        }
        if h < d + 1 {
            h = d + 1;
        }
        if h > n {
            h = n;
        }
        let rng = u.random_state(self._params["random_state"]);
        let best_cov = null;
        let best_loc = null;
        let best_det = 1.0e18;
        let starts = 8;
        let s = 0;
        while s < starts {
            // random h-subset
            let idx = rng.sample_indices(n, h);
            let sub = u.take_rows(Xa, idx);
            let loc = u.col_means(sub);
            let cov = cov_of(sub, loc);
            // concentration steps
            let step = 0;
            while step < 20 {
                let inv = ll.inv(cov);
                let dist = list();
                let i = 0;
                while i < n {
                    let row = u.row_list(Xa, i, d);
                    dist.push(u.mahalanobis(row, loc, inv));
                    i += 1;
                }
                let order = u.argsort_floats(dist, false);
                let keep = list();
                i = 0;
                while i < h {
                    keep.push(order[i]);
                    i += 1;
                }
                let sub2 = u.take_rows(Xa, keep);
                let loc2 = u.col_means(sub2);
                let cov2 = cov_of(sub2, loc2);
                loc = loc2;
                cov = cov2;
                step += 1;
            }
            let det = ll.det(cov);
            if det > 0.0 and det < best_det {
                best_det = det;
                best_cov = cov;
                best_loc = loc;
            }
            s += 1;
        }
        if best_cov == null {
            throw "EllipticEnvelope: could not estimate a positive-definite covariance";
        }
        let inv = ll.inv(best_cov);
        let raw = list();
        let i2 = 0;
        while i2 < n {
            raw.push(u.mahalanobis(u.row_list(Xa, i2, d), best_loc, inv));
            i2 += 1;
        }
        let thr = contamination_threshold(raw, float(self._params["contamination"]));
        let signed = list();
        i2 = 0;
        while i2 < n {
            signed.push(thr - raw[i2]);
            i2 += 1;
        }
        let labels = list();
        i2 = 0;
        while i2 < n {
            if signed[i2] < 0.0 {
                labels.push(-1.0);
            } else {
                labels.push(1.0);
            }
            i2 += 1;
        }
        let sup = list();
        i2 = 0;
        while i2 < n {
            if signed[i2] >= 0.0 {
                sup.push(i2);
            }
            i2 += 1;
        }
        self.location_ = u.from_list(best_loc);
        self.covariance_ = best_cov;
        self.precision_ = inv;
        self.support_ = sup;
        self.offset_ = thr;
        self.threshold_ = thr;
        self.decision_scores_ = signed;
        self.labels_ = labels;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("EllipticEnvelope.decision_function", X);
        core.check_n_features("EllipticEnvelope.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let loc = list_of(self.location_);
        let out = list();
        let i = 0;
        while i < n {
            let dist = u.mahalanobis(u.row_list(Xa, i, d), loc, self.precision_);
            out.push(self.threshold_ - dist);
            i += 1;
        }
        return u.from_list(out);
    }

    public fn clone(self) {
        return self._inherit_params(new EllipticEnvelope());
    }
}

/// Plain (non-robust) covariance of a centred matrix.
public fn cov_of(X, mean: list) {
    let n = X.shape[0];
    let d = X.shape[1];
    let out = list();
    let i = 0;
    while i < d * d {
        out.push(0.0);
        i += 1;
    }
    let r = 0;
    while r < n {
        let a = 0;
        while a < d {
            let da = X.data[r * d + a] - mean[a];
            let b = 0;
            while b < d {
                out[a * d + b] = out[a * d + b] + da * (X.data[r * d + b] - mean[b]);
                b += 1;
            }
            a += 1;
        }
        r += 1;
    }
    let denom = float(n - 1);
    if denom < 1.0 {
        denom = 1.0;
    }
    i = 0;
    while i < d * d {
        out[i] = out[i] / denom;
        i += 1;
    }
    // small ridge for numerical safety
    let j = 0;
    while j < d {
        out[j * d + j] = out[j * d + j] + 1.0e-9;
        j += 1;
    }
    return new NDArray(list(d, d), out, "float");
}

/// A 1-D array as a plain list.
public fn list_of(a) {
    let out = list();
    let i = 0;
    while i < len(a.data) {
        out.push(a.data[i]);
        i += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// 5. HBOS
// ---------------------------------------------------------------------------

/// Histogram-based outlier score: the sum of negative log-densities per feature.
public class HBOS extends BaseOutlierDetector {
    public let histograms_: list;
    public let edges_: list;
    public let threshold_: float;
    public let offset_: float;

    fn new(n_bins: int = 10, alpha: float = 0.1, contamination = 0.1) {
        self._init_od("HBOS");
        self._params = map(
            "n_bins", n_bins,
            "alpha", alpha,
            "contamination", contamination
        );
        self.histograms_ = list();
        self.edges_ = list();
        self.threshold_ = 0.0;
        self.offset_ = 0.0;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("HBOS.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let bins = int(self._params["n_bins"]);
        if bins < 2 {
            bins = 2;
        }
        let alpha = float(self._params["alpha"]);
        let hists = list();
        let edges_all = list();
        let j = 0;
        while j < d {
            let col = list();
            let i = 0;
            while i < n {
                col.push(Xa.data[i * d + j]);
                i += 1;
            }
            let mn = quantile(col, 0.0);
            let mx = quantile(col, 1.0);
            if mx <= mn {
                mx = mn + 1.0;
            }
            let width = (mx - mn) / float(bins);
            let counts = list();
            i = 0;
            while i < bins {
                counts.push(0);
                i += 1;
            }
            i = 0;
            while i < n {
                let b = int((Xa.data[i * d + j] - mn) / width);
                if b < 0 {
                    b = 0;
                }
                if b >= bins {
                    b = bins - 1;
                }
                counts[b] = counts[b] + 1;
                i += 1;
            }
            // smoothed probabilities
            let probs = list();
            i = 0;
            while i < bins {
                probs.push((float(counts[i]) + alpha) / (float(n) + alpha * float(bins)));
                i += 1;
            }
            hists.push(probs);
            edges_all.push(list(mn, width, bins));
            j += 1;
        }
        let raw = list();
        let r = 0;
        while r < n {
            let s = 0.0;
            j = 0;
            while j < d {
                let e = edges_all[j];
                let b = int((Xa.data[r * d + j] - e[0]) / e[1]);
                if b < 0 {
                    b = 0;
                }
                if b >= int(e[2]) {
                    b = int(e[2]) - 1;
                }
                s += -ln(hists[j][b]);
                j += 1;
            }
            raw.push(s);
            r += 1;
        }
        let thr = contamination_threshold(raw, float(self._params["contamination"]));
        let signed = list();
        r = 0;
        while r < n {
            signed.push(thr - raw[r]);
            r += 1;
        }
        let labels = list();
        r = 0;
        while r < n {
            if signed[r] < 0.0 {
                labels.push(-1.0);
            } else {
                labels.push(1.0);
            }
            r += 1;
        }
        self.histograms_ = hists;
        self.edges_ = edges_all;
        self.threshold_ = thr;
        self.offset_ = thr;
        self.decision_scores_ = signed;
        self.labels_ = labels;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("HBOS.decision_function", X);
        core.check_n_features("HBOS.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let out = list();
        let r = 0;
        while r < n {
            let s = 0.0;
            let j = 0;
            while j < d {
                let e = self.edges_[j];
                let b = int((Xa.data[r * d + j] - e[0]) / e[1]);
                if b < 0 {
                    b = 0;
                }
                if b >= int(e[2]) {
                    b = int(e[2]) - 1;
                }
                s += -ln(self.histograms_[j][b]);
                j += 1;
            }
            out.push(self.threshold_ - s);
            r += 1;
        }
        return u.from_list(out);
    }

    public fn clone(self) {
        return self._inherit_params(new HBOS());
    }
}

// ---------------------------------------------------------------------------
// 6. COPOD
// ---------------------------------------------------------------------------

/// Per-dimension negative log tail probabilities of one sample.
///
/// Returns `map("l", left, "r", right)` where `left[d] = -log(U_d(x_d))` and
/// `right[d] = -log(1 - U_d(x_d) + 1/n)`; `U_d` is the empirical CDF of column
/// `d`.  A sample far in the *upper* tail of a column therefore has a large
/// `right` entry and a near-zero `left` entry, which is exactly why both tails
/// must be considered.
public fn copod_tails(sorted_columns: list, n: int, vals: list) -> map {
    let d = len(sorted_columns);
    let left = list();
    let right = list();
    let j = 0;
    while j < d {
        let p = ecdf(sorted_columns[j], vals[j]);
        left.push(-ln(u.clip_prob(p)));
        right.push(-ln(u.clip_prob(1.0 - p + 1.0 / float(n))));
        j += 1;
    }
    return map("l", left, "r", right);
}

/// Skewness-corrected COPOD aggregate.
///
/// For a column with positive skew the left tail is the heavy one, so `L` is
/// attributed to the "left" aggregate and `R` to the "right" one; negative skew
/// swaps them.  The three reported aggregates are the left sum, the right sum
/// and their average, and COPOD takes the largest (an outlier only has to be
/// extreme on one side).
public fn copod_score(sorted_columns: list, skews: list, n: int, vals: list) -> float {
    let t = copod_tails(sorted_columns, n, vals);
    let left = t["l"];
    let right = t["r"];
    let d = len(sorted_columns);
    let sl = 0.0;
    let sr = 0.0;
    let j = 0;
    while j < d {
        if skews[j] >= 0.0 {
            sl += left[j];
            sr += right[j];
        } else {
            sl += right[j];
            sr += left[j];
        }
        j += 1;
    }
    let best = sl;
    if sr > best {
        best = sr;
    }
    let avg = 0.5 * (sl + sr);
    if avg > best {
        best = avg;
    }
    return best;
}

/// Copula-based outlier detection: tail probabilities of the empirical copula.
public class COPOD extends BaseOutlierDetector {
    public let sorted_columns_: list;
    public let skews_: list;
    public let threshold_: float;
    public let offset_: float;

    fn new(contamination = 0.1) {
        self._init_od("COPOD");
        self._params = map("contamination", contamination);
        self.sorted_columns_ = list();
        self.skews_ = list();
        self.threshold_ = 0.0;
        self.offset_ = 0.0;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("COPOD.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let cols = list();
        let skews = list();
        let j = 0;
        while j < d {
            let col = list();
            let i = 0;
            while i < n {
                col.push(Xa.data[i * d + j]);
                i += 1;
            }
            cols.push(u.sort_floats(col));
            skews.push(skewness(col));
            j += 1;
        }
        let raw = list();
        let r = 0;
        while r < n {
            let vals = list();
            j = 0;
            while j < d {
                vals.push(Xa.data[r * d + j]);
                j += 1;
            }
            raw.push(copod_score(cols, skews, n, vals));
            r += 1;
        }
        let thr = contamination_threshold(raw, float(self._params["contamination"]));
        let signed = list();
        r = 0;
        while r < n {
            signed.push(thr - raw[r]);
            r += 1;
        }
        let labels = list();
        r = 0;
        while r < n {
            if signed[r] < 0.0 {
                labels.push(-1.0);
            } else {
                labels.push(1.0);
            }
            r += 1;
        }
        self.sorted_columns_ = cols;
        self.skews_ = skews;
        self.threshold_ = thr;
        self.offset_ = thr;
        self.decision_scores_ = signed;
        self.labels_ = labels;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("COPOD.decision_function", X);
        core.check_n_features("COPOD.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let out = list();
        let r = 0;
        while r < n {
            let vals = list();
            let j = 0;
            while j < d {
                vals.push(Xa.data[r * d + j]);
                j += 1;
            }
            out.push(self.threshold_ - copod_score(self.sorted_columns_, self.skews_,
                                                  len(self.sorted_columns_[0]), vals));
            r += 1;
        }
        return u.from_list(out);
    }

    public fn clone(self) {
        return self._inherit_params(new COPOD());
    }
}

// ---------------------------------------------------------------------------
// 7. ECOD
// ---------------------------------------------------------------------------

/// Skewness-corrected ECOD aggregate: the larger of the two tail sums.
public fn ecod_score(sorted_columns: list, skews: list, n: int, vals: list) -> float {
    let t = copod_tails(sorted_columns, n, vals);
    let left = t["l"];
    let right = t["r"];
    let d = len(sorted_columns);
    let sl = 0.0;
    let sr = 0.0;
    let j = 0;
    while j < d {
        if skews[j] >= 0.0 {
            sl += left[j];
            sr += right[j];
        } else {
            sl += right[j];
            sr += left[j];
        }
        j += 1;
    }
    if sr > sl {
        return sr;
    }
    return sl;
}

/// Empirical-CDF outlier detection with a skewness-aware tail choice.
public class ECOD extends BaseOutlierDetector {
    public let sorted_columns_: list;
    public let skews_: list;
    public let threshold_: float;
    public let offset_: float;

    fn new(contamination = 0.1) {
        self._init_od("ECOD");
        self._params = map("contamination", contamination);
        self.sorted_columns_ = list();
        self.skews_ = list();
        self.threshold_ = 0.0;
        self.offset_ = 0.0;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("ECOD.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let cols = list();
        let skews = list();
        let j = 0;
        while j < d {
            let col = list();
            let i = 0;
            while i < n {
                col.push(Xa.data[i * d + j]);
                i += 1;
            }
            cols.push(u.sort_floats(col));
            skews.push(skewness(col));
            j += 1;
        }
        // ECOD keeps the two skew-selected tail sums and reports the larger one;
        // unlike COPOD it has no averaging (copula) term.
        let raw = list();
        let r = 0;
        while r < n {
            let vals = list();
            j = 0;
            while j < d {
                vals.push(Xa.data[r * d + j]);
                j += 1;
            }
            raw.push(ecod_score(cols, skews, n, vals));
            r += 1;
        }
        let thr = contamination_threshold(raw, float(self._params["contamination"]));
        let signed = list();
        r = 0;
        while r < n {
            signed.push(thr - raw[r]);
            r += 1;
        }
        let labels = list();
        r = 0;
        while r < n {
            if signed[r] < 0.0 {
                labels.push(-1.0);
            } else {
                labels.push(1.0);
            }
            r += 1;
        }
        self.sorted_columns_ = cols;
        self.skews_ = skews;
        self.threshold_ = thr;
        self.offset_ = thr;
        self.decision_scores_ = signed;
        self.labels_ = labels;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("ECOD.decision_function", X);
        core.check_n_features("ECOD.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let out = list();
        let r = 0;
        while r < n {
            let vals = list();
            let j = 0;
            while j < d {
                vals.push(Xa.data[r * d + j]);
                j += 1;
            }
            out.push(self.threshold_ - ecod_score(self.sorted_columns_, self.skews_,
                                                  len(self.sorted_columns_[0]), vals));
            r += 1;
        }
        return u.from_list(out);
    }

    public fn clone(self) {
        return self._inherit_params(new ECOD());
    }
}

// ---------------------------------------------------------------------------
// 8. MahalanobisDetector
// ---------------------------------------------------------------------------

/// Mahalanobis distance from the (robust or classical) mean.
public class MahalanobisDetector extends BaseOutlierDetector {
    public let location_: NDArray;
    public let precision_: NDArray;
    public let threshold_: float;
    public let offset_: float;

    fn new(robust: bool = true, contamination = 0.1) {
        self._init_od("MahalanobisDetector");
        self._params = map("robust", robust, "contamination", contamination);
        self.location_ = null;
        self.precision_ = null;
        self.threshold_ = 0.0;
        self.offset_ = 0.0;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("MahalanobisDetector.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let loc = u.col_means(Xa);
        let cov = cov_of(Xa, loc);
        let inv = ll.inv(cov);
        if self._params["robust"] {
            // one reweighting step with the chi-square-like cut at 97.5%
            let dist = list();
            let i = 0;
            while i < n {
                dist.push(u.mahalanobis(u.row_list(Xa, i, d), loc, inv));
                i += 1;
            }
            let cut = contamination_threshold(dist, 0.05);
            let keep = list();
            i = 0;
            while i < n {
                if dist[i] <= cut {
                    keep.push(i);
                }
                i += 1;
            }
            if len(keep) > d + 1 {
                let sub = u.take_rows(Xa, keep);
                let loc2 = u.col_means(sub);
                let cov2 = cov_of(sub, loc2);
                let inv2 = ll.inv(cov2);
                let raw = list();
                i = 0;
                while i < n {
                    raw.push(u.mahalanobis(u.row_list(Xa, i, d), loc2, inv2));
                    i += 1;
                }
                let thr = contamination_threshold(raw, float(self._params["contamination"]));
                let signed = list();
                i = 0;
                while i < n {
                    signed.push(thr - raw[i]);
                    i += 1;
                }
                let labels = list();
                i = 0;
                while i < n {
                    if signed[i] < 0.0 {
                        labels.push(-1.0);
                    } else {
                        labels.push(1.0);
                    }
                    i += 1;
                }
                self.location_ = u.from_list(loc2);
                self.precision_ = inv2;
                self.threshold_ = thr;
                self.offset_ = thr;
                self.decision_scores_ = signed;
                self.labels_ = labels;
                self.n_features_in_ = d;
                self._fitted = true;
                return self;
            }
        }
        let raw = list();
        let i = 0;
        while i < n {
            raw.push(u.mahalanobis(u.row_list(Xa, i, d), loc, inv));
            i += 1;
        }
        let thr = contamination_threshold(raw, float(self._params["contamination"]));
        let signed = list();
        i = 0;
        while i < n {
            signed.push(thr - raw[i]);
            i += 1;
        }
        let labels = list();
        i = 0;
        while i < n {
            if signed[i] < 0.0 {
                labels.push(-1.0);
            } else {
                labels.push(1.0);
            }
            i += 1;
        }
        self.location_ = u.from_list(loc);
        self.precision_ = inv;
        self.threshold_ = thr;
        self.offset_ = thr;
        self.decision_scores_ = signed;
        self.labels_ = labels;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("MahalanobisDetector.decision_function", X);
        core.check_n_features("MahalanobisDetector.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let loc = list_of(self.location_);
        let out = list();
        let i = 0;
        while i < n {
            out.push(self.threshold_ - u.mahalanobis(u.row_list(Xa, i, d), loc, self.precision_));
            i += 1;
        }
        return u.from_list(out);
    }

    public fn clone(self) {
        return self._inherit_params(new MahalanobisDetector());
    }
}

// ---------------------------------------------------------------------------
// 9. KNNOutlierDetector
// ---------------------------------------------------------------------------

/// Distance to the k-th nearest neighbour (a simple, inductive density score).
public class KNNOutlierDetector extends BaseOutlierDetector {
    public let X_train_: NDArray;
    public let threshold_: float;
    public let offset_: float;

    fn new(n_neighbors: int = 5, metric: string = "euclidean", contamination = 0.1) {
        self._init_od("KNNOutlierDetector");
        self._params = map(
            "n_neighbors", n_neighbors,
            "metric", metric,
            "contamination", contamination
        );
        self.X_train_ = null;
        self.threshold_ = 0.0;
        self.offset_ = 0.0;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("KNNOutlierDetector.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = int(self._params["n_neighbors"]);
        if k > n - 1 {
            k = n - 1;
        }
        if k < 1 {
            throw "KNNOutlierDetector: n_neighbors must be >= 1";
        }
        let D = u.pairwise_distances(Xa, null, self._params["metric"]);
        let raw = list();
        let i = 0;
        while i < n {
            let order = u.kneighbors_rows(D, i, k, true);
            let s = 0.0;
            let q = 0;
            while q < len(order) {
                s += D.data[i * n + order[q]];
                q += 1;
            }
            raw.push(u.safe_div(s, float(len(order)), 0.0));
            i += 1;
        }
        let thr = contamination_threshold(raw, float(self._params["contamination"]));
        let signed = list();
        i = 0;
        while i < n {
            signed.push(thr - raw[i]);
            i += 1;
        }
        let labels = list();
        i = 0;
        while i < n {
            if signed[i] < 0.0 {
                labels.push(-1.0);
            } else {
                labels.push(1.0);
            }
            i += 1;
        }
        self.X_train_ = u.clone_array(Xa);
        self.threshold_ = thr;
        self.offset_ = thr;
        self.decision_scores_ = signed;
        self.labels_ = labels;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn decision_function(self, X) {
        let Xa = core.check_X("KNNOutlierDetector.decision_function", X);
        core.check_n_features("KNNOutlierDetector.decision_function", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let m = self.X_train_.shape[0];
        let k = int(self._params["n_neighbors"]);
        let out = list();
        let i = 0;
        while i < n {
            let row = u.row_list(Xa, i, d);
            let dist = list();
            let j = 0;
            while j < m {
                dist.push(u.distance(row, u.row_list(self.X_train_, j, d), self._params["metric"]));
                j += 1;
            }
            let order = u.argsort_floats(dist, false);
            let s = 0.0;
            let q = 0;
            while q < k and q < len(order) {
                s += dist[order[q]];
                q += 1;
            }
            out.push(self.threshold_ - u.safe_div(s, float(k), 0.0));
            i += 1;
        }
        return u.from_list(out);
    }

    public fn clone(self) {
        return self._inherit_params(new KNNOutlierDetector());
    }
}

// ---------------------------------------------------------------------------
// comparison helper
// ---------------------------------------------------------------------------

/// Run several detectors on the same data and report agreement.
public fn compare_detectors(detectors: list, X) -> list {
    let Xa = core.check_X("compare_detectors", X);
    let out = list();
    let i = 0;
    while i < len(detectors) {
        let det = detectors[i];
        det.fit(Xa);
        out.push(map(
            "name", det.kind(),
            "n_outliers", int(det.contamination_rate() * float(Xa.shape[0]) + 0.5),
            "rate", det.contamination_rate()
        ));
        i += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// phase-4 addition: z-score detector
// ---------------------------------------------------------------------------

/// Per-feature z-score outlier detector: a row's raw score is the LARGEST
/// absolute z across its features, so a single extreme coordinate flags the
/// row. `contamination` sets the fraction of training rows labeled -1 (the
/// highest scores), matching the other detectors.
///
/// Honest limitation, documented: per-feature z-scores assume roughly Gaussian
/// marginals and miss outliers that are only visible in feature
/// *combinations* — use IsolationForest or COPOD for that.
public class ZScoreDetector extends BaseOutlierDetector {
    public let mean_: list;
    public let var_: list;
    public let threshold_: float;

    fn new(contamination: float = 0.1) {
        self._init_od("ZScoreDetector");
        self._params = map("contamination", contamination);
        self.mean_ = list();
        self.var_ = list();
        self.threshold_ = 0.0;
    }

    /// Max-|z| score for every row against the fitted mean/std.
    fn zscores(self, Xa) -> list {
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let out = list();
        let i = 0;
        while i < n {
            let best = 0.0;
            let c = 0;
            while c < d {
                let sd = sqrt(self.var_[c]);
                if sd <= 0.0 {
                    c += 1;
                    continue;
                }
                let z = abs(Xa.data[i * d + c] - self.mean_[c]) / sd;
                if z > best {
                    best = z;
                }
                c += 1;
            }
            out.push(best);
            i += 1;
        }
        return out;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("ZScoreDetector.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let means = u.col_means(Xa);
        let vars_ = list();
        let c = 0;
        while c < d {
            let s = 0.0;
            let i = 0;
            while i < n {
                let dv = Xa.data[i * d + c] - means[c];
                s += dv * dv;
                i += 1;
            }
            vars_.push(u.safe_div(s, float(n)));
            c += 1;
        }
        self.mean_ = means;
        self.var_ = vars_;
        let raw = self.zscores(Xa);
        let thr = contamination_threshold(raw, float(self._params["contamination"]));
        let signed = list();
        let labels = list();
        let i = 0;
        while i < n {
            signed.push(thr - raw[i]);
            if signed[i] < 0.0 {
                labels.push(-1.0);
            } else {
                labels.push(1.0);
            }
            i += 1;
        }
        self.threshold_ = thr;
        self.decision_scores_ = signed;
        self.labels_ = labels;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    /// `threshold_ - max|z|`: positive = inlier, negative = outlier.
    public fn decision_function(self, X) {
        let Xa = core.check_X("ZScoreDetector.decision_function", X);
        core.check_n_features("ZScoreDetector.decision_function", self, Xa);
        let raw = self.zscores(Xa);
        let out = list();
        let i = 0;
        while i < len(raw) {
            out.push(self.threshold_ - raw[i]);
            i += 1;
        }
        return u.from_list(out);
    }

    /// Raw max-|z| scores (higher = more anomalous).
    public fn score_samples(self, X) {
        let Xa = core.check_X("ZScoreDetector.score_samples", X);
        core.check_n_features("ZScoreDetector.score_samples", self, Xa);
        return u.from_list(self.zscores(Xa));
    }

    public fn clone(self) {
        return self._inherit_params(new ZScoreDetector());
    }
}
