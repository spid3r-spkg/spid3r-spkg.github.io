// decomposition.mt — matrix decomposition and dimensionality reduction.
//
// Catalogue
//   1. PCA                   6. FastICA
//   2. IncrementalPCA        7. FactorAnalysis
//   3. KernelPCA             8. NMF
//   4. SparsePCA             9. RandomProjection
//   5. TruncatedSVD         10. FeatureAgglomeration
//
// Every class is a transformer: `fit`, `transform`, `fit_transform` and — where
// the mapping is invertible — `inverse_transform`.

import "landlord/lib" as ll;
import { NDArray } from "landlord/core";
import "utils" as u;
import "core" as core;
import { BaseTransformer } from "core";
import { AgglomerativeClustering, top_eigenvectors } from "cluster";

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------

/// A 1-D NDArray as a plain list.
public fn list_of(a) {
    let out = list();
    let i = 0;
    while i < len(a.data) {
        out.push(a.data[i]);
        i += 1;
    }
    return out;
}

/// Row-wise mean subtraction.
public fn center_rows(X, mean: list) {
    let n = X.shape[0];
    let d = X.shape[1];
    let out = list();
    let i = 0;
    while i < n {
        let j = 0;
        while j < d {
            out.push(X.data[i * d + j] - mean[j]);
            j += 1;
        }
        i += 1;
    }
    return new NDArray(list(n, d), out, "float");
}

/// `A @ B` for two dense float arrays.
public fn matmul_ab(A, B) {
    let n = A.shape[0];
    let d = A.shape[1];
    let m = B.shape[1];
    let out = list();
    let i = 0;
    while i < n {
        let c = 0;
        while c < m {
            let s = 0.0;
            let q = 0;
            while q < d {
                s += A.data[i * d + q] * B.data[q * m + c];
                q += 1;
            }
            out.push(s);
            c += 1;
        }
        i += 1;
    }
    return new NDArray(list(n, m), out, "float");
}

/// `A @ B^T` for two dense float arrays.
public fn matmul_abt(A, B) {
    let n = A.shape[0];
    let d = A.shape[1];
    let k = B.shape[0];
    let out = list();
    let i = 0;
    while i < n {
        let c = 0;
        while c < k {
            let s = 0.0;
            let q = 0;
            while q < d {
                s += A.data[i * d + q] * B.data[c * d + q];
                q += 1;
            }
            out.push(s);
            c += 1;
        }
        i += 1;
    }
    return new NDArray(list(n, k), out, "float");
}

/// The first `k` rows of a `(r, d)` array.
public fn first_rows(A, k: int) {
    let d = A.shape[1];
    let out = list();
    let i = 0;
    while i < k and i < A.shape[0] {
        let j = 0;
        while j < d {
            out.push(A.data[i * d + j]);
            j += 1;
        }
        i += 1;
    }
    return new NDArray(list(k, d), out, "float");
}

/// Resolve `n_components` against the data shape.
public fn resolve_components(spec, n: int, d: int) -> int {
    let cap = d;
    if n < cap {
        cap = n;
    }
    if spec == null {
        return cap;
    }
    let k = int(spec);
    if k < 1 {
        k = 1;
    }
    if k > cap {
        k = cap;
    }
    return k;
}

/// Elementwise soft-thresholding.
public fn soft(v: float, t: float) -> float {
    if v > t {
        return v - t;
    }
    if v < -t {
        return v + t;
    }
    return 0.0;
}

/// Variance / ratio bookkeeping shared by the PCA family.
public fn variance_report(s: list, ddof: int) -> map {
    let ev = list();
    let total = 0.0;
    let dd = float(ddof);
    if dd < 1.0 {
        dd = 1.0;
    }
    let i = 0;
    while i < len(s) {
        let v = s[i] * s[i] / dd;
        ev.push(v);
        total += v;
        i += 1;
    }
    let ratio = list();
    i = 0;
    while i < len(ev) {
        if total > 0.0 {
            ratio.push(ev[i] / total);
        } else {
            ratio.push(0.0);
        }
        i += 1;
    }
    return map("variance", ev, "ratio", ratio);
}

// ---------------------------------------------------------------------------
// 1. PCA
// ---------------------------------------------------------------------------

/// Principal component analysis via SVD of the centred data matrix.
public class PCA extends BaseTransformer {
    public let mean_: NDArray;
    /// `(n_components, n_features)` — each row is a principal axis.
    public let components_: NDArray;
    public let explained_variance_: list;
    public let explained_variance_ratio_: list;
    public let singular_values_: list;
    public let n_components_: int;

    fn new(n_components = null, whiten: bool = false) {
        self._init_tr("PCA");
        self._params = map("n_components", n_components, "whiten", whiten);
        self.mean_ = null;
        self.components_ = null;
        self.explained_variance_ = list();
        self.explained_variance_ratio_ = list();
        self.singular_values_ = list();
        self.n_components_ = 0;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("PCA.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let mu = u.col_means(Xa);
        let Xc = center_rows(Xa, mu);
        let res = ll.svd(Xc).unwrap();
        let vt = res["vt"];
        let s = res["s"];
        let k = resolve_components(self._params["n_components"], n, d);
        let rep = variance_report(list_of(s), n - 1);
        self.mean_ = u.from_list(mu);
        self.components_ = first_rows(vt, k);
        self.explained_variance_ = rep["variance"];
        self.explained_variance_ratio_ = rep["ratio"];
        self.singular_values_ = list_of(s);
        self.n_components_ = k;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("PCA.transform", X);
        core.check_n_features("PCA.transform", self, Xa);
        let Xc = center_rows(Xa, list_of(self.mean_));
        let Z = matmul_abt(Xc, self.components_);
        if not self._params["whiten"] {
            return Z;
        }
        let n = Z.shape[0];
        let k = Z.shape[1];
        let out = list();
        let i = 0;
        while i < n {
            let c = 0;
            while c < k {
                let v = self.explained_variance_[c];
                if v > 0.0 {
                    out.push(Z.data[i * k + c] / sqrt(v));
                } else {
                    out.push(0.0);
                }
                c += 1;
            }
            i += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn inverse_transform(self, Z) {
        let Za = core.check_X("PCA.inverse_transform", Z);
        if Za.shape[1] != self.n_components_ {
            throw "PCA.inverse_transform: expected " + string(self.n_components_) + " columns, got " + string(Za.shape[1]);
        }
        let Y = Za;
        if self._params["whiten"] {
            let n = Za.shape[0];
            let k = Za.shape[1];
            let out = list();
            let i = 0;
            while i < n {
                let c = 0;
                while c < k {
                    out.push(Za.data[i * k + c] * sqrt(self.explained_variance_[c]));
                    c += 1;
                }
                i += 1;
            }
            Y = new NDArray(list(n, k), out, "float");
        }
        let Xr = matmul_ab(Y, self.components_);
        let n2 = Xr.shape[0];
        let d = Xr.shape[1];
        let mu = list_of(self.mean_);
        let out2 = list();
        let i2 = 0;
        while i2 < n2 {
            let j = 0;
            while j < d {
                out2.push(Xr.data[i2 * d + j] + mu[j]);
                j += 1;
            }
            i2 += 1;
        }
        return new NDArray(list(n2, d), out2, "float");
    }

    /// Cumulative share of variance explained by the first `k` components.
    public fn cumulative_variance_ratio(self) -> list {
        let out = list();
        let acc = 0.0;
        let i = 0;
        while i < len(self.explained_variance_ratio_) {
            acc += self.explained_variance_ratio_[i];
            out.push(acc);
            i += 1;
        }
        return out;
    }

    public fn clone(self) {
        return self._inherit_params(new PCA());
    }
}

// ---------------------------------------------------------------------------
// 2. IncrementalPCA
// ---------------------------------------------------------------------------

/// PCA fitted over batches with a mean-corrected incremental SVD.
///
/// The running state is `(n_seen, mean, diag(s) Vt)`, so memory is
/// O(n_components * n_features) plus the current batch — the full data matrix is
/// never held at once.
public class IncrementalPCA extends BaseTransformer {
    public let mean_: NDArray;
    public let components_: NDArray;
    public let explained_variance_: list;
    public let explained_variance_ratio_: list;
    public let singular_values_: list;
    public let n_components_: int;
    public let n_samples_seen_: int;

    fn new(n_components = null, batch_size = null, whiten: bool = false) {
        self._init_tr("IncrementalPCA");
        self._params = map(
            "n_components", n_components,
            "batch_size", batch_size,
            "whiten", whiten
        );
        self.mean_ = null;
        self.components_ = null;
        self.explained_variance_ = list();
        self.explained_variance_ratio_ = list();
        self.singular_values_ = list();
        self.n_components_ = 0;
        self.n_samples_seen_ = 0;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("IncrementalPCA.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = resolve_components(self._params["n_components"], n, d);
        let bs = self._params["batch_size"];
        if bs == null {
            bs = n;
            if bs > 256 {
                bs = 256;
            }
        }
        let batch = int(bs);
        if batch < k {
            batch = k;
        }
        let n_seen = 0;
        let mean = list();
        let i = 0;
        while i < d {
            mean.push(0.0);
            i += 1;
        }
        let svt = list();
        i = 0;
        while i < k * d {
            svt.push(0.0);
            i += 1;
        }
        let kk = 0;
        let start = 0;
        while start < n {
            let stop = start + batch;
            if stop > n {
                stop = n;
            }
            let m = stop - start;
            let bmean = list();
            let j = 0;
            while j < d {
                bmean.push(0.0);
                j += 1;
            }
            let r = 0;
            while r < m {
                let j2 = 0;
                while j2 < d {
                    bmean[j2] = bmean[j2] + Xa.data[(start + r) * d + j2];
                    j2 += 1;
                }
                r += 1;
            }
            j = 0;
            while j < d {
                bmean[j] = bmean[j] / float(m);
                j += 1;
            }
            let ntot = n_seen + m;
            let new_mean = list();
            j = 0;
            while j < d {
                new_mean.push((float(n_seen) * mean[j] + float(m) * bmean[j]) / float(ntot));
                j += 1;
            }
            let shift = list();
            j = 0;
            while j < d {
                shift.push(new_mean[j] - mean[j]);
                j += 1;
            }
            let rows = list();
            let sqrt_old = sqrt(float(n_seen));
            let r2 = 0;
            while r2 < kk {
                let row = list();
                j = 0;
                while j < d {
                    row.push(svt[r2 * d + j] - sqrt_old * shift[j]);
                    j += 1;
                }
                rows.push(row);
                r2 += 1;
            }
            let corr = list();
            j = 0;
            while j < d {
                corr.push(sqrt(float(n_seen) * float(m) / float(ntot)) * (bmean[j] - new_mean[j]));
                j += 1;
            }
            rows.push(corr);
            r2 = 0;
            while r2 < m {
                let row2 = list();
                j = 0;
                while j < d {
                    row2.push(Xa.data[(start + r2) * d + j] - new_mean[j]);
                    j += 1;
                }
                rows.push(row2);
                r2 += 1;
            }
            let M = u.from_rows(rows, d);
            let res = ll.svd(M).unwrap();
            let vt = res["vt"];
            let s = res["s"];
            let nrows = len(rows);
            let take = k;
            if take > nrows {
                take = nrows;
            }
            let new_svt = list();
            let r3 = 0;
            while r3 < take {
                let j3 = 0;
                while j3 < d {
                    new_svt.push(s.data[r3] * vt.data[r3 * d + j3]);
                    j3 += 1;
                }
                r3 += 1;
            }
            let pad = take;
            while pad < k {
                let j4 = 0;
                while j4 < d {
                    new_svt.push(0.0);
                    j4 += 1;
                }
                pad += 1;
            }
            svt = new_svt;
            kk = k;
            mean = new_mean;
            n_seen = ntot;
            start = stop;
        }
        // recover the final factors from the sketch
        let Mf = new NDArray(list(k, d), svt, "float");
        let res2 = ll.svd(Mf).unwrap();
        let vt2 = res2["vt"];
        let s2 = res2["s"];
        let rep = variance_report(list_of(s2), n_seen - 1);
        self.mean_ = u.from_list(mean);
        self.components_ = first_rows(vt2, k);
        self.explained_variance_ = rep["variance"];
        self.explained_variance_ratio_ = rep["ratio"];
        self.singular_values_ = list_of(s2);
        self.n_components_ = k;
        self.n_samples_seen_ = n_seen;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("IncrementalPCA.transform", X);
        core.check_n_features("IncrementalPCA.transform", self, Xa);
        let Xc = center_rows(Xa, list_of(self.mean_));
        let Z = matmul_abt(Xc, self.components_);
        if not self._params["whiten"] {
            return Z;
        }
        let n = Z.shape[0];
        let k = Z.shape[1];
        let out = list();
        let i = 0;
        while i < n {
            let c = 0;
            while c < k {
                let v = self.explained_variance_[c];
                if v > 0.0 {
                    out.push(Z.data[i * k + c] / sqrt(v));
                } else {
                    out.push(0.0);
                }
                c += 1;
            }
            i += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn inverse_transform(self, Z) {
        let Za = core.check_X("IncrementalPCA.inverse_transform", Z);
        let Xr = matmul_ab(Za, self.components_);
        let n = Xr.shape[0];
        let d = Xr.shape[1];
        let mu = list_of(self.mean_);
        let out = list();
        let i = 0;
        while i < n {
            let j = 0;
            while j < d {
                out.push(Xr.data[i * d + j] + mu[j]);
                j += 1;
            }
            i += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new IncrementalPCA());
    }
}

// ---------------------------------------------------------------------------
// 3. KernelPCA
// ---------------------------------------------------------------------------

/// Non-linear dimensionality reduction on the centred kernel Gram matrix.
public class KernelPCA extends BaseTransformer {
    public let X_fit_: NDArray;
    public let eigenvalues_: list;
    public let eigenvectors_: NDArray;
    public let n_components_: int;
    public let _row_mean: list;
    public let _grand_mean: float;

    fn new(n_components: int = 2, kernel: string = "rbf", gamma = null,
           degree: int = 3, coef0: float = 1.0, random_state = null) {
        self._init_tr("KernelPCA");
        self._params = map(
            "n_components", n_components,
            "kernel", kernel,
            "gamma", gamma,
            "degree", degree,
            "coef0", coef0,
            "random_state", random_state
        );
        self.X_fit_ = null;
        self.eigenvalues_ = list();
        self.eigenvectors_ = null;
        self.n_components_ = 0;
        self._row_mean = list();
        self._grand_mean = 0.0;
    }

    /// Resolved RBF gamma (1 / (d * var) when not given).
    public fn gamma_value(self, X) -> float {
        let g = self._params["gamma"];
        if g == null {
            return u.compute_gamma_scale(X);
        }
        return float(g);
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("KernelPCA.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let g = self.gamma_value(Xa);
        let kind = self._params["kernel"];
        let K = u.kernel_matrix(Xa, null, kind, g, float(self._params["coef0"]), int(self._params["degree"]));
        let rowmean = list();
        let i = 0;
        while i < n {
            let s = 0.0;
            let j = 0;
            while j < n {
                s += K.data[i * n + j];
                j += 1;
            }
            rowmean.push(s / float(n));
            i += 1;
        }
        let grand = 0.0;
        i = 0;
        while i < n {
            grand += rowmean[i];
            i += 1;
        }
        grand = grand / float(n);
        let Kc = list();
        i = 0;
        while i < n {
            let j = 0;
            while j < n {
                Kc.push(K.data[i * n + j] - rowmean[i] - rowmean[j] + grand);
                j += 1;
            }
            i += 1;
        }
        let Kcn = new NDArray(list(n, n), Kc, "float");
        let k = int(self._params["n_components"]);
        if k > n {
            k = n;
        }
        let V = top_eigenvectors(Kcn, n, k, 300);
        let ev = list();
        let c = 0;
        while c < k {
            let acc = 0.0;
            i = 0;
            while i < n {
                let s = 0.0;
                let j = 0;
                while j < n {
                    s += Kcn.data[i * n + j] * V[j * k + c];
                    j += 1;
                }
                acc += V[i * k + c] * s;
                i += 1;
            }
            ev.push(acc);
            c += 1;
        }
        self.X_fit_ = u.clone_array(Xa);
        self.eigenvalues_ = ev;
        self.eigenvectors_ = new NDArray(list(n, k), V, "float");
        self.n_components_ = k;
        self._row_mean = rowmean;
        self._grand_mean = grand;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("KernelPCA.transform", X);
        core.check_n_features("KernelPCA.transform", self, Xa);
        let m = Xa.shape[0];
        let n = self.X_fit_.shape[0];
        let g = self.gamma_value(self.X_fit_);
        let kind = self._params["kernel"];
        let Kn = u.kernel_matrix(Xa, self.X_fit_, kind, g, float(self._params["coef0"]), int(self._params["degree"]));
        let k = self.n_components_;
        let out = list();
        let i = 0;
        while i < m {
            let srow = 0.0;
            let j = 0;
            while j < n {
                srow += Kn.data[i * n + j];
                j += 1;
            }
            srow = srow / float(n);
            let c = 0;
            while c < k {
                let acc = 0.0;
                j = 0;
                while j < n {
                    let kc = Kn.data[i * n + j] - self._row_mean[j] - srow + self._grand_mean;
                    acc += kc * self.eigenvectors_.data[j * k + c];
                    j += 1;
                }
                let lam = self.eigenvalues_[c];
                if lam > 1.0e-12 {
                    out.push(acc / sqrt(lam));
                } else {
                    out.push(0.0);
                }
                c += 1;
            }
            i += 1;
        }
        return new NDArray(list(m, k), out, "float");
    }

    /// Mean squared reconstruction error of the truncated kernel expansion.
    public fn reconstruction_error(self, X) -> float {
        let Xa = core.check_X("KernelPCA.reconstruction_error", X);
        let Z = self.transform(Xa);
        let n = Z.shape[0];
        let k = Z.shape[1];
        let g = self.gamma_value(self.X_fit_);
        let kind = self._params["kernel"];
        let K = u.kernel_matrix(Xa, null, kind, g, float(self._params["coef0"]), int(self._params["degree"]));
        let err = 0.0;
        let i = 0;
        while i < n {
            let approx = 0.0;
            let c = 0;
            while c < k {
                approx += Z.data[i * k + c] * Z.data[i * k + c];
                c += 1;
            }
            err += K.data[i * n + i] - approx;
            i += 1;
        }
        return err / float(n);
    }

    public fn clone(self) {
        return self._inherit_params(new KernelPCA());
    }
}

// ---------------------------------------------------------------------------
// 4. SparsePCA
// ---------------------------------------------------------------------------

/// Sparse principal components via alternating regression with an L1 penalty.
///
/// Given components `V`, the codes `A` solve a ridge problem; `V` is then
/// soft-thresholded and renormalised. This is the elastic-net formulation of
/// sparse PCA (Zou, Hastie & Tibshirani) rather than the semi-definite
/// programme, and it is documented as such.
public class SparsePCA extends BaseTransformer {
    public let mean_: NDArray;
    public let components_: NDArray;
    public let n_components_: int;
    public let n_iter_: int;
    public let converged_: bool;
    public let objective_: float;
    public let sparsity_: list;

    fn new(n_components: int = 2, alpha: float = 1.0, ridge: float = 0.1,
           max_iter: int = 100, tol: float = 1.0e-5, random_state = null) {
        self._init_tr("SparsePCA");
        self._params = map(
            "n_components", n_components,
            "alpha", alpha,
            "ridge", ridge,
            "max_iter", max_iter,
            "tol", tol,
            "random_state", random_state
        );
        self.mean_ = null;
        self.components_ = null;
        self.n_components_ = 0;
        self.n_iter_ = 0;
        self.converged_ = false;
        self.objective_ = 0.0;
        self.sparsity_ = list();
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("SparsePCA.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = resolve_components(self._params["n_components"], n, d);
        let alpha = float(self._params["alpha"]);
        let ridge = float(self._params["ridge"]);
        let mu = u.col_means(Xa);
        let Xc = center_rows(Xa, mu);
        let res = ll.svd(Xc).unwrap();
        let V = first_rows(res["vt"], k);
        let max_iter = int(self._params["max_iter"]);
        let tol = float(self._params["tol"]);
        let prev = -1.0;
        let obj = 0.0;
        let iter = 0;
        let converged = false;
        let A = null;
        while iter < max_iter {
            // codes: A = Xc V^T (V V^T + ridge I)^-1
            let G = matmul_abt(V, V);
            let i = 0;
            while i < k {
                G.data[i * k + i] = G.data[i * k + i] + ridge;
                i += 1;
            }
            let Ginv = ll.inv(G);
            let T = matmul_abt(Xc, V);
            A = matmul_ab(T, Ginv);
            // dictionary: V = soft(A^T Xc / n, alpha), then unit rows
            let B = matmul_ab(A.transpose(), Xc);
            let rows = list();
            let r = 0;
            while r < k {
                let row = list();
                let j = 0;
                while j < d {
                    row.push(soft(B.data[r * d + j] / float(n), alpha));
                    j += 1;
                }
                let norm = 0.0;
                j = 0;
                while j < d {
                    norm += row[j] * row[j];
                    j += 1;
                }
                norm = sqrt(norm);
                if norm > 1.0e-12 {
                    j = 0;
                    while j < d {
                        row[j] = row[j] / norm;
                        j += 1;
                    }
                }
                rows.push(row);
                r += 1;
            }
            V = u.from_rows(rows, d);
            // objective
            let R = matmul_ab(A, V);
            let err = 0.0;
            i = 0;
            while i < n {
                let j = 0;
                while j < d {
                    let dv = Xc.data[i * d + j] - R.data[i * d + j];
                    err += dv * dv;
                    j += 1;
                }
                i += 1;
            }
            let l1 = 0.0;
            r = 0;
            while r < k {
                let j = 0;
                while j < d {
                    l1 += abs(V.data[r * d + j]);
                    j += 1;
                }
                r += 1;
            }
            let l2 = 0.0;
            i = 0;
            while i < n * k {
                l2 += A.data[i] * A.data[i];
                i += 1;
            }
            obj = err / float(n) + alpha * l1 + 0.5 * ridge * l2;
            iter += 1;
            if prev >= 0.0 {
                if abs(prev - obj) <= tol * abs(prev) {
                    converged = true;
                    break;
                }
            }
            prev = obj;
        }
        let sp = list();
        let r2 = 0;
        while r2 < k {
            let zeros = 0;
            let j = 0;
            while j < d {
                if abs(V.data[r2 * d + j]) < 1.0e-12 {
                    zeros += 1;
                }
                j += 1;
            }
            sp.push(float(zeros) / float(d));
            r2 += 1;
        }
        self.mean_ = u.from_list(mu);
        self.components_ = V;
        self.n_components_ = k;
        self.n_iter_ = iter;
        self.converged_ = converged;
        self.objective_ = obj;
        self.sparsity_ = sp;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("SparsePCA.transform", X);
        core.check_n_features("SparsePCA.transform", self, Xa);
        let Xc = center_rows(Xa, list_of(self.mean_));
        return matmul_abt(Xc, self.components_);
    }

    public fn clone(self) {
        return self._inherit_params(new SparsePCA());
    }
}

// ---------------------------------------------------------------------------
// 5. TruncatedSVD
// ---------------------------------------------------------------------------

/// Dimensionality reduction for sparse-style non-centred data (LSA).
public class TruncatedSVD extends BaseTransformer {
    public let components_: NDArray;
    public let singular_values_: list;
    public let explained_variance_: list;
    public let explained_variance_ratio_: list;
    public let n_components_: int;

    fn new(n_components: int = 2, random_state = null) {
        self._init_tr("TruncatedSVD");
        self._params = map("n_components", n_components, "random_state", random_state);
        self.components_ = null;
        self.singular_values_ = list();
        self.explained_variance_ = list();
        self.explained_variance_ratio_ = list();
        self.n_components_ = 0;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("TruncatedSVD.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = resolve_components(self._params["n_components"], n, d);
        let res = ll.svd(Xa).unwrap();
        let s = list_of(res["s"]);
        let total = 0.0;
        let i = 0;
        while i < len(s) {
            total += s[i] * s[i];
            i += 1;
        }
        let ratio = list();
        i = 0;
        while i < len(s) {
            if total > 0.0 {
                ratio.push(s[i] * s[i] / total);
            } else {
                ratio.push(0.0);
            }
            i += 1;
        }
        self.components_ = first_rows(res["vt"], k);
        self.singular_values_ = s;
        self.explained_variance_ = ratio;
        self.explained_variance_ratio_ = ratio;
        self.n_components_ = k;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("TruncatedSVD.transform", X);
        core.check_n_features("TruncatedSVD.transform", self, Xa);
        return matmul_abt(Xa, self.components_);
    }

    public fn inverse_transform(self, Z) {
        let Za = core.check_X("TruncatedSVD.inverse_transform", Z);
        return matmul_ab(Za, self.components_);
    }

    public fn clone(self) {
        return self._inherit_params(new TruncatedSVD());
    }
}

// ---------------------------------------------------------------------------
// 6. FastICA
// ---------------------------------------------------------------------------

/// Independent component analysis with the symmetric FastICA fixed point and a
/// tanh contrast function.
public class FastICA extends BaseTransformer {
    public let mean_: NDArray;
    public let components_: NDArray;
    public let mixing_: NDArray;
    public let whitening_: NDArray;
    public let n_iter_: int;
    public let converged_: bool;
    public let n_components_: int;

    fn new(n_components = null, max_iter: int = 200, tol: float = 1.0e-4,
           random_state = null) {
        self._init_tr("FastICA");
        self._params = map(
            "n_components", n_components,
            "max_iter", max_iter,
            "tol", tol,
            "random_state", random_state
        );
        self.mean_ = null;
        self.components_ = null;
        self.mixing_ = null;
        self.whitening_ = null;
        self.n_iter_ = 0;
        self.converged_ = false;
        self.n_components_ = 0;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("FastICA.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = resolve_components(self._params["n_components"], n, d);
        let mu = u.col_means(Xa);
        let Xc = center_rows(Xa, mu);
        // whiten with PCA
        let res = ll.svd(Xc).unwrap();
        let vt = res["vt"];
        let s = list_of(res["s"]);
        let comp = first_rows(vt, k);
        let scale = list();
        let i = 0;
        while i < k {
            let si = s[i];
            if si > 1.0e-12 {
                scale.push(sqrt(float(n - 1)) / si);
            } else {
                scale.push(0.0);
            }
            i += 1;
        }
        // Z = Xc V^T diag(scale)  -> n x k
        let T = matmul_abt(Xc, comp);
        let Z = list();
        i = 0;
        while i < n {
            let c = 0;
            while c < k {
                Z.push(T.data[i * k + c] * scale[c]);
                c += 1;
            }
            i += 1;
        }
        let rng = u.random_state(self._params["random_state"]);
        // random orthogonal-ish start
        let W = list();
        i = 0;
        while i < k * k {
            W.push(rng.normal());
            i += 1;
        }
        W = orthonormal_rows(W, k);
        let max_iter = int(self._params["max_iter"]);
        let tol = float(self._params["tol"]);
        let iter = 0;
        let converged = false;
        while iter < max_iter {
            // W+ = E[Z g(W Z)] - E[g'(W Z)] W
            let newW = list();
            i = 0;
            while i < k * k {
                newW.push(0.0);
                i += 1;
            }
            let r = 0;
            while r < n {
                // s = W z
                let srow = list();
                let c = 0;
                while c < k {
                    let acc = 0.0;
                    let q = 0;
                    while q < k {
                        acc += W[c * k + q] * Z[r * k + q];
                        q += 1;
                    }
                    srow.push(acc);
                    c += 1;
                }
                c = 0;
                while c < k {
                    let g = u.tanh_scalar(srow[c]);
                    let gp = 1.0 - g * g;
                    let q = 0;
                    while q < k {
                        newW[c * k + q] = newW[c * k + q] + g * Z[r * k + q];
                        q += 1;
                    }
                    // accumulate the derivative term
                    let q2 = 0;
                    while q2 < k {
                        newW[c * k + q2] = newW[c * k + q2] - gp * W[c * k + q2];
                        q2 += 1;
                    }
                    c += 1;
                }
                r += 1;
            }
            i = 0;
            while i < k * k {
                newW[i] = newW[i] / float(n);
                i += 1;
            }
            let Wn = orthonormal_rows(newW, k);
            // convergence: max |<w_i, w_i_new>| near 1
            let delta = 0.0;
            i = 0;
            while i < k {
                let dot = 0.0;
                let q = 0;
                while q < k {
                    dot += Wn[i * k + q] * W[i * k + q];
                    q += 1;
                }
                let v = abs(abs(dot) - 1.0);
                if v > delta {
                    delta = v;
                }
                i += 1;
            }
            W = Wn;
            iter += 1;
            if delta < tol {
                converged = true;
                break;
            }
        }
        // unmixing in the original space: components = W diag(scale) V
        let comps = list();
        let c2 = 0;
        while c2 < k {
            let row = list();
            let j = 0;
            while j < d {
                let acc = 0.0;
                let q = 0;
                while q < k {
                    acc += W[c2 * k + q] * scale[q] * comp.data[q * d + j];
                    q += 1;
                }
                row.push(acc);
                j += 1;
            }
            comps.push(row);
            c2 += 1;
        }
        let Cm = u.from_rows(comps, d);
        self.mean_ = u.from_list(mu);
        self.components_ = Cm;
        self.whitening_ = comp;
        self.mixing_ = ll.pinv(Cm);
        self.n_iter_ = iter;
        self.converged_ = converged;
        self.n_components_ = k;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("FastICA.transform", X);
        core.check_n_features("FastICA.transform", self, Xa);
        let Xc = center_rows(Xa, list_of(self.mean_));
        return matmul_abt(Xc, self.components_);
    }

    public fn inverse_transform(self, S) {
        let Sa = core.check_X("FastICA.inverse_transform", S);
        let Xr = matmul_ab(Sa, self.mixing_.transpose());
        let n = Xr.shape[0];
        let d = Xr.shape[1];
        let mu = list_of(self.mean_);
        let out = list();
        let i = 0;
        while i < n {
            let j = 0;
            while j < d {
                out.push(Xr.data[i * d + j] + mu[j]);
                j += 1;
            }
            i += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new FastICA());
    }
}

/// Gram-Schmidt orthonormalisation of the rows of a `k x k` block.
public fn orthonormal_rows(W: list, k: int) -> list {
    let X = u.copy_list_plain(W);
    let i = 0;
    while i < k {
        let p = 0;
        while p < i {
            let dot = 0.0;
            let q = 0;
            while q < k {
                dot += X[i * k + q] * X[p * k + q];
                q += 1;
            }
            q = 0;
            while q < k {
                X[i * k + q] = X[i * k + q] - dot * X[p * k + q];
                q += 1;
            }
            p += 1;
        }
        let norm = 0.0;
        let q2 = 0;
        while q2 < k {
            norm += X[i * k + q2] * X[i * k + q2];
            q2 += 1;
        }
        norm = sqrt(norm);
        if norm < 1.0e-12 {
            norm = 1.0e-12;
        }
        q2 = 0;
        while q2 < k {
            X[i * k + q2] = X[i * k + q2] / norm;
            q2 += 1;
        }
        i += 1;
    }
    return X;
}

// ---------------------------------------------------------------------------
// 7. FactorAnalysis
// ---------------------------------------------------------------------------

/// Factor analysis fitted with EM for the model `x = W z + mu + eps`, with
/// diagonal noise covariance.
public class FactorAnalysis extends BaseTransformer {
    public let mean_: NDArray;
    /// `(n_components, n_features)` — the transpose of the loading matrix.
    public let components_: NDArray;
    public let noise_variance_: list;
    public let loglike_: float;
    public let n_iter_: int;
    public let converged_: bool;
    public let n_components_: int;

    fn new(n_components: int = 2, max_iter: int = 300, tol: float = 1.0e-5,
           random_state = null) {
        self._init_tr("FactorAnalysis");
        self._params = map(
            "n_components", n_components,
            "max_iter", max_iter,
            "tol", tol,
            "random_state", random_state
        );
        self.mean_ = null;
        self.components_ = null;
        self.noise_variance_ = list();
        self.loglike_ = 0.0;
        self.n_iter_ = 0;
        self.converged_ = false;
        self.n_components_ = 0;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("FactorAnalysis.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = int(self._params["n_components"]);
        if k < 1 {
            k = 1;
        }
        if k > d {
            k = d;
        }
        let mu = u.col_means(Xa);
        let Xc = center_rows(Xa, mu);
        let vars = u.col_vars(Xa, 1);
        // initialise the loadings from PCA
        let res = ll.svd(Xc).unwrap();
        let vt = res["vt"];
        let sv = list_of(res["s"]);
        let W = list();
        let i = 0;
        while i < k {
            let j = 0;
            while j < d {
                W.push(sv[i] * vt.data[i * d + j] / sqrt(float(n - 1)));
                j += 1;
            }
            i += 1;
        }
        let psi = list();
        i = 0;
        while i < d {
            psi.push(vars[i] * 0.5 + 1.0e-6);
            i += 1;
        }
        // sample covariance (d x d), used for the likelihood
        let S = list();
        i = 0;
        while i < d * d {
            S.push(0.0);
            i += 1;
        }
        let r0 = 0;
        while r0 < n {
            let a0 = 0;
            while a0 < d {
                let b0 = 0;
                while b0 < d {
                    S[a0 * d + b0] = S[a0 * d + b0] + Xc.data[r0 * d + a0] * Xc.data[r0 * d + b0];
                    b0 += 1;
                }
                a0 += 1;
            }
            r0 += 1;
        }
        i = 0;
        while i < d * d {
            S[i] = S[i] / float(n);
            i += 1;
        }
        let max_iter = int(self._params["max_iter"]);
        let tol = float(self._params["tol"]);
        let prev = -1.0e18;
        let loglik = 0.0;
        let iter = 0;
        let converged = false;
        while iter < max_iter {
            // ---- E step -------------------------------------------------
            // M = I + W^T Psi^-1 W  (k x k)
            let M = list();
            i = 0;
            while i < k * k {
                M.push(0.0);
                i += 1;
            }
            let a = 0;
            while a < k {
                let b = 0;
                while b < k {
                    let acc = 0.0;
                    let j = 0;
                    while j < d {
                        acc += W[a * d + j] * W[b * d + j] / psi[j];
                        j += 1;
                    }
                    if a == b {
                        acc += 1.0;
                    }
                    M[a * k + b] = acc;
                    b += 1;
                }
                a += 1;
            }
            let Minv = ll.inv(new NDArray(list(k, k), M, "float"));
            let sumEz = list();
            let sumEzz = list();
            let Sxz = list();
            i = 0;
            while i < k {
                sumEz.push(0.0);
                i += 1;
            }
            i = 0;
            while i < k * k {
                sumEzz.push(0.0);
                i += 1;
            }
            i = 0;
            while i < d * k {
                Sxz.push(0.0);
                i += 1;
            }
            let r = 0;
            while r < n {
                let rhs = list();
                a = 0;
                while a < k {
                    let acc = 0.0;
                    let j = 0;
                    while j < d {
                        acc += W[a * d + j] * Xc.data[r * d + j] / psi[j];
                        j += 1;
                    }
                    rhs.push(acc);
                    a += 1;
                }
                let ez = list();
                a = 0;
                while a < k {
                    let acc = 0.0;
                    let b = 0;
                    while b < k {
                        acc += Minv.data[a * k + b] * rhs[b];
                        b += 1;
                    }
                    ez.push(acc);
                    a += 1;
                }
                a = 0;
                while a < k {
                    sumEz[a] = sumEz[a] + ez[a];
                    let b = 0;
                    while b < k {
                        sumEzz[a * k + b] = sumEzz[a * k + b] + Minv.data[a * k + b] + ez[a] * ez[b];
                        b += 1;
                    }
                    a += 1;
                }
                let j2 = 0;
                while j2 < d {
                    let xv = Xc.data[r * d + j2];
                    a = 0;
                    while a < k {
                        Sxz[j2 * k + a] = Sxz[j2 * k + a] + xv * ez[a];
                        a += 1;
                    }
                    j2 += 1;
                }
                r += 1;
            }
            // ---- M step -------------------------------------------------
            // W = Sxz (sum Ezz)^-1, stored as d x k then transposed
            let Szz = new NDArray(list(k, k), sumEzz, "float");
            let Sxzn = new NDArray(list(d, k), Sxz, "float");
            let Wt = matmul_ab(Sxzn, ll.inv(Szz));   // d x k
            let newW = list();
            a = 0;
            while a < k {
                let j = 0;
                while j < d {
                    newW.push(Wt.data[j * k + a]);
                    j += 1;
                }
                a += 1;
            }
            // ---- noise variance ----------------------------------------
            let newpsi = list();
            let j3 = 0;
            while j3 < d {
                let xx = 0.0;
                let r2 = 0;
                while r2 < n {
                    let v = Xc.data[r2 * d + j3];
                    xx += v * v;
                    r2 += 1;
                }
                let lin = 0.0;
                a = 0;
                while a < k {
                    lin += Wt.data[j3 * k + a] * sumEz[a];
                    a += 1;
                }
                let quad = 0.0;
                a = 0;
                while a < k {
                    let b = 0;
                    while b < k {
                        quad += Wt.data[j3 * k + a] * sumEzz[a * k + b] * Wt.data[j3 * k + b];
                        b += 1;
                    }
                    a += 1;
                }
                let v2 = (xx - 2.0 * lin + quad) / float(n);
                if v2 < 1.0e-8 {
                    v2 = 1.0e-8;
                }
                newpsi.push(v2);
                j3 += 1;
            }
            W = newW;
            psi = newpsi;
            // ---- log likelihood ----------------------------------------
            // Sigma = W W^T + Psi
            let Sig = list();
            i = 0;
            while i < d * d {
                Sig.push(0.0);
                i += 1;
            }
            a = 0;
            while a < d {
                let b = 0;
                while b < d {
                    let acc = 0.0;
                    let q = 0;
                    while q < k {
                        acc += W[q * d + a] * W[q * d + b];
                        q += 1;
                    }
                    Sig[a * d + b] = acc;
                    b += 1;
                }
                Sig[a * d + a] = Sig[a * d + a] + psi[a];
                a += 1;
            }
            let Sign = new NDArray(list(d, d), Sig, "float");
            let det = ll.det(Sign);
            if det <= 0.0 {
                loglik = prev;
                iter += 1;
                continue;
            }
            let Siginv = ll.inv(Sign);
            let tr = 0.0;
            a = 0;
            while a < d {
                let b = 0;
                while b < d {
                    tr += Siginv.data[a * d + b] * S[a * d + b];
                    b += 1;
                }
                a += 1;
            }
            loglik = -0.5 * float(n) * (float(d) * ln(2.0 * u.ML_PI) + ln(det) + tr);
            iter += 1;
            if prev > -1.0e17 {
                if abs(loglik - prev) <= tol * abs(prev) {
                    converged = true;
                    break;
                }
            }
            prev = loglik;
        }
        let comps = list();
        let a2 = 0;
        while a2 < k {
            let j = 0;
            while j < d {
                comps.push(W[a2 * d + j]);
                j += 1;
            }
            a2 += 1;
        }
        self.mean_ = u.from_list(mu);
        self.components_ = new NDArray(list(k, d), comps, "float");
        self.noise_variance_ = psi;
        self.loglike_ = loglik;
        self.n_iter_ = iter;
        self.converged_ = converged;
        self.n_components_ = k;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("FactorAnalysis.transform", X);
        core.check_n_features("FactorAnalysis.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_components_;
        let Xc = center_rows(Xa, list_of(self.mean_));
        let W = self.components_;
        let psi = self.noise_variance_;
        let M = list();
        let i = 0;
        while i < k * k {
            M.push(0.0);
            i += 1;
        }
        let a = 0;
        while a < k {
            let b = 0;
            while b < k {
                let acc = 0.0;
                let j = 0;
                while j < d {
                    acc += W.data[a * d + j] * W.data[b * d + j] / psi[j];
                    j += 1;
                }
                if a == b {
                    acc += 1.0;
                }
                M[a * k + b] = acc;
                b += 1;
            }
            a += 1;
        }
        let Minv = ll.inv(new NDArray(list(k, k), M, "float"));
        let out = list();
        let r = 0;
        while r < n {
            let rhs = list();
            a = 0;
            while a < k {
                let acc = 0.0;
                let j = 0;
                while j < d {
                    acc += W.data[a * d + j] * Xc.data[r * d + j] / psi[j];
                    j += 1;
                }
                rhs.push(acc);
                a += 1;
            }
            a = 0;
            while a < k {
                let acc2 = 0.0;
                let b = 0;
                while b < k {
                    acc2 += Minv.data[a * k + b] * rhs[b];
                    b += 1;
                }
                out.push(acc2);
                a += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new FactorAnalysis());
    }
}




// ---------------------------------------------------------------------------
// 8. NMF
// ---------------------------------------------------------------------------

/// Non-negative matrix factorisation with multiplicative updates (Frobenius
/// loss). `components_` is the `(n_components, n_features)` factor `H`.
public class NMF extends BaseTransformer {
    public let components_: NDArray;
    public let reconstruction_err_: float;
    public let n_iter_: int;
    public let n_components_: int;

    fn new(n_components: int = 2, max_iter: int = 200, tol: float = 1.0e-4,
           alpha: float = 0.0, random_state = null) {
        self._init_tr("NMF");
        self._params = map(
            "n_components", n_components,
            "max_iter", max_iter,
            "tol", tol,
            "alpha", alpha,
            "random_state", random_state
        );
        self.components_ = null;
        self.reconstruction_err_ = 0.0;
        self.n_iter_ = 0;
        self.n_components_ = 0;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("NMF.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = int(self._params["n_components"]);
        if k < 1 {
            k = 1;
        }
        let rng = u.random_state(self._params["random_state"]);
        let eps = 1.0e-9;
        // non-negative check
        let i = 0;
        while i < n * d {
            if Xa.data[i] < -1.0e-12 {
                throw "NMF.fit: X contains negative values (NMF requires non-negative data)";
            }
            i += 1;
        }
        let W = list();
        i = 0;
        while i < n * k {
            W.push(rng.next_float() + 0.1);
            i += 1;
        }
        let H = list();
        i = 0;
        while i < k * d {
            H.push(rng.next_float() + 0.1);
            i += 1;
        }
        let max_iter = int(self._params["max_iter"]);
        let tol = float(self._params["tol"]);
        let alpha = float(self._params["alpha"]);
        let prev = -1.0;
        let err = 0.0;
        let iter = 0;
        let Wn = new NDArray(list(n, k), W, "float");
        let Hn = new NDArray(list(k, d), H, "float");
        while iter < max_iter {
            // H <- H * (W^T X) / (W^T W H + alpha)
            let WtX = matmul_ab(Wn.transpose(), Xa);    // k x d
            let WtW = matmul_ab(Wn.transpose(), Wn);    // k x k
            let WtWH = matmul_ab(WtW, Hn);              // k x d
            let newH = list();
            i = 0;
            while i < k * d {
                let denom = WtWH.data[i] + alpha + eps;
                newH.push(Hn.data[i] * WtX.data[i] / denom);
                i += 1;
            }
            Hn = new NDArray(list(k, d), newH, "float");
            // W <- W * (X H^T) / (W H H^T + alpha)
            let XHt = matmul_abt(Xa, Hn);               // n x k
            let HHt = matmul_abt(Hn, Hn);               // k x k
            let WHHt = matmul_ab(Wn, HHt);              // n x k
            let newW = list();
            i = 0;
            while i < n * k {
                let denom = WHHt.data[i] + alpha + eps;
                newW.push(Wn.data[i] * XHt.data[i] / denom);
                i += 1;
            }
            Wn = new NDArray(list(n, k), newW, "float");
            // Frobenius error
            let R = matmul_ab(Wn, Hn);
            let acc = 0.0;
            i = 0;
            while i < n * d {
                let dv = Xa.data[i] - R.data[i];
                acc += dv * dv;
                i += 1;
            }
            err = sqrt(acc);
            iter += 1;
            if prev >= 0.0 {
                if abs(prev - err) <= tol * abs(prev) {
                    break;
                }
            }
            prev = err;
        }
        self.components_ = Hn;
        self.reconstruction_err_ = err;
        self.n_iter_ = iter;
        self.n_components_ = k;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("NMF.transform", X);
        core.check_n_features("NMF.transform", self, Xa);
        let n = Xa.shape[0];
        let _d = Xa.shape[1];
        let k = self.n_components_;
        let eps = 1.0e-9;
        let H = self.components_;
        let HHt = matmul_abt(H, H);
        let XHt = matmul_abt(Xa, H);
        let W = list();
        let i = 0;
        while i < n * k {
            W.push(1.0);
            i += 1;
        }
        let it = 0;
        while it < 100 {
            let WHHt = matmul_ab(new NDArray(list(n, k), W, "float"), HHt);
            i = 0;
            while i < n * k {
                W[i] = W[i] * XHt.data[i] / (WHHt.data[i] + eps);
                i += 1;
            }
            it += 1;
        }
        return new NDArray(list(n, k), W, "float");
    }

    public fn inverse_transform(self, W) {
        let Wa = core.check_X("NMF.inverse_transform", W);
        return matmul_ab(Wa, self.components_);
    }

    public fn clone(self) {
        return self._inherit_params(new NMF());
    }
}

// ---------------------------------------------------------------------------
// 9. RandomProjection
// ---------------------------------------------------------------------------

/// Johnson-Lindenstrauss random projection (Gaussian or sparse).
public class RandomProjection extends BaseTransformer {
    public let components_: NDArray;
    public let n_components_: int;

    fn new(n_components: int = 2, density: float = 1.0, random_state = null) {
        self._init_tr("RandomProjection");
        self._params = map(
            "n_components", n_components,
            "density", density,
            "random_state", random_state
        );
        self.components_ = null;
        self.n_components_ = 0;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("RandomProjection.fit", X);
        let d = Xa.shape[1];
        let k = int(self._params["n_components"]);
        if k < 1 {
            k = 1;
        }
        let density = float(self._params["density"]);
        if density <= 0.0 or density > 1.0 {
            throw "RandomProjection: density must be in (0, 1]";
        }
        let rng = u.random_state(self._params["random_state"]);
        let rows = list();
        let i = 0;
        while i < k {
            let row = list();
            let j = 0;
            while j < d {
                let v = 0.0;
                if density >= 1.0 {
                    v = rng.normal() / sqrt(float(k));
                } else {
                    // Achlioptas sparse projection
                    let u = rng.next_float();
                    if u < density * 0.5 {
                        v = sqrt(1.0 / (density * float(k)));
                    } else {
                        if u > 1.0 - density * 0.5 {
                            v = -sqrt(1.0 / (density * float(k)));
                        }
                    }
                }
                row.push(v);
                j += 1;
            }
            rows.push(row);
            i += 1;
        }
        self.components_ = u.from_rows(rows, d);
        self.n_components_ = k;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("RandomProjection.transform", X);
        core.check_n_features("RandomProjection.transform", self, Xa);
        return matmul_abt(Xa, self.components_);
    }

    public fn clone(self) {
        return self._inherit_params(new RandomProjection());
    }
}

// ---------------------------------------------------------------------------
// 10. FeatureAgglomeration
// ---------------------------------------------------------------------------

/// Merge features that behave similarly and pool them, which shrinks the
/// feature space while keeping interpretable groups.
public class FeatureAgglomeration extends BaseTransformer {
    public let labels_: list;
    public let n_clusters_: int;
    public let cluster_sizes_: list;

    fn new(n_clusters: int = 2, linkage: string = "ward",
           pooling: string = "mean", metric: string = "euclidean") {
        self._init_tr("FeatureAgglomeration");
        self._params = map(
            "n_clusters", n_clusters,
            "linkage", linkage,
            "pooling", pooling,
            "metric", metric
        );
        self.labels_ = list();
        self.n_clusters_ = 0;
        self.cluster_sizes_ = list();
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("FeatureAgglomeration.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = int(self._params["n_clusters"]);
        if k < 1 {
            k = 1;
        }
        if k > d {
            k = d;
        }
        // cluster the columns: transpose so each feature becomes a sample
        let rows = list();
        let j = 0;
        while j < d {
            let row = list();
            let i = 0;
            while i < n {
                row.push(Xa.data[i * d + j]);
                i += 1;
            }
            rows.push(row);
            j += 1;
        }
        let Xt = u.from_rows(rows, n);
        let agg = AgglomerativeClustering(k, self._params["linkage"], self._params["metric"]);
        agg.fit(Xt);
        let counts = list();
        j = 0;
        while j < k {
            counts.push(0);
            j += 1;
        }
        j = 0;
        while j < d {
            counts[int(agg.labels_[j])] = counts[int(agg.labels_[j])] + 1;
            j += 1;
        }
        self.labels_ = agg.labels_;
        self.n_clusters_ = k;
        self.cluster_sizes_ = counts;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("FeatureAgglomeration.transform", X);
        core.check_n_features("FeatureAgglomeration.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_clusters_;
        let pooling = self._params["pooling"];
        let out = list();
        let i = 0;
        while i < n {
            let sums = list();
            let cnts = list();
            let c = 0;
            while c < k {
                sums.push(0.0);
                cnts.push(0);
                c += 1;
            }
            let j = 0;
            while j < d {
                let cl2 = int(self.labels_[j]);
                sums[cl2] = sums[cl2] + Xa.data[i * d + j];
                cnts[cl2] = cnts[cl2] + 1;
                j += 1;
            }
            c = 0;
            while c < k {
                if cnts[c] == 0 {
                    out.push(0.0);
                } else {
                    if pooling == "max" {
                        // recompute the max for this group
                        let mx = -1.0e18;
                        j = 0;
                        while j < d {
                            if int(self.labels_[j]) == c {
                                let v = Xa.data[i * d + j];
                                if v > mx {
                                    mx = v;
                                }
                            }
                            j += 1;
                        }
                        out.push(mx);
                    } else {
                        out.push(sums[c] / float(cnts[c]));
                    }
                }
                c += 1;
            }
            i += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    /// Expand pooled features back to the original feature space.
    public fn inverse_transform(self, Z) {
        let Za = core.check_X("FeatureAgglomeration.inverse_transform", Z);
        let n = Za.shape[0];
        let d = self.n_features_in_;
        let k = self.n_clusters_;
        let out = list();
        let i = 0;
        while i < n {
            let j = 0;
            while j < d {
                out.push(Za.data[i * k + int(self.labels_[j])]);
                j += 1;
            }
            i += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new FeatureAgglomeration());
    }
}
