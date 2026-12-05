// preprocessing.mt — scaling, encoding, imputation and feature transforms.
//
// Every class follows the transformer protocol:
//
//   let sc = new StandardScaler();
//   let Xs = sc.fit_transform(X, null);
//   let Xt = sc.transform(X_test);      // uses the statistics from fit()
//
// Transformers never mutate their input. `fit` learns attributes with the
// trailing-underscore convention (`mean_`, `scale_`, `categories_`, ...).

import "landlord/lib" as ll;
import { NDArray } from "landlord/core";
import "utils" as u;
import "core" as core;
import { BaseTransformer } from "core";

/// A category label for use inside a feature name.
///
/// `ll.fmt_val` renders floats through a general format, so a category stored
/// as the code `0.0` would name a column `city_0.0`. Names are labels, not
/// measurements — integral values lose the trailing `.0`.
fn cat_label(v) -> string {
    if type_of(v) == "float" {
        let f = float(v);
        let whole = false;
        try {
            whole = f == float(int(f));
        } catch (_e) {
            whole = false;
        }
        if whole {
            return string(int(f));
        }
    }
    return ll.fmt_val(v);
}

// ===========================================================================
// 1. SCALING
// ===========================================================================

/// Standardise features to zero mean and unit variance.
public class StandardScaler extends BaseTransformer {
    public let mean_: list;
    public let var_: list;
    public let scale_: list;

    fn new(with_mean: bool = true, with_std: bool = true) {
        self._init_tr("StandardScaler");
        self._params = map("with_mean", with_mean, "with_std", with_std);
        self.mean_ = list();
        self.var_ = list();
        self.scale_ = list();
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("StandardScaler.fit", X);
        let with_mean = self._params["with_mean"];
        let with_std = self._params["with_std"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let mean = list();
        let i = 0;
        while i < d {
            mean.push(0.0);
            i += 1;
        }
        if with_mean {
            let r = 0;
            while r < n {
                let base = r * d;
                let c = 0;
                while c < d {
                    mean[c] += Xa.data[base + c];
                    c += 1;
                }
                r += 1;
            }
            let c2 = 0;
            while c2 < d {
                mean[c2] = mean[c2] / float(n);
                c2 += 1;
            }
        }
        let var = list();
        let c3 = 0;
        while c3 < d {
            var.push(0.0);
            c3 += 1;
        }
        let r2 = 0;
        while r2 < n {
            let base = r2 * d;
            let c4 = 0;
            while c4 < d {
                let dv = Xa.data[base + c4] - mean[c4];
                var[c4] += dv * dv;
                c4 += 1;
            }
            r2 += 1;
        }
        let scale = list();
        let c5 = 0;
        while c5 < d {
            let v = var[c5] / float(n);
            var[c5] = v;
            let s = 1.0;
            if with_std and v > 0.0 {
                s = sqrt(v);
            }
            scale.push(s);
            c5 += 1;
        }
        self.mean_ = mean;
        self.var_ = var;
        self.scale_ = scale;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("StandardScaler.transform", X);
        core.check_n_features("StandardScaler.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let out = list();
        let i = 0;
        while i < n * d {
            out.push(0.0);
            i += 1;
        }
        let r = 0;
        while r < n {
            let base = r * d;
            let c = 0;
            while c < d {
                out[base + c] = (Xa.data[base + c] - self.mean_[c]) / self.scale_[c];
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn inverse_transform(self, X) {
        let Xa = core.check_X("StandardScaler.inverse_transform", X);
        core.check_n_features("StandardScaler.inverse_transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let out = list();
        let r = 0;
        while r < n {
            let base = r * d;
            let c = 0;
            while c < d {
                out.push(Xa.data[base + c] * self.scale_[c] + self.mean_[c]);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new StandardScaler());
    }
}

/// Scale features into a fixed range (default [0, 1]).
public class MinMaxScaler extends BaseTransformer {
    public let data_min_: list;
    public let data_max_: list;
    public let min_: list;
    public let scale_: list;

    fn new(feature_min: float = 0.0, feature_max: float = 1.0) {
        self._init_tr("MinMaxScaler");
        self._params = map("feature_min", feature_min, "feature_max", feature_max);
        self.data_min_ = list();
        self.data_max_ = list();
        self.min_ = list();
        self.scale_ = list();
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("MinMaxScaler.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let lo = list();
        let hi = list();
        let c = 0;
        while c < d {
            lo.push(Xa.data[c]);
            hi.push(Xa.data[c]);
            c += 1;
        }
        let r = 0;
        while r < n {
            let base = r * d;
            let c2 = 0;
            while c2 < d {
                let v = Xa.data[base + c2];
                if v < lo[c2] {
                    lo[c2] = v;
                }
                if v > hi[c2] {
                    hi[c2] = v;
                }
                c2 += 1;
            }
            r += 1;
        }
        let fmin = float(self._params["feature_min"]);
        let fmax = float(self._params["feature_max"]);
        let mn = list();
        let sc = list();
        let c3 = 0;
        while c3 < d {
            let rng = hi[c3] - lo[c3];
            let s = 1.0;
            if rng != 0.0 {
                s = (fmax - fmin) / rng;
            }
            mn.push(fmin - lo[c3] * s);
            sc.push(s);
            c3 += 1;
        }
        self.data_min_ = lo;
        self.data_max_ = hi;
        self.min_ = mn;
        self.scale_ = sc;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("MinMaxScaler.transform", X);
        core.check_n_features("MinMaxScaler.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let out = list();
        let r = 0;
        while r < n {
            let base = r * d;
            let c = 0;
            while c < d {
                out.push(Xa.data[base + c] * self.scale_[c] + self.min_[c]);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn inverse_transform(self, X) {
        let Xa = core.check_X("MinMaxScaler.inverse_transform", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let out = list();
        let r = 0;
        while r < n {
            let base = r * d;
            let c = 0;
            while c < d {
                out.push((Xa.data[base + c] - self.min_[c]) / self.scale_[c]);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new MinMaxScaler());
    }
}

/// Scale using the inter-quartile range: robust to outliers.
public class RobustScaler extends BaseTransformer {
    public let center_: list;
    public let scale_: list;

    fn new(with_centering: bool = true, with_scaling: bool = true, quantile_min: float = 25.0, quantile_max: float = 75.0) {
        self._init_tr("RobustScaler");
        self._params = map(
            "with_centering", with_centering,
            "with_scaling", with_scaling,
            "quantile_min", quantile_min,
            "quantile_max", quantile_max
        );
        self.center_ = list();
        self.scale_ = list();
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("RobustScaler.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let qmin = float(self._params["quantile_min"]);
        let qmax = float(self._params["quantile_max"]);
        let center = list();
        let scale = list();
        let c = 0;
        while c < d {
            let col = list();
            let r = 0;
            while r < n {
                col.push(Xa.data[r * d + c]);
                r += 1;
            }
            let sorted = u.sort_floats(col);
            let lo = percentile_sorted(sorted, qmin);
            let hi = percentile_sorted(sorted, qmax);
            let med = percentile_sorted(sorted, 50.0);
            let ctr = 0.0;
            if self._params["with_centering"] {
                ctr = med;
            }
            let s = 1.0;
            if self._params["with_scaling"] and hi - lo > 0.0 {
                s = hi - lo;
            }
            center.push(ctr);
            scale.push(s);
            c += 1;
        }
        self.center_ = center;
        self.scale_ = scale;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("RobustScaler.transform", X);
        core.check_n_features("RobustScaler.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let out = list();
        let r = 0;
        while r < n {
            let base = r * d;
            let c = 0;
            while c < d {
                out.push((Xa.data[base + c] - self.center_[c]) / self.scale_[c]);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn inverse_transform(self, X) {
        let Xa = core.check_X("RobustScaler.inverse_transform", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let out = list();
        let r = 0;
        while r < n {
            let base = r * d;
            let c = 0;
            while c < d {
                out.push(Xa.data[base + c] * self.scale_[c] + self.center_[c]);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new RobustScaler());
    }
}

/// Linear percentile of an already-sorted list (q in 0..100).
public fn percentile_sorted(sorted: list, q: float) -> float {
    let n = len(sorted);
    if n == 0 {
        throw "percentile_sorted: empty list";
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = (q / 100.0) * float(n - 1);
    let lo = int(pos);
    if lo >= n - 1 {
        return sorted[n - 1];
    }
    let frac = pos - float(lo);
    return sorted[lo] + frac * (sorted[lo + 1] - sorted[lo]);
}

/// Scale each feature by its maximum absolute value.
public class MaxAbsScaler extends BaseTransformer {
    public let scale_: list;

    fn new() {
        self._init_tr("MaxAbsScaler");
        self._params = map();
        self.scale_ = list();
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("MaxAbsScaler.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let scale = list();
        let c = 0;
        while c < d {
            scale.push(0.0);
            c += 1;
        }
        let r = 0;
        while r < n {
            let base = r * d;
            let c2 = 0;
            while c2 < d {
                let v = abs(Xa.data[base + c2]);
                if v > scale[c2] {
                    scale[c2] = v;
                }
                c2 += 1;
            }
            r += 1;
        }
        let c3 = 0;
        while c3 < d {
            if scale[c3] == 0.0 {
                scale[c3] = 1.0;
            }
            c3 += 1;
        }
        self.scale_ = scale;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("MaxAbsScaler.transform", X);
        core.check_n_features("MaxAbsScaler.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let out = list();
        let r = 0;
        while r < n {
            let base = r * d;
            let c = 0;
            while c < d {
                out.push(Xa.data[base + c] / self.scale_[c]);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn inverse_transform(self, X) {
        let Xa = core.check_X("MaxAbsScaler.inverse_transform", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let out = list();
        let r = 0;
        while r < n {
            let base = r * d;
            let c = 0;
            while c < d {
                out.push(Xa.data[base + c] * self.scale_[c]);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new MaxAbsScaler());
    }
}

/// Scale each *sample* to unit norm (l1, l2 or max).
public class Normalizer extends BaseTransformer {
    fn new(norm: string = "l2") {
        self._init_tr("Normalizer");
        self._params = map("norm", norm);
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("Normalizer.fit", X);
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("Normalizer.transform", X);
        core.check_n_features("Normalizer.transform", self, Xa);
        let norm = self._params["norm"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let out = list();
        let r = 0;
        while r < n {
            let base = r * d;
            let c = 0;
            let nrm = 0.0;
            while c < d {
                let v = Xa.data[base + c];
                if norm == "l1" {
                    nrm += abs(v);
                } else if norm == "max" {
                    if abs(v) > nrm {
                        nrm = abs(v);
                    }
                } else {
                    nrm += v * v;
                }
                c += 1;
            }
            if norm == "l2" {
                nrm = sqrt(nrm);
            }
            if nrm == 0.0 {
                nrm = 1.0;
            }
            let c2 = 0;
            while c2 < d {
                out.push(Xa.data[base + c2] / nrm);
                c2 += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new Normalizer());
    }
}

/// Map each feature onto a uniform or normal distribution using its empirical
/// quantiles. Handles outliers far better than StandardScaler.
public class QuantileTransformer extends BaseTransformer {
    public let quantiles_: list;
    public let references_: list;

    fn new(n_quantiles: int = 1000, output_distribution: string = "uniform", subsample: int = 100000, random_state = null) {
        self._init_tr("QuantileTransformer");
        self._params = map(
            "n_quantiles", n_quantiles,
            "output_distribution", output_distribution,
            "subsample", subsample,
            "random_state", random_state
        );
        self.quantiles_ = list();
        self.references_ = list();
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("QuantileTransformer.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let want = int(self._params["n_quantiles"]);
        let nq = want;
        if nq > n {
            nq = n;
        }
        if nq < 2 {
            nq = 2;
        }
        let refs = list();
        let i = 0;
        while i < nq {
            refs.push(100.0 * float(i) / float(nq - 1));
            i += 1;
        }
        let qs = list();
        let c = 0;
        while c < d {
            let col = list();
            let r = 0;
            while r < n {
                col.push(Xa.data[r * d + c]);
                r += 1;
            }
            let sorted = u.sort_floats(col);
            let qc = list();
            let k = 0;
            while k < nq {
                qc.push(percentile_sorted(sorted, refs[k]));
                k += 1;
            }
            // enforce strict monotonicity so interpolation is well defined
            let j = 1;
            while j < nq {
                if qc[j] <= qc[j - 1] {
                    qc[j] = qc[j - 1] + 1.0e-12;
                }
                j += 1;
            }
            qs.push(qc);
            c += 1;
        }
        self.quantiles_ = qs;
        self.references_ = refs;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("QuantileTransformer.transform", X);
        core.check_n_features("QuantileTransformer.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let nq = len(self.references_);
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < d {
                let v = Xa.data[r * d + c];
                let qc = self.quantiles_[c];
                // empirical CDF via linear interpolation on the quantile grid
                let cdf = 0.0;
                if v <= qc[0] {
                    cdf = 0.0;
                } else if v >= qc[nq - 1] {
                    cdf = 1.0;
                } else {
                    let lo = 0;
                    let hi = nq - 1;
                    while hi - lo > 1 {
                        let mid = (lo + hi) / 2;
                        if qc[mid] <= v {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    let span = qc[hi] - qc[lo];
                    let frac = u.safe_div(v - qc[lo], span);
                    cdf = (float(lo) + frac) / float(nq - 1);
                }
                // keep away from the exact 0/1 endpoints
                let eps = 1.0e-6;
                if cdf < eps {
                    cdf = eps;
                }
                if cdf > 1.0 - eps {
                    cdf = 1.0 - eps;
                }
                if self._params["output_distribution"] == "normal" {
                    out.push(ll.norm_ppf(cdf));
                } else {
                    out.push(cdf);
                }
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new QuantileTransformer());
    }
}

/// Yeo-Johnson / Box-Cox power transform fitted by maximum likelihood.
public class PowerTransformer extends BaseTransformer {
    public let lambdas_: list;

    fn new(method: string = "yeo-johnson", standardize: bool = true) {
        self._init_tr("PowerTransformer");
        self._params = map("method", method, "standardize", standardize);
        self.lambdas_ = list();
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("PowerTransformer.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let method = self._params["method"];
        let lambdas = list();
        let c = 0;
        while c < d {
            let col = list();
            let r = 0;
            while r < n {
                col.push(Xa.data[r * d + c]);
                r += 1;
            }
            if method == "box-cox" {
                let neg = 0;
                let i = 0;
                while i < n {
                    if col[i] <= 0.0 {
                        neg += 1;
                    }
                    i += 1;
                }
                if neg > 0 {
                    throw "PowerTransformer.fit: box-cox requires strictly positive feature " + string(c) +
                        " (" + string(neg) + " non-positive values)";
                }
            }
            let lam = fit_lambda(col, method);
            lambdas.push(lam);
            c += 1;
        }
        self.lambdas_ = lambdas;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("PowerTransformer.transform", X);
        core.check_n_features("PowerTransformer.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let method = self._params["method"];
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < d {
                let v = Xa.data[r * d + c];
                out.push(power_transform_value(v, self.lambdas_[c], method));
                c += 1;
            }
            r += 1;
        }
        let arr = new NDArray(list(n, d), out, "float");
        if self._params["standardize"] {
            return standardize_inplace(arr);
        }
        return arr;
    }

    public fn inverse_transform(self, X) {
        let Xa = core.check_X("PowerTransformer.inverse_transform", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let method = self._params["method"];
        let src = Xa;
        if self._params["standardize"] {
            src = standardize_inplace(u.clone_array(Xa));
        }
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < d {
                out.push(power_inverse_value(src.data[r * d + c], self.lambdas_[c], method));
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new PowerTransformer());
    }
}

/// Standardise a fresh array in place (used by PowerTransformer).
fn standardize_inplace(a) {
    let n = a.shape[0];
    let d = a.shape[1];
    let mu = u.col_means(a);
    let c = 0;
    while c < d {
        let s = 0.0;
        let r = 0;
        while r < n {
            let dv = a.data[r * d + c] - mu[c];
            s += dv * dv;
            r += 1;
        }
        let sd = sqrt(s / float(n));
        if sd <= 0.0 {
            sd = 1.0;
        }
        r = 0;
        while r < n {
            a.data[r * d + c] = (a.data[r * d + c] - mu[c]) / sd;
            r += 1;
        }
        c += 1;
    }
    return a;
}

fn power_transform_value(v: float, lam: float, method: string) -> float {
    if method == "box-cox" {
        if lam == 0.0 {
            return ln(v);
        }
        return (u.pow_scalar(v, lam) - 1.0) / lam;
    }
    // yeo-johnson
    if v >= 0.0 {
        if lam == 0.0 {
            return u.log1p_stable(v);
        }
        return (u.pow_scalar(v + 1.0, lam) - 1.0) / lam;
    }
    if lam == 2.0 {
        return -u.log1p_stable(-v);
    }
    return -(u.pow_scalar(1.0 - v, 2.0 - lam) - 1.0) / (2.0 - lam);
}

fn power_inverse_value(v: float, lam: float, method: string) -> float {
    if method == "box-cox" {
        if lam == 0.0 {
            return exp(v);
        }
        let base = lam * v + 1.0;
        if base <= 0.0 {
            return 0.0;
        }
        return u.pow_scalar(base, 1.0 / lam);
    }
    if v >= 0.0 {
        if lam == 0.0 {
            return exp(v) - 1.0;
        }
        let base = lam * v + 1.0;
        if base <= 0.0 {
            return 0.0;
        }
        return u.pow_scalar(base, 1.0 / lam) - 1.0;
    }
    if lam == 2.0 {
        return 1.0 - exp(-v);
    }
    let base = -((2.0 - lam) * v - 1.0);
    if base <= 0.0 {
        return 0.0;
    }
    return 1.0 - u.pow_scalar(base, 1.0 / (2.0 - lam));
}

/// Profile log-likelihood of Yeo-Johnson / Box-Cox for a given lambda.
fn profile_loglik(col: list, lam: float, method: string) -> float {
    let n = len(col);
    let z = list();
    let i = 0;
    while i < n {
        z.push(power_transform_value(col[i], lam, method));
        i += 1;
    }
    let mean = 0.0;
    i = 0;
    while i < n {
        mean += z[i];
        i += 1;
    }
    mean = mean / float(n);
    let var = 0.0;
    i = 0;
    while i < n {
        let dv = z[i] - mean;
        var += dv * dv;
        i += 1;
    }
    var = var / float(n);
    if var <= 0.0 {
        var = 1.0e-12;
    }
    // Jacobian term
    let jac = 0.0;
    i = 0;
    while i < n {
        if method == "box-cox" {
            jac += (lam - 1.0) * ln(col[i]);
        } else {
            if col[i] >= 0.0 {
                jac += (lam - 1.0) * u.log1p_stable(col[i]);
            } else {
                jac += (1.0 - lam) * u.log1p_stable(-col[i]);
            }
        }
        i += 1;
    }
    return -0.5 * float(n) * ln(var) + jac;
}

/// Golden-section maximisation of the profile likelihood over [-5, 5].
fn fit_lambda(col: list, method: string) -> float {
    let lo = -5.0;
    let hi = 5.0;
    let f = fn(lam) {
        return -profile_loglik(col, lam, method);
    };
    let res = ll.minimize_scalar(f, lo, hi, 1.0e-6, 120);
    if res.is_err() {
        return 0.0;
    }
    let info = res.unwrap();
    return info["x"][0];
}

// ===========================================================================
// 2. ENCODING
// ===========================================================================

/// Encode a 1-D label vector into integer codes 0..k-1.
public class LabelEncoder extends BaseTransformer {
    public let classes_: list;

    fn new() {
        self._init_tr("LabelEncoder");
        self._params = map();
        self.classes_ = list();
    }

    public fn fit(self, y, x = null) {
        let _ = x;
        let a = core.to_1d(y, "LabelEncoder.fit");
        let vals = list();
        let i = 0;
        while i < len(a.data) {
            vals.push(a.data[i]);
            i += 1;
        }
        self.classes_ = u.unique_floats(vals);
        self.n_features_in_ = 1;
        self._fitted = true;
        return self;
    }

    public fn transform(self, y) {
        if not self._fitted {
            throw "LabelEncoder.transform: encoder is not fitted";
        }
        let a = core.to_1d(y, "LabelEncoder.transform");
        let idx = u.build_class_index(self.classes_);
        let out = list();
        let i = 0;
        while i < len(a.data) {
            let pos = u.class_index_of(idx, a.data[i]);
            if pos < 0 {
                // sklearn raises here; silently emitting -1 would poison
                // every downstream metric
                throw "LabelEncoder.transform: unseen label " + string(a.data[i]) +
                      " (fitted classes: " + string(self.classes_) + ")";
            }
            out.push(float(pos));
            i += 1;
        }
        return u.from_list(out);
    }

    public fn fit_transform(self, y, x = null) {
        self.fit(y, x);
        return self.transform(y);
    }

    public fn inverse_transform(self, codes) {
        let a = core.to_1d(codes, "LabelEncoder.inverse_transform");
        let out = list();
        let i = 0;
        while i < len(a.data) {
            let c = int(a.data[i]);
            if c < 0 or c >= len(self.classes_) {
                throw "LabelEncoder.inverse_transform: code " + string(c) + " out of range";
            }
            out.push(self.classes_[c]);
            i += 1;
        }
        return u.from_list(out);
    }

    public fn clone(self) {
        return self._inherit_params(new LabelEncoder());
    }
}

/// One-hot encode integer-valued columns.
public class OneHotEncoder extends BaseTransformer {
    public let categories_: list;
    public let n_output_features_: int;
    /// Per column: the values grouped into the single "infrequent" column
    /// (empty list when every category was kept).
    public let infrequent_categories_: list;

    fn new(drop_first: bool = false, handle_unknown: string = "error",
           min_frequency = null, max_categories = null) {
        self._init_tr("OneHotEncoder");
        self._params = map(
            "drop_first", drop_first,
            "handle_unknown", handle_unknown,
            "min_frequency", min_frequency,
            "max_categories", max_categories
        );
        self.categories_ = list();
        self.n_output_features_ = 0;
        self.infrequent_categories_ = list();
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("OneHotEncoder.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let minf = self._params["min_frequency"];
        let maxc = self._params["max_categories"];
        let cats = list();
        let infreqs = list();
        let c = 0;
        while c < d {
            // counts per distinct value
            let vals = list();
            let cnts = list();
            let r = 0;
            while r < n {
                let v = Xa.data[r * d + c];
                let pos = -1;
                let t = 0;
                while t < len(vals) {
                    if vals[t] == v {
                        pos = t;
                        break;
                    }
                    t += 1;
                }
                if pos < 0 {
                    vals.push(v);
                    cnts.push(1.0);
                } else {
                    cnts[pos] += 1.0;
                }
                r += 1;
            }
            // order by value (deterministic) before applying the thresholds
            let ord = u.argsort_floats(vals, false);
            let svals = list();
            let scnts = list();
            let oi = 0;
            while oi < len(ord) {
                svals.push(vals[ord[oi]]);
                scnts.push(cnts[ord[oi]]);
                oi += 1;
            }
            // threshold: count >= min_frequency (fraction when < 1)
            let thr = 0.0;
            if minf != null {
                thr = float(minf);
                if thr < 1.0 {
                    thr = thr * float(n);
                }
            }
            let keep_flags = list();
            let i = 0;
            while i < len(svals) {
                let keep = true;
                if minf != null and scnts[i] < thr {
                    keep = false;
                }
                keep_flags.push(keep);
                i += 1;
            }
            // max_categories: keep the most frequent (maxc - 1) values
            if maxc != null {
                let cap = int(maxc);
                let kept_now = 0;
                i = 0;
                while i < len(keep_flags) {
                    if keep_flags[i] {
                        kept_now += 1;
                    }
                    i += 1;
                }
                if kept_now > cap - 1 {
                    // rank kept values by count desc, ties by value asc
                    let ranks = list();
                    i = 0;
                    while i < len(svals) {
                        if keep_flags[i] {
                            ranks.push(map("i", i, "c", scnts[i], "v", svals[i]));
                        }
                        i += 1;
                    }
                    // insertion sort on (count desc, value asc)
                    let sorted = list();
                    let q = 0;
                    while q < len(ranks) {
                        let item = ranks[q];
                        let pos = len(sorted);
                        let w = 0;
                        while w < len(sorted) {
                            let other = sorted[w];
                            if other["c"] < item["c"] or (other["c"] == item["c"] and other["v"] > item["v"]) {
                                pos = w;
                                break;
                            }
                            w += 1;
                        }
                        // manual insertion (lists have no insert_at)
                        sorted.push(item);
                        let ww = len(sorted) - 1;
                        while ww > pos {
                            sorted[ww] = sorted[ww - 1];
                            ww -= 1;
                        }
                        sorted[pos] = item;
                        q += 1;
                    }
                    // mark everything after the cap as infrequent
                    let w2 = cap - 1;
                    while w2 < len(sorted) {
                        keep_flags[sorted[w2]["i"]] = false;
                        w2 += 1;
                    }
                }
            }
            let kept = list();
            let inf = list();
            i = 0;
            while i < len(svals) {
                if keep_flags[i] {
                    kept.push(svals[i]);
                } else {
                    inf.push(svals[i]);
                }
                i += 1;
            }
            if len(kept) == 0 {
                // everything rare: keep the single most frequent value so the
                // column is still representable
                let best = 0;
                i = 1;
                while i < len(svals) {
                    if scnts[i] > scnts[best] {
                        best = i;
                    }
                    i += 1;
                }
                kept.push(svals[best]);
                inf = list();
                i = 0;
                while i < len(svals) {
                    if svals[i] != svals[best] {
                        inf.push(svals[i]);
                    }
                    i += 1;
                }
            }
            cats.push(kept);
            infreqs.push(inf);
            c += 1;
        }
        self.categories_ = cats;
        self.infrequent_categories_ = infreqs;
        let total = 0;
        let i = 0;
        while i < d {
            let k = len(cats[i]);
            if len(infreqs[i]) > 0 {
                k += 1;
            }
            if self._params["drop_first"] and len(cats[i]) > 1 {
                k -= 1;
            }
            total += k;
            i += 1;
        }
        self.n_output_features_ = total;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("OneHotEncoder.transform", X);
        core.check_n_features("OneHotEncoder.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let drop_first = self._params["drop_first"];
        let unknown = self._params["handle_unknown"];
        let widths = list();
        let c = 0;
        while c < d {
            let k = len(self.categories_[c]);
            if len(self.infrequent_categories_[c]) > 0 {
                k += 1;
            }
            if drop_first and len(self.categories_[c]) > 1 {
                k -= 1;
            }
            widths.push(k);
            c += 1;
        }
        let total = self.n_output_features_;
        let out = list();
        let i = 0;
        while i < n * total {
            out.push(0.0);
            i += 1;
        }
        let r = 0;
        while r < n {
            let offset = 0;
            let col = 0;
            while col < d {
                let v = Xa.data[r * d + col];
                let cats = self.categories_[col];
                let inf = self.infrequent_categories_[col];
                let has_inf = len(inf) > 0;
                let pos = -1;
                let t = 0;
                while t < len(cats) {
                    if cats[t] == v {
                        pos = t;
                        break;
                    }
                    t += 1;
                }
                if pos < 0 and has_inf {
                    let t2 = 0;
                    while t2 < len(inf) {
                        if inf[t2] == v {
                            pos = len(cats);
                            break;
                        }
                        t2 += 1;
                    }
                }
                if pos < 0 {
                    if unknown == "ignore" {
                        pos = -1;
                    } else {
                        throw "OneHotEncoder.transform: unknown category " + string(v) + " in column " + string(col);
                    }
                }
                if pos >= 0 {
                    if drop_first and len(cats) > 1 and pos == 0 {
                        pos = -1;
                    } else if drop_first and len(cats) > 1 {
                        pos = pos - 1;
                    }
                    if pos >= 0 and pos < widths[col] {
                        out[r * total + offset + pos] = 1.0;
                    }
                }
                offset += widths[col];
                col += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, total), out, "float");
    }

    public fn get_feature_names_out(self, input_features = null) -> list {
        let out = list();
        let src = input_features;
        if src == null {
            src = self.feature_names_in_;
        }
        let c = 0;
        while c < len(self.categories_) {
            let cats = self.categories_[c];
            let start = 0;
            if self._params["drop_first"] and len(cats) > 1 {
                start = 1;
            }
            // name the column after the feature it came from when the caller
            // knows it; `f0` is the positional fallback
            let prefix = "f" + string(c);
            if src != null and c < len(src) {
                prefix = string(src[c]);
            }
            let t = start;
            while t < len(cats) {
                out.push(prefix + "_" + cat_label(cats[t]));
                t += 1;
            }
            if len(self.infrequent_categories_[c]) > 0 {
                out.push(prefix + "_infrequent");
            }
            c += 1;
        }
        return out;
    }

    public fn clone(self) {
        return self._inherit_params(new OneHotEncoder());
    }
}

/// Encode integer-valued columns as a single ordinal column each.
public class OrdinalEncoder extends BaseTransformer {
    public let categories_: list;

    fn new(handle_unknown: string = "error", unknown_value: float = -1.0) {
        self._init_tr("OrdinalEncoder");
        self._params = map("handle_unknown", handle_unknown, "unknown_value", unknown_value);
        self.categories_ = list();
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("OrdinalEncoder.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let cats = list();
        let c = 0;
        while c < d {
            let col = list();
            let r = 0;
            while r < n {
                col.push(Xa.data[r * d + c]);
                r += 1;
            }
            cats.push(u.unique_floats(col));
            c += 1;
        }
        self.categories_ = cats;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("OrdinalEncoder.transform", X);
        core.check_n_features("OrdinalEncoder.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < d {
                let v = Xa.data[r * d + c];
                let cats = self.categories_[c];
                let pos = -1;
                let t = 0;
                while t < len(cats) {
                    if cats[t] == v {
                        pos = t;
                    }
                    t += 1;
                }
                if pos < 0 {
                    if self._params["handle_unknown"] == "use_encoded_value" {
                        out.push(float(self._params["unknown_value"]));
                    } else {
                        throw "OrdinalEncoder.transform: unknown category " + string(v) + " in column " + string(c);
                    }
                } else {
                    out.push(float(pos));
                }
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn inverse_transform(self, X) {
        let Xa = core.check_X("OrdinalEncoder.inverse_transform", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < d {
                let code = int(Xa.data[r * d + c]);
                let cats = self.categories_[c];
                if code < 0 or code >= len(cats) {
                    out.push(nan());
                } else {
                    out.push(cats[code]);
                }
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new OrdinalEncoder());
    }
}

/// Replace each category with the (smoothed) mean of the target for that
/// category. Works for regression targets and for 0/1 encoded classes.
///
/// NOTE: the encoding is learned from the full training set, so it leaks
/// target information into the training rows. Use it inside a
/// `model_selection.cross_val_score` run (where it is re-fitted per fold) and
/// never on the held-out test set.
/// A flat row-major list as rows of width `d`.
fn rows_of_d(flat: list, n: int, d: int) -> list {
    let rows = list();
    let r = 0;
    while r < n {
        let row = list();
        let c = 0;
        while c < d {
            row.push(flat[r * d + c]);
            c += 1;
        }
        rows.push(row);
        r += 1;
    }
    return rows;
}

public class TargetEncoder extends BaseTransformer {
    public let encodings_: list;
    public let global_mean_: float;

    fn new(smoothing: float = 1.0, cv: int = 0, random_state = null) {
        self._init_tr("TargetEncoder");
        self._params = map("smoothing", smoothing, "cv", cv,
                           "random_state", random_state);
        self.encodings_ = list();
        self.global_mean_ = 0.0;
    }

    public fn fit(self, X, y = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("TargetEncoder.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let smooth = float(self._params["smoothing"]);
        let gmean = ll.mean(ya, null);
        self.global_mean_ = gmean;
        let encs = list();
        let c = 0;
        while c < d {
            let keys = list();
            let sums = list();
            let counts = list();
            let r = 0;
            while r < n {
                let v = Xa.data[r * d + c];
                let key = ll.fmt_val(v);
                let pos = index_of_string(keys, key);
                if pos < 0 {
                    keys.push(key);
                    sums.push(ya.data[r]);
                    counts.push(1.0);
                } else {
                    sums[pos] += ya.data[r];
                    counts[pos] += 1.0;
                }
                r += 1;
            }
            let m = map();
            let k = 0;
            while k < len(keys) {
                let enc = (sums[k] + smooth * gmean) / (counts[k] + smooth);
                m[keys[k]] = enc;
                k += 1;
            }
            encs.push(m);
            c += 1;
        }
        self.encodings_ = encs;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    /// Training-time encoding. With `cv > 1` every row is encoded from the
    /// categories seen OUTSIDE its fold (internal k-fold), so the encoding
    /// carries no information about the row's own target — the leak that the
    /// plain `cv = 0` path has. `transform` on new data always uses the
    /// full-data encodings fitted by `fit`.
    public fn fit_transform(self, X, y = null) {
        self.fit(X, y);
        let folds = int(self._params["cv"]);
        if folds <= 1 {
            return self.transform(X);
        }
        let Xa = core.check_X("TargetEncoder.fit_transform", X);
        let ya = core.to_1d(y, "TargetEncoder.fit_transform");
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let smooth = float(self._params["smoothing"]);
        let rng = u.random_state(self._params["random_state"]);
        let parts = u.kfold_indices(n, folds, true, rng);
        let out = list();
        let i = 0;
        while i < n * d {
            out.push(0.0);
            i += 1;
        }
        let f = 0;
        while f < len(parts) {
            let te = parts[f];
            let tr = list();
            let g = 0;
            while g < len(parts) {
                if g != f {
                    let q = 0;
                    while q < len(parts[g]) {
                        tr.push(parts[g][q]);
                        q += 1;
                    }
                }
                g += 1;
            }
            // fold statistics from the training part only
            let gsum = 0.0;
            let q1 = 0;
            while q1 < len(tr) {
                gsum += ya.data[tr[q1]];
                q1 += 1;
            }
            let gmean = u.safe_div(gsum, float(len(tr)));
            let c = 0;
            while c < d {
                let keys = list();
                let sums = list();
                let counts = list();
                let q = 0;
                while q < len(tr) {
                    let r = tr[q];
                    let key = ll.fmt_val(Xa.data[r * d + c]);
                    let pos = index_of_string(keys, key);
                    if pos < 0 {
                        keys.push(key);
                        sums.push(ya.data[r]);
                        counts.push(1.0);
                    } else {
                        sums[pos] += ya.data[r];
                        counts[pos] += 1.0;
                    }
                    q += 1;
                }
                let q2 = 0;
                while q2 < len(te) {
                    let r = te[q2];
                    let key = ll.fmt_val(Xa.data[r * d + c]);
                    let pos = index_of_string(keys, key);
                    let enc = gmean;
                    if pos >= 0 {
                        enc = (sums[pos] + smooth * gmean) / (counts[pos] + smooth);
                    }
                    out[r * d + c] = enc;
                    q2 += 1;
                }
                c += 1;
            }
            f += 1;
        }
        return u.from_rows(rows_of_d(out, n, d), d);
    }

    public fn transform(self, X) {
        let Xa = core.check_X("TargetEncoder.transform", X);
        core.check_n_features("TargetEncoder.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < d {
                let key = ll.fmt_val(Xa.data[r * d + c]);
                let m = self.encodings_[c];
                if m.has(key) {
                    out.push(m[key]);
                } else {
                    out.push(self.global_mean_);
                }
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new TargetEncoder());
    }
}

/// Index of a string in a list, or -1.
public fn index_of_string(xs: list, key: string) -> int {
    let i = 0;
    while i < len(xs) {
        if xs[i] == key {
            return i;
        }
        i += 1;
    }
    return -1;
}

/// Binary (base-2 digit) encoding of integer categories — log2(k) columns
/// instead of k.
public class BinaryEncoder extends BaseTransformer {
    public let categories_: list;
    public let n_bits_: int;

    fn new() {
        self._init_tr("BinaryEncoder");
        self._params = map();
        self.categories_ = list();
        self.n_bits_ = 1;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("BinaryEncoder.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let cats = list();
        let maxk = 1;
        let c = 0;
        while c < d {
            let col = list();
            let r = 0;
            while r < n {
                col.push(Xa.data[r * d + c]);
                r += 1;
            }
            let uniq = u.unique_floats(col);
            cats.push(uniq);
            if len(uniq) > maxk {
                maxk = len(uniq);
            }
            c += 1;
        }
        let bits = 1;
        while u.pow_scalar(2.0, float(bits)) < float(maxk) {
            bits += 1;
        }
        self.categories_ = cats;
        self.n_bits_ = bits;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("BinaryEncoder.transform", X);
        core.check_n_features("BinaryEncoder.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let bits = self.n_bits_;
        let total = d * bits;
        let out = list();
        let i = 0;
        while i < n * total {
            out.push(0.0);
            i += 1;
        }
        let r = 0;
        while r < n {
            let c = 0;
            while c < d {
                let v = Xa.data[r * d + c];
                let cats = self.categories_[c];
                let pos = 0;
                let t = 0;
                while t < len(cats) {
                    if cats[t] == v {
                        pos = t;
                    }
                    t += 1;
                }
                let b = 0;
                while b < bits {
                    let bit = (pos / int(u.pow_scalar(2.0, float(b)))) % 2;
                    out[r * total + c * bits + b] = float(bit);
                    b += 1;
                }
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, total), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new BinaryEncoder());
    }
}

/// Replace each category with its relative frequency in the training data.
public class FrequencyEncoder extends BaseTransformer {
    public let frequencies_: list;

    fn new() {
        self._init_tr("FrequencyEncoder");
        self._params = map();
        self.frequencies_ = list();
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("FrequencyEncoder.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let freqs = list();
        let c = 0;
        while c < d {
            let keys = list();
            let counts = list();
            let r = 0;
            while r < n {
                let key = ll.fmt_val(Xa.data[r * d + c]);
                let pos = index_of_string(keys, key);
                if pos < 0 {
                    keys.push(key);
                    counts.push(1.0);
                } else {
                    counts[pos] += 1.0;
                }
                r += 1;
            }
            let m = map();
            let k = 0;
            while k < len(keys) {
                m[keys[k]] = counts[k] / float(n);
                k += 1;
            }
            freqs.push(m);
            c += 1;
        }
        self.frequencies_ = freqs;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("FrequencyEncoder.transform", X);
        core.check_n_features("FrequencyEncoder.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < d {
                let key = ll.fmt_val(Xa.data[r * d + c]);
                let m = self.frequencies_[c];
                if m.has(key) {
                    out.push(m[key]);
                } else {
                    out.push(0.0);
                }
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new FrequencyEncoder());
    }
}

// ===========================================================================
// 3. MISSING VALUES
// ===========================================================================

/// Replace missing values (NaN) with a column statistic.
public class SimpleImputer extends BaseTransformer {
    public let statistics_: list;
    public let missing_mask_: list;

    fn new(strategy: string = "mean", fill_value = null, add_indicator: bool = false) {
        self._init_tr("SimpleImputer");
        self._params = map("strategy", strategy, "fill_value", fill_value, "add_indicator", add_indicator);
        self.statistics_ = list();
        self.missing_mask_ = list();
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.to_2d(X, "SimpleImputer.fit");
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        if n == 0 {
            throw "SimpleImputer.fit: X has zero samples";
        }
        let strategy = self._params["strategy"];
        let stats = list();
        let has_missing = list();
        let c = 0;
        while c < d {
            let present = list();
            let r = 0;
            while r < n {
                let v = Xa.data[r * d + c];
                if v == v {
                    present.push(v);
                }
                r += 1;
            }
            has_missing.push(len(present) < n);
            let s = 0.0;
            if len(present) == 0 {
                if strategy == "constant" and self._params["fill_value"] != null {
                    s = float(self._params["fill_value"]);
                } else {
                    s = 0.0;
                }
            } else if strategy == "mean" {
                let acc = 0.0;
                let i = 0;
                while i < len(present) {
                    acc += present[i];
                    i += 1;
                }
                s = acc / float(len(present));
            } else if strategy == "median" {
                s = percentile_sorted(u.sort_floats(present), 50.0);
            } else if strategy == "most_frequent" {
                let uniq = u.unique_floats(present);
                let counts = list();
                let i = 0;
                while i < len(uniq) {
                    counts.push(0.0);
                    i += 1;
                }
                let idx = u.build_class_index(uniq);
                let j = 0;
                while j < len(present) {
                    counts[u.class_index_of(idx, present[j])] += 1.0;
                    j += 1;
                }
                let best = 0;
                let k = 1;
                while k < len(counts) {
                    if counts[k] > counts[best] {
                        best = k;
                    }
                    k += 1;
                }
                s = uniq[best];
            } else if strategy == "constant" {
                if self._params["fill_value"] == null {
                    s = 0.0;
                } else {
                    s = float(self._params["fill_value"]);
                }
            } else {
                throw "SimpleImputer.fit: unknown strategy '" + strategy + "' (mean/median/most_frequent/constant)";
            }
            stats.push(s);
            c += 1;
        }
        self.statistics_ = stats;
        self.missing_mask_ = has_missing;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.to_2d(X, "SimpleImputer.transform");
        core.check_n_features("SimpleImputer.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < d {
                let v = Xa.data[r * d + c];
                if v != v {
                    out.push(self.statistics_[c]);
                } else {
                    out.push(v);
                }
                c += 1;
            }
            r += 1;
        }
        if self._params["add_indicator"] {
            let ind = missing_indicator_columns(Xa, self.missing_mask_);
            return concat_arrays(new NDArray(list(n, d), out, "float"), ind);
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new SimpleImputer());
    }
}

/// Append one indicator column per feature that had missing values.
fn missing_indicator_columns(Xa, mask: list) {
    let n = Xa.shape[0];
    let d = Xa.shape[1];
    let keep = list();
    let c = 0;
    while c < d {
        if mask[c] {
            keep.push(c);
        }
        c += 1;
    }
    let k = len(keep);
    let out = list();
    let r = 0;
    while r < n {
        let t = 0;
        while t < k {
            let v = Xa.data[r * d + keep[t]];
            if v != v {
                out.push(1.0);
            } else {
                out.push(0.0);
            }
            t += 1;
        }
        r += 1;
    }
    return new NDArray(list(n, k), out, "float");
}

/// Horizontal concatenation of two 2-D arrays.
public fn concat_arrays(a, b) {
    if b.shape[1] == 0 {
        return a;
    }
    if a.shape[1] == 0 {
        return b;
    }
    let n = a.shape[0];
    let da = a.shape[1];
    let db = b.shape[1];
    let out = list();
    let r = 0;
    while r < n {
        let c = 0;
        while c < da {
            out.push(a.data[r * da + c]);
            c += 1;
        }
        c = 0;
        while c < db {
            out.push(b.data[r * db + c]);
            c += 1;
        }
        r += 1;
    }
    return new NDArray(list(n, da + db), out, "float");
}

/// Boolean mask of the missing cells, as an (n, d) 0/1 array.
public class MissingIndicator extends BaseTransformer {
    public let features_: list;

    fn new(features: string = "missing-only") {
        self._init_tr("MissingIndicator");
        self._params = map("features", features);
        self.features_ = list();
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.to_2d(X, "MissingIndicator.fit");
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let keep = list();
        let c = 0;
        while c < d {
            let any_missing = false;
            let r = 0;
            while r < n {
                let v = Xa.data[r * d + c];
                if v != v {
                    any_missing = true;
                }
                r += 1;
            }
            if self._params["features"] == "all" or any_missing {
                keep.push(c);
            }
            c += 1;
        }
        self.features_ = keep;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.to_2d(X, "MissingIndicator.transform");
        core.check_n_features("MissingIndicator.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = len(self.features_);
        let out = list();
        let r = 0;
        while r < n {
            let t = 0;
            while t < k {
                let v = Xa.data[r * d + self.features_[t]];
                if v != v {
                    out.push(1.0);
                } else {
                    out.push(0.0);
                }
                t += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new MissingIndicator());
    }
}

/// Impute with the average of the k nearest complete neighbours.
public class KNNImputer extends BaseTransformer {
    public let statistics_: list;

    fn new(n_neighbors: int = 5, weights: string = "uniform") {
        self._init_tr("KNNImputer");
        self._params = map("n_neighbors", n_neighbors, "weights", weights);
        self.statistics_ = list();
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.to_2d(X, "KNNImputer.fit");
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let stats = list();
        let c = 0;
        while c < d {
            let present = list();
            let r = 0;
            while r < n {
                let v = Xa.data[r * d + c];
                if v == v {
                    present.push(v);
                }
                r += 1;
            }
            if len(present) == 0 {
                stats.push(0.0);
            } else {
                let acc = 0.0;
                let i = 0;
                while i < len(present) {
                    acc += present[i];
                    i += 1;
                }
                stats.push(acc / float(len(present)));
            }
            c += 1;
        }
        self.statistics_ = stats;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.to_2d(X, "KNNImputer.transform");
        core.check_n_features("KNNImputer.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = int(self._params["n_neighbors"]);
        let use_distance = self._params["weights"] == "distance";
        // working copy where NaN is temporarily replaced by the column mean,
        // used only for neighbour *search*; the imputed value uses observed
        // values only.
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < d {
                out.push(Xa.data[r * d + c]);
                c += 1;
            }
            r += 1;
        }
        // pre-compute which rows are complete enough
        let r2 = 0;
        while r2 < n {
            let missing = list();
            let c2 = 0;
            while c2 < d {
                if out[r2 * d + c2] != out[r2 * d + c2] {
                    missing.push(c2);
                }
                c2 += 1;
            }
            if len(missing) > 0 {
                let neighbours = nearest_rows(Xa, r2, k, self.statistics_);
                let t = 0;
                while t < len(missing) {
                    let col = missing[t];
                    let acc = 0.0;
                    let wsum = 0.0;
                    let q = 0;
                    while q < len(neighbours) {
                        let nr = neighbours[q];
                        let nv = Xa.data[nr * d + col];
                        if nv == nv {
                            let w = 1.0;
                            if use_distance {
                                let dist = nan_aware_distance(Xa, r2, nr, d, self.statistics_);
                                if dist > 0.0 {
                                    w = 1.0 / dist;
                                } else {
                                    w = 1.0e12;
                                }
                            }
                            acc += nv * w;
                            wsum += w;
                        }
                        q += 1;
                    }
                    if wsum > 0.0 {
                        out[r2 * d + col] = acc / wsum;
                    } else {
                        out[r2 * d + col] = self.statistics_[col];
                    }
                    t += 1;
                }
            }
            r2 += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new KNNImputer());
    }
}

/// Squared distance between two rows, skipping coordinates missing in either.
fn nan_aware_distance(Xa, i: int, j: int, d: int, stats: list) -> float {
    let _ = stats;
    let s = 0.0;
    let used = 0;
    let c = 0;
    while c < d {
        let a = Xa.data[i * d + c];
        let b = Xa.data[j * d + c];
        if a == a and b == b {
            let dv = a - b;
            s += dv * dv;
            used += 1;
        }
        c += 1;
    }
    if used == 0 {
        return 0.0;
    }
    return sqrt(s * float(d) / float(used));
}

/// Indices of the k rows closest to row i (missing coordinates ignored).
fn nearest_rows(Xa, i: int, k: int, stats: list) -> list {
    let n = Xa.shape[0];
    let d = Xa.shape[1];
    let dist = list();
    let idx = list();
    let r = 0;
    while r < n {
        if r != i {
            dist.push(nan_aware_distance(Xa, i, r, d, stats));
            idx.push(r);
        }
        r += 1;
    }
    let order = u.argsort_floats(dist, false);
    let out = list();
    let t = 0;
    while t < k and t < len(order) {
        out.push(idx[order[t]]);
        t += 1;
    }
    return out;
}

/// Round-robin ("chained equation") imputation: each incomplete column is
/// regressed on the others with ridge regression until the imputed values
/// stabilise.
public class IterativeImputer extends BaseTransformer {
    public let statistics_: list;

    fn new(max_iter: int = 10, tol: float = 1.0e-3, ridge_alpha: float = 1.0) {
        self._init_tr("IterativeImputer");
        self._params = map("max_iter", max_iter, "tol", tol, "ridge_alpha", ridge_alpha);
        self.statistics_ = list();
        self.n_iter_ = 0;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.to_2d(X, "IterativeImputer.fit");
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let stats = list();
        let c = 0;
        while c < d {
            let present = list();
            let r = 0;
            while r < n {
                let v = Xa.data[r * d + c];
                if v == v {
                    present.push(v);
                }
                r += 1;
            }
            if len(present) == 0 {
                stats.push(0.0);
            } else {
                let acc = 0.0;
                let i = 0;
                while i < len(present) {
                    acc += present[i];
                    i += 1;
                }
                stats.push(acc / float(len(present)));
            }
            c += 1;
        }
        self.statistics_ = stats;
        // Seed the working matrix with the column means before the first
        // sweep. The regression below regresses one column on the others, so
        // every value it reads has to be a number — starting from the raw
        // matrix means the first `ridge_fit` call sees NaN and the solve
        // fails. sklearn's IterativeImputer does the same initial fill.
        let work = list();
        let r2 = 0;
        while r2 < n * d {
            let v = Xa.data[r2];
            if v == v {
                work.push(v);
            } else {
                work.push(stats[r2 % d]);
            }
            r2 += 1;
        }
        let max_iter = int(self._params["max_iter"]);
        let tol = float(self._params["tol"]);
        let alpha = float(self._params["ridge_alpha"]);
        let it = 0;
        let converged = false;
        while it < max_iter and not converged {
            let prev = u.copy_list_plain(work);
            let col = 0;
            while col < d {
                let obs_rows = list();
                let miss_rows = list();
                let r3 = 0;
                while r3 < n {
                    if Xa.data[r3 * d + col] == Xa.data[r3 * d + col] {
                        obs_rows.push(r3);
                    } else {
                        miss_rows.push(r3);
                    }
                    r3 += 1;
                }
                if len(miss_rows) > 0 and len(obs_rows) > 2 {
                    let Xo = submatrix(work, obs_rows, d, col, true);
                    let yo = column_values(work, obs_rows, d, col);
                    let coef = ridge_fit(Xo, yo, alpha);
                    let Xm = submatrix(work, miss_rows, d, col, true);
                    let pred = ridge_predict(Xm, coef);
                    let t = 0;
                    while t < len(miss_rows) {
                        work[miss_rows[t] * d + col] = pred[t];
                        t += 1;
                    }
                }
                col += 1;
            }
            it += 1;
            converged = u.has_converged(work, prev, tol);
        }
        self.n_iter_ = it;
        self.converged_ = converged;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.to_2d(X, "IterativeImputer.transform");
        core.check_n_features("IterativeImputer.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let alpha = float(self._params["ridge_alpha"]);
        let work = list();
        let r = 0;
        while r < n * d {
            work.push(Xa.data[r]);
            r += 1;
        }
        // first pass: fill with the training statistics
        r = 0;
        while r < n * d {
            if work[r] != work[r] {
                work[r] = self.statistics_[r % d];
            }
            r += 1;
        }
        // then refine each column from the others using complete rows only
        let col = 0;
        while col < d {
            let obs = list();
            let r2 = 0;
            while r2 < n {
                if Xa.data[r2 * d + col] == Xa.data[r2 * d + col] {
                    obs.push(r2);
                }
                r2 += 1;
            }
            if len(obs) > 2 {
                let Xo = submatrix(work, obs, d, col, true);
                let yo = column_values(work, obs, d, col);
                let coef = ridge_fit(Xo, yo, alpha);
                let r3 = 0;
                while r3 < n {
                    if Xa.data[r3 * d + col] != Xa.data[r3 * d + col] {
                        let row = submatrix_row(work, r3, d, col);
                        work[r3 * d + col] = ridge_predict_one(row, coef);
                    }
                    r3 += 1;
                }
            }
            col += 1;
        }
        return new NDArray(list(n, d), work, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new IterativeImputer());
    }
}

/// Sub-matrix of the given rows, optionally skipping one column.
fn submatrix(work: list, rows: list, d: int, skip_col: int, skip: bool) {
    let out = list();
    let i = 0;
    while i < len(rows) {
        let base = rows[i] * d;
        let c = 0;
        while c < d {
            if not (skip and c == skip_col) {
                out.push(work[base + c]);
            }
            c += 1;
        }
        i += 1;
    }
    let width = d;
    if skip {
        width = d - 1;
    }
    return new NDArray(list(len(rows), width), out, "float");
}

/// One row of `work`, optionally skipping a column.
fn submatrix_row(work: list, row: int, d: int, skip_col: int) -> list {
    let out = list();
    let base = row * d;
    let c = 0;
    while c < d {
        if c != skip_col {
            out.push(work[base + c]);
        }
        c += 1;
    }
    return out;
}

fn column_values(work: list, rows: list, d: int, col: int) -> list {
    let out = list();
    let i = 0;
    while i < len(rows) {
        out.push(work[rows[i] * d + col]);
        i += 1;
    }
    return out;
}

/// Ridge regression with an unpenalised intercept, solved on the normal
/// equations with a small diagonal jitter for stability.
public fn ridge_fit(X, y: list, alpha: float) {
    let n = X.shape[0];
    let d = X.shape[1];
    let mu = u.col_means(X);
    let ym = 0.0;
    let i = 0;
    while i < len(y) {
        ym += y[i];
        i += 1;
    }
    ym = u.safe_div(ym, float(n));
    // centre
    let A = list();
    let k = 0;
    while k < d * d {
        A.push(0.0);
        k += 1;
    }
    let b = list();
    let c = 0;
    while c < d {
        b.push(0.0);
        c += 1;
    }
    let r = 0;
    while r < n {
        let base = r * d;
        let dy = y[r] - ym;
        let i2 = 0;
        while i2 < d {
            let xi = X.data[base + i2] - mu[i2];
            b[i2] += xi * dy;
            let j = 0;
            while j < d {
                A[i2 * d + j] += xi * (X.data[base + j] - mu[j]);
                j += 1;
            }
            i2 += 1;
        }
        r += 1;
    }
    let t = 0;
    while t < d {
        A[t * d + t] += alpha;
        t += 1;
    }
    let Aarr = new NDArray(list(d, d), A, "float");
    let barr = u.from_list(b);
    let sol = null;
    try {
        sol = ll.solve(Aarr, barr);
    } catch (_e) {
        // add a larger jitter and retry: numerically safer than a raw
        // pseudo-inverse on a near-singular Gram matrix
        let t2 = 0;
        while t2 < d {
            A[t2 * d + t2] += 1.0e-8 * (1.0 + abs(A[t2 * d + t2]));
            t2 += 1;
        }
        sol = ll.solve(new NDArray(list(d, d), A, "float"), barr);
    }
    let coefs = list();
    if sol != null {
        let i3 = 0;
        while i3 < d {
            coefs.push(sol.data[i3]);
            i3 += 1;
        }
    }
    // intercept
    let icpt = ym;
    let i4 = 0;
    while i4 < d {
        icpt -= coefs[i4] * mu[i4];
        i4 += 1;
    }
    return map("coef", coefs, "intercept", icpt);
}

fn ridge_predict(X, model) -> list {
    let n = X.shape[0];
    let d = X.shape[1];
    let coef = model["coef"];
    let out = list();
    let r = 0;
    while r < n {
        let base = r * d;
        let s = model["intercept"];
        let c = 0;
        while c < d {
            s += coef[c] * X.data[base + c];
            c += 1;
        }
        out.push(s);
        r += 1;
    }
    return out;
}

fn ridge_predict_one(row: list, model) -> float {
    let coef = model["coef"];
    let s = model["intercept"];
    let c = 0;
    while c < len(row) {
        s += coef[c] * row[c];
        c += 1;
    }
    return s;
}

// ===========================================================================
// 4. TRANSFORMATIONS
// ===========================================================================

/// Generate polynomial and interaction features up to `degree`.
public class PolynomialFeatures extends BaseTransformer {
    public let powers_: list;
    public let n_output_features_: int;

    fn new(degree: int = 2, interaction_only: bool = false, include_bias: bool = true) {
        self._init_tr("PolynomialFeatures");
        self._params = map("degree", degree, "interaction_only", interaction_only, "include_bias", include_bias);
        self.powers_ = list();
        self.n_output_features_ = 0;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("PolynomialFeatures.fit", X);
        let d = Xa.shape[1];
        let degree = int(self._params["degree"]);
        let interaction_only = self._params["interaction_only"];
        let include_bias = self._params["include_bias"];
        let current = list();
        let i = 0;
        while i < d {
            current.push(0);
            i += 1;
        }
        let raw = list();
        gen_power_vectors(0, degree, d, interaction_only, current, raw);
        let powers = list();
        let t = 0;
        while t < len(raw) {
            let v = raw[t];
            let is_zero = true;
            let c = 0;
            while c < d {
                if v[c] > 0 {
                    is_zero = false;
                }
                c += 1;
            }
            if is_zero {
                if include_bias {
                    powers.push(u.copy_list_plain(v));
                }
            } else {
                powers.push(u.copy_list_plain(v));
            }
            t += 1;
        }
        self.powers_ = powers;
        self.n_output_features_ = len(powers);
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("PolynomialFeatures.transform", X);
        core.check_n_features("PolynomialFeatures.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_output_features_;
        let out = list();
        let r = 0;
        while r < n {
            let base = r * d;
            let t = 0;
            while t < k {
                let pw = self.powers_[t];
                let v = 1.0;
                let c = 0;
                while c < d {
                    let e = pw[c];
                    if e > 0 {
                        v *= u.pow_scalar(Xa.data[base + c], float(e));
                    }
                    c += 1;
                }
                out.push(v);
                t += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn get_feature_names_out(self, input_features = null) -> list {
        let out = list();
        let src = input_features;
        if src == null {
            src = self.feature_names_in_;
        }
        let t = 0;
        while t < len(self.powers_) {
            let pw = self.powers_[t];
            let name = "";
            let c = 0;
            while c < len(pw) {
                let e = pw[c];
                let i = 0;
                while i < e {
                    if len(name) > 0 {
                        name += " ";
                    }
                    if src != null and c < len(src) {
                        name += string(src[c]);
                    } else {
                        name += "x" + string(c);
                    }
                    i += 1;
                }
                c += 1;
            }
            if len(name) == 0 {
                name = "1";
            }
            out.push(name);
            t += 1;
        }
        return out;
    }

    public fn clone(self) {
        return self._inherit_params(new PolynomialFeatures());
    }
}

/// Recursively enumerate exponent vectors whose entries sum to at most
/// `remaining`, starting from feature index `idx`.
fn gen_power_vectors(idx: int, remaining: int, d: int, interaction_only: bool, current: list, out: list) {
    if idx >= d {
        out.push(u.copy_list_plain(current));
        return;
    }
    let max_e = remaining;
    if interaction_only and max_e > 1 {
        max_e = 1;
    }
    let e = 0;
    while e <= max_e {
        current[idx] = e;
        gen_power_vectors(idx + 1, remaining - e, d, interaction_only, current, out);
        e += 1;
    }
    current[idx] = 0;
}

/// Threshold features into 0/1.
public class Binarizer extends BaseTransformer {
    fn new(threshold: float = 0.0) {
        self._init_tr("Binarizer");
        self._params = map("threshold", threshold);
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("Binarizer.fit", X);
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("Binarizer.transform", X);
        core.check_n_features("Binarizer.transform", self, Xa);
        let th = float(self._params["threshold"]);
        let out = list();
        let i = 0;
        while i < len(Xa.data) {
            if Xa.data[i] > th {
                out.push(1.0);
            } else {
                out.push(0.0);
            }
            i += 1;
        }
        return new NDArray(ll.copy_list(Xa.shape), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new Binarizer());
    }
}

/// Discretise features into `n_bins` ordered bins.
public class KBinsDiscretizer extends BaseTransformer {
    public let bin_edges_: list;
    public let n_output_features_: int;

    fn new(n_bins: int = 5, encode: string = "ordinal", strategy: string = "uniform") {
        self._init_tr("KBinsDiscretizer");
        self._params = map("n_bins", n_bins, "encode", encode, "strategy", strategy);
        self.bin_edges_ = list();
        self.n_output_features_ = 0;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("KBinsDiscretizer.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let nb = int(self._params["n_bins"]);
        let strategy = self._params["strategy"];
        let edges_all = list();
        let c = 0;
        while c < d {
            let col = list();
            let r = 0;
            while r < n {
                col.push(Xa.data[r * d + c]);
                r += 1;
            }
            let edges = list();
            if strategy == "quantile" {
                let sorted = u.sort_floats(col);
                let e = 0;
                while e <= nb {
                    edges.push(percentile_sorted(sorted, 100.0 * float(e) / float(nb)));
                    e += 1;
                }
            } else if strategy == "kmeans" {
                edges = kmeans_1d_edges(col, nb);
            } else {
                let lo = col[0];
                let hi = col[0];
                let i = 1;
                while i < n {
                    if col[i] < lo {
                        lo = col[i];
                    }
                    if col[i] > hi {
                        hi = col[i];
                    }
                    i += 1;
                }
                let e2 = 0;
                while e2 <= nb {
                    edges.push(lo + (hi - lo) * float(e2) / float(nb));
                    e2 += 1;
                }
            }
            // strictly increasing
            let j = 1;
            while j < len(edges) {
                if edges[j] <= edges[j - 1] {
                    edges[j] = edges[j - 1] + 1.0e-12;
                }
                j += 1;
            }
            edges_all.push(edges);
            c += 1;
        }
        self.bin_edges_ = edges_all;
        if self._params["encode"] == "onehot" {
            self.n_output_features_ = d * nb;
        } else {
            self.n_output_features_ = d;
        }
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("KBinsDiscretizer.transform", X);
        core.check_n_features("KBinsDiscretizer.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let nb = int(self._params["n_bins"]);
        let onehot = self._params["encode"] == "onehot";
        let total = self.n_output_features_;
        let out = list();
        let i = 0;
        while i < n * total {
            out.push(0.0);
            i += 1;
        }
        let r = 0;
        while r < n {
            let c = 0;
            while c < d {
                let v = Xa.data[r * d + c];
                let edges = self.bin_edges_[c];
                let bin = 0;
                while bin < nb and v >= edges[bin + 1] {
                    bin += 1;
                }
                if bin >= nb {
                    bin = nb - 1;
                }
                if onehot {
                    out[r * total + c * nb + bin] = 1.0;
                } else {
                    out[r * total + c] = float(bin);
                }
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, total), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new KBinsDiscretizer());
    }
}

/// 1-D k-means bin edges for KBinsDiscretizer(strategy="kmeans").
fn kmeans_1d_edges(col: list, nb: int) -> list {
    let sorted = u.sort_floats(col);
    let n = len(sorted);
    let centers = list();
    let i = 0;
    while i < nb {
        centers.push(sorted[int(float(n) * (float(i) + 0.5) / float(nb))]);
        i += 1;
    }
    let it = 0;
    while it < 30 {
        let sums = list();
        let counts = list();
        let k = 0;
        while k < nb {
            sums.push(0.0);
            counts.push(0.0);
            k += 1;
        }
        let t = 0;
        while t < n {
            let best = 0;
            let bd = abs(sorted[t] - centers[0]);
            let k2 = 1;
            while k2 < nb {
                let d2 = abs(sorted[t] - centers[k2]);
                if d2 < bd {
                    bd = d2;
                    best = k2;
                }
                k2 += 1;
            }
            sums[best] += sorted[t];
            counts[best] += 1.0;
            t += 1;
        }
        let k3 = 0;
        while k3 < nb {
            if counts[k3] > 0.0 {
                centers[k3] = sums[k3] / counts[k3];
            }
            k3 += 1;
        }
        it += 1;
    }
    let edges = list();
    edges.push(sorted[0]);
    let k4 = 0;
    while k4 < nb - 1 {
        edges.push(0.5 * (centers[k4] + centers[k4 + 1]));
        k4 += 1;
    }
    edges.push(sorted[n - 1] + 1.0e-9);
    return edges;
}

/// Wrap an arbitrary function as a transformer.
///
///   let log1p = FunctionTransformer(fn(X) { return ll.log1p(X); });
public class FunctionTransformer extends BaseTransformer {
    fn new(func = null, inverse_func = null, validate: bool = true) {
        self._init_tr("FunctionTransformer");
        self._params = map("func", func, "inverse_func", inverse_func, "validate", validate);
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("FunctionTransformer.fit", X);
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("FunctionTransformer.transform", X);
        core.check_n_features("FunctionTransformer.transform", self, Xa);
        let f = self._params["func"];
        if f == null {
            return Xa;
        }
        let res = f(Xa);
        if ll.is_array(res) {
            return u.as_float(res);
        }
        if type_of(res) == "list" {
            return core.to_2d(res, "FunctionTransformer.transform");
        }
        throw "FunctionTransformer.transform: func must return an array";
    }

    public fn inverse_transform(self, X) {
        let f = self._params["inverse_func"];
        let Xa = core.to_2d(X, "FunctionTransformer.inverse_transform");
        if f == null {
            return Xa;
        }
        return f(Xa);
    }

    public fn clone(self) {
        return self._inherit_params(new FunctionTransformer());
    }
}

/// Winsorise features: clip each column to its `[lower, 1-upper]` quantiles.
public class OutlierClipper extends BaseTransformer {
    public let lower_: list;
    public let upper_: list;

    fn new(lower: float = 0.05, upper: float = 0.05) {
        self._init_tr("OutlierClipper");
        self._params = map("lower", lower, "upper", upper);
        self.lower_ = list();
        self.upper_ = list();
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("OutlierClipper.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let lq = 100.0 * float(self._params["lower"]);
        let uq = 100.0 * (1.0 - float(self._params["upper"]));
        let lo = list();
        let hi = list();
        let c = 0;
        while c < d {
            let col = list();
            let r = 0;
            while r < n {
                col.push(Xa.data[r * d + c]);
                r += 1;
            }
            let sorted = u.sort_floats(col);
            lo.push(percentile_sorted(sorted, lq));
            hi.push(percentile_sorted(sorted, uq));
            c += 1;
        }
        self.lower_ = lo;
        self.upper_ = hi;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("OutlierClipper.transform", X);
        core.check_n_features("OutlierClipper.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let out = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < d {
                let v = Xa.data[r * d + c];
                if v < self.lower_[c] {
                    v = self.lower_[c];
                }
                if v > self.upper_[c] {
                    v = self.upper_[c];
                }
                out.push(v);
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, d), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new OutlierClipper());
    }
}

/// Binarise labels: binary problems get one column (1 for the positive
/// class), multiclass gets one-hot columns. `inverse_transform` maps columns
/// back to labels; `classes_` holds the label order.
///
/// Difference from `OneHotEncoder`: it takes a label vector (not a feature
/// matrix), and for exactly two classes emits a SINGLE column — sklearn's
/// convention, which keeps binary targets shaped like binary classifiers
/// expect.
public class LabelBinarizer extends BaseTransformer {
    public let classes_: list;

    fn new(pos_label = null) {
        self._init_tr("LabelBinarizer");
        self._params = map("pos_label", pos_label);
        self.classes_ = list();
    }

    public fn fit(self, y, x = null) {
        let _ = x;
        let a = core.to_1d(y, "LabelBinarizer.fit");
        let vals = list();
        let i = 0;
        while i < len(a.data) {
            vals.push(a.data[i]);
            i += 1;
        }
        let cls = u.unique_floats(vals);
        let pl = self._params["pos_label"];
        if pl != null and len(cls) == 2 {
            // positive label becomes the SECOND entry (the 1 column)
            let out = list();
            let i2 = 0;
            while i2 < len(cls) {
                if cls[i2] != float(pl) {
                    out.push(cls[i2]);
                }
                i2 += 1;
            }
            out.push(float(pl));
            cls = out;
        }
        self.classes_ = cls;
        self.n_features_in_ = 1;
        self._fitted = true;
        return self;
    }

    public fn transform(self, y) {
        if not self._fitted {
            throw "LabelBinarizer.transform: encoder is not fitted";
        }
        let a = core.to_1d(y, "LabelBinarizer.transform");
        let k = len(self.classes_);
        let n = len(a.data);
        let idx = u.build_class_index(self.classes_);
        if k == 2 {
            let out = list();
            let i = 0;
            while i < len(a.data) {
                let pos = u.class_index_of(idx, a.data[i]);
                if pos < 0 {
                    throw "LabelBinarizer.transform: unseen label " + string(a.data[i]);
                }
                out.push(float(pos));
                i += 1;
            }
            return u.from_list(out);
        }
        let flat = list();
        let i = 0;
        while i < n * k {
            flat.push(0.0);
            i += 1;
        }
        i = 0;
        while i < n {
            let pos = u.class_index_of(idx, a.data[i]);
            if pos < 0 {
                throw "LabelBinarizer.transform: unseen label " + string(a.data[i]);
            }
            flat[i * k + pos] = 1.0;
            i += 1;
        }
        return new NDArray(list(n, k), flat, "float");
    }

    public fn fit_transform(self, y, x = null) {
        self.fit(y, x);
        return self.transform(y);
    }

    /// Columns (or the single binary column) back to labels.
    public fn inverse_transform(self, Y) {
        let a = core.to_2d(Y, "LabelBinarizer.inverse_transform");
        let k = len(self.classes_);
        let n = a.shape[0];
        let out = list();
        let r = 0;
        while r < n {
            if k == 2 {
                let v = a.data[r * a.shape[1]];
                if v >= 0.5 {
                    out.push(self.classes_[1]);
                } else {
                    out.push(self.classes_[0]);
                }
            } else {
                let best = 0;
                let c = 1;
                while c < k {
                    if a.data[r * k + c] > a.data[r * k + best] {
                        best = c;
                    }
                    c += 1;
                }
                out.push(self.classes_[best]);
            }
            r += 1;
        }
        return u.from_list(out);
    }

    public fn clone(self) {
        return self._inherit_params(new LabelBinarizer());
    }
}

// ---------------------------------------------------------------------------
// phase-4 addition: SMOTE class-imbalance resampling
// ---------------------------------------------------------------------------

/// Synthetic Minority Oversampling Technique (Chawla et al., 2002).
///
/// `fit_resample(X, y)` returns a rebalanced `(X, y)`: every minority class is
/// grown up to the majority count by synthesising points on the segments
/// between a minority row and one of its `k_neighbors` nearest minority
/// neighbours — `x_new = x + u * (nbr - x)`, `u ~ Uniform(0, 1)`.
/// Multiclass: every class below the majority count is oversampled.
///
/// Deliberately NOT a transformer: it has no `transform` (new rows cannot be
/// "oversampled"), so it does not fit the estimator protocol, is not
/// Pipeline-compatible, and is not persistable — call it once before
/// `fit`, e.g. `let r = smt.fit_resample(X, y); model.fit(r["X"], r["y"])`.
/// Classes with a single sample are skipped (no neighbour to interpolate
/// with); `k_neighbors` is clamped to the class size at runtime.
public class SMOTE {
    /// Neighbours used per synthetic point.
    public let k_neighbors: int;
    /// Seeded source of randomness (null = nondeterministic).
    public let random_state: any;

    fn new(k_neighbors: int = 5, random_state = null) {
        self.k_neighbors = k_neighbors;
        self.random_state = random_state;
    }

    public fn fit_resample(self, X, y) -> map {
        let Xa = core.check_X("SMOTE.fit_resample", X);
        let ya = core.to_1d(y, "SMOTE.fit_resample");
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k_req = self.k_neighbors;
        if k_req < 1 {
            throw "SMOTE.fit_resample: k_neighbors must be >= 1";
        }
        let rng = u.random_state(self.random_state);
        // per-class row index lists
        let cls = u.unique_floats(list_of_col(ya));
        let idx_by = map();
        let counts = list();
        let ci = 0;
        while ci < len(cls) {
            let members = list();
            let r = 0;
            while r < n {
                if ya.data[r] == cls[ci] {
                    members.push(r);
                }
                r += 1;
            }
            idx_by[string(cls[ci])] = members;
            counts.push(len(members));
            ci += 1;
        }
        let majority = 0;
        ci = 0;
        while ci < len(counts) {
            if counts[ci] > majority {
                majority = counts[ci];
            }
            ci += 1;
        }
        // keep every original row, append synthetic ones
        let out_rows = list();
        let out_labels = list();
        let r = 0;
        while r < n {
            out_rows.push(u.row_list(Xa, r, d));
            out_labels.push(ya.data[r]);
            r += 1;
        }
        let ci2 = 0;
        while ci2 < len(cls) {
            let members = idx_by[string(cls[ci2])];
            let need = majority - len(members);
            if need <= 0 {
                ci2 += 1;
                continue;
            }
            if len(members) < 2 {
                // a lone sample has no neighbour to interpolate with — skip
                // and report honestly
                ci2 += 1;
                continue;
            }
            let k = k_req;
            if k > len(members) - 1 {
                k = len(members) - 1;
            }
            let sub = u.take_rows(Xa, members);
            let D = u.pairwise_distances(sub, null, "euclidean");
            let made = 0;
            while made < need {
                let pos = rng.randint(len(members));
                let nbrs = u.kneighbors_rows(D, pos, k + 1, true);
                let pick = nbrs[rng.randint(k)];
                let src_row = members[pos];
                let nbr_row = members[pick];
                let uu = rng.uniform(0.0, 1.0);
                let row = list();
                let c = 0;
                while c < d {
                    let a = Xa.data[src_row * d + c];
                    let b = Xa.data[nbr_row * d + c];
                    row.push(a + uu * (b - a));
                    c += 1;
                }
                out_rows.push(row);
                out_labels.push(cls[ci2]);
                made += 1;
            }
            ci2 += 1;
        }
        return map("X", u.from_rows(out_rows, d), "y", u.from_list(out_labels));
    }

    public fn clone(self) {
        return self;
    }
}

/// A 1-D NDArray as a plain list (SMOTE-local helper).
fn list_of_col(a) -> list {
    let out = list();
    let i = 0;
    while i < len(a.data) {
        out.push(a.data[i]);
        i += 1;
    }
    return out;
}
