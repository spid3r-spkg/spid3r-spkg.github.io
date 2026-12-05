// feature.mt — feature construction and feature selection.
//
// Construction
//   InteractionFeatures, FeatureCrosses, CategoricalTransformer, FeatureExtractor
// Selection
//   VarianceThreshold, SelectKBest, SelectPercentile, SelectFromModel,
//   RFE, RFECV, SequentialFeatureSelector
// Scoring functions
//   variance_scores, f_classif, f_regression, chi2, mutual_info_classif,
//   mutual_info_regression
// Importance
//   permutation_importance, estimator_importance, FeatureImportance
//
// `PolynomialFeatures`, `OneHotEncoder` and `OrdinalEncoder` live in
// `preprocessing.mt`; this module adds the selection layer on top of them.

import { NDArray } from "landlord/core";
import "utils" as u;
import "core" as core;
import { BaseTransformer } from "core";
import "metrics" as met;
import "model_selection" as ms;

// ---------------------------------------------------------------------------
// 1. scoring functions
// ---------------------------------------------------------------------------

/// Variance of every column.
public fn variance_scores(X) -> list {
    let Xa = core.check_X("variance_scores", X);
    return u.col_vars(Xa, 0);
}

/// One-way ANOVA F statistic of every feature against the class labels.
public fn f_classif(X, y) -> list {
    let Xa = core.check_X("f_classif", X);
    let ya = core.to_1d(y, "f_classif");
    let n = Xa.shape[0];
    let d = Xa.shape[1];
    let classes = met.unique_labels(list_of(ya));
    let k = len(classes);
    if k < 2 {
        throw "f_classif: need at least two classes";
    }
    let idx = u.build_class_index(classes);
    let groups = list();
    let c = 0;
    while c < k {
        groups.push(list());
        c += 1;
    }
    let i = 0;
    while i < n {
        groups[u.class_index_of(idx, ya.data[i])].push(i);
        i += 1;
    }
    let out = list();
    let j = 0;
    while j < d {
        let grand = 0.0;
        i = 0;
        while i < n {
            grand += Xa.data[i * d + j];
            i += 1;
        }
        grand = grand / float(n);
        let ssb = 0.0;
        let ssw = 0.0;
        c = 0;
        while c < k {
            let g = groups[c];
            let gm = 0.0;
            let q = 0;
            while q < len(g) {
                gm += Xa.data[g[q] * d + j];
                q += 1;
            }
            if len(g) > 0 {
                gm = gm / float(len(g));
            }
            ssb += float(len(g)) * (gm - grand) * (gm - grand);
            q = 0;
            while q < len(g) {
                let dv = Xa.data[g[q] * d + j] - gm;
                ssw += dv * dv;
                q += 1;
            }
            c += 1;
        }
        let dfb = float(k - 1);
        let dfw = float(n - k);
        if dfw <= 0.0 or ssw <= 0.0 {
            out.push(0.0);
        } else {
            out.push((ssb / dfb) / (ssw / dfw));
        }
        j += 1;
    }
    return out;
}

/// F statistic of the linear correlation between every feature and `y`.
public fn f_regression(X, y) -> list {
    let Xa = core.check_X("f_regression", X);
    let ya = core.to_1d(y, "f_regression");
    let n = Xa.shape[0];
    let d = Xa.shape[1];
    let my = 0.0;
    let i = 0;
    while i < n {
        my += ya.data[i];
        i += 1;
    }
    my = my / float(n);
    let syy = 0.0;
    i = 0;
    while i < n {
        let dv = ya.data[i] - my;
        syy += dv * dv;
        i += 1;
    }
    let out = list();
    let j = 0;
    while j < d {
        let mx = 0.0;
        i = 0;
        while i < n {
            mx += Xa.data[i * d + j];
            i += 1;
        }
        mx = mx / float(n);
        let sxy = 0.0;
        let sxx = 0.0;
        i = 0;
        while i < n {
            let dx = Xa.data[i * d + j] - mx;
            sxy += dx * (ya.data[i] - my);
            sxx += dx * dx;
            i += 1;
        }
        if sxx <= 0.0 or syy <= 0.0 or n < 3 {
            out.push(0.0);
        } else {
            let r = sxy / sqrt(sxx * syy);
            let r2 = r * r;
            if r2 >= 1.0 {
                out.push(1.0e12);
            } else {
                out.push(r2 / (1.0 - r2) * float(n - 2));
            }
        }
        j += 1;
    }
    return out;
}

/// Chi-square statistic of every non-negative feature against the labels.
public fn chi2(X, y) -> list {
    let Xa = core.check_X("chi2", X);
    let ya = core.to_1d(y, "chi2");
    let n = Xa.shape[0];
    let d = Xa.shape[1];
    let classes = met.unique_labels(list_of(ya));
    let k = len(classes);
    let idx = u.build_class_index(classes);
    let i = 0;
    while i < n * d {
        if Xa.data[i] < 0.0 {
            throw "chi2: X must be non-negative";
        }
        i += 1;
    }
    let out = list();
    let j = 0;
    while j < d {
        let total = 0.0;
        i = 0;
        while i < n {
            total += Xa.data[i * d + j];
            i += 1;
        }
        let colsum = list();
        let c = 0;
        while c < k {
            colsum.push(0.0);
            c += 1;
        }
        i = 0;
        while i < n {
            let ci = u.class_index_of(idx, ya.data[i]);
            colsum[ci] = colsum[ci] + Xa.data[i * d + j];
            i += 1;
        }
        let stat = 0.0;
        c = 0;
        while c < k {
            let rows_c = 0;
            i = 0;
            while i < n {
                if u.class_index_of(idx, ya.data[i]) == c {
                    rows_c += 1;
                }
                i += 1;
            }
            let expected = total * float(rows_c) / float(n);
            if expected > 0.0 {
                let dv = colsum[c] - expected;
                stat += dv * dv / expected;
            }
            c += 1;
        }
        out.push(stat);
        j += 1;
    }
    return out;
}

/// Histogram estimator of the mutual information between features and classes.
///
/// Each feature is discretised into `n_bins` quantile bins, which makes this a
/// binned (rather than k-NN) MI estimate — fast and dependency-free, and
/// monotone enough for feature ranking.
public fn mutual_info_classif(X, y, n_bins: int = 10) -> list {
    let Xa = core.check_X("mutual_info_classif", X);
    let ya = core.to_1d(y, "mutual_info_classif");
    let n = Xa.shape[0];
    let d = Xa.shape[1];
    let classes = met.unique_labels(list_of(ya));
    let idx = u.build_class_index(classes);
    let ybins = list();
    let i = 0;
    while i < n {
        ybins.push(u.class_index_of(idx, ya.data[i]));
        i += 1;
    }
    let k = len(classes);
    let out = list();
    let j = 0;
    while j < d {
        let col = list();
        i = 0;
        while i < n {
            col.push(Xa.data[i * d + j]);
            i += 1;
        }
        let bins = quantile_bins(col, n_bins);
        out.push(mutual_information(bins, ybins, n_bins, k, n));
        j += 1;
    }
    return out;
}

/// Histogram estimator of the mutual information between features and a
/// continuous target (the target is binned too).
public fn mutual_info_regression(X, y, n_bins: int = 10) -> list {
    let Xa = core.check_X("mutual_info_regression", X);
    let ya = core.to_1d(y, "mutual_info_regression");
    let n = Xa.shape[0];
    let d = Xa.shape[1];
    let ycol = list_of(ya);
    let ybins = quantile_bins(ycol, n_bins);
    let out = list();
    let j = 0;
    while j < d {
        let col = list();
        let i = 0;
        while i < n {
            col.push(Xa.data[i * d + j]);
            i += 1;
        }
        let bins = quantile_bins(col, n_bins);
        out.push(mutual_information(bins, ybins, n_bins, n_bins, n));
        j += 1;
    }
    return out;
}

/// Assign every value to a quantile bin in `0..n_bins-1`.
public fn quantile_bins(xs: list, n_bins: int) -> list {
    let n = len(xs);
    let sorted = u.sort_floats(xs);
    let edges = list();
    let b = 1;
    while b < n_bins {
        let pos = int(float(b) * float(n) / float(n_bins));
        if pos >= n {
            pos = n - 1;
        }
        edges.push(sorted[pos]);
        b += 1;
    }
    let out = list();
    let i = 0;
    while i < n {
        let bin = 0;
        let e = 0;
        while e < len(edges) {
            if xs[i] >= edges[e] {
                bin = e + 1;
            }
            e += 1;
        }
        out.push(bin);
        i += 1;
    }
    return out;
}

/// Empirical mutual information of two discrete label vectors.
public fn mutual_information(xb: list, yb: list, nx: int, ny: int, n: int) -> float {
    let joint = list();
    let i = 0;
    while i < nx * ny {
        joint.push(0.0);
        i += 1;
    }
    i = 0;
    while i < n {
        let a = int(xb[i]);
        let b = int(yb[i]);
        if a >= 0 and a < nx and b >= 0 and b < ny {
            joint[a * ny + b] = joint[a * ny + b] + 1.0;
        }
        i += 1;
    }
    let px = list();
    i = 0;
    while i < nx {
        px.push(0.0);
        i += 1;
    }
    let py = list();
    i = 0;
    while i < ny {
        py.push(0.0);
        i += 1;
    }
    let a2 = 0;
    while a2 < nx {
        let b2 = 0;
        while b2 < ny {
            let v = joint[a2 * ny + b2];
            px[a2] = px[a2] + v;
            py[b2] = py[b2] + v;
            b2 += 1;
        }
        a2 += 1;
    }
    let mi = 0.0;
    a2 = 0;
    while a2 < nx {
        let b3 = 0;
        while b3 < ny {
            let c = joint[a2 * ny + b3];
            if c > 0.0 {
                let denom = px[a2] * py[b3];
                if denom > 0.0 {
                    mi += (c / float(n)) * ln(c * float(n) / denom);
                }
            }
            b3 += 1;
        }
        a2 += 1;
    }
    if mi < 0.0 {
        mi = 0.0;
    }
    return mi;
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

/// Resolve a scoring function name into a callable result list.
public fn apply_scorer(name: string, X, y) -> list {
    if name == "variance" {
        return variance_scores(X);
    }
    if name == "f_classif" {
        return f_classif(X, y);
    }
    if name == "f_regression" {
        return f_regression(X, y);
    }
    if name == "chi2" {
        return chi2(X, y);
    }
    if name == "mutual_info_classif" {
        return mutual_info_classif(X, y);
    }
    if name == "mutual_info_regression" {
        return mutual_info_regression(X, y);
    }
    throw "unknown score function '" + name + "'";
}

// ---------------------------------------------------------------------------
// 2. shared selector machinery
// ---------------------------------------------------------------------------

/// Column subset of `X` given a list of indices.
public fn select_columns(X, cols: list) {
    return u.take_cols(X, cols);
}

/// Feature importances of a fitted estimator, as a per-feature list.
///
/// Trees and forests expose `feature_importances_`; linear models expose
/// `coef_` (which is summed over classes for multiclass problems).
public fn estimator_importance(est, d: int) -> list {
    let out = list();
    let i = 0;
    while i < d {
        out.push(0.0);
        i += 1;
    }
    let imp = null;
    try {
        imp = est.feature_importances_;
    } catch (_e) {
        imp = null;
    }
    if imp != null and len(imp) > 0 {
        return imp;
    }
    let coef = null;
    try {
        coef = est.coef_;
    } catch (_e2) {
        coef = null;
    }
    if coef == null {
        throw "estimator_importance: " + est.kind() + " exposes neither feature_importances_ nor coef_";
    }
    if len(coef) == 0 {
        return out;
    }
    if type_of(coef[0]) == "list" {
        let c = 0;
        while c < len(coef) {
            let j = 0;
            while j < len(coef[c]) and j < d {
                out[j] = out[j] + abs(coef[c][j]);
                j += 1;
            }
            c += 1;
        }
        return out;
    }
    let j2 = 0;
    while j2 < len(coef) and j2 < d {
        out[j2] = abs(coef[j2]);
        j2 += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// 3. constructors
// ---------------------------------------------------------------------------

/// All pairwise products of distinct features (degree-2 interactions).
public class InteractionFeatures extends BaseTransformer {
    public let pairs_: list;

    fn new(max_pairs = null) {
        self._init_tr("InteractionFeatures");
        self._params = map("max_pairs", max_pairs);
        self.pairs_ = list();
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("InteractionFeatures.fit", X);
        let d = Xa.shape[1];
        let pairs = list();
        let i = 0;
        while i < d {
            let j = i + 1;
            while j < d {
                pairs.push(list(i, j));
                j += 1;
            }
            i += 1;
        }
        let cap = self._params["max_pairs"];
        if cap != null and int(cap) < len(pairs) {
            pairs = ms_list_slice(pairs, int(cap));
        }
        self.pairs_ = pairs;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("InteractionFeatures.transform", X);
        core.check_n_features("InteractionFeatures.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let m = len(self.pairs_);
        let out = list();
        let r = 0;
        while r < n {
            let p = 0;
            while p < m {
                let a = self.pairs_[p][0];
                let b = self.pairs_[p][1];
                out.push(Xa.data[r * d + a] * Xa.data[r * d + b]);
                p += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, m), out, "float");
    }

    public fn get_feature_names_out(self, input_features = null) -> list {
        let out = list();
        let src = input_features;
        if src == null {
            src = self.feature_names_in_;
        }
        let i = 0;
        while i < len(self.pairs_) {
            let a = "x" + string(self.pairs_[i][0]);
            let b = "x" + string(self.pairs_[i][1]);
            if src != null and self.pairs_[i][0] < len(src) {
                a = string(src[self.pairs_[i][0]]);
            }
            if src != null and self.pairs_[i][1] < len(src) {
                b = string(src[self.pairs_[i][1]]);
            }
            out.push(a + " * " + b);
            i += 1;
        }
        return out;
    }

    public fn clone(self) {
        return self._inherit_params(new InteractionFeatures());
    }
}

/// The first `k` entries of a list.
public fn ms_list_slice(xs: list, k: int) -> list {
    let out = list();
    let i = 0;
    while i < k and i < len(xs) {
        out.push(xs[i]);
        i += 1;
    }
    return out;
}

/// Cross two or more categorical columns into a single combined code.
public class FeatureCrosses extends BaseTransformer {
    public let tables_: list;
    public let code_maps_: list;

    fn new(columns: list = list()) {
        self._init_tr("FeatureCrosses");
        self._params = map("columns", columns);
        self.tables_ = list();
        self.code_maps_ = list();
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("FeatureCrosses.fit", X);
        let d = Xa.shape[1];
        let cols = self._params["columns"];
        if len(cols) < 2 {
            throw "FeatureCrosses: needs at least two columns to cross";
        }
        let n = Xa.shape[0];
        let maps = list();
        let i = 0;
        while i < len(cols) {
            let c = int(cols[i]);
            if c < 0 or c >= d {
                throw "FeatureCrosses: column index " + string(c) + " out of range";
            }
            let m = map();
            let r = 0;
            while r < n {
                m[string(Xa.data[r * d + c])] = true;
                r += 1;
            }
            let codes = map();
            let keys = u.sort_strings(m.keys());
            let q = 0;
            while q < len(keys) {
                codes[keys[q]] = q;
                q += 1;
            }
            maps.push(codes);
            i += 1;
        }
        self.code_maps_ = maps;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("FeatureCrosses.transform", X);
        core.check_n_features("FeatureCrosses.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let cols = self._params["columns"];
        let out = list();
        let r = 0;
        while r < n {
            // mixed-radix combination of the per-column codes
            let code = 0;
            let mult = 1;
            let i = 0;
            while i < len(cols) {
                let c = int(cols[i]);
                let m = self.code_maps_[i];
                let key = string(Xa.data[r * d + c]);
                let v = 0;
                if m.has(key) {
                    v = m[key];
                }
                code = code + v * mult;
                mult = mult * len(m);
                i += 1;
            }
            out.push(float(code));
            r += 1;
        }
        return new NDArray(list(n, 1), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new FeatureCrosses());
    }
}

/// Select a subset of existing columns by index.
public class FeatureExtractor extends BaseTransformer {
    fn new(columns: list = list()) {
        self._init_tr("FeatureExtractor");
        self._params = map("columns", columns);
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("FeatureExtractor.fit", X);
        let d = Xa.shape[1];
        let cols = self._params["columns"];
        let i = 0;
        while i < len(cols) {
            let c = int(cols[i]);
            if c < 0 or c >= d {
                throw "FeatureExtractor: column index " + string(c) + " out of range for " + string(d) + " features";
            }
            i += 1;
        }
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("FeatureExtractor.transform", X);
        core.check_n_features("FeatureExtractor.transform", self, Xa);
        let cols = list();
        let i = 0;
        while i < len(self._params["columns"]) {
            cols.push(int(self._params["columns"][i]));
            i += 1;
        }
        return u.take_cols(Xa, cols);
    }

    public fn clone(self) {
        return self._inherit_params(new FeatureExtractor());
    }
}

/// Encode the categorical columns of a mixed matrix.
///
/// Numeric columns pass through untouched; the listed categorical columns are
/// one-hot or ordinal encoded, which makes it safe to drop straight into a
/// pipeline.
public class CategoricalTransformer extends BaseTransformer {
    public let code_maps_: list;
    public let output_columns_: list;

    fn new(columns: list = list(), strategy: string = "onehot") {
        self._init_tr("CategoricalTransformer");
        self._params = map("columns", columns, "strategy", strategy);
        self.code_maps_ = list();
        self.output_columns_ = list();
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("CategoricalTransformer.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let cols = self._params["columns"];
        let cat = map();
        let i = 0;
        while i < len(cols) {
            cat[string(int(cols[i]))] = true;
            i += 1;
        }
        let maps = list();
        i = 0;
        while i < d {
            let key = string(i);
            if cat.has(key) {
                let seen = map();
                let r = 0;
                while r < n {
                    seen[string(Xa.data[r * d + i])] = true;
                    r += 1;
                }
                let keys = u.sort_strings(seen.keys());
                let codes = map();
                let q = 0;
                while q < len(keys) {
                    codes[keys[q]] = q;
                    q += 1;
                }
                maps.push(codes);
            } else {
                maps.push(null);
            }
            i += 1;
        }
        // work out the output width
        let width = 0;
        i = 0;
        while i < d {
            if maps[i] == null {
                width += 1;
            } else {
                if self._params["strategy"] == "ordinal" {
                    width += 1;
                } else {
                    width += len(maps[i].keys());
                }
            }
            i += 1;
        }
        self.code_maps_ = maps;
        let oc = list();
        let w2 = 0;
        while w2 < width {
            oc.push(w2);
            w2 += 1;
        }
        self.output_columns_ = oc;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("CategoricalTransformer.transform", X);
        core.check_n_features("CategoricalTransformer.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let ordinal = self._params["strategy"] == "ordinal";
        let out = list();
        let r = 0;
        while r < n {
            let i = 0;
            while i < d {
                let m = self.code_maps_[i];
                let raw = Xa.data[r * d + i];
                if m == null {
                    out.push(raw);
                } else {
                    let key = string(raw);
                    let code = 0;
                    if m.has(key) {
                        code = m[key];
                    }
                    if ordinal {
                        out.push(float(code));
                    } else {
                        let width = len(m.keys());
                        let q = 0;
                        while q < width {
                            if q == code {
                                out.push(1.0);
                            } else {
                                out.push(0.0);
                            }
                            q += 1;
                        }
                    }
                }
                i += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, len(self.output_columns_)), out, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new CategoricalTransformer());
    }
}

// ---------------------------------------------------------------------------
// 4. selectors
// ---------------------------------------------------------------------------

/// Drop features whose variance is below a threshold.
public class VarianceThreshold extends BaseTransformer {
    public let variances_: list;
    public let support_: list;

    fn new(threshold: float = 0.0) {
        self._init_tr("VarianceThreshold");
        self._params = map("threshold", threshold);
        self.variances_ = list();
        self.support_ = list();
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("VarianceThreshold.fit", X);
        let d = Xa.shape[1];
        let vars = u.col_vars(Xa, 0);
        let sup = list();
        let i = 0;
        while i < d {
            if vars[i] > float(self._params["threshold"]) {
                sup.push(i);
            }
            i += 1;
        }
        self.variances_ = vars;
        self.support_ = sup;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("VarianceThreshold.transform", X);
        core.check_n_features("VarianceThreshold.transform", self, Xa);
        return u.take_cols(Xa, self.support_);
    }

    /// Boolean mask over the input features.
    public fn get_support(self) -> list {
        let out = list();
        let i = 0;
        while i < self.n_features_in_ {
            out.push(false);
            i += 1;
        }
        i = 0;
        while i < len(self.support_) {
            out[self.support_[i]] = true;
            i += 1;
        }
        return out;
    }

    public fn clone(self) {
        return self._inherit_params(new VarianceThreshold());
    }
}

/// Keep the `k` features with the highest score.
public class SelectKBest extends BaseTransformer {
    public let scores_: list;
    public let support_: list;

    fn new(score_func: string = "f_classif", k: int = 10) {
        self._init_tr("SelectKBest");
        self._params = map("score_func", score_func, "k", k);
        self.scores_ = list();
        self.support_ = list();
    }

    public fn fit(self, X, y = null) {
        core.note_feature_names(self, X);
        let Xa = core.check_X("SelectKBest.fit", X);
        let d = Xa.shape[1];
        let scores = apply_scorer(self._params["score_func"], Xa, y);
        let order = u.argsort_floats(scores, true);
        let k = int(self._params["k"]);
        if k > d {
            k = d;
        }
        let chosen = list();
        let i = 0;
        while i < k {
            chosen.push(order[i]);
            i += 1;
        }
        self.scores_ = scores;
        self.support_ = u.sort_floats(chosen);
        let ints = list();
        i = 0;
        while i < len(self.support_) {
            ints.push(int(self.support_[i]));
            i += 1;
        }
        self.support_ = ints;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("SelectKBest.transform", X);
        core.check_n_features("SelectKBest.transform", self, Xa);
        return u.take_cols(Xa, self.support_);
    }

    public fn get_support(self) -> list {
        let out = list();
        let i = 0;
        while i < self.n_features_in_ {
            out.push(false);
            i += 1;
        }
        i = 0;
        while i < len(self.support_) {
            out[self.support_[i]] = true;
            i += 1;
        }
        return out;
    }

    public fn clone(self) {
        return self._inherit_params(new SelectKBest());
    }
}

/// Keep the top `percentile` percent of features by score.
public class SelectPercentile extends BaseTransformer {
    public let scores_: list;
    public let support_: list;

    fn new(score_func: string = "f_classif", percentile: float = 50.0) {
        self._init_tr("SelectPercentile");
        self._params = map("score_func", score_func, "percentile", percentile);
        self.scores_ = list();
        self.support_ = list();
    }

    public fn fit(self, X, y = null) {
        core.note_feature_names(self, X);
        let Xa = core.check_X("SelectPercentile.fit", X);
        let d = Xa.shape[1];
        let scores = apply_scorer(self._params["score_func"], Xa, y);
        let order = u.argsort_floats(scores, true);
        let k = int(float(d) * float(self._params["percentile"]) / 100.0 + 0.5);
        if k < 1 {
            k = 1;
        }
        if k > d {
            k = d;
        }
        let ints = list();
        let i = 0;
        while i < k {
            ints.push(order[i]);
            i += 1;
        }
        ints = u.sort_floats(ints);
        let sup = list();
        i = 0;
        while i < len(ints) {
            sup.push(int(ints[i]));
            i += 1;
        }
        self.scores_ = scores;
        self.support_ = sup;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("SelectPercentile.transform", X);
        core.check_n_features("SelectPercentile.transform", self, Xa);
        return u.take_cols(Xa, self.support_);
    }

    public fn clone(self) {
        return self._inherit_params(new SelectPercentile());
    }
}

/// Keep the features an estimator considers important.
public class SelectFromModel extends BaseTransformer {
    public let importances_: list;
    public let support_: list;
    public let threshold_: float;
    public let estimator_: any;

    fn new(estimator, threshold = null) {
        self._init_tr("SelectFromModel");
        self._params = map("estimator", estimator, "threshold", threshold);
        self.importances_ = list();
        self.support_ = list();
        self.threshold_ = 0.0;
        self.estimator_ = null;
    }

    public fn fit(self, X, y = null) {
        core.note_feature_names(self, X);
        let Xa = core.check_X("SelectFromModel.fit", X);
        let d = Xa.shape[1];
        let est = self._params["estimator"].clone();
        if y == null {
            est.fit(Xa);
        } else {
            est.fit(Xa, y);
        }
        let imp = estimator_importance(est, d);
        let thr = self._params["threshold"];
        let limit = 0.0;
        if thr == null {
            let mean = 0.0;
            let i = 0;
            while i < len(imp) {
                mean += imp[i];
                i += 1;
            }
            limit = mean / float(d);
        } else {
            limit = float(thr);
        }
        let sup = list();
        let i2 = 0;
        while i2 < d {
            if imp[i2] > limit {
                sup.push(i2);
            }
            i2 += 1;
        }
        if len(sup) == 0 {
            // never return an empty design matrix: keep the strongest feature
            let best = 0;
            let bv = -1.0e18;
            i2 = 0;
            while i2 < d {
                if imp[i2] > bv {
                    bv = imp[i2];
                    best = i2;
                }
                i2 += 1;
            }
            sup.push(best);
        }
        self.importances_ = imp;
        self.support_ = sup;
        self.threshold_ = limit;
        self.estimator_ = est;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("SelectFromModel.transform", X);
        core.check_n_features("SelectFromModel.transform", self, Xa);
        return u.take_cols(Xa, self.support_);
    }

    public fn clone(self) {
        return self._inherit_params(new SelectFromModel(null, null));
    }
}

/// Recursive feature elimination.
public class RFE extends BaseTransformer {
    public let support_: list;
    public let ranking_: list;
    public let estimator_: any;
    public let n_features_: int;

    fn new(estimator, n_features_to_select = null, step: int = 1) {
        self._init_tr("RFE");
        self._params = map(
            "estimator", estimator,
            "n_features_to_select", n_features_to_select,
            "step", step
        );
        self.support_ = list();
        self.ranking_ = list();
        self.estimator_ = null;
        self.n_features_ = 0;
    }

    public fn fit(self, X, y = null) {
        core.note_feature_names(self, X);
        let Xa = core.check_X("RFE.fit", X);
        let d = Xa.shape[1];
        let target = self._params["n_features_to_select"];
        let want = d;
        if target != null {
            want = int(target);
            if want < 1 {
                want = 1;
            }
        } else {
            want = d / 2;
            if want < 1 {
                want = 1;
            }
        }
        let step = int(self._params["step"]);
        if step < 1 {
            step = 1;
        }
        let active = list();
        let i = 0;
        while i < d {
            active.push(i);
            i += 1;
        }
        let rank = list();
        i = 0;
        while i < d {
            rank.push(1);
            i += 1;
        }
        let level = 2;
        let est = null;
        while len(active) > want {
            est = self._params["estimator"].clone();
            let Xs = u.take_cols(Xa, active);
            if y == null {
                est.fit(Xs);
            } else {
                est.fit(Xs, y);
            }
            let imp = estimator_importance(est, len(active));
            let order = u.argsort_floats(imp, false);   // ascending importance
            let remove = step;
            if len(active) - remove < want {
                remove = len(active) - want;
            }
            let drop = list();
            let q = 0;
            while q < remove {
                drop.push(active[order[q]]);
                rank[active[order[q]]] = level;
                q += 1;
            }
            let next = list();
            i = 0;
            while i < len(active) {
                let keep = true;
                let t = 0;
                while t < len(drop) {
                    if active[i] == drop[t] {
                        keep = false;
                    }
                    t += 1;
                }
                if keep {
                    next.push(active[i]);
                }
                i += 1;
            }
            active = next;
            level += 1;
        }
        // final fit on the surviving features
        est = self._params["estimator"].clone();
        if y == null {
            est.fit(u.take_cols(Xa, active));
        } else {
            est.fit(u.take_cols(Xa, active), y);
        }
        self.support_ = active;
        self.ranking_ = rank;
        self.estimator_ = est;
        self.n_features_ = len(active);
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("RFE.transform", X);
        core.check_n_features("RFE.transform", self, Xa);
        return u.take_cols(Xa, self.support_);
    }

    public fn clone(self) {
        return self._inherit_params(new RFE(null, null, 1));
    }
}

/// RFE with the number of features chosen by cross-validation.
public class RFECV extends BaseTransformer {
    public let support_: list;
    public let ranking_: list;
    public let estimator_: any;
    public let n_features_: int;
    public let cv_scores_: list;
    public let grid_sizes_: list;

    fn new(estimator, min_features: int = 1, step: int = 1, cv: int = 5,
           scoring = null) {
        self._init_tr("RFECV");
        self._params = map(
            "estimator", estimator,
            "min_features", min_features,
            "step", step,
            "cv", cv,
            "scoring", scoring
        );
        self.support_ = list();
        self.ranking_ = list();
        self.estimator_ = null;
        self.n_features_ = 0;
        self.cv_scores_ = list();
        self.grid_sizes_ = list();
    }

    public fn fit(self, X, y = null) {
        core.note_feature_names(self, X);
        let Xa = core.check_X("RFECV.fit", X);
        let d = Xa.shape[1];
        let step = int(self._params["step"]);
        if step < 1 {
            step = 1;
        }
        let minf = int(self._params["min_features"]);
        if minf < 1 {
            minf = 1;
        }
        // walk the elimination path once, scoring each size
        let active = list();
        let i = 0;
        while i < d {
            active.push(i);
            i += 1;
        }
        let sizes = list();
        let scores = list();
        let paths = list();
        let rank = list();
        i = 0;
        while i < d {
            rank.push(1);
            i += 1;
        }
        let level = 2;
        while true {
            let est = self._params["estimator"].clone();
            if y == null {
                est.fit(u.take_cols(Xa, active));
            } else {
                est.fit(u.take_cols(Xa, active), y);
            }
            if y != null {
                let sc = ms.cross_val_score(est, u.take_cols(Xa, active), y,
                                            self._params["cv"], self._params["scoring"], null);
                sizes.push(len(active));
                scores.push(ms.mean_of(sc));
                paths.push(ms_list_slice(active, len(active)));
            }
            if len(active) <= minf {
                break;
            }
            let imp = estimator_importance(est, len(active));
            let order = u.argsort_floats(imp, false);
            let remove = step;
            if len(active) - remove < minf {
                remove = len(active) - minf;
            }
            let drop = list();
            let q = 0;
            while q < remove {
                drop.push(active[order[q]]);
                rank[active[order[q]]] = level;
                q += 1;
            }
            let next = list();
            i = 0;
            while i < len(active) {
                let keep = true;
                let t = 0;
                while t < len(drop) {
                    if active[i] == drop[t] {
                        keep = false;
                    }
                    t += 1;
                }
                if keep {
                    next.push(active[i]);
                }
                i += 1;
            }
            active = next;
            level += 1;
        }
        // choose the best size
        let best = 0;
        let bv = -1.0e18;
        i = 0;
        while i < len(scores) {
            if scores[i] > bv {
                bv = scores[i];
                best = i;
            }
            i += 1;
        }
        let chosen = paths[best];
        // rebuild the ranking relative to the chosen subset
        let newrank = list();
        i = 0;
        while i < d {
            newrank.push(0);
            i += 1;
        }
        i = 0;
        while i < len(chosen) {
            newrank[chosen[i]] = 1;
            i += 1;
        }
        let _r = 2;
        let remaining = list();
        i = 0;
        while i < d {
            let is_in = false;
            let q = 0;
            while q < len(chosen) {
                if chosen[q] == i {
                    is_in = true;
                }
                q += 1;
            }
            if not is_in {
                remaining.push(i);
            }
            i += 1;
        }
        let est2 = self._params["estimator"].clone();
        if y == null {
            est2.fit(u.take_cols(Xa, chosen));
        } else {
            est2.fit(u.take_cols(Xa, chosen), y);
        }
        // features dropped earlier rank worse
        i = 0;
        while i < len(remaining) {
            newrank[remaining[i]] = rank[remaining[i]] + 1;
            i += 1;
        }
        self.support_ = chosen;
        self.ranking_ = newrank;
        self.estimator_ = est2;
        self.n_features_ = len(chosen);
        self.cv_scores_ = scores;
        self.grid_sizes_ = sizes;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("RFECV.transform", X);
        core.check_n_features("RFECV.transform", self, Xa);
        return u.take_cols(Xa, self.support_);
    }

    public fn clone(self) {
        return self._inherit_params(new RFECV(null, 1, 1, 5, null));
    }
}

/// Greedy forward or backward feature selection scored by cross-validation.
public class SequentialFeatureSelector extends BaseTransformer {
    public let support_: list;
    public let history_: list;
    public let best_score_: float;

    fn new(estimator, n_features: int = 3, direction: string = "forward",
           cv: int = 3, scoring = null) {
        self._init_tr("SequentialFeatureSelector");
        self._params = map(
            "estimator", estimator,
            "n_features", n_features,
            "direction", direction,
            "cv", cv,
            "scoring", scoring
        );
        self.support_ = list();
        self.history_ = list();
        self.best_score_ = -1.0e18;
    }

    public fn fit(self, X, y = null) {
        core.note_feature_names(self, X);
        let Xa = core.check_X("SequentialFeatureSelector.fit", X);
        if y == null {
            throw "SequentialFeatureSelector: requires y for cross-validated scoring";
        }
        let d = Xa.shape[1];
        let want = int(self._params["n_features"]);
        if want < 1 {
            want = 1;
        }
        if want > d {
            want = d;
        }
        let forward = self._params["direction"] == "forward";
        let active = list();
        let i = 0;
        if forward {
            while i < d {
                active.push(i);
                i += 1;
            }
            active = list();
            while len(active) < want {
                let best_c = -1;
                let best_s = -1.0e18;
                let c = 0;
                while c < d {
                    let already = false;
                    let q = 0;
                    while q < len(active) {
                        if active[q] == c {
                            already = true;
                        }
                        q += 1;
                    }
                    if not already {
                        let trial = ms_list_slice(active, len(active));
                        trial.push(c);
                        let s = self.score_subset(Xa, y, trial);
                        if s > best_s {
                            best_s = s;
                            best_c = c;
                        }
                    }
                    c += 1;
                }
                if best_c < 0 {
                    break;
                }
                active.push(best_c);
                self.history_.push(map("step", len(active), "feature", best_c, "score", best_s));
                self.best_score_ = best_s;
            }
        } else {
            while i < d {
                active.push(i);
                i += 1;
            }
            while len(active) > want {
                let best_c = -1;
                let best_s = -1.0e18;
                let q = 0;
                while q < len(active) {
                    let trial = list();
                    let t = 0;
                    while t < len(active) {
                        if t != q {
                            trial.push(active[t]);
                        }
                        t += 1;
                    }
                    let s = self.score_subset(Xa, y, trial);
                    if s > best_s {
                        best_s = s;
                        best_c = active[q];
                    }
                    q += 1;
                }
                if best_c < 0 {
                    break;
                }
                let next = list();
                let t2 = 0;
                while t2 < len(active) {
                    if active[t2] != best_c {
                        next.push(active[t2]);
                    }
                    t2 += 1;
                }
                active = next;
                self.history_.push(map("step", len(active), "removed", best_c, "score", best_s));
                self.best_score_ = best_s;
            }
        }
        self.support_ = u.sort_floats(active);
        let ints = list();
        i = 0;
        while i < len(self.support_) {
            ints.push(int(self.support_[i]));
            i += 1;
        }
        self.support_ = ints;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    /// Cross-validated score of one candidate feature subset.
    public fn score_subset(self, Xa, y, cols: list) -> float {
        if len(cols) == 0 {
            return -1.0e18;
        }
        let est = self._params["estimator"].clone();
        let sc = ms.cross_val_score(est, u.take_cols(Xa, cols), y,
                                    self._params["cv"], self._params["scoring"], null);
        return ms.mean_of(sc);
    }

    public fn transform(self, X) {
        let Xa = core.check_X("SequentialFeatureSelector.transform", X);
        core.check_n_features("SequentialFeatureSelector.transform", self, Xa);
        return u.take_cols(Xa, self.support_);
    }

    public fn clone(self) {
        return self._inherit_params(new SequentialFeatureSelector(null, 3, "forward", 3, null));
    }
}

// ---------------------------------------------------------------------------
// 5. importance
// ---------------------------------------------------------------------------

/// Permutation importance: the drop in score when one feature is shuffled.
///
/// Returns `map("importances", list, "mean", list, "std", list)` where the lists
/// are per-feature statistics over `n_repeats` shuffles.
public fn permutation_importance(est, X, y, scoring = null, n_repeats: int = 5,
                                 random_state = null) -> map {
    let Xa = core.check_X("permutation_importance", X);
    let d = Xa.shape[1];
    let sc = scoring;
    if sc == null {
        sc = ms.default_scoring(est, y);
    }
    let base = ms.score_estimator(est, Xa, y, sc);
    let rng = u.random_state(random_state);
    let means = list();
    let stds = list();
    let all = list();
    let j = 0;
    while j < d {
        let drops = list();
        let r = 0;
        while r < n_repeats {
            let perm = rng.permutation(Xa.shape[0]);
            let Xp = u.clone_array(Xa);
            let i = 0;
            while i < Xa.shape[0] {
                Xp.data[i * d + j] = Xa.data[perm[i] * d + j];
                i += 1;
            }
            let s = ms.score_estimator(est, Xp, y, sc);
            drops.push(base - s);
            r += 1;
        }
        means.push(ms.mean_of(drops));
        stds.push(ms.std_of(drops));
        all.push(drops);
        j += 1;
    }
    return map(
        "importances", all,
        "mean", means,
        "std", stds,
        "baseline", base
    );
}

/// Ranked feature importances of a fitted estimator.
///
/// Returns a list of `map("feature", index, "importance", value)` sorted from
/// most to least important.
public fn FeatureImportance(est, d = null) -> list {
    let dim = d;
    if dim == null {
        dim = est.n_features_in_;
    }
    let imp = estimator_importance(est, dim);
    let order = u.argsort_floats(imp, true);
    let out = list();
    let i = 0;
    while i < len(order) {
        out.push(map("feature", order[i], "importance", imp[order[i]]));
        i += 1;
    }
    return out;
}
