// ensemble.mt — ensemble learning: bagging, voting, stacking, blending and
// random subspace, plus the forest / boosting families.
//
// The five "tree ensemble" families (RandomForest, ExtraTrees, AdaBoost,
// GradientBoosting, HistGradientBoosting) are implemented in `regression.mt`
// and `classification.mt` next to the trees they are built from, and are
// re-exported by `ml` — they are not duplicated here. This module adds the
// generic combiners, which work with *any* estimator that follows the
// `ml` estimator protocol (fit / predict / predict_proba / clone).
//
// Combiners
//   BaggingClassifier / BaggingRegressor
//   VotingClassifier / VotingRegressor
//   StackingClassifier / StackingRegressor
//   BlendingClassifier / BlendingRegressor
//   RandomSubspaceClassifier / RandomSubspaceRegressor

import { NDArray } from "landlord/core";
import "utils" as u;
import "core" as core;
import { BaseClassifier, BaseRegressor } from "core";
import "regression" as reg;
import { DecisionTreeRegressor } from "regression";
import "classification" as clf;
import { DecisionTreeClassifier } from "classification";

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------

/// Default base learner for classification ensembles (a shallow-ish tree).
public fn default_classifier() {
    return DecisionTreeClassifier(12, 2, 1, "sqrt", "gini", "best", null, null);
}

/// Default base learner for regression ensembles.
public fn default_regressor() {
    return DecisionTreeRegressor(12, 2, 1, "sqrt", "squared_error", "best", null);
}

/// Fresh, unfitted copy of an estimator prototype.
public fn fresh(est) {
    if est == null {
        throw "ensemble: base estimator is null";
    }
    return est.clone();
}

/// Column indices for a feature subset of size `k` drawn from `d`.
public fn feature_subset(d: int, k: int, rng) -> list {
    if k >= d {
        let all = list();
        let i = 0;
        while i < d {
            all.push(i);
            i += 1;
        }
        return all;
    }
    return rng.sample_indices(d, k);
}

/// Resolve `max_features` (float fraction, int count, or null) to a count.
public fn resolve_count(spec, d: int) -> int {
    if spec == null {
        return d;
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
            let k = int(ln(float(d)) / ln(2.0));
            if k < 1 {
                k = 1;
            }
            return k;
        }
        return d;
    }
    let f = float(spec);
    if f <= 1.0 {
        let k = int(f * float(d) + 0.5);
        if k < 1 {
            k = 1;
        }
        return k;
    }
    let kk = int(f);
    if kk > d {
        kk = d;
    }
    return kk;
}

/// Resolve `max_samples` to a count for `n` rows.
public fn resolve_samples(spec, n: int) -> int {
    if spec == null {
        return n;
    }
    let f = float(spec);
    let k = 0;
    if f <= 1.0 {
        k = int(f * float(n) + 0.5);
    } else {
        k = int(f);
    }
    if k < 1 {
        k = 1;
    }
    if k > n {
        k = n;
    }
    return k;
}

/// Probability matrix of `est` re-indexed onto the global class list.
///
/// Estimators fitted on bootstrap samples may have seen only a subset of the
/// classes, so their `predict_proba` columns must be scattered into the global
/// column order before they can be averaged.
public fn aligned_proba(est, X, classes: list) {
    let k = len(classes);
    let n = X.shape[0];
    let idx = u.build_class_index(classes);
    let ec = est.classes_;
    let src_of = list();
    let i = 0;
    while i < k {
        src_of.push(-1);
        i += 1;
    }
    let j = 0;
    while j < len(ec) {
        let key = string(ec[j]);
        if idx.has(key) {
            src_of[idx[key]] = j;
        }
        j += 1;
    }
    let P = est.predict_proba(X);
    let m = P.shape[1];
    let out = list();
    let r = 0;
    while r < n {
        let c = 0;
        while c < k {
            let src = src_of[c];
            if src >= 0 and src < m {
                out.push(P.data[r * m + src]);
            } else {
                out.push(0.0);
            }
            c += 1;
        }
        r += 1;
    }
    return new NDArray(list(n, k), out, "float");
}

/// Argmax of a probability matrix, expressed as a class label.
public fn proba_labels(P, classes: list) {
    let n = P.shape[0];
    let k = P.shape[1];
    let out = list();
    let i = 0;
    while i < n {
        let best = 0;
        let bv = P.data[i * k];
        let c = 1;
        while c < k {
            if P.data[i * k + c] > bv {
                bv = P.data[i * k + c];
                best = c;
            }
            c += 1;
        }
        out.push(classes[best]);
        i += 1;
    }
    return u.from_list(out);
}

/// Validate an estimator list of `[name, prototype]` pairs.
public fn check_estimator_list(estimators: list) {
    if len(estimators) == 0 {
        throw "ensemble: `estimators` must contain at least one [name, estimator] pair";
    }
    let seen = map();
    let i = 0;
    while i < len(estimators) {
        let pair = estimators[i];
        if type_of(pair) != "list" or len(pair) != 2 {
            throw "ensemble: each estimator must be given as [name, estimator]";
        }
        let key = string(pair[0]);
        if seen.has(key) {
            throw "ensemble: duplicate estimator name '" + key + "'";
        }
        seen[key] = true;
        if pair[1] == null {
            throw "ensemble: estimator '" + key + "' is null";
        }
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// BaggingClassifier
// ---------------------------------------------------------------------------

/// Bootstrap aggregation over arbitrary classifiers.
public class BaggingClassifier extends BaseClassifier {
    /// Fitted base learners.
    public let estimators_: list;
    /// Names, parallel to `estimators_`.
    public let estimator_names_: list;
    /// Feature indices used by each learner (null entry = all features).
    public let estimators_features_: list;

    fn new(base = null, n_estimators: int = 10, max_samples = 1.0,
           max_features = 1.0, bootstrap: bool = true,
           bootstrap_features: bool = false, random_state = null, warm_start: bool = false) {
        self._init_clf("BaggingClassifier");
        self._params = map(
            "base_estimator", base,
            "n_estimators", n_estimators,
            "max_samples", max_samples,
            "max_features", max_features,
            "bootstrap", bootstrap,
            "bootstrap_features", bootstrap_features,
            "random_state", random_state,
            "warm_start", warm_start
        );
        self.estimators_ = list();
        self.estimator_names_ = list();
        self.estimators_features_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("BaggingClassifier.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        self._set_classes(ya);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let warm = core.should_warm_start(self, d);
        let start = 0;
        if warm {
            start = len(self.estimators_);
        }
        let base = self._params["base_estimator"];
        if base == null {
            base = default_classifier();
        }
        let m = int(self._params["n_estimators"]);
        if m < 1 {
            throw "BaggingClassifier: n_estimators must be >= 1";
        }
        let rng = u.random_state(core.warm_seed(self._params["random_state"], start));
        let n_sub = resolve_samples(self._params["max_samples"], n);
        let d_sub = resolve_count(self._params["max_features"], d);
        let use_boot = self._params["bootstrap"];
        let boot_feat = self._params["bootstrap_features"];
        let fits = list();
        let names = list();
        let feats = list();
        if warm {
            fits = self.estimators_;
            names = self.estimator_names_;
            feats = self.estimators_features_;
        }
        let i = start;
        while i < m {
            let rows = list();
            if use_boot {
                rows = rng.choice_indices(n, n_sub, true);
            } else {
                rows = rng.sample_indices(n, n_sub);
            }
            let cols = null;
            if d_sub < d {
                if boot_feat {
                    cols = rng.choice_indices(d, d_sub, true);
                } else {
                    cols = rng.sample_indices(d, d_sub);
                }
            }
            let Xs = u.take_rows(Xa, rows);
            if cols != null {
                Xs = u.take_cols(Xs, cols);
            }
            let ys = list();
            let r = 0;
            while r < len(rows) {
                ys.push(ya.data[rows[r]]);
                r += 1;
            }
            let est = fresh(base);
            est.fit(Xs, u.from_list(ys));
            fits.push(est);
            names.push("bag" + string(i));
            feats.push(cols);
            i += 1;
        }
        self.estimators_ = fits;
        self.estimator_names_ = names;
        self.estimators_features_ = feats;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict_proba(self, X) {
        let Xa = core.check_X("BaggingClassifier.predict_proba", X);
        core.check_n_features("BaggingClassifier.predict_proba", self, Xa);
        let k = self.n_classes_;
        let n = Xa.shape[0];
        let total = list();
        let i = 0;
        while i < n * k {
            total.push(0.0);
            i += 1;
        }
        let e = 0;
        while e < len(self.estimators_) {
            let cols = self.estimators_features_[e];
            let Xs = Xa;
            if cols != null {
                Xs = u.take_cols(Xa, cols);
            }
            let P = aligned_proba(self.estimators_[e], Xs, self.classes_);
            i = 0;
            while i < n * k {
                total[i] = total[i] + P.data[i];
                i += 1;
            }
            e += 1;
        }
        let denom = float(len(self.estimators_));
        i = 0;
        while i < n * k {
            total[i] = total[i] / denom;
            i += 1;
        }
        return new NDArray(list(n, k), total, "float");
    }

    public fn predict(self, X) {
        return proba_labels(self.predict_proba(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new BaggingClassifier());
    }
}

// ---------------------------------------------------------------------------
// BaggingRegressor
// ---------------------------------------------------------------------------

/// Bootstrap aggregation over arbitrary regressors.
public class BaggingRegressor extends BaseRegressor {
    public let estimators_: list;
    public let estimator_names_: list;
    public let estimators_features_: list;

    fn new(base = null, n_estimators: int = 10, max_samples = 1.0,
           max_features = 1.0, bootstrap: bool = true,
           bootstrap_features: bool = false, random_state = null, warm_start: bool = false) {
        self._init_reg("BaggingRegressor");
        self._params = map(
            "base_estimator", base,
            "n_estimators", n_estimators,
            "max_samples", max_samples,
            "max_features", max_features,
            "bootstrap", bootstrap,
            "bootstrap_features", bootstrap_features,
            "random_state", random_state,
            "warm_start", warm_start
        );
        self.estimators_ = list();
        self.estimator_names_ = list();
        self.estimators_features_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("BaggingRegressor.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let warm = core.should_warm_start(self, d);
        let start = 0;
        if warm {
            start = len(self.estimators_);
        }
        let base = self._params["base_estimator"];
        if base == null {
            base = default_regressor();
        }
        let m = int(self._params["n_estimators"]);
        if m < 1 {
            throw "BaggingRegressor: n_estimators must be >= 1";
        }
        let rng = u.random_state(core.warm_seed(self._params["random_state"], start));
        let n_sub = resolve_samples(self._params["max_samples"], n);
        let d_sub = resolve_count(self._params["max_features"], d);
        let use_boot = self._params["bootstrap"];
        let boot_feat = self._params["bootstrap_features"];
        let fits = list();
        let names = list();
        let feats = list();
        if warm {
            fits = self.estimators_;
            names = self.estimator_names_;
            feats = self.estimators_features_;
        }
        let i = start;
        while i < m {
            let rows = list();
            if use_boot {
                rows = rng.choice_indices(n, n_sub, true);
            } else {
                rows = rng.sample_indices(n, n_sub);
            }
            let cols = null;
            if d_sub < d {
                if boot_feat {
                    cols = rng.choice_indices(d, d_sub, true);
                } else {
                    cols = rng.sample_indices(d, d_sub);
                }
            }
            let Xs = u.take_rows(Xa, rows);
            if cols != null {
                Xs = u.take_cols(Xs, cols);
            }
            let ys = list();
            let r = 0;
            while r < len(rows) {
                ys.push(ya.data[rows[r]]);
                r += 1;
            }
            let est = fresh(base);
            est.fit(Xs, u.from_list(ys));
            fits.push(est);
            names.push("bag" + string(i));
            feats.push(cols);
            i += 1;
        }
        self.estimators_ = fits;
        self.estimator_names_ = names;
        self.estimators_features_ = feats;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("BaggingRegressor.predict", X);
        core.check_n_features("BaggingRegressor.predict", self, Xa);
        let n = Xa.shape[0];
        let total = list();
        let i = 0;
        while i < n {
            total.push(0.0);
            i += 1;
        }
        let e = 0;
        while e < len(self.estimators_) {
            let cols = self.estimators_features_[e];
            let Xs = Xa;
            if cols != null {
                Xs = u.take_cols(Xa, cols);
            }
            let p = self.estimators_[e].predict(Xs);
            i = 0;
            while i < n {
                total[i] = total[i] + p.data[i];
                i += 1;
            }
            e += 1;
        }
        let denom = float(len(self.estimators_));
        i = 0;
        while i < n {
            total[i] = total[i] / denom;
            i += 1;
        }
        return u.from_list(total);
    }

    public fn clone(self) {
        return self._inherit_params(new BaggingRegressor());
    }
}

// ---------------------------------------------------------------------------
// VotingClassifier
// ---------------------------------------------------------------------------

/// Hard or soft voting over a fixed set of classifiers.
public class VotingClassifier extends BaseClassifier {
    public let estimators_: list;
    public let estimator_names_: list;

    fn new(estimators: list = list(), voting: string = "hard", weights = null) {
        self._init_clf("VotingClassifier");
        self._params = map("estimators", estimators, "voting", voting, "weights", weights);
        self.estimators_ = list();
        self.estimator_names_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        check_estimator_list(self._params["estimators"]);
        let d0 = core.check_Xy("VotingClassifier.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        self._set_classes(ya);
        let voting = self._params["voting"];
        if voting != "hard" and voting != "soft" {
            throw "VotingClassifier: voting must be 'hard' or 'soft'";
        }
        let fits = list();
        let names = list();
        let i = 0;
        while i < len(self._params["estimators"]) {
            let pair = self._params["estimators"][i];
            let est = fresh(pair[1]);
            est.fit(Xa, ya, sample_weight);
            fits.push(est);
            names.push(pair[0]);
            i += 1;
        }
        self.estimators_ = fits;
        self.estimator_names_ = names;
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    /// Per-estimator weights, normalised to sum to one.
    public fn normalized_weights(self) -> list {
        let m = len(self.estimators_);
        let w = self._params["weights"];
        let out = list();
        let i = 0;
        if w == null {
            while i < m {
                out.push(1.0 / float(m));
                i += 1;
            }
            return out;
        }
        if len(w) != m {
            throw "VotingClassifier: len(weights) must equal len(estimators)";
        }
        let total = 0.0;
        i = 0;
        while i < m {
            total += float(w[i]);
            i += 1;
        }
        if total <= 0.0 {
            throw "VotingClassifier: weights must sum to a positive value";
        }
        i = 0;
        while i < m {
            out.push(float(w[i]) / total);
            i += 1;
        }
        return out;
    }

    public fn predict_proba(self, X) {
        let Xa = core.check_X("VotingClassifier.predict_proba", X);
        core.check_n_features("VotingClassifier.predict_proba", self, Xa);
        let n = Xa.shape[0];
        let k = self.n_classes_;
        let w = self.normalized_weights();
        let acc = list();
        let i = 0;
        while i < n * k {
            acc.push(0.0);
            i += 1;
        }
        let voting = self._params["voting"];
        let e = 0;
        while e < len(self.estimators_) {
            let est = self.estimators_[e];
            let we = w[e];
            if voting == "soft" {
                let P = aligned_proba(est, Xa, self.classes_);
                i = 0;
                while i < n * k {
                    acc[i] = acc[i] + we * P.data[i];
                    i += 1;
                }
            } else {
                // hard voting expressed as a one-hot average
                let lab = est.predict(Xa);
                let idx = u.build_class_index(self.classes_);
                let r = 0;
                while r < n {
                    let c = u.class_index_of(idx, lab.data[r]);
                    acc[r * k + c] = acc[r * k + c] + we;
                    r += 1;
                }
            }
            e += 1;
        }
        return new NDArray(list(n, k), acc, "float");
    }

    public fn predict(self, X) {
        return proba_labels(self.predict_proba(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new VotingClassifier());
    }
}

// ---------------------------------------------------------------------------
// VotingRegressor
// ---------------------------------------------------------------------------

/// Weighted average of several regressors.
public class VotingRegressor extends BaseRegressor {
    public let estimators_: list;
    public let estimator_names_: list;

    fn new(estimators: list = list(), weights = null) {
        self._init_reg("VotingRegressor");
        self._params = map("estimators", estimators, "weights", weights);
        self.estimators_ = list();
        self.estimator_names_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        check_estimator_list(self._params["estimators"]);
        let d0 = core.check_Xy("VotingRegressor.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let fits = list();
        let names = list();
        let i = 0;
        while i < len(self._params["estimators"]) {
            let pair = self._params["estimators"][i];
            let est = fresh(pair[1]);
            est.fit(Xa, ya, sample_weight);
            fits.push(est);
            names.push(pair[0]);
            i += 1;
        }
        self.estimators_ = fits;
        self.estimator_names_ = names;
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn normalized_weights(self) -> list {
        let m = len(self.estimators_);
        let w = self._params["weights"];
        let out = list();
        let i = 0;
        if w == null {
            while i < m {
                out.push(1.0 / float(m));
                i += 1;
            }
            return out;
        }
        if len(w) != m {
            throw "VotingRegressor: len(weights) must equal len(estimators)";
        }
        let total = 0.0;
        i = 0;
        while i < m {
            total += float(w[i]);
            i += 1;
        }
        if total <= 0.0 {
            throw "VotingRegressor: weights must sum to a positive value";
        }
        i = 0;
        while i < m {
            out.push(float(w[i]) / total);
            i += 1;
        }
        return out;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("VotingRegressor.predict", X);
        core.check_n_features("VotingRegressor.predict", self, Xa);
        let n = Xa.shape[0];
        let w = self.normalized_weights();
        let acc = list();
        let i = 0;
        while i < n {
            acc.push(0.0);
            i += 1;
        }
        let e = 0;
        while e < len(self.estimators_) {
            let p = self.estimators_[e].predict(Xa);
            i = 0;
            while i < n {
                acc[i] = acc[i] + w[e] * p.data[i];
                i += 1;
            }
            e += 1;
        }
        return u.from_list(acc);
    }

    public fn clone(self) {
        return self._inherit_params(new VotingRegressor());
    }
}

// ---------------------------------------------------------------------------
// StackingClassifier
// ---------------------------------------------------------------------------

/// Out-of-fold stacking with an arbitrary meta learner.
///
/// The base learners are trained on K folds; their out-of-fold probabilities
/// become the meta features, and a fresh copy of every base learner is then
/// refitted on the full training set for prediction time.
public class StackingClassifier extends BaseClassifier {
    public let estimators_: list;
    public let estimator_names_: list;
    public let final_estimator_: any;
    public let stack_features_: NDArray;

    fn new(estimators: list = list(), final_estimator = null, cv: int = 3,
           passthrough: bool = false, random_state = null) {
        self._init_clf("StackingClassifier");
        self._params = map(
            "estimators", estimators,
            "final_estimator", final_estimator,
            "cv", cv,
            "passthrough", passthrough,
            "random_state", random_state
        );
        self.estimators_ = list();
        self.estimator_names_ = list();
        self.final_estimator_ = null;
        self.stack_features_ = null;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        check_estimator_list(self._params["estimators"]);
        let d0 = core.check_Xy("StackingClassifier.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        self._set_classes(ya);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_classes_;
        let m = len(self._params["estimators"]);
        let folds = int(self._params["cv"]);
        if folds < 2 {
            folds = 2;
        }
        let rng = u.random_state(self._params["random_state"]);
        let parts = u.stratified_kfold_indices(list_of_labels(ya), folds, true, rng);
        let passthrough = self._params["passthrough"];
        let n_meta = m * k;
        if passthrough {
            n_meta = n_meta + d;
        }
        let meta = list();
        let i = 0;
        while i < n * n_meta {
            meta.push(0.0);
            i += 1;
        }
        let e = 0;
        while e < m {
            let proto = self._params["estimators"][e][1];
            let f = 0;
            while f < folds {
                let test_idx = parts[f];
                let train_idx = list();
                let g = 0;
                while g < folds {
                    if g != f {
                        let q = 0;
                        while q < len(parts[g]) {
                            train_idx.push(parts[g][q]);
                            q += 1;
                        }
                    }
                    g += 1;
                }
                if len(test_idx) == 0 or len(train_idx) == 0 {
                    f += 1;
                    continue;
                }
                let Xtr = u.take_rows(Xa, train_idx);
                let ytr = labels_at(ya, train_idx);
                let Xte = u.take_rows(Xa, test_idx);
                let est = fresh(proto);
                est.fit(Xtr, ytr);
                let P = aligned_proba(est, Xte, self.classes_);
                let t = 0;
                while t < len(test_idx) {
                    let r = test_idx[t];
                    let c = 0;
                    while c < k {
                        meta[r * n_meta + e * k + c] = P.data[t * k + c];
                        c += 1;
                    }
                    t += 1;
                }
                f += 1;
            }
            e += 1;
        }
        if passthrough {
            let i2 = 0;
            while i2 < n {
                let j = 0;
                while j < d {
                    meta[i2 * n_meta + m * k + j] = Xa.data[i2 * d + j];
                    j += 1;
                }
                i2 += 1;
            }
        }
        let M = new NDArray(list(n, n_meta), meta, "float");
        let final_est = self._params["final_estimator"];
        if final_est == null {
            final_est = clf.LogisticRegression(1.0, "l2", true, 500, 1.0e-6, null, "auto");
        }
        let fitted_final = fresh(final_est);
        fitted_final.fit(M, ya);
        // refit the base learners on the full training set
        let fits = list();
        let names = list();
        e = 0;
        while e < m {
            let proto2 = self._params["estimators"][e][1];
            let est2 = fresh(proto2);
            est2.fit(Xa, ya, sample_weight);
            fits.push(est2);
            names.push(self._params["estimators"][e][0]);
            e += 1;
        }
        self.estimators_ = fits;
        self.estimator_names_ = names;
        self.final_estimator_ = fitted_final;
        self.stack_features_ = M;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    /// Meta features for `X`, built from the refitted base learners.
    public fn transform(self, X) {
        let Xa = core.check_X("StackingClassifier.transform", X);
        core.check_n_features("StackingClassifier.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_classes_;
        let m = len(self.estimators_);
        let n_meta = self.stack_features_.shape[1];
        let out = list();
        let i = 0;
        while i < n * n_meta {
            out.push(0.0);
            i += 1;
        }
        let e = 0;
        while e < m {
            let P = aligned_proba(self.estimators_[e], Xa, self.classes_);
            let r = 0;
            while r < n {
                let c = 0;
                while c < k {
                    out[r * n_meta + e * k + c] = P.data[r * k + c];
                    c += 1;
                }
                r += 1;
            }
            e += 1;
        }
        if n_meta > m * k {
            let r2 = 0;
            while r2 < n {
                let j = 0;
                while j < d {
                    out[r2 * n_meta + m * k + j] = Xa.data[r2 * d + j];
                    j += 1;
                }
                r2 += 1;
            }
        }
        return new NDArray(list(n, n_meta), out, "float");
    }

    public fn predict_proba(self, X) {
        let M = self.transform(X);
        return self.final_estimator_.predict_proba(M);
    }

    public fn predict(self, X) {
        let M = self.transform(X);
        return self.final_estimator_.predict(M);
    }

    public fn clone(self) {
        return self._inherit_params(new StackingClassifier());
    }
}

// ---------------------------------------------------------------------------
// StackingRegressor
// ---------------------------------------------------------------------------

/// Out-of-fold stacking for regression.
public class StackingRegressor extends BaseRegressor {
    public let estimators_: list;
    public let estimator_names_: list;
    public let final_estimator_: any;
    public let stack_features_: NDArray;

    fn new(estimators: list = list(), final_estimator = null, cv: int = 3,
           passthrough: bool = false, random_state = null) {
        self._init_reg("StackingRegressor");
        self._params = map(
            "estimators", estimators,
            "final_estimator", final_estimator,
            "cv", cv,
            "passthrough", passthrough,
            "random_state", random_state
        );
        self.estimators_ = list();
        self.estimator_names_ = list();
        self.final_estimator_ = null;
        self.stack_features_ = null;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        check_estimator_list(self._params["estimators"]);
        let d0 = core.check_Xy("StackingRegressor.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let m = len(self._params["estimators"]);
        let folds = int(self._params["cv"]);
        if folds < 2 {
            folds = 2;
        }
        let rng = u.random_state(self._params["random_state"]);
        let parts = u.kfold_indices(n, folds, true, rng);
        let passthrough = self._params["passthrough"];
        let n_meta = m;
        if passthrough {
            n_meta = n_meta + d;
        }
        let meta = list();
        let i = 0;
        while i < n * n_meta {
            meta.push(0.0);
            i += 1;
        }
        let e = 0;
        while e < m {
            let proto = self._params["estimators"][e][1];
            let f = 0;
            while f < folds {
                let test_idx = parts[f];
                let train_idx = list();
                let g = 0;
                while g < folds {
                    if g != f {
                        let q = 0;
                        while q < len(parts[g]) {
                            train_idx.push(parts[g][q]);
                            q += 1;
                        }
                    }
                    g += 1;
                }
                if len(test_idx) > 0 and len(train_idx) > 0 {
                    let Xtr = u.take_rows(Xa, train_idx);
                    let ytr = labels_at(ya, train_idx);
                    let Xte = u.take_rows(Xa, test_idx);
                    let est = fresh(proto);
                    est.fit(Xtr, ytr);
                    let p = est.predict(Xte);
                    let t = 0;
                    while t < len(test_idx) {
                        meta[test_idx[t] * n_meta + e] = p.data[t];
                        t += 1;
                    }
                }
                f += 1;
            }
            e += 1;
        }
        if passthrough {
            let i2 = 0;
            while i2 < n {
                let j = 0;
                while j < d {
                    meta[i2 * n_meta + m + j] = Xa.data[i2 * d + j];
                    j += 1;
                }
                i2 += 1;
            }
        }
        let M = new NDArray(list(n, n_meta), meta, "float");
        let final_est = self._params["final_estimator"];
        if final_est == null {
            final_est = reg.LinearRegression(true);
        }
        let fitted_final = fresh(final_est);
        fitted_final.fit(M, ya);
        let fits = list();
        let names = list();
        e = 0;
        while e < m {
            let proto2 = self._params["estimators"][e][1];
            let est2 = fresh(proto2);
            est2.fit(Xa, ya, sample_weight);
            fits.push(est2);
            names.push(self._params["estimators"][e][0]);
            e += 1;
        }
        self.estimators_ = fits;
        self.estimator_names_ = names;
        self.final_estimator_ = fitted_final;
        self.stack_features_ = M;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("StackingRegressor.transform", X);
        core.check_n_features("StackingRegressor.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let m = len(self.estimators_);
        let n_meta = self.stack_features_.shape[1];
        let out = list();
        let i = 0;
        while i < n * n_meta {
            out.push(0.0);
            i += 1;
        }
        let e = 0;
        while e < m {
            let p = self.estimators_[e].predict(Xa);
            let r = 0;
            while r < n {
                out[r * n_meta + e] = p.data[r];
                r += 1;
            }
            e += 1;
        }
        if n_meta > m {
            let r2 = 0;
            while r2 < n {
                let j = 0;
                while j < d {
                    out[r2 * n_meta + m + j] = Xa.data[r2 * d + j];
                    j += 1;
                }
                r2 += 1;
            }
        }
        return new NDArray(list(n, n_meta), out, "float");
    }

    public fn predict(self, X) {
        return self.final_estimator_.predict(self.transform(X));
    }

    public fn clone(self) {
        return self._inherit_params(new StackingRegressor());
    }
}

// ---------------------------------------------------------------------------
// Blending
// ---------------------------------------------------------------------------

/// Hold-out blending: base learners see only `1 - holdout` of the data, and the
/// meta learner is trained on the held-out predictions.
public class BlendingClassifier extends BaseClassifier {
    public let estimators_: list;
    public let estimator_names_: list;
    public let final_estimator_: any;
    public let blend_features_: NDArray;

    fn new(estimators: list = list(), final_estimator = null,
           holdout: float = 0.3, random_state = null) {
        self._init_clf("BlendingClassifier");
        self._params = map(
            "estimators", estimators,
            "final_estimator", final_estimator,
            "holdout", holdout,
            "random_state", random_state
        );
        self.estimators_ = list();
        self.estimator_names_ = list();
        self.final_estimator_ = null;
        self.blend_features_ = null;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        check_estimator_list(self._params["estimators"]);
        let d0 = core.check_Xy("BlendingClassifier.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        self._set_classes(ya);
        let _n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_classes_;
        let m = len(self._params["estimators"]);
        let rng = u.random_state(self._params["random_state"]);
        let sp = u.stratified_split_indices(list_of_labels(ya), float(self._params["holdout"]), rng);
        let tr = sp["train"];
        let te = sp["test"];
        if len(tr) == 0 or len(te) == 0 {
            throw "BlendingClassifier: holdout split produced an empty side";
        }
        let Xtr = u.take_rows(Xa, tr);
        let ytr = labels_at(ya, tr);
        let Xte = u.take_rows(Xa, te);
        let yte = labels_at(ya, te);
        let fits = list();
        let names = list();
        let n_meta = m * k;
        let meta = list();
        let i = 0;
        while i < len(te) * n_meta {
            meta.push(0.0);
            i += 1;
        }
        let e = 0;
        while e < m {
            let proto = self._params["estimators"][e][1];
            let est = fresh(proto);
            est.fit(Xtr, ytr);
            let P = aligned_proba(est, Xte, self.classes_);
            let r = 0;
            while r < len(te) {
                let c = 0;
                while c < k {
                    meta[r * n_meta + e * k + c] = P.data[r * k + c];
                    c += 1;
                }
                r += 1;
            }
            fits.push(est);
            names.push(self._params["estimators"][e][0]);
            e += 1;
        }
        let M = new NDArray(list(len(te), n_meta), meta, "float");
        let final_est = self._params["final_estimator"];
        if final_est == null {
            final_est = clf.LogisticRegression(1.0, "l2", true, 500, 1.0e-6, null, "auto");
        }
        let fitted_final = fresh(final_est);
        fitted_final.fit(M, yte);
        self.estimators_ = fits;
        self.estimator_names_ = names;
        self.final_estimator_ = fitted_final;
        self.blend_features_ = M;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("BlendingClassifier.transform", X);
        core.check_n_features("BlendingClassifier.transform", self, Xa);
        let n = Xa.shape[0];
        let k = self.n_classes_;
        let m = len(self.estimators_);
        let n_meta = m * k;
        let out = list();
        let i = 0;
        while i < n * n_meta {
            out.push(0.0);
            i += 1;
        }
        let e = 0;
        while e < m {
            let P = aligned_proba(self.estimators_[e], Xa, self.classes_);
            let r = 0;
            while r < n {
                let c = 0;
                while c < k {
                    out[r * n_meta + e * k + c] = P.data[r * k + c];
                    c += 1;
                }
                r += 1;
            }
            e += 1;
        }
        return new NDArray(list(n, n_meta), out, "float");
    }

    public fn predict_proba(self, X) {
        return self.final_estimator_.predict_proba(self.transform(X));
    }

    public fn predict(self, X) {
        return self.final_estimator_.predict(self.transform(X));
    }

    public fn clone(self) {
        return self._inherit_params(new BlendingClassifier());
    }
}

/// Hold-out blending for regression.
public class BlendingRegressor extends BaseRegressor {
    public let estimators_: list;
    public let estimator_names_: list;
    public let final_estimator_: any;
    public let blend_features_: NDArray;

    fn new(estimators: list = list(), final_estimator = null,
           holdout: float = 0.3, random_state = null) {
        self._init_reg("BlendingRegressor");
        self._params = map(
            "estimators", estimators,
            "final_estimator", final_estimator,
            "holdout", holdout,
            "random_state", random_state
        );
        self.estimators_ = list();
        self.estimator_names_ = list();
        self.final_estimator_ = null;
        self.blend_features_ = null;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        check_estimator_list(self._params["estimators"]);
        let d0 = core.check_Xy("BlendingRegressor.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let m = len(self._params["estimators"]);
        let rng = u.random_state(self._params["random_state"]);
        let sp = u.split_indices(n, float(self._params["holdout"]), true, rng);
        let tr = sp["train"];
        let te = sp["test"];
        if len(tr) == 0 or len(te) == 0 {
            throw "BlendingRegressor: holdout split produced an empty side";
        }
        let Xtr = u.take_rows(Xa, tr);
        let ytr = labels_at(ya, tr);
        let Xte = u.take_rows(Xa, te);
        let yte = labels_at(ya, te);
        let fits = list();
        let names = list();
        let meta = list();
        let i = 0;
        while i < len(te) * m {
            meta.push(0.0);
            i += 1;
        }
        let e = 0;
        while e < m {
            let proto = self._params["estimators"][e][1];
            let est = fresh(proto);
            est.fit(Xtr, ytr);
            let p = est.predict(Xte);
            let r = 0;
            while r < len(te) {
                meta[r * m + e] = p.data[r];
                r += 1;
            }
            fits.push(est);
            names.push(self._params["estimators"][e][0]);
            e += 1;
        }
        let M = new NDArray(list(len(te), m), meta, "float");
        let final_est = self._params["final_estimator"];
        if final_est == null {
            final_est = reg.LinearRegression(true);
        }
        let fitted_final = fresh(final_est);
        fitted_final.fit(M, yte);
        self.estimators_ = fits;
        self.estimator_names_ = names;
        self.final_estimator_ = fitted_final;
        self.blend_features_ = M;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        let Xa = core.check_X("BlendingRegressor.transform", X);
        core.check_n_features("BlendingRegressor.transform", self, Xa);
        let n = Xa.shape[0];
        let m = len(self.estimators_);
        let out = list();
        let i = 0;
        while i < n * m {
            out.push(0.0);
            i += 1;
        }
        let e = 0;
        while e < m {
            let p = self.estimators_[e].predict(Xa);
            let r = 0;
            while r < n {
                out[r * m + e] = p.data[r];
                r += 1;
            }
            e += 1;
        }
        return new NDArray(list(n, m), out, "float");
    }

    public fn predict(self, X) {
        return self.final_estimator_.predict(self.transform(X));
    }

    public fn clone(self) {
        return self._inherit_params(new BlendingRegressor());
    }
}

// ---------------------------------------------------------------------------
// Random subspace
// ---------------------------------------------------------------------------

/// Random subspace method: every learner sees a random subset of the features
/// but all of the samples.
public class RandomSubspaceClassifier extends BaseClassifier {
    public let estimators_: list;
    public let estimator_names_: list;
    public let estimators_features_: list;

    fn new(base = null, n_estimators: int = 10, max_features = 0.5,
           random_state = null) {
        self._init_clf("RandomSubspaceClassifier");
        self._params = map(
            "base_estimator", base,
            "n_estimators", n_estimators,
            "max_features", max_features,
            "random_state", random_state
        );
        self.estimators_ = list();
        self.estimator_names_ = list();
        self.estimators_features_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("RandomSubspaceClassifier.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        self._set_classes(ya);
        let d = Xa.shape[1];
        let base = self._params["base_estimator"];
        if base == null {
            base = default_classifier();
        }
        let m = int(self._params["n_estimators"]);
        let k = resolve_count(self._params["max_features"], d);
        let rng = u.random_state(self._params["random_state"]);
        let fits = list();
        let names = list();
        let feats = list();
        let i = 0;
        while i < m {
            let cols = feature_subset(d, k, rng);
            let Xs = u.take_cols(Xa, cols);
            let est = fresh(base);
            est.fit(Xs, ya);
            fits.push(est);
            names.push("rs" + string(i));
            feats.push(cols);
            i += 1;
        }
        self.estimators_ = fits;
        self.estimator_names_ = names;
        self.estimators_features_ = feats;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict_proba(self, X) {
        let Xa = core.check_X("RandomSubspaceClassifier.predict_proba", X);
        core.check_n_features("RandomSubspaceClassifier.predict_proba", self, Xa);
        let n = Xa.shape[0];
        let k = self.n_classes_;
        let acc = list();
        let i = 0;
        while i < n * k {
            acc.push(0.0);
            i += 1;
        }
        let e = 0;
        while e < len(self.estimators_) {
            let Xs = u.take_cols(Xa, self.estimators_features_[e]);
            let P = aligned_proba(self.estimators_[e], Xs, self.classes_);
            i = 0;
            while i < n * k {
                acc[i] = acc[i] + P.data[i];
                i += 1;
            }
            e += 1;
        }
        let denom = float(len(self.estimators_));
        i = 0;
        while i < n * k {
            acc[i] = acc[i] / denom;
            i += 1;
        }
        return new NDArray(list(n, k), acc, "float");
    }

    public fn predict(self, X) {
        return proba_labels(self.predict_proba(X), self.classes_);
    }

    public fn clone(self) {
        return self._inherit_params(new RandomSubspaceClassifier());
    }
}

/// Random subspace method for regression.
public class RandomSubspaceRegressor extends BaseRegressor {
    public let estimators_: list;
    public let estimator_names_: list;
    public let estimators_features_: list;

    fn new(base = null, n_estimators: int = 10, max_features = 0.5,
           random_state = null) {
        self._init_reg("RandomSubspaceRegressor");
        self._params = map(
            "base_estimator", base,
            "n_estimators", n_estimators,
            "max_features", max_features,
            "random_state", random_state
        );
        self.estimators_ = list();
        self.estimator_names_ = list();
        self.estimators_features_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("RandomSubspaceRegressor.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let d = Xa.shape[1];
        let base = self._params["base_estimator"];
        if base == null {
            base = default_regressor();
        }
        let m = int(self._params["n_estimators"]);
        let k = resolve_count(self._params["max_features"], d);
        let rng = u.random_state(self._params["random_state"]);
        let fits = list();
        let names = list();
        let feats = list();
        let i = 0;
        while i < m {
            let cols = feature_subset(d, k, rng);
            let Xs = u.take_cols(Xa, cols);
            let est = fresh(base);
            est.fit(Xs, ya);
            fits.push(est);
            names.push("rs" + string(i));
            feats.push(cols);
            i += 1;
        }
        self.estimators_ = fits;
        self.estimator_names_ = names;
        self.estimators_features_ = feats;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("RandomSubspaceRegressor.predict", X);
        core.check_n_features("RandomSubspaceRegressor.predict", self, Xa);
        let n = Xa.shape[0];
        let acc = list();
        let i = 0;
        while i < n {
            acc.push(0.0);
            i += 1;
        }
        let e = 0;
        while e < len(self.estimators_) {
            let Xs = u.take_cols(Xa, self.estimators_features_[e]);
            let p = self.estimators_[e].predict(Xs);
            i = 0;
            while i < n {
                acc[i] = acc[i] + p.data[i];
                i += 1;
            }
            e += 1;
        }
        let denom = float(len(self.estimators_));
        i = 0;
        while i < n {
            acc[i] = acc[i] / denom;
            i += 1;
        }
        return u.from_list(acc);
    }

    public fn clone(self) {
        return self._inherit_params(new RandomSubspaceRegressor());
    }
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// The labels of `y` at the given row indices.
public fn labels_at(y, idx: list) -> list {
    let out = list();
    let i = 0;
    while i < len(idx) {
        out.push(y.data[idx[i]]);
        i += 1;
    }
    return u.from_list(out);
}

/// `y` as a plain list of values.
public fn list_of_labels(y) -> list {
    let out = list();
    let i = 0;
    while i < len(y.data) {
        out.push(y.data[i]);
        i += 1;
    }
    return out;
}
