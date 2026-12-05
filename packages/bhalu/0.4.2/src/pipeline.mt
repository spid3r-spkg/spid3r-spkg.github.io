// pipeline.mt — composable model pipelines for the `ml` package.
//
// A Pipeline chains transformations and a final estimator while presenting a
// single estimator interface, so that preprocessing is fitted *inside* every
// cross-validation fold (no leakage).  FeatureUnion and ColumnTransformer build
// wide feature spaces out of several transformers.
//
// Design notes
// ------------
// * Every step is stored as `map("name", <string>, "est", <estimator>)`; names
//   must be unique and must not contain the "__" separator.
// * Nested hyper-parameters use the usual `step__param` spelling, which makes
//   pipelines work unchanged with GridSearchCV / RandomizedSearchCV.
// * Caching is *opt-in*: pass a plain `map()` as `memory` and clone it freely —
//   clones share the same map object, so a hyper-parameter search re-uses
//   already-computed `fit_transform` results across candidates.

import "landlord/lib" as ll;
import { NDArray } from "landlord/core";
import "utils" as u;
import "core" as core;
import { BaseEstimator, BaseTransformer } from "core";
import "preprocessing" as pp;

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------

/// Canonical one-line rendering of an arbitrary parameter value.
///
/// Used to build cache keys and human readable descriptions, so it must be
/// stable across runs (maps are emitted with sorted keys).
public fn value_str(v) -> string {
    if v == null {
        return "null";
    }
    let t = type_of(v);
    if t == "list" {
        let out = "[";
        let i = 0;
        while i < len(v) {
            if i > 0 {
                out += ",";
            }
            out += value_str(v[i]);
            i += 1;
        }
        return out + "]";
    }
    if t == "map" {
        let ks = u.sort_strings(v.keys());
        let out = "{";
        let i = 0;
        while i < len(ks) {
            if i > 0 {
                out += ",";
            }
            out += ks[i] + ":" + value_str(v[ks[i]]);
            i += 1;
        }
        return out + "}";
    }
    // Spid3r 1.5.5: type_of(instance) returns the class name, so there is no
    // generic "instance" tag any more. Anything that is not a primitive is
    // rendered with describe() when it answers — string(instance) prints an
    // address, which would make cache keys unstable across runs.
    if t != "int" and t != "float" and t != "bool" and t != "string" and t != "bytes" {
        try {
            return v.describe();
        } catch (_e) {
            return "<" + t + ">";
        }
    }
    return string(v);
}

/// Deterministic signature of an estimator's hyper-parameters.
public fn param_signature(est) -> string {
    let p = est.get_params();
    let ks = u.sort_strings(p.keys());
    let out = est.kind() + "(";
    let i = 0;
    while i < len(ks) {
        if i > 0 {
            out += ",";
        }
        out += ks[i] + "=" + value_str(p[ks[i]]);
        i += 1;
    }
    return out + ")";
}

/// 31-bit fingerprint of an array's contents (used for cache keys).
///
/// This is a hash, not a checksum: a collision would silently reuse a cached
/// transform, so the modulus is kept prime and the multiplier odd, and the
/// cache is documented as advisory.
public fn array_hash(X) -> int {
    let n = X.shape[0];
    let d = X.shape[1];
    let h = 216613;
    let total = n * d;
    let i = 0;
    while i < total {
        let v = X.data[i];
        let k = 0;
        if u.is_finite(v) {
            k = int(v * 1000003.0) % 1000000007;
        }
        h = (h * 131 + k) % 1000000007;
        if h < 0 {
            h = h + 1000000007;
        }
        i += 1;
    }
    return h;
}

/// Index of a step by name, or -1.
public fn step_index(entries: list, name: string) -> int {
    let i = 0;
    while i < len(entries) {
        if entries[i]["name"] == name {
            return i;
        }
        i += 1;
    }
    return -1;
}

/// Flattened `name__param` view of a list of step entries.
public fn nested_get_params(entries: list) -> map {
    let out = map();
    let i = 0;
    while i < len(entries) {
        let nm = entries[i]["name"];
        let est = entries[i]["est"];
        let sub = est.get_params();
        for k in sub {
            out[nm + "__" + k] = sub[k];
        }
        i += 1;
    }
    return out;
}

/// Route `name__param` keys into the matching step; return the leftover keys.
///
/// Throws when a step name is unknown, so a typo in a search grid cannot be
/// silently ignored.
public fn apply_nested_params(entries: list, params: map, who: string) -> list {
    let plain = list();
    for k in params {
        let parts = k.split("__");
        if len(parts) < 2 {
            plain.push(k);
        } else {
            let nm = parts[0];
            let pn = parts[1];
            let idx = step_index(entries, nm);
            if idx < 0 {
                throw who + ".set_params: unknown step '" + nm + "' in key '" + k + "'";
            }
            let e = entries[idx]["est"];
            let one = map();
            one[pn] = params[k];
            e.set_params(one);
        }
    }
    return plain;
}

/// Reject malformed step lists early with an actionable message.
public fn check_steps(entries: list, who: string) -> bool {
    if len(entries) == 0 {
        throw who + ": needs at least one step";
    }
    let i = 0;
    while i < len(entries) {
        let e = entries[i];
        // Guard the container type before touching it: a caller who writes
        // sklearn's `[("scale", StandardScaler()), ...]` pair form would
        // otherwise hit "unknown method 'has' on list" from deep inside here.
        if type_of(e) != "map" {
            throw who + ": step " + string(i) + " must be a map like " +
                "map(\"name\", \"scale\", \"est\", StandardScaler()), got " + type_of(e);
        }
        if not e.has("name") {
            throw who + ": every step needs a 'name'";
        }
        if not e.has("est") {
            throw who + ": step '" + string(e["name"]) + "' has no 'est'";
        }
        if e["name"].contains("__") {
            throw who + ": step name '" + e["name"] + "' must not contain '__'";
        }
        let j = 0;
        while j < i {
            if entries[j]["name"] == e["name"] {
                throw who + ": duplicate step name '" + e["name"] + "'";
            }
            j += 1;
        }
        i += 1;
    }
    return true;
}

/// Dimensionality check that tolerates missing values.
///
/// A pipeline deliberately does **not** reject NaNs up front: the first step is
/// often an imputer, and rejecting early would make leakage-safe imputation
/// impossible.  Every concrete step still validates its own input, so a
/// pipeline without an imputer fails with the scaler's own message.
public fn pipe_check_X(who: string, X) {
    let a = core.to_2d(X, who);
    if a.shape[0] == 0 {
        throw who + ": X has zero samples";
    }
    if a.shape[1] == 0 {
        throw who + ": X has zero features";
    }
    return a;
}

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

/// Chain of transformers followed by an optional final estimator.
public class Pipeline extends BaseEstimator {
    public let steps: list;
    public let memory: any;
    public let verbose: bool;
    public let n_transform_steps_: int;
    public let _hits: int;
    public let _misses: int;

    fn new(steps: list, memory = null, verbose: bool = false) {
        self._init("Pipeline");
        self._params = map(
            "steps", steps,
            "memory", memory,
            "verbose", verbose
        );
        self.steps = steps;
        self.memory = memory;
        self.verbose = verbose;
        self.n_transform_steps_ = 0;
        self._hits = 0;
        self._misses = 0;
    }

    /// Map of `name -> estimator` for inspection.
    public fn named_steps(self) -> map {
        let out = map();
        let i = 0;
        while i < len(self.steps) {
            out[self.steps[i]["name"]] = self.steps[i]["est"];
            i += 1;
        }
        return out;
    }

    /// One step by name.
    public fn step(self, name: string) {
        let idx = step_index(self.steps, name);
        if idx < 0 {
            throw "Pipeline.step: no step named '" + name + "'";
        }
        return self.steps[idx]["est"];
    }

    /// The final step (the estimator, when there is one).
    public fn final_estimator(self) {
        if len(self.steps) == 0 {
            throw "Pipeline.final_estimator: empty pipeline";
        }
        return self.steps[len(self.steps) - 1]["est"];
    }

    /// A pipeline is a regressor when its last step is one, and so on. This is
    /// what makes `scoring=null` pick R² for a regression pipeline instead of
    /// falling back to accuracy.
    public fn family(self) -> string {
        if len(self.steps) == 0 {
            return "estimator";
        }
        let last = self.steps[len(self.steps) - 1]["est"];
        return last.family();
    }

    /// True when the last step exposes `predict`.
    public fn is_predictor(self) -> bool {
        if len(self.steps) == 0 {
            return false;
        }
        let last = self.final_estimator();
        try {
            last.predict(new NDArray(list(1, 1), list(0.0), "float"));
            return true;
        } catch (_e) {
            // either it is not a predictor or it is not fitted yet; probe the
            // kind instead, which is reliable and side-effect free
            return last.kind() != "Pipeline";
        }
    }

    /// Number of cached `fit_transform` results reused so far.
    public fn cache_info(self) -> map {
        let size = 0;
        if self.memory != null {
            size = len(self.memory.keys());
        }
        return map("enabled", self.memory != null, "hits", self._hits,
                   "misses", self._misses, "size", size);
    }

    /// Drop every cached transform.
    public fn clear_cache(self) {
        if self.memory != null {
            let ks = self.memory.keys();
            let i = 0;
            while i < len(ks) {
                self.memory.remove(ks[i]);
                i += 1;
            }
        }
        self._hits = 0;
        self._misses = 0;
        return self;
    }

    fn cache_key(self, i: int, est, X) -> string {
        return string(i) + "|" + param_signature(est) + "|" + string(array_hash(X));
    }

    /// Apply steps `0 .. upto-1` and return the transformed array.
    public fn transform_upto(self, X, upto: int) {
        let cur = pipe_check_X("Pipeline.transform_upto", X);
        let i = 0;
        while i < upto {
            let st = self.steps[i];
            let est = st["est"];
            cur = core.check_X("Pipeline.transform_upto[" + st["name"] + "]", est.transform(cur));
            i += 1;
        }
        return cur;
    }

    /// Fit every step in order, then the final estimator.
    ///
    /// With `y == null` the pipeline is treated as a pure transformer chain and
    /// the last step is fitted with `fit_transform`.
    public fn fit(self, X, y = null) {
        core.note_feature_names(self, X);
        let Xa = pipe_check_X("Pipeline.fit", X);
        check_steps(self.steps, "Pipeline.fit");
        let n = len(self.steps);
        let cur = Xa;
        let i = 0;
        while i < n - 1 {
            let st = self.steps[i];
            let est = st["est"];
            let key = "";
            let use_cache = self.memory != null;
            if use_cache {
                key = self.cache_key(i, est, cur);
                if self.memory.has(key) {
                    let hit = self.memory[key];
                    self._hits += 1;
                    // restore the *fitted* step as well as the transformed block,
                    // otherwise the clone that hit the cache would stay unfitted
                    self.steps[i]["est"] = hit["est"];
                    cur = core.check_X("Pipeline.fit[" + st["name"] + "]", hit["out"]);
                    if self.verbose {
                        print("[Pipeline] cache hit  " + st["name"]);
                    }
                    i += 1;
                    continue;
                }
                self._misses += 1;
            }
            let t0 = now_ms();
            // The first step sees the caller's X, not the normalised matrix:
            // a landlord DataFrame carries column names that ColumnTransformer
            // needs for string selectors. Later steps consume arrays only.
            let step_X = cur;
            if i == 0 {
                step_X = X;
            }
            let out = est.fit_transform(step_X, y);
            cur = core.check_X("Pipeline.fit[" + st["name"] + "]", out);
            if use_cache {
                self.memory[key] = map("out", u.clone_array(cur), "est", est);
            }
            if self.verbose {
                print("[Pipeline] fit " + st["name"] + "  " + string(now_ms() - t0) + "ms");
            }
            i += 1;
        }
        let last = self.steps[n - 1]["est"];
        if y == null {
            let out = last.fit_transform(cur);
            cur = core.check_X("Pipeline.fit[" + self.steps[n - 1]["name"] + "]", out);
            self.n_transform_steps_ = n;
        } else {
            last.fit(cur, y);
            self.n_transform_steps_ = n - 1;
        }
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    /// Transform through every transformer step (the final estimator is skipped
    /// when the pipeline was fitted with a target).
    public fn transform(self, X) {
        if not self._fitted {
            throw "Pipeline.transform: call fit() first";
        }
        return self.transform_upto(X, self.n_transform_steps_);
    }

    /// Fit and transform in one pass, honouring the cache.
    public fn fit_transform(self, X, y = null) {
        self.fit(X, y);
        return self.transform(X);
    }

    public fn predict(self, X) {
        if not self._fitted {
            throw "Pipeline.predict: call fit() first";
        }
        if self.n_transform_steps_ != len(self.steps) - 1 {
            throw "Pipeline.predict: the last step is a transformer, not a predictor";
        }
        let cur = self.transform_upto(X, self.n_transform_steps_);
        let last = self.final_estimator();
        return last.predict(cur);
    }

    public fn predict_proba(self, X) {
        if not self._fitted {
            throw "Pipeline.predict_proba: call fit() first";
        }
        let cur = self.transform_upto(X, self.n_transform_steps_);
        let last = self.final_estimator();
        return last.predict_proba(cur);
    }

    public fn predict_log_proba(self, X) {
        let p = self.predict_proba(X);
        let out = list();
        let i = 0;
        while i < len(p.data) {
            out.push(ln(p.data[i] + 1.0e-300));
            i += 1;
        }
        return new NDArray(ll.copy_list(p.shape), out, "float");
    }

    public fn decision_function(self, X) {
        let cur = self.transform_upto(X, self.n_transform_steps_);
        let last = self.final_estimator();
        return last.decision_function(cur);
    }

    public fn score(self, X, y) {
        let cur = self.transform_upto(X, self.n_transform_steps_);
        let last = self.final_estimator();
        return last.score(cur, y);
    }

    /// Undo the transformer chain, last transformer first.
    public fn inverse_transform(self, X) {
        let cur = pipe_check_X("Pipeline.inverse_transform", X);
        let i = self.n_transform_steps_ - 1;
        while i >= 0 {
            let st = self.steps[i];
            let est = st["est"];
            cur = core.check_X("Pipeline.inverse_transform[" + st["name"] + "]", est.inverse_transform(cur));
            i -= 1;
        }
        return cur;
    }

    /// Names of the columns the transformer stages produce.
    ///
    /// Delegates to the last transformer step, so a `ColumnTransformer` fed a
    /// landlord `Frame` hands back the frame's own column names (prefixed per
    /// step) instead of synthesised `x0 …`. A pipeline with no transformer
    /// step reports the names it was fitted with.
    public fn get_feature_names_out(self, input_features = null) -> list {
        if not self._fitted {
            throw "Pipeline.get_feature_names_out: call fit() first";
        }
        if self.n_transform_steps_ > 0 {
            let last = self.steps[self.n_transform_steps_ - 1]["est"];
            return last.get_feature_names_out(input_features);
        }
        let out = list();
        let src = input_features;
        if src == null {
            src = self.feature_names_in_;
        }
        if src != null and len(src) == self.n_features_in_ {
            return u.copy_list_plain(src);
        }
        let i = 0;
        while i < self.n_features_in_ {
            out.push("x" + string(i));
            i += 1;
        }
        return out;
    }

    /// Flattened `step__param` view plus the pipeline's own parameters.
    public fn get_params(self) -> map {
        let out = u.copy_map(self._params);
        let nested = nested_get_params(self.steps);
        for k in nested {
            out[k] = nested[k];
        }
        return out;
    }

    public fn set_params(self, params: map) {
        let plain = apply_nested_params(self.steps, params, self._kind);
        let i = 0;
        while i < len(plain) {
            let k = plain[i];
            if not self._params.has(k) {
                throw self._kind + ".set_params: unknown parameter '" + k + "' (valid: " +
                    u.join_keys(self._params) + ")";
            }
            self._params[k] = params[k];
            if k == "steps" {
                self.steps = params[k];
            }
            if k == "memory" {
                self.memory = params[k];
            }
            if k == "verbose" {
                self.verbose = params[k];
            }
            i += 1;
        }
        return self;
    }

    public fn clone(self) {
        let fresh = list();
        let i = 0;
        while i < len(self.steps) {
            let st = self.steps[i];
            fresh.push(map("name", st["name"], "est", st["est"].clone()));
            i += 1;
        }
        // the memory map is deliberately shared: that is what makes the cache
        // survive across clones (and therefore across search candidates)
        return new Pipeline(fresh, self.memory, self.verbose);
    }

    /// Serialisable snapshot: the steps themselves plus the fitted bookkeeping.
    public fn get_state(self) -> map {
        return map("steps", self.steps,
                   "n_transform_steps_", self.n_transform_steps_,
                   "verbose", self.verbose,
                   "n_features_in_", self.n_features_in_,
                   "n_iter_", self.n_iter_,
                   "converged_", self.converged_,
                   "_fitted", self._fitted);
    }

    public fn set_state(self, m: map) {
        if m.has("steps") {
            self.steps = m["steps"];
            self._params["steps"] = m["steps"];
        }
        if m.has("n_transform_steps_") {
            self.n_transform_steps_ = m["n_transform_steps_"];
        }
        if m.has("verbose") {
            self.verbose = m["verbose"];
            self._params["verbose"] = m["verbose"];
        }
        if m.has("n_features_in_") {
            self.n_features_in_ = m["n_features_in_"];
        }
        if m.has("n_iter_") {
            self.n_iter_ = m["n_iter_"];
        }
        if m.has("converged_") {
            self.converged_ = m["converged_"];
        }
        if m.has("_fitted") {
            self._fitted = m["_fitted"];
        }
        return self;
    }

    public fn describe(self) -> string {
        let out = "Pipeline(";
        let i = 0;
        while i < len(self.steps) {
            if i > 0 {
                out += ", ";
            }
            out += self.steps[i]["name"] + "=" + self.steps[i]["est"].describe();
            i += 1;
        }
        return out + ")";
    }

    /// Structural validation; returns a report instead of throwing.
    public fn validate(self, X = null) -> map {
        let errors = list();
        let warnings = list();
        if len(self.steps) == 0 {
            errors.push("pipeline has no steps");
        }
        let i = 0;
        while i < len(self.steps) {
            let nm = self.steps[i]["name"];
            if nm.contains("__") {
                errors.push("step name '" + nm + "' contains '__'");
            }
            let j = 0;
            while j < i {
                if self.steps[j]["name"] == nm {
                    errors.push("duplicate step name '" + nm + "'");
                }
                j += 1;
            }
            i += 1;
        }
        if self.memory != null {
            warnings.push("caching enabled: cached transforms are keyed by a hash and are advisory only");
        }
        if X != null and len(errors) == 0 {
            let Xa = core.check_X("Pipeline.validate", X);
            let cur = Xa;
            i = 0;
            while i < len(self.steps) - 1 {
                let st = self.steps[i];
                let est = st["est"];
                try {
                    let probe = est.clone();
                    probe.fit(cur);
                    cur = probe.transform(cur);
                } catch (e) {
                    errors.push("step '" + st["name"] + "' cannot transform: " + string(e));
                    i = len(self.steps);
                    break;
                }
                i += 1;
            }
        }
        return map("ok", len(errors) == 0, "errors", errors, "warnings", warnings,
                   "n_steps", len(self.steps));
    }

    /// Plain-data description of the pipeline, suitable for persistence.
    ///
    /// Only class names and hyper-parameters are emitted — never code — so a
    /// description can be inspected before it is rebuilt.
    public fn to_params(self) -> map {
        let entries = list();
        let i = 0;
        while i < len(self.steps) {
            let st = self.steps[i];
            entries.push(map(
                "name", st["name"],
                "class", st["est"].kind(),
                "params", st["est"].get_params()
            ));
            i += 1;
        }
        return map("class", "Pipeline", "steps", entries,
                   "memory", self.memory != null, "verbose", self.verbose);
    }
}

/// Rebuild a pipeline from `to_params()` output.
///
/// `registry` maps a class name to a zero-argument factory.  Nothing in the
/// description is executed; unknown classes raise instead of being guessed.
public fn pipeline_from_params(desc: map, registry: map) -> Pipeline {
    let entries = desc["steps"];
    let steps = list();
    let i = 0;
    while i < len(entries) {
        let e = entries[i];
        let cls = e["class"];
        if not registry.has(cls) {
            throw "pipeline_from_params: unknown class '" + cls + "' (add it to the registry)";
        }
        let make = registry[cls];
        let est = make();
        est.set_params(e["params"]);
        steps.push(map("name", e["name"], "est", est));
        i += 1;
    }
    let memory = null;
    return new Pipeline(steps, memory, desc["verbose"]);
}

/// Build a pipeline from a bare list of estimators, naming them after their
/// classes (and appending an index when a class repeats).
public fn make_pipeline(estimators: list, memory = null, verbose: bool = false) -> Pipeline {
    let steps = list();
    let seen = map();
    let i = 0;
    while i < len(estimators) {
        let e = estimators[i];
        let base = e.kind().lower();
        let nm = base;
        if seen.has(base) {
            let c = seen[base] + 1;
            seen[base] = c;
            nm = base + string(c);
        } else {
            seen[base] = 1;
        }
        steps.push(map("name", nm, "est", e));
        i += 1;
    }
    return new Pipeline(steps, memory, verbose);
}

/// Build a transformer-only pipeline (no final estimator).
public fn make_transformer_pipeline(transformers: list, memory = null) -> Pipeline {
    return make_pipeline(transformers, memory, false);
}

// ---------------------------------------------------------------------------
// FeatureUnion
// ---------------------------------------------------------------------------

/// Apply several transformers to the same input and concatenate the results.
public class FeatureUnion extends BaseTransformer {
    public let transformers: list;
    public let transformer_weights: any;
    public let widths_: list;

    fn new(transformers: list, transformer_weights = null) {
        self._init_tr("FeatureUnion");
        self._params = map(
            "transformers", transformers,
            "transformer_weights", transformer_weights
        );
        self.transformers = transformers;
        self.transformer_weights = transformer_weights;
        self.widths_ = list();
    }

    fn weight_of(self, name: string) -> float {
        if self.transformer_weights == null {
            return 1.0;
        }
        if not self.transformer_weights.has(name) {
            return 1.0;
        }
        return float(self.transformer_weights[name]);
    }

    public fn named_transformers(self) -> map {
        let out = map();
        let i = 0;
        while i < len(self.transformers) {
            out[self.transformers[i]["name"]] = self.transformers[i]["est"];
            i += 1;
        }
        return out;
    }

    public fn fit(self, X, y = null) {
        core.note_feature_names(self, X);
        let Xa = pipe_check_X("FeatureUnion.fit", X);
        check_steps(self.transformers, "FeatureUnion.fit");
        let i = 0;
        while i < len(self.transformers) {
            let st = self.transformers[i];
            let est = st["est"];
            est.fit(Xa, y);
            i += 1;
        }
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        if not self._fitted {
            throw "FeatureUnion.transform: call fit() first";
        }
        let Xa = pipe_check_X("FeatureUnion.transform", X);
        let out = null;
        let widths = list();
        let i = 0;
        while i < len(self.transformers) {
            let st = self.transformers[i];
            let est = st["est"];
            let part = core.check_X("FeatureUnion.transform[" + st["name"] + "]", est.transform(Xa));
            widths.push(part.shape[1]);
            let w = self.weight_of(st["name"]);
            if w != 1.0 {
                let scaled = list();
                let k = 0;
                while k < len(part.data) {
                    scaled.push(part.data[k] * w);
                    k += 1;
                }
                part = new NDArray(ll.copy_list(part.shape), scaled, "float");
            }
            if out == null {
                out = part;
            } else {
                out = pp.concat_arrays(out, part);
            }
            i += 1;
        }
        self.widths_ = widths;
        return out;
    }

    /// Column names are derived from the fitted sub-transformers; an outer
    /// container's `input_features` is ignored because the union resolved its
    /// own selectors against the names it was fitted with.
    public fn get_feature_names_out(self, input_features = null) -> list {
        let _ = input_features;
        let out = list();
        let i = 0;
        while i < len(self.transformers) {
            let st = self.transformers[i];
            let est = st["est"];
            let names = est.get_feature_names_out(self.feature_names_in_);
            let want = len(names);
            if i < len(self.widths_) {
                want = self.widths_[i];
            }
            let k = 0;
            while k < want {
                if k < len(names) {
                    out.push(st["name"] + "__" + names[k]);
                } else {
                    out.push(st["name"] + "__x" + string(k));
                }
                k += 1;
            }
            i += 1;
        }
        return out;
    }

    public fn get_params(self) -> map {
        let out = u.copy_map(self._params);
        let nested = nested_get_params(self.transformers);
        for k in nested {
            out[k] = nested[k];
        }
        return out;
    }

    public fn set_params(self, params: map) {
        let plain = apply_nested_params(self.transformers, params, self._kind);
        let i = 0;
        while i < len(plain) {
            let k = plain[i];
            if not self._params.has(k) {
                throw self._kind + ".set_params: unknown parameter '" + k + "'";
            }
            self._params[k] = params[k];
            if k == "transformers" {
                self.transformers = params[k];
            }
            if k == "transformer_weights" {
                self.transformer_weights = params[k];
            }
            i += 1;
        }
        return self;
    }

    public fn clone(self) {
        let fresh = list();
        let i = 0;
        while i < len(self.transformers) {
            let st = self.transformers[i];
            fresh.push(map("name", st["name"], "est", st["est"].clone()));
            i += 1;
        }
        let w = null;
        if self.transformer_weights != null {
            w = u.copy_map(self.transformer_weights);
        }
        return new FeatureUnion(fresh, w);
    }

    /// Serialisable snapshot of the union.
    public fn get_state(self) -> map {
        return map("transformers", self.transformers,
                   "transformer_weights", self.transformer_weights,
                   "widths_", self.widths_,
                   "n_features_in_", self.n_features_in_,
                   "_fitted", self._fitted);
    }

    public fn set_state(self, m: map) {
        if m.has("transformers") {
            self.transformers = m["transformers"];
            self._params["transformers"] = m["transformers"];
        }
        if m.has("transformer_weights") {
            self.transformer_weights = m["transformer_weights"];
            self._params["transformer_weights"] = m["transformer_weights"];
        }
        if m.has("widths_") {
            self.widths_ = m["widths_"];
        }
        if m.has("n_features_in_") {
            self.n_features_in_ = m["n_features_in_"];
        }
        if m.has("_fitted") {
            self._fitted = m["_fitted"];
        }
        return self;
    }

    public fn describe(self) -> string {
        let out = "FeatureUnion(";
        let i = 0;
        while i < len(self.transformers) {
            if i > 0 {
                out += ", ";
            }
            out += self.transformers[i]["name"] + "=" + self.transformers[i]["est"].describe();
            i += 1;
        }
        return out + ")";
    }
}

/// Convenience constructor for a FeatureUnion.
public fn make_union(transformers: list, weights = null) -> FeatureUnion {
    let entries = list();
    let seen = map();
    let i = 0;
    while i < len(transformers) {
        let e = transformers[i];
        let base = e.kind().lower();
        let nm = base;
        if seen.has(base) {
            let c = seen[base] + 1;
            seen[base] = c;
            nm = base + string(c);
        } else {
            seen[base] = 1;
        }
        entries.push(map("name", nm, "est", e));
        i += 1;
    }
    return new FeatureUnion(entries, weights);
}

// ---------------------------------------------------------------------------
// ColumnTransformer
// ---------------------------------------------------------------------------

/// Apply different transformers to different column subsets.
///
/// `transformers` is a list of `map("name", ..., "est", ..., "columns", <list>)`
/// where `columns` holds integer column indices (or `null` for all columns).
/// `remainder` is `"drop"` (default) or `"passthrough"`.
public class ColumnTransformer extends BaseTransformer {
    public let transformers: list;
    public let remainder: string;
    public let remainder_columns_: list;
    public let output_widths_: list;
    /// Column names seen during fit (from `feature_names=`, or f0…fd-1).
    public let feature_names_in_: list;
    /// Selectors resolved to integer indices at fit time.
    public let resolved_columns_: list;

    fn new(transformers: list, remainder: string = "drop") {
        self._init_tr("ColumnTransformer");
        self._params = map(
            "transformers", transformers,
            "remainder", remainder
        );
        self.transformers = transformers;
        self.remainder = remainder;
        self.remainder_columns_ = list();
        self.output_widths_ = list();
        self.feature_names_in_ = list();
        self.resolved_columns_ = list();
    }

    public fn named_transformers(self) -> map {
        let out = map();
        let i = 0;
        while i < len(self.transformers) {
            out[self.transformers[i]["name"]] = self.transformers[i]["est"];
            i += 1;
        }
        return out;
    }

    /// Resolve step `i`'s selector against the feature names. Integer
    /// selectors pass through; strings match `feature_names_in_`.
    fn columns_of(self, i: int, d: int) -> list {
        let who = "ColumnTransformer[" + self.transformers[i]["name"] + "]";
        return core.resolve_selector(who, self.transformers[i]["columns"],
                                     self.feature_names_in_, d);
    }

    /// `feature_names` names the columns so selectors may be strings. When it
    /// is omitted and `X` is a landlord `DataFrame`, the frame's own column
    /// names are used — so a frame flows through with its names attached and
    /// string selectors resolve without the caller naming anything.
    public fn fit(self, X, y = null, feature_names = null) {
        core.note_feature_names(self, X);
        if feature_names == null {
            feature_names = core.feature_names_from(X);
        }
        let Xa = pipe_check_X("ColumnTransformer.fit", X);
        check_steps(self.transformers, "ColumnTransformer.fit");
        let d = Xa.shape[1];
        self.feature_names_in_ = core.resolve_feature_names(
            "ColumnTransformer.fit", feature_names, d);
        let used = list();
        let k = 0;
        while k < d {
            used.push(false);
            k += 1;
        }
        let resolved = list();
        let i = 0;
        while i < len(self.transformers) {
            let st = self.transformers[i];
            let est = st["est"];
            let cols = self.columns_of(i, d);
            let c = 0;
            while c < len(cols) {
                let ci = int(cols[c]);
                if ci < 0 or ci >= d {
                    throw "ColumnTransformer.fit: step '" + st["name"] + "' references column " +
                        string(ci) + " but X has " + string(d) + " columns";
                }
                used[ci] = true;
                c += 1;
            }
            let sub = u.take_cols(Xa, cols);
            est.fit(sub, y);
            resolved.push(cols);
            i += 1;
        }
        let rest = list();
        k = 0;
        while k < d {
            if not used[k] {
                rest.push(k);
            }
            k += 1;
        }
        self.remainder_columns_ = rest;
        self.resolved_columns_ = resolved;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        if not self._fitted {
            throw "ColumnTransformer.transform: call fit() first";
        }
        let Xa = pipe_check_X("ColumnTransformer.transform", X);
        let d = Xa.shape[1];
        let out = null;
        let widths = list();
        let _resolved = list();
        let i = 0;
        while i < len(self.transformers) {
            let st = self.transformers[i];
            let est = st["est"];
            let cols = self.columns_of(i, d);
            if i < len(self.resolved_columns_) {
                cols = self.resolved_columns_[i];
            }
            let sub = u.take_cols(Xa, cols);
            let part = core.check_X("ColumnTransformer.transform[" + st["name"] + "]", est.transform(sub));
            widths.push(part.shape[1]);
            if out == null {
                out = part;
            } else {
                out = pp.concat_arrays(out, part);
            }
            i += 1;
        }
        if self.remainder == "passthrough" and len(self.remainder_columns_) > 0 {
            let rest = u.take_cols(Xa, self.remainder_columns_);
            widths.push(rest.shape[1]);
            if out == null {
                out = rest;
            } else {
                out = pp.concat_arrays(out, rest);
            }
        }
        self.output_widths_ = widths;
        return out;
    }

    /// Names of the columns step `i`'s transformer was fitted on, so that it
    /// can name its own outputs after the frame instead of after positions.
    fn step_input_names(self, i: int) -> list {
        let out = list();
        let names_in = self.feature_names_in_;
        if names_in == null or len(names_in) == 0 {
            return null;
        }
        let cols = self.resolved_columns_[i];
        let c = 0;
        while c < len(cols) {
            let ci = int(cols[c]);
            if ci < len(names_in) {
                out.push(names_in[ci]);
            } else {
                out.push("x" + string(ci));
            }
            c += 1;
        }
        return out;
    }

    /// Column names come from the fitted sub-transformers; an outer
    /// container's `input_features` is ignored because the selectors were
    /// already resolved against the names seen at fit time.
    public fn get_feature_names_out(self, input_features = null) -> list {
        let _ = input_features;
        let out = list();
        let i = 0;
        while i < len(self.transformers) {
            let st = self.transformers[i];
            let est = st["est"];
            let sub = null;
            if i < len(self.resolved_columns_) {
                sub = self.step_input_names(i);
            }
            let names = est.get_feature_names_out(sub);
            let want = len(names);
            if i < len(self.output_widths_) {
                want = self.output_widths_[i];
            }
            let k = 0;
            while k < want {
                if k < len(names) {
                    out.push(st["name"] + "__" + names[k]);
                } else {
                    out.push(st["name"] + "__x" + string(k));
                }
                k += 1;
            }
            i += 1;
        }
        if self.remainder == "passthrough" {
            let k = 0;
            while k < len(self.remainder_columns_) {
                let ci = self.remainder_columns_[k];
                if ci < len(self.feature_names_in_) {
                    out.push("remainder__" + self.feature_names_in_[ci]);
                } else {
                    out.push("remainder__x" + string(ci));
                }
                k += 1;
            }
        }
        return out;
    }

    public fn get_params(self) -> map {
        let out = u.copy_map(self._params);
        let nested = nested_get_params(self.transformers);
        for k in nested {
            out[k] = nested[k];
        }
        return out;
    }

    public fn set_params(self, params: map) {
        let plain = apply_nested_params(self.transformers, params, self._kind);
        let i = 0;
        while i < len(plain) {
            let k = plain[i];
            if not self._params.has(k) {
                throw self._kind + ".set_params: unknown parameter '" + k + "'";
            }
            self._params[k] = params[k];
            if k == "transformers" {
                self.transformers = params[k];
            }
            if k == "remainder" {
                self.remainder = params[k];
            }
            i += 1;
        }
        return self;
    }

    public fn clone(self) {
        let fresh = list();
        let i = 0;
        while i < len(self.transformers) {
            let st = self.transformers[i];
            let cols = null;
            if st["columns"] != null {
                cols = u.copy_list_plain(st["columns"]);
            }
            fresh.push(map("name", st["name"], "est", st["est"].clone(), "columns", cols));
            i += 1;
        }
        return new ColumnTransformer(fresh, self.remainder);
    }

    /// Serialisable snapshot of the column router.
    public fn get_state(self) -> map {
        return map("transformers", self.transformers,
                   "remainder", self.remainder,
                   "remainder_columns_", self.remainder_columns_,
                   "output_widths_", self.output_widths_,
                   "feature_names_in_", self.feature_names_in_,
                   "resolved_columns_", self.resolved_columns_,
                   "n_features_in_", self.n_features_in_,
                   "_fitted", self._fitted);
    }

    public fn set_state(self, m: map) {
        if m.has("transformers") {
            self.transformers = m["transformers"];
            self._params["transformers"] = m["transformers"];
        }
        if m.has("remainder") {
            self.remainder = m["remainder"];
            self._params["remainder"] = m["remainder"];
        }
        if m.has("remainder_columns_") {
            self.remainder_columns_ = m["remainder_columns_"];
        }
        if m.has("output_widths_") {
            self.output_widths_ = m["output_widths_"];
        }
        if m.has("feature_names_in_") {
            self.feature_names_in_ = m["feature_names_in_"];
        }
        if m.has("resolved_columns_") {
            self.resolved_columns_ = m["resolved_columns_"];
        }
        if m.has("n_features_in_") {
            self.n_features_in_ = m["n_features_in_"];
        }
        if m.has("_fitted") {
            self._fitted = m["_fitted"];
        }
        return self;
    }

    public fn describe(self) -> string {
        let out = "ColumnTransformer(remainder=" + self.remainder + ", [";
        let i = 0;
        while i < len(self.transformers) {
            if i > 0 {
                out += ", ";
            }
            out += self.transformers[i]["name"] + "=" + self.transformers[i]["est"].describe();
            i += 1;
        }
        return out + "])";
    }
}

/// Convenience constructor taking `list(name, estimator, columns)` triples.
public fn make_column_transformer(specs: list, remainder: string = "drop") -> ColumnTransformer {
    let entries = list();
    let i = 0;
    while i < len(specs) {
        let s = specs[i];
        entries.push(map("name", s[0], "est", s[1], "columns", s[2]));
        i += 1;
    }
    return new ColumnTransformer(entries, remainder);
}

// ---------------------------------------------------------------------------
// LambdaTransformer — a custom transformer built from a function
// ---------------------------------------------------------------------------

/// Wrap a plain function as a transformer.
///
/// `func` receives an NDArray and must return something `check_X` accepts;
/// `inverse` is optional and only needed for `inverse_transform`.
public class LambdaTransformer extends BaseTransformer {
    public let func: any;
    public let inverse: any;
    public let label: string;

    fn new(func, inverse = null, label: string = "lambda") {
        self._init_tr("LambdaTransformer");
        self._params = map(
            "func", func,
            "inverse", inverse,
            "label", label
        );
        self.func = func;
        self.inverse = inverse;
        self.label = label;
    }

    public fn fit(self, X, y = null) {
        let _ = y;
        core.note_feature_names(self, X);
        let Xa = core.check_X("LambdaTransformer.fit", X);
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        if not self._fitted {
            throw "LambdaTransformer.transform: call fit() first";
        }
        let Xa = core.check_X("LambdaTransformer.transform", X);
        let f = self.func;
        return core.check_X("LambdaTransformer[" + self.label + "]", f(Xa));
    }

    public fn inverse_transform(self, X) {
        if self.inverse == null {
            throw "LambdaTransformer[" + self.label + "].inverse_transform: no inverse function supplied";
        }
        let Xa = core.check_X("LambdaTransformer.inverse_transform", X);
        let g = self.inverse;
        return core.check_X("LambdaTransformer[" + self.label + "].inverse_transform", g(Xa));
    }

    public fn clone(self) {
        return new LambdaTransformer(self.func, self.inverse, self.label);
    }

    /// A function cannot be serialised: refuse loudly instead of writing a
    /// model file that would silently fail to reload.
    public fn get_state(self) -> map {
        throw "LambdaTransformer[" + self.label + "].get_state: closures cannot be serialised; " +
              "replace it with a concrete transformer before saving";
    }

    public fn describe(self) -> string {
        return "LambdaTransformer(" + self.label + ")";
    }
}

// ---------------------------------------------------------------------------
// CachedTransformer — memoise an expensive transformation
// ---------------------------------------------------------------------------

/// Cache `transform` results keyed by a hash of the input.
///
/// The cache is advisory: a hash collision would return a stale block, so it is
/// meant for repeated transforms of the *same* array (e.g. during a search),
/// not as a correctness mechanism.
public class CachedTransformer extends BaseTransformer {
    public let transformer: any;
    public let store: any;
    public let hits_: int;
    public let misses_: int;

    fn new(transformer, store = null) {
        self._init_tr("CachedTransformer");
        if store == null {
            store = map();
        }
        self._params = map(
            "transformer", transformer,
            "store", store
        );
        self.transformer = transformer;
        self.store = store;
        self.hits_ = 0;
        self.misses_ = 0;
    }

    public fn fit(self, X, y = null) {
        core.note_feature_names(self, X);
        let Xa = core.check_X("CachedTransformer.fit", X);
        self.transformer.fit(Xa, y);
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn transform(self, X) {
        if not self._fitted {
            throw "CachedTransformer.transform: call fit() first";
        }
        let Xa = core.check_X("CachedTransformer.transform", X);
        let key = string(array_hash(Xa)) + "|" + string(Xa.shape[0]) + "x" + string(Xa.shape[1]);
        if self.store.has(key) {
            self.hits_ += 1;
            return u.clone_array(self.store[key]);
        }
        self.misses_ += 1;
        let out = core.check_X("CachedTransformer.transform", self.transformer.transform(Xa));
        self.store[key] = u.clone_array(out);
        return out;
    }

    public fn inverse_transform(self, X) {
        return self.transformer.inverse_transform(X);
    }

    public fn get_feature_names_out(self, input_features = null) -> list {
        let src = input_features;
        if src == null {
            src = self.feature_names_in_;
        }
        return self.transformer.get_feature_names_out(src);
    }

    public fn cache_info(self) -> map {
        return map("hits", self.hits_, "misses", self.misses_, "size", len(self.store.keys()));
    }

    public fn clear_cache(self) {
        let ks = self.store.keys();
        let i = 0;
        while i < len(ks) {
            self.store.remove(ks[i]);
            i += 1;
        }
        self.hits_ = 0;
        self.misses_ = 0;
        return self;
    }

    public fn get_params(self) -> map {
        let out = u.copy_map(self._params);
        let sub = self.transformer.get_params();
        for k in sub {
            out["transformer__" + k] = sub[k];
        }
        return out;
    }

    public fn set_params(self, params: map) {
        let plain = list();
        for k in params {
            let parts = k.split("__");
            if len(parts) < 2 {
                plain.push(k);
            } else {
                let one = map();
                one[parts[1]] = params[k];
                self.transformer.set_params(one);
            }
        }
        let i = 0;
        while i < len(plain) {
            let k = plain[i];
            if not self._params.has(k) {
                throw self._kind + ".set_params: unknown parameter '" + k + "'";
            }
            self._params[k] = params[k];
            if k == "transformer" {
                self.transformer = params[k];
            }
            if k == "store" {
                self.store = params[k];
            }
            i += 1;
        }
        return self;
    }

    public fn clone(self) {
        return new CachedTransformer(self.transformer.clone(), self.store);
    }

    /// Serialisable snapshot (the cache itself is not persisted).
    public fn get_state(self) -> map {
        return map("transformer", self.transformer,
                   "n_features_in_", self.n_features_in_,
                   "_fitted", self._fitted);
    }

    public fn set_state(self, m: map) {
        if m.has("transformer") {
            self.transformer = m["transformer"];
            self._params["transformer"] = m["transformer"];
        }
        if m.has("n_features_in_") {
            self.n_features_in_ = m["n_features_in_"];
        }
        if m.has("_fitted") {
            self._fitted = m["_fitted"];
        }
        return self;
    }

    public fn describe(self) -> string {
        return "CachedTransformer(" + self.transformer.describe() + ")";
    }
}

// ---------------------------------------------------------------------------
// workflow helpers
// ---------------------------------------------------------------------------

/// End-to-end helper: fit `pipeline` on a train split and report the held-out
/// score in one call.  Keeps the leakage-safe ordering explicit.
public fn fit_and_evaluate(pipeline, X_train, y_train, X_test, y_test, scoring = null) -> map {
    let _ = scoring;
    let t0 = now_ms();
    pipeline.fit(X_train, y_train);
    let fit_ms = now_ms() - t0;
    let t1 = now_ms();
    let train_score = pipeline.score(X_train, y_train);
    let test_score = pipeline.score(X_test, y_test);
    let score_ms = now_ms() - t1;
    return map("train_score", train_score, "test_score", test_score,
               "fit_ms", fit_ms, "score_ms", score_ms);
}

/// Human readable one-line summary of a fitted pipeline.
public fn pipeline_summary(pipeline) -> string {
    let out = pipeline.describe();
    if pipeline.is_fitted() {
        out += "  [fitted, n_features_in_=" + string(pipeline.n_features_in_) + "]";
    } else {
        out += "  [not fitted]";
    }
    return out;
}
