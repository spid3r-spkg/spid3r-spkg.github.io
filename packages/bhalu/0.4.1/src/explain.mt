// explain.mt — model-agnostic and model-specific explanations.
//
// Everything here answers "why did the model say that?" at three scales:
//
//   global      feature_importance, permutation_importance, model_inspection
//   local       shap_values, lime_explain, feature_contribution, explain_prediction
//   behavioural partial_dependence, ice_curves, decision_boundary_2d
//
// Cost model
// ----------
// The expensive routines are explicit about their budget:
//   * `shap_values` is **exact** Shapley-value enumeration and therefore costs
//     `2**d` model evaluations, so it refuses to run above `max_features`
//     (default 10) and falls back to sampling above that.
//   * `lime_explain` costs `n_samples` evaluations.
//   * PDP/ICE cost `grid_size` full passes over X.
//
// Limitations
// -----------
// * Shapley values use the *interventional* conditional expectation: features
//   outside the coalition are replaced by draws from the background set.  This
//   is the KernelSHAP definition, and it can produce non-zero attributions for
//   features the model never uses when the background is not independent.
// * LIME fits a weighted ridge surrogate on a binary neighbourhood; the
//   coefficients are locally faithful, not globally meaningful.
// * `feature_contribution` is only exact for models that expose a linear
//   `coef_` (linear/logistic models and single-output trees expose
//   `feature_importances_` instead, which is global, not per-instance).

import "landlord/lib" as ll;
import { NDArray } from "landlord/core";
import "utils" as u;
import "core" as core;
import { BaseEstimator } from "core";
import "metrics" as met;
import "feature" as feat;
import "model_selection" as ms;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Evaluate a model on `X` and return a plain list of floats.
///
/// Classifiers contribute their probability for `class_index` (the last class by
/// default, i.e. the positive class for a binary problem); regressors contribute
/// their prediction.
public fn model_values(est, X, class_index: int = -1) -> list {
    let Xa = core.to_2d(X, "explain.model_values");
    try {
        let p = est.predict_proba(Xa);
        let k = p.shape[1];
        let ci = class_index;
        if ci < 0 {
            ci = k - 1;
        }
        if ci >= k {
            throw "explain.model_values: class_index " + string(ci) + " out of range for " + string(k) + " classes";
        }
        let out = list();
        let i = 0;
        while i < len(p.data) {
            out.push(p.data[i * k + ci]);
            i += 1;
        }
        return out;
    } catch (e) {
        let pr = est.predict(Xa);
        return u.copy_list_plain(pr.data);
    }
}

/// One row of `X` as a plain list.
fn row_of(X, i: int) -> list {
    let d = X.shape[1];
    let out = list();
    let c = 0;
    while c < d {
        out.push(X.data[i * d + c]);
        c += 1;
    }
    return out;
}

/// Default feature names: `f0 .. f(d-1)`.
public fn default_names(d: int) -> list {
    let out = list();
    let i = 0;
    while i < d {
        out.push("f" + string(i));
        i += 1;
    }
    return out;
}

fn resolve_names(feature_names, d: int) -> list {
    if feature_names == null {
        return default_names(d);
    }
    if len(feature_names) != d {
        throw "explain: feature_names has " + string(len(feature_names)) +
            " entries but X has " + string(d) + " columns";
    }
    return feature_names;
}

/// An explicit `feature_names=` argument wins. When it is omitted, use the
/// names the estimator recorded while fitting from a DataFrame; otherwise
/// fall back to `f0 … f(d-1)`. A stored list of the wrong width is ignored.
fn importance_names(est, feature_names, d: int) -> list {
    if feature_names == null {
        try {
            let stored = est.feature_names_in_;
            if stored != null and len(stored) == d {
                return stored;
            }
        } catch (e) {
            // estimator without the field — use positional defaults
        }
    }
    return resolve_names(feature_names, d);
}

fn popcount(v: int) -> int {
    let n = v;
    let c = 0;
    while n > 0 {
        if n % 2 == 1 {
            c += 1;
        }
        n = n / 2;
    }
    return c;
}

fn factorial(n: int) -> float {
    let out = 1.0;
    let i = 2;
    while i <= n {
        out = out * float(i);
        i += 1;
    }
    return out;
}

/// Deterministic subsample of row indices.
fn subsample(n: int, k: int, rng) -> list {
    if k >= n {
        let all = list();
        let i = 0;
        while i < n {
            all.push(i);
            i += 1;
        }
        return all;
    }
    let perm = rng.permutation(n);
    let out = list();
    let i = 0;
    while i < k {
        out.push(perm[i]);
        i += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// global: feature importance
// ---------------------------------------------------------------------------

/// Ranked feature importance of a fitted model.
///
/// Tries `feature_importances_` first (tree ensembles), then `coef_` (linear
/// models, summed over classes for multiclass).  Returns an empty list when the
/// model exposes neither — use `permutation_importance` in that case.
public fn feature_importance(est, feature_names = null) -> list {
    let d = est.n_features_in_;
    if d <= 0 {
        throw "explain.feature_importance: the model is not fitted";
    }
    let names = importance_names(est, feature_names, d);
    let vals = list();
    let source = "none";
    try {
        let fi = est.feature_importances_;
        if fi != null {
            let i = 0;
            while i < len(fi) {
                vals.push(float(fi[i]));
                i += 1;
            }
            source = "feature_importances_";
        }
    } catch (e) {
        source = "none";
    }
    if len(vals) == 0 {
        try {
            let coef = est.coef_;
            if coef != null {
                if type_of(coef) == "list" {
                    if len(coef) > 0 and type_of(coef[0]) == "list" {
                        // multiclass: one coefficient row per class
                        let i = 0;
                        while i < d {
                            vals.push(0.0);
                            i += 1;
                        }
                        let c = 0;
                        while c < len(coef) {
                            let row = coef[c];
                            i = 0;
                            while i < d and i < len(row) {
                                vals[i] = vals[i] + abs(row[i]);
                                i += 1;
                            }
                            c += 1;
                        }
                    } else {
                        let i = 0;
                        while i < len(coef) and i < d {
                            vals.push(abs(coef[i]));
                            i += 1;
                        }
                    }
                    source = "coef_";
                }
            }
        } catch (e) {
            source = "none";
        }
    }
    if len(vals) != d {
        return list();
    }
    let order = u.argsort_floats(vals, true);
    let out = list();
    let total = 0.0;
    let i = 0;
    while i < len(vals) {
        total += vals[i];
        i += 1;
    }
    i = 0;
    while i < len(order) {
        let k = order[i];
        let share = 0.0;
        if total > 0.0 {
            share = vals[k] / total;
        }
        out.push(map("feature", names[k], "index", k, "importance", vals[k], "share", share,
                     "source", source));
        i += 1;
    }
    return out;
}

/// Permutation importance — model-agnostic, measured in score units.
///
/// Thin wrapper over `feature.permutation_importance` that adds ranked output.
public fn permutation_importance(est, X, y, scoring = null, n_repeats: int = 5,
                                random_state = null, feature_names = null) -> map {
    let rep = feat.permutation_importance(est, X, y, scoring, n_repeats, random_state);
    let d = est.n_features_in_;
    let names = importance_names(est, feature_names, d);
    let means = rep["mean"];
    let order = u.argsort_floats(means, true);
    let ranked = list();
    let i = 0;
    while i < len(order) {
        let k = order[i];
        ranked.push(map("feature", names[k], "index", k,
                        "importance", means[k], "std", rep["std"][k]));
        i += 1;
    }
    return map("mean", means, "std", rep["std"], "baseline", rep["baseline"],
               "ranked", ranked, "feature_names", names);
}

// ---------------------------------------------------------------------------
// local: SHAP (Shapley values)
// ---------------------------------------------------------------------------

/// `2**k` without relying on a power operator on integers.
fn pow2(k: int) -> int {
    let out = 1;
    let i = 0;
    while i < k {
        out = out * 2;
        i += 1;
    }
    return out;
}

/// Rows of the background set, materialised once.
fn background_rows(bg, idx: list) -> list {
    let out = list();
    let i = 0;
    while i < len(idx) {
        out.push(row_of(bg, idx[i]));
        i += 1;
    }
    return out;
}

/// Mean model output when the features in `S` come from `x` and the rest come
/// from the background sample.
fn coalition_mean(est, x: list, bgmat: list, S: list, d: int) -> float {
    let buf = list();
    let b = 0;
    while b < len(bgmat) {
        let src = bgmat[b];
        let z = list();
        let c = 0;
        while c < d {
            if S[c] {
                z.push(x[c]);
            } else {
                z.push(src[c]);
            }
            c += 1;
        }
        buf.push(z);
        b += 1;
    }
    let H = u.from_rows(buf, d);
    let pv = model_values(est, H, -1);
    let acc = 0.0;
    let q = 0;
    while q < len(pv) {
        acc += pv[q];
        q += 1;
    }
    return u.safe_div(acc, float(len(pv)));
}

/// Shapley values for one instance or a whole matrix.
///
/// Two regimes, both documented in the output as `exact`:
///
/// * `d <= max_features` — every coalition is enumerated, so the result is the
///   exact Shapley value under the interventional conditional expectation.
///   Cost: `2**d` model evaluations per row.
/// * `d > max_features` — permutation sampling: `n_samples` random orderings,
///   each contributing `f(x_{S+f}) - f(x_S)`.  Cost: `n_samples * d`
///   evaluations per row.  Unbiased but noisy.
///
/// Returns `map("values", <list of list>, "base_value", <float>,
/// "feature_names", <list>, "exact", <bool>)`.
public fn shap_values(est, X, background = null, max_features: int = 10,
                      n_samples: int = 100, random_state = null) -> map {
    let Xa = core.to_2d(X, "explain.shap_values");
    let n = Xa.shape[0];
    let d = Xa.shape[1];
    if est.n_features_in_ != d {
        throw "explain.shap_values: model expects " + string(est.n_features_in_) +
            " features but X has " + string(d);
    }
    let rng = u.random_state(random_state);
    let bg = Xa;
    if background != null {
        bg = core.to_2d(background, "explain.shap_values[background]");
    } else if n < 2 {
        // with a single row and no background the "expected value" collapses to
        // the prediction itself and every attribution becomes zero, so refuse
        // instead of returning a meaningless explanation
        throw "explain.shap_values: pass `background` when explaining fewer than 2 rows " +
              "(the baseline is otherwise estimated from X itself)";
    }
    let bgmat = background_rows(bg, subsample(bg.shape[0], 50, rng));
    let exact = d <= max_features;
    let weights = list();
    if exact {
        let fact_d = factorial(d);
        let s = 0;
        while s < d {
            weights.push(factorial(s) * factorial(d - s - 1) / fact_d);
            s += 1;
        }
    }
    let total = 1;
    if exact {
        total = pow2(d);
    }
    let values = list();
    let base_out = 0.0;
    let row = 0;
    while row < n {
        let x = row_of(Xa, row);
        let phi = list();
        let f = 0;
        while f < d {
            phi.push(0.0);
            f += 1;
        }
        let base = 0.0;
        if exact {
            // ---- exact enumeration -------------------------------------
            let preds = list();
            let mask = 0;
            while mask < total {
                let S = list();
                let c = 0;
                while c < d {
                    S.push((mask / pow2(c)) % 2 == 1);
                    c += 1;
                }
                preds.push(coalition_mean(est, x, bgmat, S, d));
                mask += 1;
            }
            base = preds[0];
            f = 0;
            while f < d {
                let contrib = 0.0;
                let sub = 0;
                while sub < total {
                    if (sub / pow2(f)) % 2 == 0 {
                        let sz = popcount(sub);
                        contrib += weights[sz] * (preds[sub + pow2(f)] - preds[sub]);
                    }
                    sub += 1;
                }
                phi[f] = contrib;
                f += 1;
            }
        } else {
            // ---- permutation sampling ----------------------------------
            let empty = list();
            let c = 0;
            while c < d {
                empty.push(false);
                c += 1;
            }
            base = coalition_mean(est, x, bgmat, empty, d);
            let reps = n_samples;
            if reps < 1 {
                reps = 1;
            }
            let r = 0;
            while r < reps {
                let perm = rng.permutation(d);
                let S = u.copy_list_plain(empty);
                let prev = base;
                let idx = 0;
                while idx < d {
                    let ff = perm[idx];
                    S[ff] = true;
                    let cur = coalition_mean(est, x, bgmat, S, d);
                    phi[ff] = phi[ff] + (cur - prev) / float(reps);
                    prev = cur;
                    idx += 1;
                }
                r += 1;
            }
        }
        values.push(phi);
        if row == 0 {
            base_out = base;
        }
        row += 1;
    }
    return map("values", values, "base_value", base_out,
               "feature_names", default_names(d), "exact", exact);
}

/// Shapley values of a single instance, as a ranked list of contributions.
public fn shap_explanation(est, x, background = null, max_features: int = 10,
                           random_state = null) -> map {
    let Xa = core.to_2d(x, "explain.shap_explanation");
    let sv = shap_values(est, Xa, background, max_features, 200, random_state);
    let vals = sv["values"][0];
    let names = sv["feature_names"];
    let order = u.argsort_floats(vals, true);
    let ranked = list();
    let i = 0;
    while i < len(order) {
        let k = order[i];
        ranked.push(map("feature", names[k], "index", k, "contribution", vals[k]));
        i += 1;
    }
    let prediction = model_values(est, Xa, -1)[0];
    return map("base_value", sv["base_value"], "prediction", prediction,
               "contributions", vals, "ranked", ranked, "exact", sv["exact"],
               "feature_names", names);
}

// ---------------------------------------------------------------------------
// local: LIME
// ---------------------------------------------------------------------------

/// Local surrogate explanation (LIME).
///
/// Samples a binary neighbourhood around `x`, weights the samples by an
/// exponential kernel on the Hamming distance, and fits a weighted ridge
/// regression of the model output on the binary mask.  The ridge coefficients
/// are the reported local importances.
public fn lime_explain(est, x, background = null, n_samples: int = 500,
                       kernel_width: float = 0.75, ridge_alpha: float = 1.0,
                       random_state = null) -> map {
    let Xa = core.to_2d(x, "explain.lime_explain");
    let d = Xa.shape[1];
    if est.n_features_in_ != d {
        throw "explain.lime_explain: model expects " + string(est.n_features_in_) +
            " features but x has " + string(d);
    }
    let rng = u.random_state(random_state);
    let xrow = row_of(Xa, 0);
    let bg = Xa;
    if background != null {
        bg = core.to_2d(background, "explain.lime_explain[background]");
    } else if Xa.shape[0] < 2 {
        // perturbing against the instance itself makes the neighbourhood
        // constant, so every coefficient would be exactly zero
        throw "explain.lime_explain: pass `background` when explaining fewer than 2 rows";
    }
    let bg_rows = subsample(bg.shape[0], 100, rng);
    // 1. sample binary masks (always include the all-ones and all-zeros cases)
    let masks = list();
    let ones = list();
    let zeros = list();
    let c = 0;
    while c < d {
        ones.push(1);
        zeros.push(0);
        c += 1;
    }
    masks.push(ones);
    masks.push(zeros);
    let k = 2;
    while k < n_samples {
        let m = list();
        c = 0;
        while c < d {
            m.push(rng.randint(2));
            c += 1;
        }
        masks.push(m);
        k += 1;
    }
    // 2. build the perturbed samples and their weights
    let Z = list();
    let weights = list();
    // LIME's width is expressed relative to sqrt(n_features) so that the
    // weights do not collapse to zero as the dimension grows
    let kk = kernel_width;
    if kk <= 0.0 {
        kk = 0.75;
    }
    kk = kk * u.pow_scalar(float(d), 0.5);
    let j = 0;
    while j < len(masks) {
        let m = masks[j];
        let src = row_of(bg, bg_rows[j % len(bg_rows)]);
        let z = list();
        let changed = 0;
        c = 0;
        while c < d {
            if m[c] == 1 {
                z.push(xrow[c]);
            } else {
                z.push(src[c]);
                changed += 1;
            }
            c += 1;
        }
        Z.push(z);
        // Hamming distance in [0, sqrt(d)]
        let dist = u.pow_scalar(float(changed), 0.5);
        let w = u.exp_clip(-(dist * dist) / (kk * kk));
        weights.push(w);
        j += 1;
    }
    let ZX = u.from_rows(Z, d);
    let fv = model_values(est, ZX, -1);
    // 3. weighted ridge regression of f on the binary mask
    //    (Z^T W Z + a I) beta = Z^T W (f - fbar)
    let fbar = 0.0;
    let wsum = 0.0;
    j = 0;
    while j < len(fv) {
        fbar += weights[j] * fv[j];
        wsum += weights[j];
        j += 1;
    }
    fbar = u.safe_div(fbar, wsum);
    let a = list();
    let i = 0;
    while i < d * d {
        a.push(0.0);
        i += 1;
    }
    let rhs = list();
    i = 0;
    while i < d {
        rhs.push(0.0);
        i += 1;
    }
    j = 0;
    while j < len(masks) {
        let m = masks[j];
        let w = weights[j];
        let yv = fv[j] - fbar;
        let r = 0;
        while r < d {
            if m[r] == 1 {
                rhs[r] = rhs[r] + w * yv;
                let cc = 0;
                while cc < d {
                    if m[cc] == 1 {
                        a[r * d + cc] = a[r * d + cc] + w;
                    }
                    cc += 1;
                }
            }
            r += 1;
        }
        j += 1;
    }
    i = 0;
    while i < d {
        a[i * d + i] = a[i * d + i] + ridge_alpha;
        i += 1;
    }
    let A = new NDArray(list(d, d), a, "float");
    let b = new NDArray(list(d, 1), rhs, "float");
    let sol = ll.solve(A, b);
    let coefs = list();
    i = 0;
    while i < d {
        coefs.push(sol.data[i]);
        i += 1;
    }
    let names = default_names(d);
    let order = u.argsort_floats(coefs, true);
    let ranked = list();
    i = 0;
    while i < len(order) {
        let idx = order[i];
        ranked.push(map("feature", names[idx], "index", idx, "contribution", coefs[idx]));
        i += 1;
    }
    return map("contributions", coefs, "ranked", ranked, "intercept", fbar,
               "prediction", model_values(est, Xa, -1)[0], "feature_names", names,
               "n_samples", len(masks), "kernel_width", kk);
}

// ---------------------------------------------------------------------------
// behavioural: partial dependence and ICE
// ---------------------------------------------------------------------------

/// Partial dependence of the model output on one feature.
///
/// `map("grid", <list>, "average", <list>, "ice", <NDArray n x grid>, "feature", <name>)`
public fn partial_dependence(est, X, feature: int, grid_size: int = 20,
                            ice: bool = true, max_ice_rows: int = 100) -> map {
    let Xa = core.to_2d(X, "explain.partial_dependence");
    let n = Xa.shape[0];
    let d = Xa.shape[1];
    if feature < 0 or feature >= d {
        throw "explain.partial_dependence: feature " + string(feature) +
            " out of range for " + string(d) + " columns";
    }
    if grid_size < 2 {
        grid_size = 2;
    }
    let lo = 1.0e300;
    let hi = -1.0e300;
    let i = 0;
    while i < n {
        let v = Xa.data[i * d + feature];
        if u.is_finite(v) {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
        i += 1;
    }
    if lo > hi {
        throw "explain.partial_dependence: feature " + string(feature) + " has no finite values";
    }
    let grid = list();
    let step = 0.0;
    if grid_size > 1 {
        step = (hi - lo) / float(grid_size - 1);
    }
    i = 0;
    while i < grid_size {
        grid.push(lo + step * float(i));
        i += 1;
    }
    let rows_used = n;
    if ice and max_ice_rows < n {
        rows_used = max_ice_rows;
    }
    let ice_data = list();
    let avg = list();
    let g = 0;
    while g < grid_size {
        // build the modified copy
        let buf = list();
        let r = 0;
        while r < rows_used {
            let zrow = list();
            let c = 0;
            while c < d {
                if c == feature {
                    zrow.push(grid[g]);
                } else {
                    zrow.push(Xa.data[r * d + c]);
                }
                c += 1;
            }
            buf.push(zrow);
            r += 1;
        }
        let Xg = u.from_rows(buf, d);
        let pv = model_values(est, Xg, -1);
        let acc = 0.0;
        r = 0;
        while r < len(pv) {
            acc += pv[r];
            ice_data.push(pv[r]);
            r += 1;
        }
        avg.push(u.safe_div(acc, float(len(pv))));
        g += 1;
    }
    let ice_mat = new NDArray(list(rows_used, grid_size), ice_data, "float");
    return map("grid", grid, "average", avg, "ice", ice_mat, "feature", feature,
               "lower", lo, "upper", hi);
}

/// Individual conditional expectation curves, one row per sample.
public fn ice_curves(est, X, feature: int, grid_size: int = 20,
                     max_curves: int = 50) -> NDArray {
    let pd = partial_dependence(est, X, feature, grid_size, true, max_curves);
    return pd["ice"];
}

/// Two-feature partial dependence surface.
public fn partial_dependence_2d(est, X, f1: int, f2: int, grid_size: int = 15) -> map {
    let Xa = core.to_2d(X, "explain.partial_dependence_2d");
    let n = Xa.shape[0];
    let d = Xa.shape[1];
    if f1 < 0 or f1 >= d or f2 < 0 or f2 >= d {
        throw "explain.partial_dependence_2d: feature index out of range";
    }
    let a = partial_dependence(est, X, f1, grid_size, false);
    let b = partial_dependence(est, X, f2, grid_size, false);
    let ga = a["grid"];
    let gb = b["grid"];
    let surface = list();
    let i = 0;
    while i < len(ga) {
        let j = 0;
        while j < len(gb) {
            let buf = list();
            let r = 0;
            let rows = n;
            if rows > 80 {
                rows = 80;
            }
            while r < rows {
                let zrow = list();
                let c = 0;
                while c < d {
                    if c == f1 {
                        zrow.push(ga[i]);
                    } else if c == f2 {
                        zrow.push(gb[j]);
                    } else {
                        zrow.push(Xa.data[r * d + c]);
                    }
                    c += 1;
                }
                buf.push(zrow);
                r += 1;
            }
            let Xg = u.from_rows(buf, d);
            let pv = model_values(est, Xg, -1);
            let acc = 0.0;
            let q = 0;
            while q < len(pv) {
                acc += pv[q];
                q += 1;
            }
            surface.push(u.safe_div(acc, float(len(pv))));
            j += 1;
        }
        i += 1;
    }
    return map("grid_x", ga, "grid_y", gb, "surface", surface,
               "shape", list(len(ga), len(gb)), "features", list(f1, f2));
}

// ---------------------------------------------------------------------------
// behavioural: decision boundary
// ---------------------------------------------------------------------------

/// Prediction labels on a 2-D grid — useful for plotting a decision boundary.
public fn decision_boundary_2d(est, X, features = null, resolution: int = 40) -> map {
    let Xa = core.to_2d(X, "explain.decision_boundary_2d");
    let d = Xa.shape[1];
    let f1 = 0;
    let f2 = 1;
    if features != null {
        f1 = int(features[0]);
        f2 = int(features[1]);
    }
    if f2 >= d {
        throw "explain.decision_boundary_2d: need at least 2 columns (use `features` to pick another pair)";
    }
    if resolution < 2 {
        resolution = 2;
    }
    let a = partial_dependence(est, X, f1, resolution, false);
    let b = partial_dependence(est, X, f2, resolution, false);
    let ga = a["grid"];
    let gb = b["grid"];
    let n = Xa.shape[0];
    let rows = n;
    if rows > 200 {
        rows = 200;
    }
    let labels = list();
    let i = 0;
    while i < len(ga) {
        let j = 0;
        while j < len(gb) {
            let buf = list();
            let r = 0;
            while r < rows {
                let zrow = list();
                let c = 0;
                while c < d {
                    if c == f1 {
                        zrow.push(ga[i]);
                    } else if c == f2 {
                        zrow.push(gb[j]);
                    } else {
                        zrow.push(Xa.data[r * d + c]);
                    }
                    c += 1;
                }
                buf.push(zrow);
                r += 1;
            }
            let Xg = u.from_rows(buf, d);
            let pv = est.predict(Xg);
            // majority vote over the background rows gives the cell label
            let tally = map();
            let best = 0.0;
            let bestc = 0;
            let q = 0;
            while q < len(pv.data) {
                let key = string(pv.data[q]);
                let cur = 0;
                if tally.has(key) {
                    cur = tally[key];
                }
                tally[key] = cur + 1;
                if tally[key] > bestc {
                    bestc = tally[key];
                    best = pv.data[q];
                }
                q += 1;
            }
            labels.push(best);
            j += 1;
        }
        i += 1;
    }
    return map("grid_x", ga, "grid_y", gb, "labels", labels,
               "shape", list(len(ga), len(gb)), "features", list(f1, f2));
}

// ---------------------------------------------------------------------------
// local: linear feature contribution
// ---------------------------------------------------------------------------

/// Exact per-instance contribution for linear models: `coef * x` (centred).
///
/// Returns `null` when the model has no `coef_`.
public fn feature_contribution(est, x, feature_names = null) -> any {
    let Xa = core.to_2d(x, "explain.feature_contribution");
    let d = Xa.shape[1];
    let coef = null;
    try {
        coef = est.coef_;
    } catch (e) {
        return null;
    }
    if coef == null {
        return null;
    }
    let row = row_of(Xa, 0);
    let vals = list();
    let cls = -1;
    if type_of(coef) == "list" and len(coef) > 0 and type_of(coef[0]) == "list" {
        // multiclass: use the predicted class
        let p = est.predict(Xa);
        cls = int(p.data[0]);
        let prow = coef[cls];
        let i = 0;
        while i < d {
            vals.push(prow[i] * row[i]);
            i += 1;
        }
    } else {
        let i = 0;
        while i < len(coef) and i < d {
            vals.push(coef[i] * row[i]);
            i += 1;
        }
    }
    if len(vals) != d {
        // a placeholder `coef_` (e.g. on a tree) carries no per-feature weights
        return null;
    }
    let names = resolve_names(feature_names, d);
    let order = u.argsort_floats(vals, true);
    let ranked = list();
    let i = 0;
    while i < len(order) {
        let k = order[i];
        ranked.push(map("feature", names[k], "index", k, "contribution", vals[k]));
        i += 1;
    }
    let base = 0.0;
    try {
        base = float(est.intercept_);
    } catch (e) {
        base = 0.0;
    }
    return map("contributions", vals, "ranked", ranked, "intercept", base,
               "class_index", cls, "feature_names", names);
}

// ---------------------------------------------------------------------------
// unified entry point + inspection
// ---------------------------------------------------------------------------

/// Explain one prediction, choosing the best method for the model.
///
/// Exact Shapley values are used when the model has at most `max_features`
/// inputs, otherwise LIME; linear models with a `coef_` use the exact
/// contribution decomposition when `prefer_linear` is true.
public fn explain_prediction(est, x, background = null, max_features: int = 10,
                            prefer_linear: bool = true, random_state = null) -> map {
    let Xa = core.to_2d(x, "explain.explain_prediction");
    let d = Xa.shape[1];
    if prefer_linear {
        let fc = feature_contribution(est, Xa);
        if fc != null {
            return map("method", "linear", "result", fc, "n_features", d);
        }
    }
    if d <= max_features {
        return map("method", "shap", "result",
                   shap_explanation(est, Xa, background, max_features, random_state),
                   "n_features", d);
    }
    return map("method", "lime", "result",
               lime_explain(est, Xa, background, 500, 0.75, 1.0, random_state),
               "n_features", d);
}

/// Structural report about a fitted model — no data needed.
public fn model_inspection(est) -> map {
    let out = map(
        "kind", est.kind(),
        "fitted", est.is_fitted(),
        "params", est.get_params(),
        "n_features_in_", est.n_features_in_,
        "n_iter_", est.n_iter_,
        "converged_", est.converged_
    );
    try {
        let fi = est.feature_importances_;
        if fi != null {
            out["has_feature_importances"] = true;
            out["n_importances"] = len(fi);
        }
    } catch (e) {
        out["has_feature_importances"] = false;
    }
    try {
        let c = est.coef_;
        let usable = false;
        if c != null {
            if type_of(c) == "list" {
                usable = len(c) > 0;
            } else {
                usable = true;
            }
        }
        out["has_coef"] = usable;
    } catch (e) {
        out["has_coef"] = false;
    }
    try {
        let b = est.intercept_;
        out["has_intercept"] = b != null;
    } catch (e) {
        out["has_intercept"] = false;
    }
    try {
        let cl = est.classes_;
        if cl != null {
            out["classes"] = cl;
        }
    } catch (e) {
        out["classes"] = null;
    }
    return out;
}

/// Compare the explanations produced by SHAP and LIME on the same instance.
///
/// Divergence between the two rankings is the honest signal that the local
/// explanation is not trustworthy.
public fn compare_local_methods(est, x, background = null, random_state = null) -> map {
    let Xa = core.to_2d(x, "explain.compare_local_methods");
    let d = Xa.shape[1];
    let shap = null;
    if d <= 10 {
        shap = shap_explanation(est, Xa, background, 10, random_state);
    }
    let lime = lime_explain(est, Xa, background, 500, 0.75, 1.0, random_state);
    let rows = list();
    let i = 0;
    while i < d {
        let s = 0.0;
        if shap != null {
            s = shap["contributions"][i];
        }
        rows.push(map("feature", "f" + string(i), "index", i,
                      "shap", s, "lime", lime["contributions"][i]));
        i += 1;
    }
    return map("shap", shap, "lime", lime, "rows", rows,
               "prediction", lime["prediction"]);
}
