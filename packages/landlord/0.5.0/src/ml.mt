// ml.mt — the modelling layer: splitting, scaling, regression, clustering,
// dimensionality reduction and evaluation.
//
// This is the part a data scientist reaches for after the cleaning is done:
//
//   let split = ml.train_test_split(X, y, 0.25, 42, true).unwrap();
//   let sc    = ml.standardize(split["X_train"]).unwrap();
//   let model = ml.ols(sc["X"], split["y_train"], true).unwrap();
//   println(model["r2"]);
//
// Conventions:
//   * X is a 2-D array (rows = observations, columns = features)
//   * y is a 1-D array (regression targets or integer class labels)
//   * every function returns ok(map(...)) / err(string) so failures are
//     values, not crashes
//   * randomness always goes through a seed and restores the caller's RNG
//     state, so a script's other random draws are unaffected

import "core" as core;
import { NDArray } from "core";
import "mathf" as mf;
import "ops" as op;
import "indexing" as ix;
import "manip" as mn;
import "linalg" as la;
import "stats" as st;
import "rand" as rnd;
import "distributions" as dz;

// ---------------------------------------------------------------------------
// data splitting
// ---------------------------------------------------------------------------

fn check_xy(who: string, X, y) {
    core.check_array_pub(who, X);
    core.check_array_pub(who, y);
    if len(X.shape) != 2 {
        throw who + ": X must be 2-D (rows x features)";
    }
    if len(y.shape) != 1 {
        throw who + ": y must be 1-D";
    }
    if X.shape[0] != y.shape[0] {
        throw who + ": X has " + string(X.shape[0]) + " rows but y has " + string(y.shape[0]);
    }
}

/// Split (X, y) into train/test sets.
///
/// test_size is a fraction when 0 < test_size < 1, otherwise an absolute
/// count. `seed` makes the shuffle reproducible and the caller's RNG stream
/// is restored afterwards.
public fn train_test_split(X, y, test_size = 0.2, seed: int = 0, shuffle: bool = true) {
    check_xy("train_test_split", X, y);
    let n = X.shape[0];
    if n < 2 {
        return err("train_test_split: need at least two observations");
    }
    let n_test = 0;
    if test_size < 1.0 {
        n_test = int(mf.m_round(float(n) * test_size));
    } else {
        n_test = int(test_size);
    }
    if n_test < 1 {
        n_test = 1;
    }
    if n_test >= n {
        return err("train_test_split: test set would consume every row");
    }
    let order = list();
    let i = 0;
    while i < n {
        order.push(i);
        i += 1;
    }
    if shuffle {
        let saved = rnd.get_state();
        rnd.set_seed(seed);
        let perm = rnd.permutation(n);
        rnd.set_state(saved);
        order = core.copy_list(perm.data);
    }
    let test_idx = list();
    let train_idx = list();
    i = 0;
    while i < n {
        if i < n_test {
            test_idx.push(order[i]);
        } else {
            train_idx.push(order[i]);
        }
        i += 1;
    }
    return ok(map(
        "X_train", ix.take_axis(X, train_idx, 0),
        "X_test", ix.take_axis(X, test_idx, 0),
        "y_train", ix.take_axis(y, train_idx, 0),
        "y_test", ix.take_axis(y, test_idx, 0),
        "idx_train", new NDArray(list(len(train_idx)), train_idx, "int"),
        "idx_test", new NDArray(list(len(test_idx)), test_idx, "int")
    ));
}

// ---------------------------------------------------------------------------
// feature scaling
// ---------------------------------------------------------------------------

/// Column-wise standardization (z-scores, population std).
/// Returns ok(map("X", scaled, "mean", column means, "std", column stds)).
public fn standardize(X) {
    core.check_array_pub("standardize", X);
    if len(X.shape) != 2 {
        throw "standardize: X must be 2-D";
    }
    let mu = st.mean(X, 0);
    let sd = st.std(X, 0, 0);
    return ok(map(
        "X", apply_scaler(X, mu, sd),
        "mean", mu,
        "std", sd
    ));
}

/// Apply a fitted standardization (constant columns map to 0).
public fn apply_scaler(X, mean, std) {
    core.check_array_pub("apply_scaler", X);
    core.check_array_pub("apply_scaler", mean);
    core.check_array_pub("apply_scaler", std);
    let safe = mn.where(op.greater(std, 0.0), std, 1.0);
    return op.divide(op.subtract(X, mean), safe);
}

/// Column-wise min-max scaling to [0, 1] (constant columns map to 0).
public fn minmax_scale(X) {
    core.check_array_pub("minmax_scale", X);
    if len(X.shape) != 2 {
        throw "minmax_scale: X must be 2-D";
    }
    let lo = st.min(X, 0);
    let hi = st.max(X, 0);
    return ok(map(
        "X", apply_minmax(X, lo, hi),
        "min", lo,
        "max", hi
    ));
}

/// Apply a fitted min-max scaling.
public fn apply_minmax(X, lo, hi) {
    core.check_array_pub("apply_minmax", X);
    let span = op.subtract(hi, lo);
    let safe = mn.where(op.greater(span, 0.0), span, 1.0);
    let scaled = op.divide(op.subtract(X, lo), safe);
    return mn.where(op.greater(span, 0.0), scaled, 0.0);
}

/// One-hot encode integer class labels into an (n x k) float matrix.
/// k defaults to max(label) + 1.
public fn one_hot(labels, k = null) {
    core.check_array_pub("one_hot", labels);
    if len(labels.shape) != 1 {
        throw "one_hot: labels must be 1-D";
    }
    let n = labels.shape[0];
    let classes = k;
    let i = 0;
    if classes == null {
        let top = -1;
        while i < n {
            let v = int(labels.data[i]);
            if v > top {
                top = v;
            }
            i += 1;
        }
        classes = top + 1;
    }
    if classes <= 0 {
        return err("one_hot: need at least one class");
    }
    let data = list();
    let z = 0;
    while z < n * classes {
        data.push(0.0);
        z += 1;
    }
    i = 0;
    while i < n {
        let v = int(labels.data[i]);
        if v < 0 {
            return err("one_hot: negative label at row " + string(i));
        }
        if v >= classes {
            return err("one_hot: label " + string(v) + " exceeds k = " + string(classes));
        }
        data[i * classes + v] = 1.0;
        i += 1;
    }
    return ok(new NDArray(list(n, classes), data, "float"));
}

// ---------------------------------------------------------------------------
// activation functions
// ---------------------------------------------------------------------------

/// Logistic sigmoid, elementwise.
public fn sigmoid(a) {
    core.check_array_pub("sigmoid", a);
    let data = list();
    let i = 0;
    while i < len(a.data) {
        let x = core.to_float_safe(a.data[i]);
        let v = 0.0;
        if x >= 0.0 {
            v = 1.0 / (1.0 + mf.m_exp(-x));
        } else {
            let e = mf.m_exp(x);
            v = e / (1.0 + e);
        }
        data.push(v);
        i += 1;
    }
    return new NDArray(core.copy_list(a.shape), data, "float");
}

/// log(sum(exp(x))) computed without overflow.
public fn logsumexp(a) {
    core.check_array_pub("logsumexp", a);
    let mx = st.max(a, null);
    if mx == -inf() {
        return -inf();
    }
    let acc = 0.0;
    let i = 0;
    while i < len(a.data) {
        acc += mf.m_exp(core.to_float_safe(a.data[i]) - mx);
        i += 1;
    }
    return mx + mf.m_ln(acc);
}

/// Softmax over a 1-D array (numerically stable).
public fn softmax(a) {
    core.check_array_pub("softmax", a);
    if len(a.shape) != 1 {
        throw "softmax: requires a 1-D array";
    }
    let mx = st.max(a, null);
    let data = list();
    let total = 0.0;
    let i = 0;
    while i < len(a.data) {
        let e = mf.m_exp(core.to_float_safe(a.data[i]) - mx);
        data.push(e);
        total += e;
        i += 1;
    }
    if total == 0.0 {
        return err("softmax: all exponentials underflowed");
    }
    let i2 = 0;
    while i2 < len(data) {
        data[i2] = data[i2] / total;
        i2 += 1;
    }
    return ok(new NDArray(list(len(data)), data, "float"));
}

// ---------------------------------------------------------------------------
// regression
// ---------------------------------------------------------------------------

// Prepend a column of ones to a design matrix.
fn add_ones(X) {
    let n = X.shape[0];
    let p = X.shape[1];
    let data = list();
    let i = 0;
    while i < n {
        data.push(1.0);
        let j = 0;
        while j < p {
            data.push(core.to_float_safe(X.data[i * p + j]));
            j += 1;
        }
        i += 1;
    }
    return new NDArray(list(n, p + 1), data, "float");
}

/// Ordinary least squares with full inference.
///
/// Returns ok(map("params","coef","intercept","se","t","p","r2","adj_r2",
/// "rmse","resid","n","df_resid","sigma")). `params` includes the intercept
/// (first) when add_intercept is true; `coef` never does.
public fn ols(X, y, add_intercept: bool = true) {
    check_xy("ols", X, y);
    let n = X.shape[0];
    let design = X;
    if add_intercept {
        design = add_ones(X);
    }
    let p = design.shape[1];
    if n <= p {
        return err("ols: need more observations (" + string(n) + ") than parameters (" + string(p) + ")");
    }
    let fit = la.lstsq(design, y);
    if fit.is_err() {
        return fit;
    }
    let beta = fit.unwrap()["x"];
    let pred = la.matmul(design, beta);
    let resid = op.subtract(y, pred);
    let sse = st.sum(op.multiply(resid, resid), null);
    let ybar = st.mean(y, null);
    let dev = op.subtract(y, ybar);
    let sst = st.sum(op.multiply(dev, dev), null);
    let df_resid = n - p;
    let sigma2 = sse / float(df_resid);
    let r2 = nan();
    if sst > 0.0 {
        r2 = 1.0 - sse / sst;
    }
    let adj = nan();
    if sst > 0.0 {
        adj = 1.0 - (1.0 - r2) * float(n - 1) / float(df_resid);
    }
    // standard errors: sigma^2 * (X'X)^-1
    let xt = design.transpose();
    let xtx = la.matmul(xt, design);
    let inv = null;
    try {
        inv = la.inv(xtx);
    } catch (_e) {
        inv = null;
    }
    let se_data = list();
    let t_data = list();
    let p_data = list();
    let i = 0;
    while i < p {
        se_data.push(nan());
        t_data.push(nan());
        p_data.push(nan());
        i += 1;
    }
    if inv != null {
        i = 0;
        while i < p {
            let v = inv.data[i * p + i] * sigma2;
            if v > 0.0 {
                let s = mf.m_sqrt(v);
                se_data[i] = s;
                let tj = beta.data[i] / s;
                t_data[i] = tj;
                p_data[i] = dz.p_t(tj, float(df_resid));
            }
            i += 1;
        }
    }
    let coef = list();
    let start = 0;
    if add_intercept {
        start = 1;
    }
    i = start;
    while i < p {
        coef.push(beta.data[i]);
        i += 1;
    }
    let intercept = null;
    if add_intercept {
        intercept = beta.data[0];
    }
    return ok(map(
        "params", beta,
        "coef", new NDArray(list(len(coef)), coef, "float"),
        "intercept", intercept,
        "se", new NDArray(list(p), se_data, "float"),
        "t", new NDArray(list(p), t_data, "float"),
        "p", new NDArray(list(p), p_data, "float"),
        "r2", r2,
        "adj_r2", adj,
        "rmse", mf.m_sqrt(sse / float(n)),
        "resid", resid,
        "n", n,
        "df_resid", df_resid,
        "sigma", mf.m_sqrt(sigma2)
    ));
}

/// Ridge regression (L2 penalty, intercept unpenalized).
/// Returns ok(map("params","coef","intercept","r2","rmse")).
public fn ridge(X, y, alpha: float = 1.0, add_intercept: bool = true) {
    check_xy("ridge", X, y);
    if alpha < 0.0 {
        throw "ridge: alpha must be non-negative";
    }
    let n = X.shape[0];
    let design = X;
    if add_intercept {
        design = add_ones(X);
    }
    let p = design.shape[1];
    let xt = design.transpose();
    let xtx = la.matmul(xt, design);
    // add alpha on the diagonal, skipping the intercept term
    let start = 0;
    if add_intercept {
        start = 1;
    }
    let i = start;
    while i < p {
        xtx.data[i * p + i] += alpha;
        i += 1;
    }
    let xty = la.matmul(xt, y);
    let beta = null;
    try {
        beta = la.solve(xtx, xty);
    } catch (_e) {
        return err("ridge: system is singular (try a larger alpha)");
    }
    let pred = la.matmul(design, beta);
    let resid = op.subtract(y, pred);
    let sse = st.sum(op.multiply(resid, resid), null);
    let ybar = st.mean(y, null);
    let dev = op.subtract(y, ybar);
    let sst = st.sum(op.multiply(dev, dev), null);
    let r2 = nan();
    if sst > 0.0 {
        r2 = 1.0 - sse / sst;
    }
    let coef = list();
    i = start;
    while i < p {
        coef.push(beta.data[i]);
        i += 1;
    }
    let intercept = null;
    if add_intercept {
        intercept = beta.data[0];
    }
    return ok(map(
        "params", beta,
        "coef", new NDArray(list(len(coef)), coef, "float"),
        "intercept", intercept,
        "r2", r2,
        "rmse", mf.m_sqrt(sse / float(n))
    ));
}

// ---------------------------------------------------------------------------
// principal component analysis
// ---------------------------------------------------------------------------

/// PCA via SVD on the centred data.
///
/// Returns ok(map("components","explained_variance","explained_ratio",
/// "singular_values","mean","transformed","n_components")).
/// `components` is (k x features): each ROW is a loading vector.
public fn pca(X, k = null) {
    core.check_array_pub("pca", X);
    if len(X.shape) != 2 {
        throw "pca: X must be 2-D";
    }
    let n = X.shape[0];
    let p = X.shape[1];
    if n < 2 {
        return err("pca: need at least two observations");
    }
    let mu = st.mean(X, 0);
    let centered = op.subtract(X, mu);
    let sv = la.svd(centered);
    if sv.is_err() {
        return sv;
    }
    let f = sv.unwrap();
    let s = f["s"];
    let vt = f["vt"];
    let total = len(s.data);
    let kk = k;
    if kk == null {
        kk = total;
    }
    if kk <= 0 {
        return err("pca: k must be positive");
    }
    if kk > total {
        kk = total;
    }
    let components = ix.slice(vt, list(list(0, kk), null));
    // explained variance = s^2 / (n - 1)
    let var_data = list();
    let var_total = 0.0;
    let i = 0;
    while i < total {
        let v = s.data[i] * s.data[i] / float(n - 1);
        var_data.push(v);
        var_total += v;
        i += 1;
    }
    let ratio = list();
    i = 0;
    while i < kk {
        if var_total > 0.0 {
            ratio.push(var_data[i] / var_total);
        } else {
            ratio.push(0.0);
        }
        i += 1;
    }
    let ev = list();
    i = 0;
    while i < kk {
        ev.push(var_data[i]);
        i += 1;
    }
    let transformed = la.matmul(centered, components.transpose());
    return ok(map(
        "components", components,
        "explained_variance", new NDArray(list(kk), ev, "float"),
        "explained_ratio", new NDArray(list(kk), ratio, "float"),
        "singular_values", s,
        "mean", mu,
        "transformed", transformed,
        "n_components", kk
    ));
}

// ---------------------------------------------------------------------------
// k-means clustering
// ---------------------------------------------------------------------------

fn sq_dist(X, i: int, c: list, p: int) -> float {
    let acc = 0.0;
    let j = 0;
    while j < p {
        let d = core.to_float_safe(X.data[i * p + j]) - c[j];
        acc += d * d;
        j += 1;
    }
    return acc;
}

fn row_of(X, i: int, p: int) -> list {
    let out = list();
    let j = 0;
    while j < p {
        out.push(core.to_float_safe(X.data[i * p + j]));
        j += 1;
    }
    return out;
}

/// k-means clustering with k-means++ seeding.
///
/// Returns ok(map("labels","centroids","inertia","iterations","n_iter")).
/// Deterministic for a given seed; the caller's RNG state is restored.
public fn kmeans(X, k: int, iters: int = 100, seed: int = 0, tol: float = 1.0e-8) {
    core.check_array_pub("kmeans", X);
    if len(X.shape) != 2 {
        throw "kmeans: X must be 2-D";
    }
    let n = X.shape[0];
    let p = X.shape[1];
    if k <= 0 {
        return err("kmeans: k must be positive");
    }
    if k > n {
        return err("kmeans: k (" + string(k) + ") exceeds the number of rows (" + string(n) + ")");
    }
    let saved = rnd.get_state();
    rnd.set_seed(seed);
    // --- k-means++ seeding -------------------------------------------------
    let centroids = list();
    let first = rnd.randint(0, n - 1);
    centroids.push(row_of(X, first, p));
    let chosen = 1;
    while chosen < k {
        let dists = list();
        let total = 0.0;
        let i = 0;
        while i < n {
            let best = inf();
            let c = 0;
            while c < len(centroids) {
                let d = sq_dist(X, i, centroids[c], p);
                if d < best {
                    best = d;
                }
                c += 1;
            }
            dists.push(best);
            total += best;
            i += 1;
        }
        let pick = 0;
        if total > 0.0 {
            let target = rnd.rand() * total;
            let acc = 0.0;
            i = 0;
            while i < n {
                acc += dists[i];
                if acc >= target {
                    pick = i;
                    break;
                }
                i += 1;
            }
        } else {
            pick = chosen % n;
        }
        centroids.push(row_of(X, pick, p));
        chosen += 1;
    }
    rnd.set_state(saved);
    // --- Lloyd iterations --------------------------------------------------
    let labels = list();
    let i2 = 0;
    while i2 < n {
        labels.push(0);
        i2 += 1;
    }
    let iter = 0;
    let moved = true;
    while iter < iters {
        if not moved {
            break;
        }
        moved = false;
        // assign
        let i = 0;
        while i < n {
            let best = inf();
            let best_c = 0;
            let c = 0;
            while c < len(centroids) {
                let d = sq_dist(X, i, centroids[c], p);
                if d < best {
                    best = d;
                    best_c = c;
                }
                c += 1;
            }
            if labels[i] != best_c {
                labels[i] = best_c;
                moved = true;
            }
            i += 1;
        }
        // update
        let sums = list();
        let counts = list();
        let c2 = 0;
        while c2 < k {
            let row = list();
            let j = 0;
            while j < p {
                row.push(0.0);
                j += 1;
            }
            sums.push(row);
            counts.push(0);
            c2 += 1;
        }
        i = 0;
        while i < n {
            let lab = labels[i];
            counts[lab] += 1;
            let j = 0;
            while j < p {
                sums[lab][j] += core.to_float_safe(X.data[i * p + j]);
                j += 1;
            }
            i += 1;
        }
        let shift = 0.0;
        c2 = 0;
        while c2 < k {
            if counts[c2] > 0 {
                let j = 0;
                while j < p {
                    let nv = sums[c2][j] / float(counts[c2]);
                    let d = nv - centroids[c2][j];
                    shift += d * d;
                    centroids[c2][j] = nv;
                    j += 1;
                }
            }
            c2 += 1;
        }
        iter += 1;
        if shift <= tol * tol {
            break;
        }
    }
    // --- inertia -----------------------------------------------------------
    let inertia = 0.0;
    let i3 = 0;
    while i3 < n {
        inertia += sq_dist(X, i3, centroids[labels[i3]], p);
        i3 += 1;
    }
    let cdata = list();
    let c = 0;
    while c < k {
        let j = 0;
        while j < p {
            cdata.push(centroids[c][j]);
            j += 1;
        }
        c += 1;
    }
    return ok(map(
        "labels", new NDArray(list(n), labels, "int"),
        "centroids", new NDArray(list(k, p), cdata, "float"),
        "inertia", inertia,
        "iterations", iter
    ));
}

// ---------------------------------------------------------------------------
// regression metrics
// ---------------------------------------------------------------------------

/// Mean squared error.
public fn mse(y_true, y_pred) -> float {
    core.check_array_pub("mse", y_true);
    core.check_array_pub("mse", y_pred);
    if y_true.size() != y_pred.size() {
        throw "mse: arrays must have the same size";
    }
    let acc = 0.0;
    let i = 0;
    while i < len(y_true.data) {
        let d = core.to_float_safe(y_true.data[i]) - core.to_float_safe(y_pred.data[i]);
        acc += d * d;
        i += 1;
    }
    return acc / float(len(y_true.data));
}

/// Root mean squared error.
public fn rmse(y_true, y_pred) -> float {
    return mf.m_sqrt(mse(y_true, y_pred));
}

/// Mean absolute error.
public fn mae(y_true, y_pred) -> float {
    core.check_array_pub("mae", y_true);
    core.check_array_pub("mae", y_pred);
    if y_true.size() != y_pred.size() {
        throw "mae: arrays must have the same size";
    }
    let acc = 0.0;
    let i = 0;
    while i < len(y_true.data) {
        let d = core.to_float_safe(y_true.data[i]) - core.to_float_safe(y_pred.data[i]);
        acc += mf.m_abs(d);
        i += 1;
    }
    return acc / float(len(y_true.data));
}

/// Coefficient of determination R^2 (nan when y_true is constant).
public fn r2_score(y_true, y_pred) -> float {
    core.check_array_pub("r2_score", y_true);
    core.check_array_pub("r2_score", y_pred);
    if y_true.size() != y_pred.size() {
        throw "r2_score: arrays must have the same size";
    }
    let n = len(y_true.data);
    let mean_t = st.mean(y_true, null);
    let sse = 0.0;
    let sst = 0.0;
    let i = 0;
    while i < n {
        let t = core.to_float_safe(y_true.data[i]);
        let p = core.to_float_safe(y_pred.data[i]);
        let d = t - p;
        let dev = t - mean_t;
        sse += d * d;
        sst += dev * dev;
        i += 1;
    }
    if sst == 0.0 {
        return nan();
    }
    return 1.0 - sse / sst;
}

/// Mean absolute percentage error (in percent). Zeros in y_true are skipped.
public fn mape(y_true, y_pred) -> float {
    core.check_array_pub("mape", y_true);
    core.check_array_pub("mape", y_pred);
    if y_true.size() != y_pred.size() {
        throw "mape: arrays must have the same size";
    }
    let acc = 0.0;
    let used = 0;
    let i = 0;
    while i < len(y_true.data) {
        let t = core.to_float_safe(y_true.data[i]);
        if t != 0.0 {
            let p = core.to_float_safe(y_pred.data[i]);
            acc += mf.m_abs((t - p) / t);
            used += 1;
        }
        i += 1;
    }
    if used == 0 {
        return nan();
    }
    return 100.0 * acc / float(used);
}

// ---------------------------------------------------------------------------
// classification metrics
// ---------------------------------------------------------------------------

/// Fraction of exactly matching labels.
public fn accuracy(y_true, y_pred) -> float {
    core.check_array_pub("accuracy", y_true);
    core.check_array_pub("accuracy", y_pred);
    if y_true.size() != y_pred.size() {
        throw "accuracy: arrays must have the same size";
    }
    let hit = 0;
    let i = 0;
    while i < len(y_true.data) {
        if int(y_true.data[i]) == int(y_pred.data[i]) {
            hit += 1;
        }
        i += 1;
    }
    return float(hit) / float(len(y_true.data));
}

/// Confusion matrix (rows = true class, columns = predicted class).
public fn confusion_matrix(y_true, y_pred, k = null) {
    core.check_array_pub("confusion_matrix", y_true);
    core.check_array_pub("confusion_matrix", y_pred);
    if y_true.size() != y_pred.size() {
        throw "confusion_matrix: arrays must have the same size";
    }
    let n = len(y_true.data);
    let classes = k;
    if classes == null {
        let top = -1;
        let i = 0;
        while i < n {
            let a = int(y_true.data[i]);
            let b = int(y_pred.data[i]);
            if a > top {
                top = a;
            }
            if b > top {
                top = b;
            }
            i += 1;
        }
        classes = top + 1;
    }
    if classes <= 0 {
        return err("confusion_matrix: need at least one class");
    }
    let data = list();
    let z = 0;
    while z < classes * classes {
        data.push(0);
        z += 1;
    }
    let i = 0;
    while i < n {
        let a = int(y_true.data[i]);
        let b = int(y_pred.data[i]);
        if a < 0 {
            return err("confusion_matrix: negative label");
        }
        if b < 0 {
            return err("confusion_matrix: negative label");
        }
        if a >= classes {
            return err("confusion_matrix: label " + string(a) + " exceeds k");
        }
        if b >= classes {
            return err("confusion_matrix: label " + string(b) + " exceeds k");
        }
        data[a * classes + b] += 1;
        i += 1;
    }
    return ok(new NDArray(list(classes, classes), data, "int"));
}

/// Per-class precision, recall, F1 and support, plus macro/weighted means.
/// Returns ok(map("precision","recall","f1","support","macro_f1",
/// "weighted_f1","accuracy","confusion")).
public fn classification_report(y_true, y_pred, k = null) {
    let cm = confusion_matrix(y_true, y_pred, k);
    if cm.is_err() {
        return cm;
    }
    let conf = cm.unwrap();
    let classes = conf.shape[0];
    let prec = list();
    let rec = list();
    let f1 = list();
    let support = list();
    let c = 0;
    while c < classes {
        let tp = float(conf.data[c * classes + c]);
        let row_sum = 0.0;
        let col_sum = 0.0;
        let j = 0;
        while j < classes {
            row_sum += float(conf.data[c * classes + j]);
            col_sum += float(conf.data[j * classes + c]);
            j += 1;
        }
        let p = nan();
        let r = nan();
        if col_sum > 0.0 {
            p = tp / col_sum;
        }
        if row_sum > 0.0 {
            r = tp / row_sum;
        }
        let f = nan();
        if not is_nan(p) {
            if not is_nan(r) {
                if p + r > 0.0 {
                    f = 2.0 * p * r / (p + r);
                } else {
                    f = 0.0;
                }
            }
        }
        prec.push(p);
        rec.push(r);
        f1.push(f);
        support.push(int(row_sum));
        c += 1;
    }
    let macro = 0.0;
    let macro_n = 0;
    let weighted = 0.0;
    let total = 0.0;
    c = 0;
    while c < classes {
        if not is_nan(f1[c]) {
            macro += f1[c];
            macro_n += 1;
        }
        let s = float(support[c]);
        if not is_nan(f1[c]) {
            weighted += f1[c] * s;
        }
        total += s;
        c += 1;
    }
    let macro_f1 = nan();
    if macro_n > 0 {
        macro_f1 = macro / float(macro_n);
    }
    let weighted_f1 = nan();
    if total > 0.0 {
        weighted_f1 = weighted / total;
    }
    return ok(map(
        "precision", new NDArray(list(classes), prec, "float"),
        "recall", new NDArray(list(classes), rec, "float"),
        "f1", new NDArray(list(classes), f1, "float"),
        "support", new NDArray(list(classes), support, "int"),
        "macro_f1", macro_f1,
        "weighted_f1", weighted_f1,
        "accuracy", accuracy(y_true, y_pred),
        "confusion", conf
    ));
}

// ---------------------------------------------------------------------------
// regression diagnostics
// ---------------------------------------------------------------------------

/// Variance inflation factors for each column of a design matrix.
/// VIF_j = 1 / (1 - R^2_j) where R^2_j comes from regressing column j on the
/// others. Values above ~10 signal serious multicollinearity.
public fn vif(X) {
    core.check_array_pub("vif", X);
    if len(X.shape) != 2 {
        throw "vif: X must be 2-D";
    }
    let n = X.shape[0];
    let p = X.shape[1];
    if p < 2 {
        return new NDArray(list(p), list(1.0), "float");
    }
    let out = list();
    let j = 0;
    while j < p {
        let others = list();
        let k = 0;
        while k < p {
            if k != j {
                others.push(k);
            }
            k += 1;
        }
        let Xo = ix.take_axis(X, others, 1);
        let colj = ix.take_axis(X, list(j), 1);
        let yv = new NDArray(list(n), core.copy_list(colj.data), "float");
        let fit = ols(Xo, yv, true);
        if fit.is_err() {
            out.push(inf());
        } else {
            let r2 = fit.unwrap()["r2"];
            if is_nan(r2) {
                out.push(inf());
            } elif r2 >= 1.0 {
                out.push(inf());
            } else {
                out.push(1.0 / (1.0 - r2));
            }
        }
        j += 1;
    }
    return new NDArray(list(p), out, "float");
}

/// Durbin-Watson statistic for residual autocorrelation.
/// ~2 means no autocorrelation, near 0 positive, near 4 negative.
public fn durbin_watson(resid) {
    core.check_array_pub("durbin_watson", resid);
    if len(resid.shape) != 1 {
        throw "durbin_watson: residuals must be 1-D";
    }
    let n = resid.shape[0];
    if n < 2 {
        return nan();
    }
    let num = 0.0;
    let den = 0.0;
    let i = 0;
    while i < n {
        let e = core.to_float_safe(resid.data[i]);
        den += e * e;
        if i > 0 {
            let d = e - core.to_float_safe(resid.data[i - 1]);
            num += d * d;
        }
        i += 1;
    }
    if den == 0.0 {
        return nan();
    }
    return num / den;
}

/// Confidence intervals for the coefficients of a fitted ols()/ridge() model.
/// Returns ok(map("lo","hi","t_crit","level")) aligned with model["params"].
public fn coef_ci(model, level: float = 0.95) {
    if type_of(model) != "map" {
        return err("coef_ci: pass the map returned by ols()");
    }
    if not model.has("params") {
        return err("coef_ci: model has no 'params'");
    }
    if not model.has("se") {
        return err("coef_ci: model has no 'se' (ridge has no standard errors)");
    }
    let params = model["params"];
    let se = model["se"];
    let df = model["df_resid"];
    if df <= 0 {
        return err("coef_ci: no residual degrees of freedom");
    }
    let tcrit = dz.t_ppf(0.5 + level / 2.0, float(df));
    let lo = list();
    let hi = list();
    let i = 0;
    while i < params.size() {
        let s = se.data[i];
        lo.push(params.data[i] - tcrit * s);
        hi.push(params.data[i] + tcrit * s);
        i += 1;
    }
    return ok(map(
        "lo", new NDArray(list(params.size()), lo, "float"),
        "hi", new NDArray(list(params.size()), hi, "float"),
        "t_crit", tcrit,
        "level", level,
        "df", df
    ));
}

/// Regression influence diagnostics.
///
/// Returns ok(map("leverage", "cooks_distance", "std_resid", "fitted")).
/// Leverage above 2p/n and Cook's distance above 1 (or 4/n) flag influential
/// observations.
public fn influence(X, y, add_intercept: bool = true) {
    check_xy("influence", X, y);
    let n = X.shape[0];
    let design = X;
    if add_intercept {
        design = add_ones(X);
    }
    let p = design.shape[1];
    if n <= p {
        return err("influence: need more observations than parameters");
    }
    let fit = la.lstsq(design, y);
    if fit.is_err() {
        return fit;
    }
    let beta = fit.unwrap()["x"];
    let fitted = la.matmul(design, beta);
    let resid = op.subtract(y, fitted);
    let sse = st.sum(op.multiply(resid, resid), null);
    let sigma2 = sse / float(n - p);
    let xt = design.transpose();
    let xtx = la.matmul(xt, design);
    let inv = null;
    try {
        inv = la.inv(xtx);
    } catch (_e) {
        return err("influence: design matrix is singular");
    }
    let lev = list();
    let cook = list();
    let sres = list();
    let i = 0;
    while i < n {
        // h_ii = x_i' (X'X)^-1 x_i
        let h = 0.0;
        let a = 0;
        while a < p {
            let xa = core.to_float_safe(design.data[i * p + a]);
            let b = 0;
            while b < p {
                h += xa * inv.data[a * p + b] * core.to_float_safe(design.data[i * p + b]);
                b += 1;
            }
            a += 1;
        }
        lev.push(h);
        let e = core.to_float_safe(resid.data[i]);
        let denom = 1.0 - h;
        if denom > 0.0 {
            sres.push(e / mf.m_sqrt(sigma2 * denom));
            cook.push(e * e * h / (float(p) * sigma2 * denom * denom));
        } else {
            sres.push(nan());
            cook.push(nan());
        }
        i += 1;
    }
    return ok(map(
        "leverage", new NDArray(list(n), lev, "float"),
        "cooks_distance", new NDArray(list(n), cook, "float"),
        "std_resid", new NDArray(list(n), sres, "float"),
        "fitted", fitted,
        "p", p,
        "n", n
    ));
}

/// Summary of a residual vector: centre, spread, shape and normality.
public fn residual_summary(resid) {
    core.check_array_pub("residual_summary", resid);
    let n = resid.shape[0];
    if n < 3 {
        return err("residual_summary: need at least three residuals");
    }
    let m = st.mean(resid, null);
    let s = st.std(resid, 1);
    let sk = st.skewness(resid);
    let ku = st.kurtosis(resid) + 3.0;
    let jb = float(n) / 6.0 * (sk * sk + (ku - 3.0) * (ku - 3.0) / 4.0);
    return ok(map(
        "mean", m,
        "sd", s,
        "skewness", sk,
        "kurtosis", ku,
        "jb", jb,
        "jb_p", dz.chi2_sf(jb, 2.0),
        "durbin_watson", durbin_watson(resid),
        "n", n
    ));
}

// ---------------------------------------------------------------------------
// weighted least squares
// ---------------------------------------------------------------------------

/// Weighted least squares. Returns ok(map("params","coef","intercept","se",
/// "t","p","r2","n","df_resid","sigma")).
public fn wls(X, y, w, add_intercept: bool = true) {
    check_xy("wls", X, y);
    core.check_array_pub("wls", w);
    if len(w.shape) != 1 {
        throw "wls: weights must be 1-D";
    }
    let n = X.shape[0];
    if w.shape[0] != n {
        throw "wls: weights must have one entry per row";
    }
    let design = X;
    if add_intercept {
        design = add_ones(X);
    }
    let p = design.shape[1];
    if n <= p {
        return err("wls: need more observations than parameters");
    }
    // normal equations with weights: (X' W X) b = X' W y
    let xtwx = list();
    let i = 0;
    while i < p * p {
        xtwx.push(0.0);
        i += 1;
    }
    let xtwy = list();
    i = 0;
    while i < p {
        xtwy.push(0.0);
        i += 1;
    }
    let r = 0;
    while r < n {
        let wt = core.to_float_safe(w.data[r]);
        if wt < 0.0 {
            return err("wls: weights must be non-negative");
        }
        let yr = core.to_float_safe(y.data[r]);
        let a = 0;
        while a < p {
            let xa = core.to_float_safe(design.data[r * p + a]);
            xtwy[a] += xa * wt * yr;
            let b = 0;
            while b < p {
                xtwx[a * p + b] += xa * wt * core.to_float_safe(design.data[r * p + b]);
                b += 1;
            }
            a += 1;
        }
        r += 1;
    }
    let beta = null;
    try {
        beta = la.solve(new NDArray(list(p, p), xtwx, "float"), new NDArray(list(p), xtwy, "float"));
    } catch (_e) {
        return err("wls: singular system");
    }
    let pred = la.matmul(design, beta);
    let resid = op.subtract(y, pred);
    let wss = 0.0;
    let wsum = 0.0;
    r = 0;
    while r < n {
        let wt = core.to_float_safe(w.data[r]);
        let e = core.to_float_safe(resid.data[r]);
        wss += wt * e * e;
        wsum += wt;
        r += 1;
    }
    let df_resid = n - p;
    let sigma2 = wss / float(df_resid);
    // weighted mean and total sum of squares
    let ybar = 0.0;
    r = 0;
    while r < n {
        ybar += core.to_float_safe(w.data[r]) * core.to_float_safe(y.data[r]);
        r += 1;
    }
    ybar = ybar / wsum;
    let wtss = 0.0;
    r = 0;
    while r < n {
        let d = core.to_float_safe(y.data[r]) - ybar;
        wtss += core.to_float_safe(w.data[r]) * d * d;
        r += 1;
    }
    let r2 = nan();
    if wtss > 0.0 {
        r2 = 1.0 - wss / wtss;
    }
    let inv = null;
    try {
        inv = la.inv(new NDArray(list(p, p), xtwx, "float"));
    } catch (_e) {
        inv = null;
    }
    let se = list();
    let tval = list();
    let pval = list();
    i = 0;
    while i < p {
        se.push(nan());
        tval.push(nan());
        pval.push(nan());
        i += 1;
    }
    if inv != null {
        i = 0;
        while i < p {
            let v = inv.data[i * p + i] * sigma2;
            if v > 0.0 {
                let s = mf.m_sqrt(v);
                se[i] = s;
                let tj = beta.data[i] / s;
                tval[i] = tj;
                pval[i] = dz.p_t(tj, float(df_resid));
            }
            i += 1;
        }
    }
    let coef = list();
    let start = 0;
    if add_intercept {
        start = 1;
    }
    i = start;
    while i < p {
        coef.push(beta.data[i]);
        i += 1;
    }
    let intercept = null;
    if add_intercept {
        intercept = beta.data[0];
    }
    return ok(map(
        "params", beta,
        "coef", new NDArray(list(len(coef)), coef, "float"),
        "intercept", intercept,
        "se", new NDArray(list(p), se, "float"),
        "t", new NDArray(list(p), tval, "float"),
        "p", new NDArray(list(p), pval, "float"),
        "r2", r2,
        "n", n,
        "df_resid", df_resid,
        "sigma", mf.m_sqrt(sigma2)
    ));
}

// ---------------------------------------------------------------------------
// logistic regression (IRLS)
// ---------------------------------------------------------------------------

fn logistic_eta(design, beta, n: int, p: int) -> list {
    let out = list();
    let i = 0;
    while i < n {
        let eta = 0.0;
        let a = 0;
        while a < p {
            eta += core.to_float_safe(design.data[i * p + a]) * beta.data[a];
            a += 1;
        }
        out.push(eta);
        i += 1;
    }
    return out;
}

fn logit_inv(eta: float) -> float {
    if eta >= 0.0 {
        return 1.0 / (1.0 + mf.m_exp(-eta));
    }
    let e = mf.m_exp(eta);
    return e / (1.0 + e);
}

/// Logistic regression by iteratively reweighted least squares.
///
/// `y` must hold 0/1 (or boolean) outcomes. Returns ok(map("params","coef",
/// "intercept","se","z","p","odds_ratio","loglik","deviance","null_deviance",
/// "pseudo_r2","accuracy","iterations","converged","n")).
public fn logistic(X, y, add_intercept: bool = true, iters: int = 50, tol: float = 1.0e-8) {
    check_xy("logistic", X, y);
    let n = X.shape[0];
    let design = X;
    if add_intercept {
        design = add_ones(X);
    }
    let p = design.shape[1];
    if n <= p {
        return err("logistic: need more observations than parameters");
    }
    let yy = list();
    let ones = 0;
    let i = 0;
    while i < n {
        let v = core.to_float_safe(y.data[i]);
        if v != 0.0 {
            if v != 1.0 {
                return err("logistic: y must contain only 0 and 1");
            }
            yy.push(1.0);
            ones += 1;
        } else {
            yy.push(0.0);
        }
        i += 1;
    }
    if ones == 0 {
        return err("logistic: y has no successes");
    }
    if ones == n {
        return err("logistic: y has no failures");
    }
    let beta = list();
    i = 0;
    while i < p {
        beta.push(0.0);
        i += 1;
    }
    let bvec = new NDArray(list(p), beta, "float");
    let iter = 0;
    let converged = false;
    while iter < iters {
        let eta = logistic_eta(design, bvec, n, p);
        // working weights and response
        let wdata = list();
        let zdata = list();
        let r = 0;
        while r < n {
            let mu = logit_inv(eta[r]);
            let w = mu * (1.0 - mu);
            if w < 1.0e-10 {
                w = 1.0e-10;
            }
            wdata.push(w);
            zdata.push(eta[r] + (yy[r] - mu) / w);
            r += 1;
        }
        let wmat = new NDArray(list(n), wdata, "float");
        let zmat = new NDArray(list(n), zdata, "float");
        let step = wls(design, zmat, wmat, false);
        if step.is_err() {
            return err("logistic: IRLS failed to converge (separation?)");
        }
        let newbeta = step.unwrap()["params"];
        // convergence check
        let delta = 0.0;
        i = 0;
        while i < p {
            let d = newbeta.data[i] - bvec.data[i];
            delta += d * d;
            i += 1;
        }
        bvec = newbeta;
        iter += 1;
        if mf.m_sqrt(delta) <= tol {
            converged = true;
            break;
        }
    }
    // final statistics
    let eta2 = logistic_eta(design, bvec, n, p);
    let mu = list();
    let loglik = 0.0;
    let hits = 0;
    i = 0;
    while i < n {
        let m = logit_inv(eta2[i]);
        if m < 1.0e-12 {
            m = 1.0e-12;
        }
        if m > 1.0 - 1.0e-12 {
            m = 1.0 - 1.0e-12;
        }
        mu.push(m);
        if yy[i] == 1.0 {
            loglik += mf.m_ln(m);
            if m >= 0.5 {
                hits += 1;
            }
        } else {
            loglik += mf.m_ln(1.0 - m);
            if m < 0.5 {
                hits += 1;
            }
        }
        i += 1;
    }
    let base = float(ones) / float(n);
    let null_ll = float(ones) * mf.m_ln(base) + float(n - ones) * mf.m_ln(1.0 - base);
    // covariance: inverse of X' W X at the solution
    let xtwx = list();
    i = 0;
    while i < p * p {
        xtwx.push(0.0);
        i += 1;
    }
    let r2 = 0;
    while r2 < n {
        let w = mu[r2] * (1.0 - mu[r2]);
        let a = 0;
        while a < p {
            let xa = core.to_float_safe(design.data[r2 * p + a]);
            let b = 0;
            while b < p {
                xtwx[a * p + b] += xa * w * core.to_float_safe(design.data[r2 * p + b]);
                b += 1;
            }
            a += 1;
        }
        r2 += 1;
    }
    let inv = null;
    try {
        inv = la.inv(new NDArray(list(p, p), xtwx, "float"));
    } catch (_e) {
        return err("logistic: singular information matrix");
    }
    let se = list();
    let zval = list();
    let pval = list();
    let odds = list();
    i = 0;
    while i < p {
        let v = inv.data[i * p + i];
        if v > 0.0 {
            let s = mf.m_sqrt(v);
            se.push(s);
            let zz = bvec.data[i] / s;
            zval.push(zz);
            pval.push(2.0 * dz.norm_sf(mf.m_abs(zz)));
            odds.push(mf.m_exp(bvec.data[i]));
        } else {
            se.push(nan());
            zval.push(nan());
            pval.push(nan());
            odds.push(nan());
        }
        i += 1;
    }
    let coef = list();
    let start = 0;
    if add_intercept {
        start = 1;
    }
    i = start;
    while i < p {
        coef.push(bvec.data[i]);
        i += 1;
    }
    let intercept = null;
    if add_intercept {
        intercept = bvec.data[0];
    }
    let pseudo = nan();
    if null_ll != 0.0 {
        pseudo = 1.0 - loglik / null_ll;
    }
    return ok(map(
        "params", bvec,
        "coef", new NDArray(list(len(coef)), coef, "float"),
        "intercept", intercept,
        "se", new NDArray(list(p), se, "float"),
        "z", new NDArray(list(p), zval, "float"),
        "p", new NDArray(list(p), pval, "float"),
        "odds_ratio", new NDArray(list(p), odds, "float"),
        "loglik", loglik,
        "deviance", -2.0 * loglik,
        "null_deviance", -2.0 * null_ll,
        "pseudo_r2", pseudo,
        "accuracy", float(hits) / float(n),
        "iterations", iter,
        "converged", converged,
        "n", n
    ));
}
