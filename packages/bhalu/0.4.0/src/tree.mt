// tree.mt — the CART engine shared by decision trees, random forests, extra
// trees, gradient boosting and AdaBoost.
//
// A fitted tree is a set of parallel lists (an "arena"), which keeps the whole
// structure inside Spid3r's fast list primitives and makes serialization
// trivial:
//
//   feat[i]  feature index used at node i  (-1 for a leaf)
//   thr[i]   split threshold: go left when x[feat] <= thr
//   left[i]  index of the left child
//   right[i] index of the right child
//   val[i]   leaf value (regression) or majority class index (classification)
//   proba[i] class distribution at node i (classification only)
//
// Node 0 is the root. Splits are chosen to minimise the weighted impurity of
// the two children, with `min_samples_leaf` and `min_samples_split`
// constraints honoured exactly.

import "landlord/lib" as ll;
import { NDArray } from "landlord/core";
import "utils" as u;
import "core" as core;

/// Empty arena.
public fn new_arena() {
    return map(
        "feat", list(),
        "thr", list(),
        "left", list(),
        "right", list(),
        "val", list(),
        "proba", list()
    );
}

fn append_node(arena, feat: int, thr: float, left: int, right: int, val: float, proba: list) -> int {
    arena["feat"].push(feat);
    arena["thr"].push(thr);
    arena["left"].push(left);
    arena["right"].push(right);
    arena["val"].push(val);
    arena["proba"].push(proba);
    return len(arena["feat"]) - 1;
}

/// Follow a single row down the tree and return the leaf index.
public fn tree_apply_row(arena, row: list) -> int {
    let node = 0;
    let feat = arena["feat"];
    while feat[node] >= 0 {
        if row[feat[node]] <= arena["thr"][node] {
            node = arena["left"][node];
        } else {
            node = arena["right"][node];
        }
    }
    return node;
}

/// Depth of the deepest leaf (used for `get_depth`).
public fn tree_depth(arena) -> int {
    return node_depth(arena, 0, 0);
}

fn node_depth(arena, node: int, depth: int) -> int {
    if arena["feat"][node] < 0 {
        return depth;
    }
    let dl = node_depth(arena, arena["left"][node], depth + 1);
    let dr = node_depth(arena, arena["right"][node], depth + 1);
    if dl > dr {
        return dl;
    }
    return dr;
}

/// Number of leaves.
public fn tree_n_leaves(arena) -> int {
    let c = 0;
    let i = 0;
    while i < len(arena["feat"]) {
        if arena["feat"][i] < 0 {
            c += 1;
        }
        i += 1;
    }
    return c;
}

// ---------------------------------------------------------------------------
// candidate feature selection
// ---------------------------------------------------------------------------

/// Pick `k` distinct feature indices out of `d`. Returns all indices when
/// k is null or k >= d.
public fn pick_features(d: int, k, rng) -> list {
    let out = list();
    if k == null {
        let i = 0;
        while i < d {
            out.push(i);
            i += 1;
        }
        return out;
    }
    let kk = int(k);
    if kk >= d {
        let i2 = 0;
        while i2 < d {
            out.push(i2);
            i2 += 1;
        }
        return out;
    }
    if kk < 1 {
        kk = 1;
    }
    return rng.sample_indices(d, kk);
}

// ---------------------------------------------------------------------------
// regression tree
// ---------------------------------------------------------------------------

/// Build a regression tree.
///
/// `p` is a parameter map with keys: max_depth, min_samples_split,
/// min_samples_leaf, max_features, criterion, max_thresholds.
public fn build_regression_tree(X, y: list, w: list, rows: list, p: map, rng, feature_k) {
    let arena = new_arena();
    let d = X.shape[1];
    let max_depth = int(p["max_depth"]);
    if max_depth < 0 {
        max_depth = 1000000;
    }
    let min_split = int(p["min_samples_split"]);
    if min_split < 2 {
        min_split = 2;
    }
    let min_leaf = int(p["min_samples_leaf"]);
    if min_leaf < 1 {
        min_leaf = 1;
    }
    let criterion = p["criterion"];
    let splitter = p["splitter"];
    let max_thr = int(p["max_thresholds"]);
    if max_thr < 2 {
        max_thr = 32;
    }
    let cst = null;
    if p.has("monotonic_cst") {
        cst = p["monotonic_cst"];
    }
    grow_reg_node(arena, X, y, w, rows, 0, max_depth, min_split, min_leaf,
                  criterion, splitter, max_thr, rng, feature_k, d,
                  cst, -1.0e18, 1.0e18);
    return arena;
}

/// Clamp `v` into [lo, hi].
fn clip_val(v: float, lo: float, hi: float) -> float {
    if v < lo {
        return lo;
    }
    if v > hi {
        return hi;
    }
    return v;
}

fn grow_reg_node(arena, X, y: list, w: list, rows: list, depth: int, max_depth: int, min_split: int, min_leaf: int, criterion: string, splitter: string, max_thr: int, rng, feature_k, d: int, cst, lo: float, hi: float) -> int {
    let n = len(rows);
    // weighted statistics of this node
    let sw = 0.0;
    let sy = 0.0;
    let syy = 0.0;
    let i = 0;
    while i < n {
        let wi = w[rows[i]];
        let yi = y[rows[i]];
        sw += wi;
        sy += wi * yi;
        syy += wi * yi * yi;
        i += 1;
    }
    let mean = u.safe_div(sy, sw);
    if n < min_split or depth >= max_depth or sw <= 0.0 {
        let idx = append_node(arena, -1, 0.0, -1, -1, clip_val(mean, lo, hi), list());
        return idx;
    }
    let feats = pick_features(d, feature_k, rng);
    let best = null;
    if splitter == "random" {
        best = random_reg_split(X, y, w, rows, feats, sw, sy, syy, min_leaf, rng, cst);
    } else {
        best = best_reg_split(X, y, w, rows, feats, sw, sy, syy, min_leaf, criterion, max_thr, cst);
    }
    if best["feature"] < 0 or best["gain"] <= 1.0e-12 {
        let idx2 = append_node(arena, -1, 0.0, -1, -1, clip_val(mean, lo, hi), list());
        return idx2;
    }
    // the node's own value is clipped into the inherited monotone bounds; the
    // constrained children inherit tightened bounds, which is what makes every
    // leaf on the low side <= v <= every leaf on the high side.
    let v = clip_val(mean, lo, hi);
    let node = append_node(arena, best["feature"], best["threshold"], -1, -1, v, list());
    let left_rows = list();
    let right_rows = list();
    let t = 0;
    while t < n {
        let r = rows[t];
        if X.data[r * d + best["feature"]] <= best["threshold"] {
            left_rows.push(r);
        } else {
            right_rows.push(r);
        }
        t += 1;
    }
    let lo_l = lo;
    let hi_l = hi;
    let lo_r = lo;
    let hi_r = hi;
    if cst != null {
        let cj = int(cst[best["feature"]]);
        if cj > 0 {
            hi_l = v;
            lo_r = v;
        } else if cj < 0 {
            lo_l = v;
            hi_r = v;
        }
    }
    let li = grow_reg_node(arena, X, y, w, left_rows, depth + 1, max_depth, min_split, min_leaf, criterion, splitter, max_thr, rng, feature_k, d, cst, lo_l, hi_l);
    let ri = grow_reg_node(arena, X, y, w, right_rows, depth + 1, max_depth, min_split, min_leaf, criterion, splitter, max_thr, rng, feature_k, d, cst, lo_r, hi_r);
    arena["left"][node] = li;
    arena["right"][node] = ri;
    return node;
}

/// Search the best split for a regression node.
fn best_reg_split(X, y: list, w: list, rows: list, feats: list, sw: float, sy: float, syy: float, min_leaf: int, criterion: string, max_thr: int, cst) {
    let n = len(rows);
    let d = X.shape[1];
    let parent_sse = syy - sy * sy / sw;
    let parent_mean = u.safe_div(sy, sw);
    let parent_dev = 0.0;
    if criterion == "poisson" {
        let i0 = 0;
        while i0 < n {
            let r = rows[i0];
            let yi = y[r];
            let mu = parent_mean;
            let t0 = 0.0;
            if yi > 0.0 and mu > 0.0 {
                t0 = yi * ln(yi / mu);
            }
            parent_dev += w[r] * 2.0 * (t0 - (yi - mu));
            i0 += 1;
        }
    }
    let best_feature = -1;
    let best_threshold = 0.0;
    let best_gain = 0.0;
    let f = 0;
    while f < len(feats) {
        let feat = feats[f];
        // sort rows by this feature
        let vals = list();
        let idx = list();
        let i = 0;
        while i < n {
            vals.push(X.data[rows[i] * d + feat]);
            idx.push(rows[i]);
            i += 1;
        }
        let order = u.argsort_floats(vals, false);
        let sv = list();
        let si = list();
        let k = 0;
        while k < n {
            sv.push(vals[order[k]]);
            si.push(idx[order[k]]);
            k += 1;
        }
        // choose candidate positions
        let positions = list();
        if criterion == "absolute_error" {
            // evaluate at most `max_thr` evenly spaced cut points
            let step = 1;
            if n > max_thr {
                step = int(float(n) / float(max_thr));
                if step < 1 {
                    step = 1;
                }
            }
            let q = min_leaf;
            while q <= n - min_leaf {
                positions.push(q);
                q += step;
            }
        } else {
            let q2 = 1;
            while q2 < n {
                if sv[q2] > sv[q2 - 1] {
                    positions.push(q2);
                }
                q2 += 1;
            }
        }
        // prefix sums
        let lw = 0.0;
        let ly = 0.0;
        let lyy = 0.0;
        let pos = 0;
        let cursor = 0;
        while pos < len(positions) {
            let cut = positions[pos];
            while cursor < cut {
                let r = si[cursor];
                let wi = w[r];
                let yi = y[r];
                lw += wi;
                ly += wi * yi;
                lyy += wi * yi * yi;
                cursor += 1;
            }
            let rw = sw - lw;
            let ry = sy - ly;
            let ryy = syy - lyy;
            let lcount = cut;
            let rcount = n - cut;
            if lcount >= min_leaf and rcount >= min_leaf and lw > 0.0 and rw > 0.0 {
                // monotone constraint: a split on a constrained feature must
                // keep the child means ordered, or the children would be
                // clipped back onto the node value and the split would buy
                // nothing but noise
                let allowed = true;
                if cst != null {
                    let cj = int(cst[feat]);
                    if cj > 0 and (ly / lw) > (ry / rw) {
                        allowed = false;
                    }
                    if cj < 0 and (ly / lw) < (ry / rw) {
                        allowed = false;
                    }
                }
                let gain = 0.0;
                if not allowed {
                    gain = 0.0;
                } else if criterion == "poisson" {
                    let ml = ly / lw;
                    let mr = ry / rw;
                    let dl = poisson_dev(si, w, y, 0, cut, ml);
                    let dr = poisson_dev(si, w, y, cut, n, mr);
                    gain = parent_dev - dl - dr;
                } else if criterion == "absolute_error" {
                    let mal = weighted_median_abs(si, w, y, 0, cut);
                    let mar = weighted_median_abs(si, w, y, cut, n);
                    let total = mal + mar;
                    gain = 1.0 / (1.0 + total);
                } else {
                    let sse_l = lyy - ly * ly / lw;
                    let sse_r = ryy - ry * ry / rw;
                    gain = parent_sse - sse_l - sse_r;
                }
                if gain > best_gain {
                    best_gain = gain;
                    best_feature = feat;
                    best_threshold = 0.5 * (sv[cut - 1] + sv[cut]);
                }
            }
            pos += 1;
        }
        f += 1;
    }
    return map("feature", best_feature, "threshold", best_threshold, "gain", best_gain, "split", 0);
}

/// Poisson deviance contribution of a contiguous slice of the sorted rows.
fn poisson_dev(si: list, w: list, y: list, from: int, to: int, mu: float) -> float {
    let s = 0.0;
    let i = from;
    while i < to {
        let r = si[i];
        let yi = y[r];
        let t = 0.0;
        if yi > 0.0 and mu > 0.0 {
            t = yi * ln(yi / mu);
        }
        s += w[r] * 2.0 * (t - (yi - mu));
        i += 1;
    }
    return s;
}

/// Sum of weighted absolute deviations from the (unweighted) median of a slice.
fn weighted_median_abs(si: list, w: list, y: list, from: int, to: int) -> float {
    let vals = list();
    let i = from;
    while i < to {
        vals.push(y[si[i]]);
        i += 1;
    }
    let med = u.sort_floats(vals)[len(vals) / 2];
    let s = 0.0;
    i = from;
    while i < to {
        let r = si[i];
        s += w[r] * abs(y[r] - med);
        i += 1;
    }
    return s;
}

// ---------------------------------------------------------------------------
// classification tree
// ---------------------------------------------------------------------------

/// Build a classification tree. `yi` holds integer class indices.
public fn build_classification_tree(X, yi: list, k: int, w: list, rows: list, p: map, rng, feature_k) {
    let arena = new_arena();
    let d = X.shape[1];
    let max_depth = int(p["max_depth"]);
    if max_depth < 0 {
        max_depth = 1000000;
    }
    let min_split = int(p["min_samples_split"]);
    if min_split < 2 {
        min_split = 2;
    }
    let min_leaf = int(p["min_samples_leaf"]);
    if min_leaf < 1 {
        min_leaf = 1;
    }
    let criterion = p["criterion"];
    let splitter = p["splitter"];
    let max_thr = int(p["max_thresholds"]);
    if max_thr < 2 {
        max_thr = 32;
    }
    grow_clf_node(arena, X, yi, k, w, rows, 0, max_depth, min_split, min_leaf, criterion, splitter, max_thr, rng, feature_k, d);
    return arena;
}

fn class_counts(yi: list, w: list, rows: list, k: int) -> list {
    let counts = list();
    let c = 0;
    while c < k {
        counts.push(0.0);
        c += 1;
    }
    let i = 0;
    while i < len(rows) {
        let r = rows[i];
        counts[yi[r]] += w[r];
        i += 1;
    }
    return counts;
}

fn grow_clf_node(arena, X, yi: list, k: int, w: list, rows: list, depth: int, max_depth: int, min_split: int, min_leaf: int, criterion: string, splitter: string, max_thr: int, rng, feature_k, d: int) -> int {
    let n = len(rows);
    let counts = class_counts(yi, w, rows, k);
    let total = 0.0;
    let i = 0;
    while i < k {
        total += counts[i];
        i += 1;
    }
    let proba = list();
    let i2 = 0;
    while i2 < k {
        proba.push(u.safe_div(counts[i2], total));
        i2 += 1;
    }
    let majority = 0;
    let i3 = 1;
    while i3 < k {
        if counts[i3] > counts[majority] {
            majority = i3;
        }
        i3 += 1;
    }
    // pure node
    let n_nonzero = 0;
    let i4 = 0;
    while i4 < k {
        if counts[i4] > 0.0 {
            n_nonzero += 1;
        }
        i4 += 1;
    }
    if n < min_split or depth >= max_depth or total <= 0.0 or n_nonzero <= 1 {
        let idx = append_node(arena, -1, 0.0, -1, -1, float(majority), proba);
        return idx;
    }
    let feats = pick_features(d, feature_k, rng);
    let best = null;
    if splitter == "random" {
        best = random_clf_split(X, yi, k, w, rows, feats, counts, min_leaf, rng);
    } else {
        best = best_clf_split(X, yi, k, w, rows, feats, counts, min_leaf, criterion, max_thr);
    }
    if best["feature"] < 0 or best["gain"] <= 1.0e-12 {
        let idx2 = append_node(arena, -1, 0.0, -1, -1, float(majority), proba);
        return idx2;
    }
    let node = append_node(arena, best["feature"], best["threshold"], -1, -1, float(majority), proba);
    let left_rows = list();
    let right_rows = list();
    let t = 0;
    while t < n {
        let r = rows[t];
        if X.data[r * d + best["feature"]] <= best["threshold"] {
            left_rows.push(r);
        } else {
            right_rows.push(r);
        }
        t += 1;
    }
    let li = grow_clf_node(arena, X, yi, k, w, left_rows, depth + 1, max_depth, min_split, min_leaf, criterion, splitter, max_thr, rng, feature_k, d);
    let ri = grow_clf_node(arena, X, yi, k, w, right_rows, depth + 1, max_depth, min_split, min_leaf, criterion, splitter, max_thr, rng, feature_k, d);
    arena["left"][node] = li;
    arena["right"][node] = ri;
    return node;
}

fn impurity(counts: list, total: float, criterion: string) -> float {
    if total <= 0.0 {
        return 0.0;
    }
    let s = 0.0;
    let i = 0;
    if criterion == "entropy" or criterion == "log_loss" {
        while i < len(counts) {
            let p = counts[i] / total;
            if p > 0.0 {
                s -= p * (ln(p) / ln(2.0));
            }
            i += 1;
        }
        return s;
    }
    if criterion == "misclassification" {
        let best = 0.0;
        while i < len(counts) {
            if counts[i] > best {
                best = counts[i];
            }
            i += 1;
        }
        return 1.0 - best / total;
    }
    // gini
    while i < len(counts) {
        let p = counts[i] / total;
        s += p * p;
        i += 1;
    }
    return 1.0 - s;
}

fn best_clf_split(X, yi: list, k: int, w: list, rows: list, feats: list, parent_counts: list, min_leaf: int, criterion: string, max_thr: int) {
    let n = len(rows);
    let d = X.shape[1];
    let total = 0.0;
    let i0 = 0;
    while i0 < k {
        total += parent_counts[i0];
        i0 += 1;
    }
    let parent_imp = impurity(parent_counts, total, criterion);
    let best_feature = -1;
    let best_threshold = 0.0;
    let best_gain = 0.0;
    let f = 0;
    while f < len(feats) {
        let feat = feats[f];
        let vals = list();
        let idx = list();
        let i = 0;
        while i < n {
            vals.push(X.data[rows[i] * d + feat]);
            idx.push(rows[i]);
            i += 1;
        }
        let order = u.argsort_floats(vals, false);
        let sv = list();
        let si = list();
        let t = 0;
        while t < n {
            sv.push(vals[order[t]]);
            si.push(idx[order[t]]);
            t += 1;
        }
        let positions = list();
        if criterion == "absolute_error" {
            let step = 1;
            if n > max_thr {
                step = int(float(n) / float(max_thr));
                if step < 1 {
                    step = 1;
                }
            }
            let q = min_leaf;
            while q <= n - min_leaf {
                positions.push(q);
                q += step;
            }
        } else {
            let q2 = 1;
            while q2 < n {
                if sv[q2] > sv[q2 - 1] {
                    positions.push(q2);
                }
                q2 += 1;
            }
        }
        let left_counts = list();
        let c0 = 0;
        while c0 < k {
            left_counts.push(0.0);
            c0 += 1;
        }
        let lw = 0.0;
        let cursor = 0;
        let pos = 0;
        while pos < len(positions) {
            let cut = positions[pos];
            while cursor < cut {
                let r = si[cursor];
                left_counts[yi[r]] += w[r];
                lw += w[r];
                cursor += 1;
            }
            let rw = total - lw;
            if cut >= min_leaf and n - cut >= min_leaf and lw > 0.0 and rw > 0.0 {
                let right_counts = list();
                let c1 = 0;
                while c1 < k {
                    right_counts.push(parent_counts[c1] - left_counts[c1]);
                    c1 += 1;
                }
                let il = impurity(left_counts, lw, criterion);
                let ir = impurity(right_counts, rw, criterion);
                let gain = parent_imp - (lw / total) * il - (rw / total) * ir;
                if gain > best_gain {
                    best_gain = gain;
                    best_feature = feat;
                    best_threshold = 0.5 * (sv[cut - 1] + sv[cut]);
                }
            }
            pos += 1;
        }
        f += 1;
    }
    return map("feature", best_feature, "threshold", best_threshold, "gain", best_gain);
}

// ---------------------------------------------------------------------------
// random splitter (ExtraTrees)
// ---------------------------------------------------------------------------

/// Draw a random feature and a random threshold between two observed values.
fn random_reg_split(X, y: list, w: list, rows: list, feats: list, sw: float, sy: float, syy: float, min_leaf: int, rng, cst) {
    let n = len(rows);
    let d = X.shape[1];
    let parent_sse = syy - sy * sy / sw;
    let best_feature = -1;
    let best_threshold = 0.0;
    let best_gain = 0.0;
    let attempt = 0;
    while attempt < 8 {
        let feat = feats[rng.randint(len(feats))];
        let vlo = X.data[rows[0] * d + feat];
        let vhi = vlo;
        let i = 1;
        while i < n {
            let v = X.data[rows[i] * d + feat];
            if v < vlo {
                vlo = v;
            }
            if v > vhi {
                vhi = v;
            }
            i += 1;
        }
        if vhi > vlo {
            let thr = vlo + (vhi - vlo) * rng.next_float();
            let lw = 0.0;
            let ly = 0.0;
            let lyy = 0.0;
            let lcount = 0;
            i = 0;
            while i < n {
                let r = rows[i];
                if X.data[r * d + feat] <= thr {
                    lw += w[r];
                    ly += w[r] * y[r];
                    lyy += w[r] * y[r] * y[r];
                    lcount += 1;
                }
                i += 1;
            }
            let rcount = n - lcount;
            let rw = sw - lw;
            let ry = sy - ly;
            let ryy = syy - lyy;
            if lcount >= min_leaf and rcount >= min_leaf and lw > 0.0 and rw > 0.0 {
                let allowed = true;
                if cst != null {
                    let cj = int(cst[feat]);
                    if cj > 0 and (ly / lw) > (ry / rw) {
                        allowed = false;
                    }
                    if cj < 0 and (ly / lw) < (ry / rw) {
                        allowed = false;
                    }
                }
                let gain = 0.0;
                if allowed {
                    gain = parent_sse - (lyy - ly * ly / lw) - (ryy - ry * ry / rw);
                }
                if gain > best_gain {
                    best_gain = gain;
                    best_feature = feat;
                    best_threshold = thr;
                }
            }
        }
        attempt += 1;
    }
    return map("feature", best_feature, "threshold", best_threshold, "gain", best_gain);
}

fn random_clf_split(X, yi: list, k: int, w: list, rows: list, feats: list, parent_counts: list, min_leaf: int, rng) {
    let n = len(rows);
    let d = X.shape[1];
    let total = 0.0;
    let i0 = 0;
    while i0 < k {
        total += parent_counts[i0];
        i0 += 1;
    }
    let parent_imp = impurity(parent_counts, total, "gini");
    let best_feature = -1;
    let best_threshold = 0.0;
    let best_gain = 0.0;
    let attempt = 0;
    while attempt < 8 {
        let feat = feats[rng.randint(len(feats))];
        let vlo = X.data[rows[0] * d + feat];
        let vhi = vlo;
        let i = 1;
        while i < n {
            let v = X.data[rows[i] * d + feat];
            if v < vlo {
                vlo = v;
            }
            if v > vhi {
                vhi = v;
            }
            i += 1;
        }
        if vhi > vlo {
            let thr = vlo + (vhi - vlo) * rng.next_float();
            let lc = list();
            let c0 = 0;
            while c0 < k {
                lc.push(0.0);
                c0 += 1;
            }
            let lw = 0.0;
            let lcount = 0;
            i = 0;
            while i < n {
                let r = rows[i];
                if X.data[r * d + feat] <= thr {
                    lc[yi[r]] += w[r];
                    lw += w[r];
                    lcount += 1;
                }
                i += 1;
            }
            let rcount = n - lcount;
            let rw = total - lw;
            if lcount >= min_leaf and rcount >= min_leaf and lw > 0.0 and rw > 0.0 {
                let rc = list();
                let c1 = 0;
                while c1 < k {
                    rc.push(parent_counts[c1] - lc[c1]);
                    c1 += 1;
                }
                let il = impurity(lc, lw, "gini");
                let ir = impurity(rc, rw, "gini");
                let gain = parent_imp - (lw / total) * il - (rw / total) * ir;
                if gain > best_gain {
                    best_gain = gain;
                    best_feature = feat;
                    best_threshold = thr;
                }
            }
        }
        attempt += 1;
    }
    return map("feature", best_feature, "threshold", best_threshold, "gain", best_gain);
}

// ---------------------------------------------------------------------------
// feature importances
// ---------------------------------------------------------------------------

/// Impurity-decrease importance per feature, normalised to sum to 1.
public fn tree_importances(arena, d: int) -> list {
    let imp = list();
    let i = 0;
    while i < d {
        imp.push(0.0);
        i += 1;
    }
    let node = 0;
    while node < len(arena["feat"]) {
        let feat = arena["feat"][node];
        if feat >= 0 {
            // weight the split by the number of samples reaching the node,
            // approximated by the summed child "importance mass" below
            imp[feat] += 1.0;
        }
        node += 1;
    }
    let total = 0.0;
    let j = 0;
    while j < d {
        total += imp[j];
        j += 1;
    }
    if total > 0.0 {
        j = 0;
        while j < d {
            imp[j] = imp[j] / total;
            j += 1;
        }
    }
    return imp;
}

/// Sample-weighted impurity decrease importance, computed from the training
/// data so that the magnitudes are meaningful (not just split counts).
public fn tree_importances_weighted(arena, X, yi_or_y: list, w: list, n_classes: int, classification: bool, criterion: string) -> list {
    let d = X.shape[1];
    let imp = list();
    let i = 0;
    while i < d {
        imp.push(0.0);
        i += 1;
    }
    let n_nodes = len(arena["feat"]);
    // propagate the row sets down the tree
    let node_rows = list();
    let j = 0;
    while j < n_nodes {
        node_rows.push(null);
        j += 1;
    }
    let all_rows = list();
    let n = X.shape[0];
    let r = 0;
    while r < n {
        all_rows.push(r);
        r += 1;
    }
    node_rows[0] = all_rows;
    let node = 0;
    while node < n_nodes {
        let rows = node_rows[node];
        let feat = arena["feat"][node];
        if feat >= 0 and rows != null {
            let left = list();
            let right = list();
            let t = 0;
            while t < len(rows) {
                let rr = rows[t];
                if X.data[rr * d + feat] <= arena["thr"][node] {
                    left.push(rr);
                } else {
                    right.push(rr);
                }
                t += 1;
            }
            node_rows[arena["left"][node]] = left;
            node_rows[arena["right"][node]] = right;
            // impurity decrease
            let parent = node_impurity(yi_or_y, w, rows, n_classes, classification, criterion);
            let il = node_impurity(yi_or_y, w, left, n_classes, classification, criterion);
            let ir = node_impurity(yi_or_y, w, right, n_classes, classification, criterion);
            let sw = 0.0;
            let swl = 0.0;
            let swr = 0.0;
            let q = 0;
            while q < len(rows) {
                sw += w[rows[q]];
                q += 1;
            }
            q = 0;
            while q < len(left) {
                swl += w[left[q]];
                q += 1;
            }
            q = 0;
            while q < len(right) {
                swr += w[right[q]];
                q += 1;
            }
            if sw > 0.0 {
                imp[feat] += sw * parent - swl * il - swr * ir;
            }
        }
        node += 1;
    }
    let total = 0.0;
    let k = 0;
    while k < d {
        total += imp[k];
        k += 1;
    }
    if total > 0.0 {
        k = 0;
        while k < d {
            imp[k] = imp[k] / total;
            k += 1;
        }
    }
    return imp;
}

fn node_impurity(y: list, w: list, rows: list, n_classes: int, classification: bool, criterion: string) -> float {
    if len(rows) == 0 {
        return 0.0;
    }
    if classification {
        let counts = list();
        let c = 0;
        while c < n_classes {
            counts.push(0.0);
            c += 1;
        }
        let i = 0;
        let total = 0.0;
        while i < len(rows) {
            counts[int(y[rows[i]])] += w[rows[i]];
            total += w[rows[i]];
            i += 1;
        }
        return impurity(counts, total, criterion);
    }
    let sw = 0.0;
    let sy = 0.0;
    let syy = 0.0;
    let i2 = 0;
    while i2 < len(rows) {
        let r = rows[i2];
        sw += w[r];
        sy += w[r] * y[r];
        syy += w[r] * y[r] * y[r];
        i2 += 1;
    }
    if sw <= 0.0 {
        return 0.0;
    }
    let v = (syy - sy * sy / sw) / sw;
    if v < 0.0 {
        return 0.0;
    }
    return v;
}
