// model_selection.mt — dataset splitting, cross-validation, hyper-parameter
// search and model diagnostics.
//
// Splitting
//   train_test_split, stratified_split, group_split, time_series_split,
//   train_validation_test_split
// Cross-validation
//   KFold, StratifiedKFold, RepeatedKFold, LeaveOneOut, LeavePOut, GroupKFold,
//   nested_cross_validate
// Search
//   GridSearchCV, RandomizedSearchCV, HalvingGridSearchCV, BayesianSearchCV
// Diagnostics
//   cross_val_score, cross_validate, cross_val_predict, learning_curve,
//   validation_curve, compare_models
//
// Every scorer is expressed as "higher is better": error metrics are returned
// negated (the `neg_` prefix), so a search can always maximise the score.

import "landlord/lib" as ll;
import { NDArray } from "landlord/core";
import "utils" as u;
import { RandomState } from "utils";
import "core" as core;
import { BaseEstimator } from "core";
import "metrics" as met;

// ---------------------------------------------------------------------------
// 1. dataset splitting
// ---------------------------------------------------------------------------

/// Split `X` / `y` into train and test subsets.
///
/// Returns `map("X_train","X_test","y_train","y_test","train_index","test_index")`.
public fn train_test_split(X, y = null, test_size: float = 0.25,
                           shuffle: bool = true, random_state = null) -> map {
    let Xa = core.check_X("train_test_split", X);
    let n = Xa.shape[0];
    let rng = u.random_state(random_state);
    let idx = u.split_indices(n, test_size, shuffle, rng);
    let tr = idx["train"];
    let te = idx["test"];
    let out = map(
        "X_train", u.take_rows(Xa, tr),
        "X_test", u.take_rows(Xa, te),
        "train_index", tr,
        "test_index", te
    );
    if y != null {
        let ya = core.to_1d(y, "train_test_split");
        out["y_train"] = u.from_list(labels_at_list(ya, tr));
        out["y_test"] = u.from_list(labels_at_list(ya, te));
    }
    return out;
}

/// Class-balanced train/test split.
public fn stratified_split(X, y, test_size: float = 0.25,
                           random_state = null) -> map {
    let Xa = core.check_X("stratified_split", X);
    let ya = core.to_1d(y, "stratified_split");
    let rng = u.random_state(random_state);
    let idx = u.stratified_split_indices(list_of_values(ya), test_size, rng);
    let tr = idx["train"];
    let te = idx["test"];
    return map(
        "X_train", u.take_rows(Xa, tr),
        "X_test", u.take_rows(Xa, te),
        "y_train", u.from_list(labels_at_list(ya, tr)),
        "y_test", u.from_list(labels_at_list(ya, te)),
        "train_index", tr,
        "test_index", te
    );
}

/// Split so that no group appears in both sides.
public fn group_split(X, y, groups: list, test_size: float = 0.25,
                      random_state = null) -> map {
    let Xa = core.check_X("group_split", X);
    let ya = core.to_1d(y, "group_split");
    let rng = u.random_state(random_state);
    let uniq = list();
    let seen = map();
    let i = 0;
    while i < len(groups) {
        let key = string(groups[i]);
        if not seen.has(key) {
            seen[key] = true;
            uniq.push(key);
        }
        i += 1;
    }
    let order = rng.shuffle(uniq);
    let n_test = int(float(len(order)) * test_size + 0.5);
    if n_test < 1 and len(order) > 1 {
        n_test = 1;
    }
    let test_keys = map();
    i = 0;
    while i < n_test {
        test_keys[order[i]] = true;
        i += 1;
    }
    let tr = list();
    let te = list();
    i = 0;
    while i < len(groups) {
        if test_keys.has(string(groups[i])) {
            te.push(i);
        } else {
            tr.push(i);
        }
        i += 1;
    }
    return map(
        "X_train", u.take_rows(Xa, tr),
        "X_test", u.take_rows(Xa, te),
        "y_train", u.from_list(labels_at_list(ya, tr)),
        "y_test", u.from_list(labels_at_list(ya, te)),
        "train_index", tr,
        "test_index", te
    );
}

/// Expanding-window splits for ordered data: every fold trains on the past and
/// tests on the immediately following block.
public fn time_series_split(X, y = null, n_splits: int = 5,
                            test_size = null) -> list {
    let Xa = core.check_X("time_series_split", X);
    let n = Xa.shape[0];
    if n_splits < 2 {
        throw "time_series_split: n_splits must be >= 2";
    }
    let ts = test_size;
    if ts == null {
        ts = n / (n_splits + 1);
    }
    let step = int(ts);
    if step < 1 {
        step = 1;
    }
    let out = list();
    let f = 0;
    while f < n_splits {
        let test_start = n - (n_splits - f) * step;
        let test_end = test_start + step;
        if test_start < 1 {
            f += 1;
            continue;
        }
        if test_end > n {
            test_end = n;
        }
        let tr = list();
        let i = 0;
        while i < test_start {
            tr.push(i);
            i += 1;
        }
        let te = list();
        i = test_start;
        while i < test_end {
            te.push(i);
            i += 1;
        }
        out.push(map(
            "train_index", tr,
            "test_index", te,
            "fold", f
        ));
        f += 1;
    }
    return out;
}

/// Three-way split with an explicit validation fraction.
public fn train_validation_test_split(X, y = null, test_size: float = 0.2,
                                      val_size: float = 0.2,
                                      random_state = null) -> map {
    let Xa = core.check_X("train_validation_test_split", X);
    let n = Xa.shape[0];
    let rng = u.random_state(random_state);
    let first = u.split_indices(n, test_size, true, rng);
    let rest = first["train"];
    let holdout = first["test"];
    let Xr = u.take_rows(Xa, rest);
    let rng2 = u.random_state(random_state);
    let inner = u.split_indices(len(rest), val_size / (1.0 - test_size), true, rng2);
    let tr_local = inner["train"];
    let va_local = inner["test"];
    let tr = list();
    let i = 0;
    while i < len(tr_local) {
        tr.push(rest[tr_local[i]]);
        i += 1;
    }
    let va = list();
    i = 0;
    while i < len(va_local) {
        va.push(rest[va_local[i]]);
        i += 1;
    }
    let out = map(
        "X_train", u.take_rows(Xa, tr),
        "X_validation", u.take_rows(Xa, va),
        "X_test", u.take_rows(Xa, holdout),
        "train_index", tr,
        "validation_index", va,
        "test_index", holdout
    );
    if y != null {
        let ya = core.to_1d(y, "train_validation_test_split");
        out["y_train"] = u.from_list(labels_at_list(ya, tr));
        out["y_validation"] = u.from_list(labels_at_list(ya, va));
        out["y_test"] = u.from_list(labels_at_list(ya, holdout));
    }
    return out;
}

/// Values of a 1-D array at the given row indices.
public fn labels_at_list(a, idx: list) -> list {
    let out = list();
    let i = 0;
    while i < len(idx) {
        out.push(a.data[idx[i]]);
        i += 1;
    }
    return out;
}

/// A 1-D array as a plain list.
public fn list_of_values(a) -> list {
    let out = list();
    let i = 0;
    while i < len(a.data) {
        out.push(a.data[i]);
        i += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// 2. cross-validation iterators
// ---------------------------------------------------------------------------

/// Plain K-fold.
public class KFold {
    public let n_splits: int;
    public let shuffle: bool;
    public let random_state: any;

    fn new(n_splits: int = 5, shuffle: bool = true, random_state = null) {
        self.n_splits = n_splits;
        self.shuffle = shuffle;
        self.random_state = random_state;
    }

    /// List of `map("train_index", .., "test_index", ..)` folds.
    public fn split(self, n: int) -> list {
        let parts = u.kfold_indices(n, self.n_splits, self.shuffle,
                                    u.random_state(self.random_state));
        let out = list();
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
            out.push(map("train_index", tr, "test_index", te, "fold", f));
            f += 1;
        }
        return out;
    }

    public fn get_n_splits(self) -> int {
        return self.n_splits;
    }
}

/// Class-stratified K-fold.
public class StratifiedKFold {
    public let n_splits: int;
    public let shuffle: bool;
    public let random_state: any;

    fn new(n_splits: int = 5, shuffle: bool = true, random_state = null) {
        self.n_splits = n_splits;
        self.shuffle = shuffle;
        self.random_state = random_state;
    }

    public fn split(self, y: list) -> list {
        let parts = u.stratified_kfold_indices(y, self.n_splits, self.shuffle,
                                               u.random_state(self.random_state));
        let out = list();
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
            out.push(map("train_index", tr, "test_index", te, "fold", f));
            f += 1;
        }
        return out;
    }

    public fn get_n_splits(self) -> int {
        return self.n_splits;
    }
}

/// K-fold repeated with different shuffles.
public class RepeatedKFold {
    public let n_splits: int;
    public let n_repeats: int;
    public let random_state: any;

    fn new(n_splits: int = 5, n_repeats: int = 3, random_state = null) {
        self.n_splits = n_splits;
        self.n_repeats = n_repeats;
        self.random_state = random_state;
    }

    public fn split(self, n: int) -> list {
        let base = u.random_state(self.random_state);
        let out = list();
        let r = 0;
        while r < self.n_repeats {
            let parts = u.kfold_indices(n, self.n_splits, true, base);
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
                out.push(map("train_index", tr, "test_index", te,
                             "fold", f, "repeat", r));
                f += 1;
            }
            r += 1;
        }
        return out;
    }

    public fn get_n_splits(self) -> int {
        return self.n_splits * self.n_repeats;
    }
}

/// Leave-one-out: every sample is a test fold exactly once.
public class LeaveOneOut {
    fn new() {
    }

    public fn split(self, n: int) -> list {
        let out = list();
        let i = 0;
        while i < n {
            let tr = list();
            let j = 0;
            while j < n {
                if j != i {
                    tr.push(j);
                }
                j += 1;
            }
            out.push(map("train_index", tr, "test_index", list(i), "fold", i));
            i += 1;
        }
        return out;
    }

    public fn get_n_splits(self) -> int {
        return 0;
    }
}

/// Leave-p-out: every p-subset is a test fold. Can explode combinatorially.
public class LeavePOut {
    public let p: int;

    fn new(p: int = 1) {
        self.p = p;
    }

    public fn split(self, n: int) -> list {
        if self.p < 1 or self.p >= n {
            throw "LeavePOut: p must satisfy 1 <= p < n_samples";
        }
        let combos = combinations(n, self.p);
        let out = list();
        let c = 0;
        while c < len(combos) {
            let te = combos[c];
            let in_test = map();
            let q = 0;
            while q < len(te) {
                in_test[string(te[q])] = true;
                q += 1;
            }
            let tr = list();
            let i = 0;
            while i < n {
                if not in_test.has(string(i)) {
                    tr.push(i);
                }
                i += 1;
            }
            out.push(map("train_index", tr, "test_index", te, "fold", c));
            c += 1;
        }
        return out;
    }

    public fn get_n_splits(self) -> int {
        return 0;
    }
}

/// All `k`-subsets of `0..n-1`, in lexicographic order.
public fn combinations(n: int, k: int) -> list {
    let out = list();
    let idx = list();
    let i = 0;
    while i < k {
        idx.push(i);
        i += 1;
    }
    while true {
        let row = list();
        i = 0;
        while i < k {
            row.push(idx[i]);
            i += 1;
        }
        out.push(row);
        // advance
        let pos = k - 1;
        while pos >= 0 and idx[pos] == n - k + pos {
            pos -= 1;
        }
        if pos < 0 {
            break;
        }
        idx[pos] = idx[pos] + 1;
        let q = pos + 1;
        while q < k {
            idx[q] = idx[q - 1] + 1;
            q += 1;
        }
    }
    return out;
}

/// K-fold that keeps every group inside a single fold.
public class GroupKFold {
    public let n_splits: int;

    fn new(n_splits: int = 5) {
        self.n_splits = n_splits;
    }

    public fn split(self, groups: list) -> list {
        let order = list();
        let seen = map();
        let i = 0;
        while i < len(groups) {
            let key = string(groups[i]);
            if not seen.has(key) {
                seen[key] = true;
                order.push(key);
            }
            i += 1;
        }
        if len(order) < self.n_splits {
            throw "GroupKFold: fewer groups (" + string(len(order)) + ") than splits (" + string(self.n_splits) + ")";
        }
        let bucket = map();
        i = 0;
        while i < len(order) {
            bucket[order[i]] = i % self.n_splits;
            i += 1;
        }
        let out = list();
        let f = 0;
        while f < self.n_splits {
            let tr = list();
            let te = list();
            i = 0;
            while i < len(groups) {
                if int(bucket[string(groups[i])]) == f {
                    te.push(i);
                } else {
                    tr.push(i);
                }
                i += 1;
            }
            out.push(map("train_index", tr, "test_index", te, "fold", f));
            f += 1;
        }
        return out;
    }

    public fn get_n_splits(self) -> int {
        return self.n_splits;
    }
}

/// Expanding-window splitter class: every fold trains on the past and tests on
/// the immediately following block. Wraps the same logic as the
/// `time_series_split` function, but as a `.split(...)` object so
/// `cross_val_score` / `cross_validate` / the search classes accept it via
/// `resolve_folds` (`cv = TimeSeriesSplit(5)`).
public class TimeSeriesSplit {
    public let n_splits: int;
    public let test_size: any;

    fn new(n_splits: int = 5, test_size = null) {
        self.n_splits = n_splits;
        self.test_size = test_size;
    }

    /// `split(n)` — n is the number of samples. Also accepts a label list
    /// (only its length is used): `resolve_folds` duck-types splitters with
    /// `split(y)` when labels are present, and time-series folds ignore them.
    public fn split(self, n) -> list {
        let count = n;
        if type_of(count) == "list" {
            count = len(count);
        }
        count = int(count);
        if self.n_splits < 2 {
            throw "TimeSeriesSplit: n_splits must be >= 2";
        }
        let ts = self.test_size;
        if ts == null {
            ts = float(count) / float(self.n_splits + 1);
        }
        let step = int(float(ts));
        if step < 1 {
            step = 1;
        }
        let out = list();
        let f = 0;
        while f < self.n_splits {
            let test_start = count - (self.n_splits - f) * step;
            let test_end = test_start + step;
            if test_start < 1 {
                f += 1;
                continue;
            }
            if test_end > count {
                test_end = count;
            }
            let tr = list();
            let i = 0;
            while i < test_start {
                tr.push(i);
                i += 1;
            }
            let te = list();
            i = test_start;
            while i < test_end {
                te.push(i);
                i += 1;
            }
            out.push(map("train_index", tr, "test_index", te, "fold", f));
            f += 1;
        }
        if len(out) == 0 {
            throw "TimeSeriesSplit: not enough samples (" + string(count) + ") for " + string(self.n_splits) + " splits";
        }
        return out;
    }

    public fn get_n_splits(self) -> int {
        return self.n_splits;
    }
}

/// Random group-wise split: whole groups land on the test side, everything
/// else on the train side. Wraps the `group_split` index logic as a splitter
/// class; pass it through `cv =` and set `groups =` on the call.
public class GroupShuffleSplit {
    public let n_splits: int;
    public let test_size: float;
    public let random_state: any;

    fn new(n_splits: int = 1, test_size: float = 0.25, random_state = null) {
        self.n_splits = n_splits;
        self.test_size = test_size;
        self.random_state = random_state;
    }

    /// `split(groups)` — the group label of every row.
    public fn split(self, groups: list) -> list {
        let out = list();
        let s = 0;
        while s < self.n_splits {
            let rng = u.random_state(self.random_state);
            if self.n_splits > 1 {
                // different seed per repeat, derived deterministically
                rng = u.RandomState(seed_for(seed_for(s + 1) + 17));
            }
            let uniq = list();
            let seen = map();
            let i = 0;
            while i < len(groups) {
                let key = string(groups[i]);
                if not seen.has(key) {
                    seen[key] = true;
                    uniq.push(key);
                }
                i += 1;
            }
            if len(uniq) < 2 {
                throw "GroupShuffleSplit: at least two groups are required";
            }
            let order = rng.shuffle(uniq);
            let n_test = int(float(len(order)) * self.test_size + 0.5);
            if n_test < 1 {
                n_test = 1;
            }
            if n_test >= len(order) {
                n_test = len(order) - 1;
            }
            let test_keys = map();
            i = 0;
            while i < n_test {
                test_keys[order[i]] = true;
                i += 1;
            }
            let tr = list();
            let te = list();
            i = 0;
            while i < len(groups) {
                if test_keys.has(string(groups[i])) {
                    te.push(i);
                } else {
                    tr.push(i);
                }
                i += 1;
            }
            out.push(map("train_index", tr, "test_index", te,
                         "fold", s, "repeat", s));
            s += 1;
        }
        return out;
    }

    public fn get_n_splits(self) -> int {
        return self.n_splits;
    }
}

/// K-fold that keeps every group inside a single fold AND keeps the class
/// ratio roughly constant per fold. Groups are assigned round-robin, largest
/// group first, choosing the bucket whose class mix is furthest from the
/// global mix — a greedy stratification, not sklearn's exact solver (the
/// difference is documented in algorithms.md).
public class StratifiedGroupKFold {
    public let n_splits: int;

    fn new(n_splits: int = 5) {
        self.n_splits = n_splits;
    }

    /// `split(y_and_groups)` is not expressible in one argument, so this class
    /// takes a list of `map("y", row_labels, "groups", row_groups)` rows —
    /// build it with `stratified_group_rows(y, groups)`.
    public fn split(self, rows: list) -> list {
        if self.n_splits < 2 {
            throw "StratifiedGroupKFold: n_splits must be >= 2";
        }
        // per-group class counts
        let group_counts = map();
        let order = list();
        let group_size = map();
        let i = 0;
        while i < len(rows) {
            let g = string(rows[i]["groups"]);
            let c = string(rows[i]["y"]);
            if not group_counts.has(g) {
                group_counts[g] = map();
                group_size[g] = 0;
                order.push(g);
            }
            let m = group_counts[g];
            if m.has(c) {
                m[c] = m[c] + 1;
            } else {
                m[c] = 1;
            }
            group_size[g] = group_size[g] + 1;
            i += 1;
        }
        if len(order) < self.n_splits {
            throw "StratifiedGroupKFold: fewer groups (" + string(len(order)) + ") than splits (" + string(self.n_splits) + ")";
        }
        // global class counts (for the target mix)
        let global_counts = map();
        let n_total = 0;
        i = 0;
        while i < len(rows) {
            let c = string(rows[i]["y"]);
            if global_counts.has(c) {
                global_counts[c] = global_counts[c] + 1;
            } else {
                global_counts[c] = 1;
            }
            n_total += 1;
            i += 1;
        }
        // largest-first assignment to the most under-filled bucket
        // (sort groups by size descending, ties by first appearance)
        let sizes = list();
        let gi0 = 0;
        while gi0 < len(order) {
            sizes.push(group_size[order[gi0]]);
            gi0 += 1;
        }
        let ord = u.argsort_floats(sizes, true);
        let sorted_groups = list();
        let oi = 0;
        while oi < len(ord) {
            sorted_groups.push(order[ord[oi]]);
            oi += 1;
        }
        let bucket_counts = list();
        let bucket_sizes = list();
        let b = 0;
        while b < self.n_splits {
            bucket_counts.push(map());
            bucket_sizes.push(0);
            b += 1;
        }
        let assignment = map();
        let gi = 0;
        while gi < len(sorted_groups) {
            let g = sorted_groups[gi];
            // Objective: put the group where it lands on the SMALLEST bucket
            // (this alone guarantees every bucket fills), breaking near-ties —
            // buckets within a couple of rows of each other — by class balance:
            // the size-weighted squared deviation of the bucket's class
            // PROPORTIONS from the global mix.
            //
            // The class term has to stay small relative to the size term. cdev
            // is a sum of squared proportion errors, so a bucket missing one of
            // three classes scores ~0.11 and a badly mixed one ~0.67; weighting
            // that by 100 made class balance worth 11-67 rows, which beat the
            // 10-row size difference every time and piled every group into
            // bucket 0 (fold 0 then tested the entire dataset and every other
            // fold had an empty training set). A weight of 3 lets class balance
            // decide only when the buckets are within about three rows.
            let best_b = 0;
            let best_dev = 1.0e18;
            b = 0;
            while b < self.n_splits {
                let size_after = bucket_sizes[b] + group_size[g];
                let cdev = 0.0;
                let cs = global_counts.keys();
                let ci = 0;
                while ci < len(cs) {
                    let c = cs[ci];
                    let gprop = u.safe_div(float(global_counts[c]), float(n_total));
                    let have = 0;
                    let m = bucket_counts[b];
                    if m.has(c) {
                        have = m[c];
                    }
                    let added = have;
                    let gm = group_counts[g];
                    if gm.has(c) {
                        added += gm[c];
                    }
                    let prop = u.safe_div(float(added), float(size_after));
                    let dv = prop - gprop;
                    cdev += dv * dv;
                    ci += 1;
                }
                let dev = float(size_after) + 3.0 * cdev;
                if dev < best_dev {
                    best_dev = dev;
                    best_b = b;
                }
                b += 1;
            }
            assignment[g] = best_b;
            let gm = group_counts[g];
            let m = bucket_counts[best_b];
            let cs = gm.keys();
            let ci = 0;
            while ci < len(cs) {
                let c = cs[ci];
                if m.has(c) {
                    m[c] = m[c] + gm[c];
                } else {
                    m[c] = gm[c];
                }
                ci += 1;
            }
            bucket_sizes[best_b] += group_size[g];
            gi += 1;
        }
        let out = list();
        let f = 0;
        while f < self.n_splits {
            let tr = list();
            let te = list();
            i = 0;
            while i < len(rows) {
                if int(assignment[string(rows[i]["groups"])]) == f {
                    te.push(i);
                } else {
                    tr.push(i);
                }
                i += 1;
            }
            out.push(map("train_index", tr, "test_index", te, "fold", f));
            f += 1;
        }
        return out;
    }

    public fn get_n_splits(self) -> int {
        return self.n_splits;
    }
}

/// Helper for `StratifiedGroupKFold.split`: zip row labels and groups into the
/// row maps it expects.
public fn stratified_group_rows(y, groups: list) -> list {
    let ya = core.to_1d(y, "stratified_group_rows");
    if len(ya.data) != len(groups) {
        throw "stratified_group_rows: y has " + string(len(ya.data)) + " rows, groups has " + string(len(groups));
    }
    let out = list();
    let i = 0;
    while i < len(groups) {
        out.push(map("y", ya.data[i], "groups", groups[i]));
        i += 1;
    }
    return out;
}

/// Apply a scorer: a metric name, or a function value `fn(y_true, y_pred)`.
/// All named scorers are "higher is better"; a callable is taken at face value
/// (return a negated error yourself if you want "higher is better").
/// A callable cannot be persisted — save_model refuses it, like any closure.
public fn score_estimator(est, X, y, scoring) -> float {
    if type_of(scoring) == "function" {
        return scoring(y, est.predict(X));
    }
    if scoring == "accuracy" {
        return met.accuracy_score(y, est.predict(X));
    }
    if scoring == "balanced_accuracy" {
        return met.balanced_accuracy_score(y, est.predict(X));
    }
    if scoring == "f1" or scoring == "f1_macro" {
        return met.f1_score(y, est.predict(X), "macro");
    }
    if scoring == "f1_binary" {
        return met.f1_score(y, est.predict(X));
    }
    if scoring == "f1_weighted" {
        return met.f1_score(y, est.predict(X), "weighted");
    }
    if scoring == "precision" {
        return met.precision_score(y, est.predict(X), "macro");
    }
    if scoring == "recall" {
        return met.recall_score(y, est.predict(X), "macro");
    }
    if scoring == "roc_auc" {
        let P = est.predict_proba(X);
        let k = P.shape[1];
        if k == 2 {
            return met.roc_auc_score(y, proba_column(P, 1));
        }
        return met.roc_auc_score(y, P);
    }
    if scoring == "log_loss" {
        return -met.log_loss(y, est.predict_proba(X));
    }
    if scoring == "matthews" or scoring == "mcc" {
        return met.matthews_corrcoef(y, est.predict(X));
    }
    if scoring == "r2" {
        return met.r2_score(y, est.predict(X));
    }
    if scoring == "explained_variance" {
        return met.explained_variance_score(y, est.predict(X));
    }
    if scoring == "neg_mean_squared_error" or scoring == "neg_mse" {
        return -met.mean_squared_error(y, est.predict(X));
    }
    if scoring == "neg_root_mean_squared_error" or scoring == "neg_rmse" {
        return -met.root_mean_squared_error(y, est.predict(X));
    }
    if scoring == "neg_mean_absolute_error" or scoring == "neg_mae" {
        return -met.mean_absolute_error(y, est.predict(X));
    }
    if scoring == "neg_mean_absolute_percentage_error" or scoring == "neg_mape" {
        return -met.mean_absolute_percentage_error(y, est.predict(X));
    }
    if scoring == "neg_median_absolute_error" {
        return -met.median_absolute_error(y, est.predict(X));
    }
    if scoring == "silhouette" {
        return met.silhouette_score(X, est.labels_);
    }
    if scoring == "adjusted_rand" {
        return met.adjusted_rand_score(y, est.predict(X));
    }
    throw "unknown scoring '" + scoring + "'";
}

/// One column of a probability matrix as a 1-D array.
public fn proba_column(P, c: int) {
    let n = P.shape[0];
    let k = P.shape[1];
    let out = list();
    let i = 0;
    while i < n {
        out.push(P.data[i * k + c]);
        i += 1;
    }
    return u.from_list(out);
}

/// The scorer implied by an estimator kind when none is given.
public fn default_scoring(est, y) -> string {
    // `est.kind()` is the class name ("Ridge"), not the family, so dispatch on
    // `family()` — comparing the class name against "regressor" silently fell
    // through to "accuracy" and scored regression models as 0.0.
    // Pipeline and the search classes override `family()` to report the family
    // of the estimator they wrap, so this stays correct for composites.
    let fam = est.family();
    if fam == "classifier" {
        return "accuracy";
    }
    if fam == "regressor" {
        return "r2";
    }
    if fam == "clusterer" {
        return "silhouette";
    }
    return "accuracy";
}

// ---------------------------------------------------------------------------
// 4. cross-validation
// ---------------------------------------------------------------------------

/// Fit on each training fold, score on each test fold; returns the score list.
public fn cross_val_score(est, X, y = null, cv = 5, scoring = null,
                          groups = null) -> list {
    let Xa = core.check_X("cross_val_score", X);
    let n = Xa.shape[0];
    let folds = resolve_folds(cv, n, y, groups);
    let sc = scoring;
    if type_of(sc) == "list" {
        throw "cross_val_score: pass ONE metric; use cross_validate for a multi-metric report";
    }
    if sc == null {
        sc = default_scoring(est, y);
    }
    let out = list();
    let f = 0;
    while f < len(folds) {
        let tr = folds[f]["train_index"];
        let te = folds[f]["test_index"];
        let Xtr = u.take_rows(Xa, tr);
        let Xte = u.take_rows(Xa, te);
        let cand = est.clone();
        if y == null {
            cand.fit(Xtr);
            out.push(score_estimator(cand, Xte, null, sc));
        } else {
            let ya = core.to_1d(y, "cross_val_score");
            let ytr = u.from_list(labels_at_list(ya, tr));
            let yte = u.from_list(labels_at_list(ya, te));
            cand.fit(Xtr, ytr);
            out.push(score_estimator(cand, Xte, yte, sc));
        }
        f += 1;
    }
    return out;
}

/// Cross-validation returning both the scores and per-fold timings.
/// Cross-validation returning both the scores and per-fold timings.
///
/// `scoring` may be a single metric (name or callable) or a LIST of them. With
/// a list, one fit per fold scores every metric; the top-level `test_score` /
/// `mean` / `std` describe the FIRST metric (backward compatible), and
/// `per_metric` carries `<name>_scores`, `<name>_mean`, `<name>_std` for all
/// of them. Callables are named `callable_1`, `callable_2`, … in the report.
public fn cross_validate(est, X, y = null, cv = 5, scoring = null,
                         groups = null) -> map {
    let Xa = core.check_X("cross_validate", X);
    let n = Xa.shape[0];
    let folds = resolve_folds(cv, n, y, groups);
    let sc = scoring;
    if sc == null {
        sc = default_scoring(est, y);
    }
    let multi = type_of(sc) == "list";
    let metrics = list();
    let names = list();
    if multi {
        let mi = 0;
        while mi < len(sc) {
            metrics.push(sc[mi]);
            if type_of(sc[mi]) == "function" {
                names.push("callable_" + string(mi + 1));
            } else {
                names.push(string(sc[mi]));
            }
            mi += 1;
        }
        if len(metrics) == 0 {
            throw "cross_validate: scoring list is empty";
        }
    } else {
        metrics.push(sc);
        names.push("score");
    }
    // one list of fold scores per metric
    let by_metric = list();
    let mi = 0;
    while mi < len(metrics) {
        by_metric.push(list());
        mi += 1;
    }
    let fit_times = list();
    let score_times = list();
    let sizes = list();
    let f = 0;
    while f < len(folds) {
        let tr = folds[f]["train_index"];
        let te = folds[f]["test_index"];
        let Xtr = u.take_rows(Xa, tr);
        let Xte = u.take_rows(Xa, te);
        let cand = est.clone();
        let t0 = now_ms();
        if y == null {
            cand.fit(Xtr);
        } else {
            let ya = core.to_1d(y, "cross_validate");
            cand.fit(Xtr, u.from_list(labels_at_list(ya, tr)));
        }
        let t1 = now_ms();
        let yte = null;
        if y != null {
            let ya2 = core.to_1d(y, "cross_validate");
            yte = u.from_list(labels_at_list(ya2, te));
        }
        mi = 0;
        while mi < len(metrics) {
            by_metric[mi].push(score_estimator(cand, Xte, yte, metrics[mi]));
            mi += 1;
        }
        let t2 = now_ms();
        fit_times.push(t1 - t0);
        score_times.push(t2 - t1);
        sizes.push(len(tr));
        f += 1;
    }
    let out = map(
        "test_score", by_metric[0],
        "mean", mean_of(by_metric[0]),
        "std", std_of(by_metric[0]),
        "fit_time", fit_times,
        "score_time", score_times,
        "train_size", sizes,
        "scoring", sc
    );
    if multi {
        let per = map();
        mi = 0;
        while mi < len(metrics) {
            per[names[mi] + "_scores"] = by_metric[mi];
            per[names[mi] + "_mean"] = mean_of(by_metric[mi]);
            per[names[mi] + "_std"] = std_of(by_metric[mi]);
            mi += 1;
        }
        out["per_metric"] = per;
        out["metrics"] = names;
    }
    return out;
}

/// Out-of-fold predictions, useful for stacking and residual analysis.
///
/// `method` selects what each fold's fitted clone produces:
/// - `"predict"` (default): class labels or values, returned as a 1-D NDArray;
/// - `"predict_proba"`: (n, k) matrix whose columns are aligned to the sorted
///   unique labels of `y` — folds that never saw a class emit 0.0 in that
///   column (this is what enables hand-rolled OOF stacking and calibration);
/// - `"decision_function"`: 1-D margins.
public fn cross_val_predict(est, X, y = null, cv = 5, method: string = "predict",
                            groups = null) {
    let Xa = core.check_X("cross_val_predict", X);
    let n = Xa.shape[0];
    let folds = resolve_folds(cv, n, y, groups);
    if method != "predict" and method != "predict_proba" and method != "decision_function" {
        throw "cross_val_predict: method must be 'predict', 'predict_proba' or 'decision_function'";
    }
    if method != "predict" and y == null {
        throw "cross_val_predict: method='" + method + "' needs y (the class alignment needs the labels)";
    }
    if method == "predict" {
        let out = list();
        let i = 0;
        while i < n {
            out.push(0.0);
            i += 1;
        }
        let f = 0;
        while f < len(folds) {
            let tr = folds[f]["train_index"];
            let te = folds[f]["test_index"];
            let cand = est.clone();
            if y == null {
                cand.fit(u.take_rows(Xa, tr));
            } else {
                let ya = core.to_1d(y, "cross_val_predict");
                cand.fit(u.take_rows(Xa, tr), u.from_list(labels_at_list(ya, tr)));
            }
            let p = cand.predict(u.take_rows(Xa, te));
            let q = 0;
            while q < len(te) {
                out[te[q]] = p.data[q];
                q += 1;
            }
            f += 1;
        }
        return u.from_list(out);
    }
    // proba / decision_function: scatter per-row outputs into an (n, k) matrix
    // aligned to the global class list.
    let ya = core.to_1d(y, "cross_val_predict");
    let classes = unique_labels_sorted(list_of_values(ya));
    let k = len(classes);
    let cls_index = map();
    let i = 0;
    while i < k {
        cls_index[string(classes[i])] = i;
        i += 1;
    }
    let out = list();
    i = 0;
    while i < n * k {
        out.push(0.0);
        i += 1;
    }
    let f = 0;
    while f < len(folds) {
        let tr = folds[f]["train_index"];
        let te = folds[f]["test_index"];
        let cand = est.clone();
        cand.fit(u.take_rows(Xa, tr), u.from_list(labels_at_list(ya, tr)));
        let te_rows = u.take_rows(Xa, te);
        if method == "predict_proba" {
            let P = cand.predict_proba(te_rows);
            let fold_classes = cand.classes_;
            let kk = P.shape[1];
            // map fold column -> global column
            let colmap = list();
            let c = 0;
            while c < kk {
                let gk = string(fold_classes[c]);
                if not cls_index.has(gk) {
                    throw "cross_val_predict: fold produced class " + gk + " which is not in y";
                }
                colmap.push(cls_index[gk]);
                c += 1;
            }
            let q = 0;
            while q < len(te) {
                let r = te[q];
                let c = 0;
                while c < kk {
                    out[r * k + colmap[c]] = P.data[q * kk + c];
                    c += 1;
                }
                q += 1;
            }
        } else {
            let D = cand.decision_function(te_rows);
            if len(D.shape) == 2 {
                // (n, k) margins: align columns like proba when possible
                let fold_classes = cand.classes_;
                let kk = D.shape[1];
                let q = 0;
                while q < len(te) {
                    let r = te[q];
                    let c = 0;
                    while c < kk {
                        if cls_index.has(string(fold_classes[c])) {
                            out[r * k + cls_index[string(fold_classes[c])]] = D.data[q * kk + c];
                        }
                        c += 1;
                    }
                    q += 1;
                }
            } else {
                let q = 0;
                while q < len(te) {
                    out[te[q] * k] = D.data[q];
                    q += 1;
                }
            }
        }
        f += 1;
    }
    // assemble the (n, k) NDArray from the flat scatter buffer
    let rows = list();
    let r = 0;
    while r < n {
        let row = list();
        let c = 0;
        while c < k {
            row.push(out[r * k + c]);
            c += 1;
        }
        rows.push(row);
        r += 1;
    }
    return u.from_rows(rows, k);
}

/// Sorted unique labels of a plain list (`u.unique_floats` already sorts).
public fn unique_labels_sorted(xs: list) -> list {
    return u.unique_floats(xs);
}

/// Permutation significance test: compares the true cross-validated score
/// against the score distribution under shuffled labels.
///
/// Returns a map:
/// - `score` — the real mean CV score;
/// - `pvalue` — (1 + #{permuted mean >= score}) / (1 + n_permutations);
/// - `permutation_scores` — the per-permutation means;
/// - `null_mean`, `null_std` — their distribution.
/// A small pvalue means the model genuinely uses the label structure.
public fn permutation_test_score(est, X, y, cv = 5, scoring = null,
                                 groups = null, n_permutations: int = 100,
                                 random_state = null) -> map {
    let ya = core.to_1d(y, "permutation_test_score");
    let labels = list_of_values(ya);
    let true_scores = cross_val_score(est, X, y, cv, scoring, groups);
    let score = mean_of(true_scores);
    let rng = u.random_state(random_state);
    let perms = list();
    let i = 0;
    while i < n_permutations {
        let shuffled = rng.shuffle(labels);
        let s = cross_val_score(est, X, u.from_list(shuffled), cv, scoring, groups);
        let m = mean_of(s);
        perms.push(m);
        i += 1;
    }
    let hits = 0;
    i = 0;
    while i < len(perms) {
        if perms[i] >= score {
            hits += 1;
        }
        i += 1;
    }
    let pvalue = (float(hits) + 1.0) / (float(n_permutations) + 1.0);
    return map(
        "score", score,
        "pvalue", pvalue,
        "permutation_scores", perms,
        "null_mean", mean_of(perms),
        "null_std", std_of(perms)
    );
}

/// Normalise a `cv` argument into a list of fold maps.
public fn resolve_folds(cv, n: int, y = null, groups = null) -> list {
    if type_of(cv) == "int" {
        let k = int(cv);
        if y != null {
            let ya = core.to_1d(y, "resolve_folds");
            return StratifiedKFold(k, true, null).split(list_of_values(ya));
        }
        return KFold(k, true, null).split(n);
    }
    if type_of(cv) == "list" {
        return cv;
    }
    // an iterator object
    if groups != null {
        return cv.split(groups);
    }
    if y != null {
        let ya = core.to_1d(y, "resolve_folds");
        return cv.split(list_of_values(ya));
    }
    return cv.split(n);
}

/// Arithmetic mean of a list of floats.
public fn mean_of(xs: list) -> float {
    if len(xs) == 0 {
        return 0.0;
    }
    let s = 0.0;
    let i = 0;
    while i < len(xs) {
        s += xs[i];
        i += 1;
    }
    return s / float(len(xs));
}

/// Deterministic seed derived from an integer.
public fn seed_for(i: int) -> int {
    return (i * 7919 + 104729) % 2147483647;
}

/// Population standard deviation of a list of floats.
public fn std_of(xs: list) -> float {
    let n = len(xs);
    if n < 2 {
        return 0.0;
    }
    let m = mean_of(xs);
    let s = 0.0;
    let i = 0;
    while i < n {
        let dv = xs[i] - m;
        s += dv * dv;
        i += 1;
    }
    return sqrt(s / float(n));
}

// ---------------------------------------------------------------------------
// 5. hyper-parameter search
// ---------------------------------------------------------------------------

/// Cartesian product of a parameter grid.
public fn grid_combinations(grid: map) -> list {
    let keys = grid.keys();
    let out = list();
    if len(keys) == 0 {
        out.push(map());
        return out;
    }
    let acc = list();
    acc.push(map());
    let ki = 0;
    while ki < len(keys) {
        let key = keys[ki];
        let values = grid[key];
        let nxt = list();
        let a = 0;
        while a < len(acc) {
            let v = 0;
            while v < len(values) {
                let m = u.copy_map(acc[a]);
                m[key] = values[v];
                nxt.push(m);
                v += 1;
            }
            a += 1;
        }
        acc = nxt;
        ki += 1;
    }
    return acc;
}

/// Stable identifier for a parameter combination (keys *and* values).
public fn param_key(m: map) -> string {
    let ks = list();
    for k in m {
        ks.push(string(k));
    }
    ks = u.sort_strings(ks);
    let out = "";
    let i = 0;
    while i < len(ks) {
        if i > 0 {
            out += "|";
        }
        out += ks[i] + "=" + string(m[ks[i]]);
        i += 1;
    }
    return out;
}

/// Exhaustive search over a parameter grid.
public class GridSearchCV extends BaseEstimator {
    public let best_params_: map;
    public let best_score_: float;
    public let best_estimator_: any;
    public let cv_results_: map;
    public let n_candidates_: int;
    /// Position of the winning parameter combination in `cv_results_` (-1 unfitted).
    public let best_index_: int;
    /// Milliseconds spent on the final refit (0 when refit is disabled).
    public let refit_time_: float;

    fn new(estimator, param_grid: map, cv: int = 5, scoring = null,
           refit: bool = true) {
        self._init("search");
        self._params = map(
            "estimator", estimator,
            "param_grid", param_grid,
            "cv", cv,
            "scoring", scoring,
            "refit", refit
        );
        self.best_params_ = map();
        self.best_score_ = -1.0e18;
        self.best_estimator_ = null;
        self.cv_results_ = map();
        self.n_candidates_ = 0;
        self.best_index_ = -1;
        self.refit_time_ = 0.0;
    }

    public fn fit(self, X, y = null, groups = null) {
        core.note_feature_names(self, X);
        let Xa = core.check_X("GridSearchCV.fit", X);
        let combos = grid_combinations(self._params["param_grid"]);
        let base = self._params["estimator"];
        let cv = self._params["cv"];
        let scoring = self._params["scoring"];
        let results = list();
        let best = null;
        let best_score = -1.0e18;
        let best_map = map();
        let best_idx = -1;
        let c = 0;
        while c < len(combos) {
            let combo = combos[c];
            let cand = base.clone();
            cand.set_params(combo);
            let scores = cross_val_score(cand, Xa, y, cv, scoring, groups);
            let mean = mean_of(scores);
            results.push(map(
                "params", combo,
                "mean_test_score", mean,
                "std_test_score", std_of(scores),
                "split_scores", scores
            ));
            if mean > best_score {
                best_score = mean;
                best_map = combo;
                best = cand;
                best_idx = c;
            }
            c += 1;
        }
        self.cv_results_ = map("results", results);
        self.best_score_ = best_score;
        self.best_params_ = best_map;
        self.n_candidates_ = len(combos);
        self.best_index_ = best_idx;
        if self._params["refit"] {
            let rt0 = now_us();
            let fitted = base.clone();
            fitted.set_params(best_map);
            if y == null {
                fitted.fit(Xa);
            } else {
                fitted.fit(Xa, y);
            }
            self.best_estimator_ = fitted;
            self.refit_time_ = float(now_us() - rt0) / 1000.0;
        }
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        return self.best_estimator_.predict(X);
    }

    public fn predict_proba(self, X) {
        return self.best_estimator_.predict_proba(X);
    }

    public fn score(self, X, y) {
        return self.best_estimator_.score(X, y);
    }

    /// A search object inherits the family of the estimator it wraps.
    public fn family(self) -> string {
        return self._params["estimator"].family();
    }

    public fn clone(self) {
        return self._inherit_params(new GridSearchCV(null, map(), 5, null, true));
    }
}

/// Random sampling from parameter distributions.
public class RandomizedSearchCV extends BaseEstimator {
    public let best_params_: map;
    public let best_score_: float;
    public let best_estimator_: any;
    public let cv_results_: map;
    public let n_candidates_: int;
    /// Position of the winning parameter combination in `cv_results_` (-1 unfitted).
    public let best_index_: int;
    /// Milliseconds spent on the final refit (0 when refit is disabled).
    public let refit_time_: float;

    fn new(estimator, param_distributions: map, n_iter: int = 10, cv: int = 5,
           scoring = null, refit: bool = true, random_state = null) {
        self._init("search");
        self._params = map(
            "estimator", estimator,
            "param_distributions", param_distributions,
            "n_iter", n_iter,
            "cv", cv,
            "scoring", scoring,
            "refit", refit,
            "random_state", random_state
        );
        self.best_params_ = map();
        self.best_score_ = -1.0e18;
        self.best_estimator_ = null;
        self.cv_results_ = map();
        self.n_candidates_ = 0;
        self.best_index_ = -1;
        self.refit_time_ = 0.0;
    }

    public fn fit(self, X, y = null, groups = null) {
        core.note_feature_names(self, X);
        let Xa = core.check_X("RandomizedSearchCV.fit", X);
        let dists = self._params["param_distributions"];
        let keys = dists.keys();
        let base = self._params["estimator"];
        let n_iter = int(self._params["n_iter"]);
        let rng = u.random_state(self._params["random_state"]);
        let results = list();
        let best = null;
        let best_score = -1.0e18;
        let best_map = map();
        let best_idx = -1;
        let c = 0;
        while c < n_iter {
            let combo = map();
            let ki = 0;
            while ki < len(keys) {
                let key = keys[ki];
                combo[key] = sample_param(dists[key], rng);
                ki += 1;
            }
            let cand = base.clone();
            cand.set_params(combo);
            let scores = cross_val_score(cand, Xa, y, self._params["cv"], self._params["scoring"], groups);
            let mean = mean_of(scores);
            results.push(map(
                "params", combo,
                "mean_test_score", mean,
                "std_test_score", std_of(scores),
                "split_scores", scores
            ));
            if mean > best_score {
                best_score = mean;
                best_map = combo;
                best = cand;
                best_idx = c;
            }
            c += 1;
        }
        self.cv_results_ = map("results", results);
        self.best_score_ = best_score;
        self.best_params_ = best_map;
        self.n_candidates_ = n_iter;
        self.best_index_ = best_idx;
        if self._params["refit"] {
            let rt0 = now_us();
            let fitted = base.clone();
            fitted.set_params(best_map);
            if y == null {
                fitted.fit(Xa);
            } else {
                fitted.fit(Xa, y);
            }
            self.best_estimator_ = fitted;
            self.refit_time_ = float(now_us() - rt0) / 1000.0;
        }
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        return self.best_estimator_.predict(X);
    }

    public fn predict_proba(self, X) {
        return self.best_estimator_.predict_proba(X);
    }

    public fn score(self, X, y) {
        return self.best_estimator_.score(X, y);
    }

    /// A search object inherits the family of the estimator it wraps.
    public fn family(self) -> string {
        return self._params["estimator"].family();
    }

    public fn clone(self) {
        return self._inherit_params(new RandomizedSearchCV(null, map(), 10, 5, null, true, null));
    }
}

/// Successive halving over RANDOMLY SAMPLED candidates: draws `n_candidates`
/// combinations from the parameter distributions, then runs the same halving
/// loop as `HalvingGridSearchCV` (many candidates on a small budget, survivors
/// get a growing budget).
public class HalvingRandomSearchCV extends BaseEstimator {
    public let best_params_: map;
    public let best_score_: float;
    public let best_estimator_: any;
    public let cv_results_: map;
    /// Position of the winning sampled candidate (-1 unfitted).
    public let best_index_: int;
    /// Milliseconds spent on the final refit (0 when refit is disabled).
    public let refit_time_: float;

    fn new(estimator, param_distributions: map, n_candidates: int = 30,
           cv: int = 3, scoring = null, factor: int = 3,
           min_resources: float = 0.3, max_resources: float = 1.0,
           refit: bool = true, random_state = null) {
        self._init("search");
        self._params = map(
            "estimator", estimator,
            "param_distributions", param_distributions,
            "n_candidates", n_candidates,
            "cv", cv,
            "scoring", scoring,
            "factor", factor,
            "min_resources", min_resources,
            "max_resources", max_resources,
            "refit", refit,
            "random_state", random_state
        );
        self.best_params_ = map();
        self.best_score_ = -1.0e18;
        self.best_estimator_ = null;
        self.cv_results_ = map();
        self.best_index_ = -1;
        self.refit_time_ = 0.0;
    }

    public fn fit(self, X, y = null, groups = null) {
        core.note_feature_names(self, X);
        let Xa = core.check_X("HalvingRandomSearchCV.fit", X);
        let n = Xa.shape[0];
        let dists = self._params["param_distributions"];
        let keys = dists.keys();
        let base = self._params["estimator"];
        let factor = int(self._params["factor"]);
        if factor < 2 {
            factor = 2;
        }
        let rng = u.random_state(self._params["random_state"]);
        // sample the candidate pool up front (deduplicated)
        let combos = list();
        let seen = map();
        let want = int(self._params["n_candidates"]);
        let tries = 0;
        while len(combos) < want and tries < want * 20 {
            let combo = map();
            let ki = 0;
            while ki < len(keys) {
                combo[keys[ki]] = sample_param(dists[keys[ki]], rng);
                ki += 1;
            }
            let kk = param_key(combo);
            if not seen.has(kk) {
                seen[kk] = true;
                combos.push(combo);
            }
            tries += 1;
        }
        if len(combos) == 0 {
            throw "HalvingRandomSearchCV.fit: no candidate could be sampled";
        }
        let frac = float(self._params["min_resources"]);
        let maxfrac = float(self._params["max_resources"]);
        let history = list();
        let alive = combos;
        let best_score = -1.0e18;
        let best_map = map();
        let best_idx = -1;
        let combo_index = map();
        let ci = 0;
        while ci < len(combos) {
            combo_index[param_key(combos[ci])] = ci;
            ci += 1;
        }
        let round_no = 0;
        while len(alive) > 1 {
            let size = int(float(n) * frac);
            if size < 10 {
                size = n;
                if size > 10 {
                    size = 10;
                }
            }
            if size > n {
                size = n;
            }
            let subset = rng.sample_indices(n, size);
            let Xs = u.take_rows(Xa, subset);
            let ys = null;
            if y != null {
                let ya = core.to_1d(y, "fit");
                ys = u.from_list(labels_at_list(ya, subset));
            }
            let scored = list();
            let c = 0;
            while c < len(alive) {
                let cand = base.clone();
                cand.set_params(alive[c]);
                let scores = cross_val_score(cand, Xs, ys, self._params["cv"], self._params["scoring"], null);
                let mean = mean_of(scores);
                scored.push(map("params", alive[c], "score", mean, "resources", size));
                if mean > best_score {
                    best_score = mean;
                    best_map = alive[c];
                }
                c += 1;
            }
            history.push(map("round", round_no, "resources", size, "candidates", scored));
            let vals = list();
            let i = 0;
            while i < len(scored) {
                vals.push(scored[i]["score"]);
                i += 1;
            }
            let order = u.argsort_floats(vals, true);
            let keep = len(alive) / factor;
            if keep < 1 {
                keep = 1;
            }
            let nxt = list();
            let q = 0;
            while q < keep and q < len(order) {
                nxt.push(alive[order[q]]);
                q += 1;
            }
            alive = nxt;
            frac = frac * float(factor);
            if frac > maxfrac {
                frac = maxfrac;
            }
            round_no += 1;
            if size >= n {
                break;
            }
        }
        if len(alive) == 1 {
            let cand = base.clone();
            cand.set_params(alive[0]);
            let scores = cross_val_score(cand, Xa, y, self._params["cv"], self._params["scoring"], groups);
            let mean = mean_of(scores);
            if mean > best_score {
                best_score = mean;
                best_map = alive[0];
            }
        }
        self.cv_results_ = map("rounds", history);
        self.best_score_ = best_score;
        self.best_params_ = best_map;
        if combo_index.has(param_key(best_map)) {
            self.best_index_ = combo_index[param_key(best_map)];
        }
        if self._params["refit"] {
            let rt0 = now_us();
            let fitted = base.clone();
            fitted.set_params(best_map);
            if y == null {
                fitted.fit(Xa);
            } else {
                fitted.fit(Xa, y);
            }
            self.best_estimator_ = fitted;
            self.refit_time_ = float(now_us() - rt0) / 1000.0;
        }
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        return self.best_estimator_.predict(X);
    }

    public fn score(self, X, y) {
        return self.best_estimator_.score(X, y);
    }

    /// A search object inherits the family of the estimator it wraps.
    public fn family(self) -> string {
        return self._params["estimator"].family();
    }

    public fn clone(self) {
        return self._inherit_params(new HalvingRandomSearchCV(null, map(), 30, 3, null, 3, 0.3, 1.0, true, null));
    }
}

/// Draw one value from a parameter distribution.
///
/// A distribution may be a plain list (uniform choice), a `map("low", ..,
/// "high", ..)` for a continuous range, or a `map("low", .., "high", ..,
/// "int", true)` for an integer range.
public fn sample_param(spec, rng) {
    if type_of(spec) == "list" {
        let i = rng.randint(len(spec));
        return spec[i];
    }
    if type_of(spec) == "map" {
        let lo = spec["low"];
        let hi = spec["high"];
        if spec.has("int") {
            if spec["int"] {
                return int(rng.uniform(float(lo), float(hi) + 0.999999));
            }
        }
        return rng.uniform(float(lo), float(hi));
    }
    return spec;
}

/// Successive halving: evaluate many candidates on a small budget, keep the best
/// fraction, and grow the budget for the survivors.
public class HalvingGridSearchCV extends BaseEstimator {
    public let best_params_: map;
    public let best_score_: float;
    public let best_estimator_: any;
    public let cv_results_: map;
    /// Position of the winning parameter combination in the full grid (-1 unfitted).
    public let best_index_: int;
    /// Milliseconds spent on the final refit (0 when refit is disabled).
    public let refit_time_: float;

    fn new(estimator, param_grid: map, cv: int = 3, scoring = null,
           factor: int = 3, min_resources: float = 0.3,
           max_resources: float = 1.0, refit: bool = true,
           random_state = null) {
        self._init("search");
        self._params = map(
            "estimator", estimator,
            "param_grid", param_grid,
            "cv", cv,
            "scoring", scoring,
            "factor", factor,
            "min_resources", min_resources,
            "max_resources", max_resources,
            "refit", refit,
            "random_state", random_state
        );
        self.best_params_ = map();
        self.best_score_ = -1.0e18;
        self.best_estimator_ = null;
        self.cv_results_ = map();
        self.best_index_ = -1;
        self.refit_time_ = 0.0;
    }

    public fn fit(self, X, y = null, groups = null) {
        core.note_feature_names(self, X);
        let Xa = core.check_X("HalvingGridSearchCV.fit", X);
        let n = Xa.shape[0];
        let combos = grid_combinations(self._params["param_grid"]);
        let base = self._params["estimator"];
        let factor = int(self._params["factor"]);
        if factor < 2 {
            factor = 2;
        }
        let rng = u.random_state(self._params["random_state"]);
        let frac = float(self._params["min_resources"]);
        let maxfrac = float(self._params["max_resources"]);
        let history = list();
        let alive = combos;
        let best_score = -1.0e18;
        let best_map = map();
        let best_idx = -1;
        // map each combination to its position in the full grid
        let combo_index = map();
        let ci = 0;
        while ci < len(combos) {
            combo_index[param_key(combos[ci])] = ci;
            ci += 1;
        }
        let round_no = 0;
        while len(alive) > 1 {
            let size = int(float(n) * frac);
            if size < 10 {
                size = n;
                if size > 10 {
                    size = 10;
                }
            }
            if size > n {
                size = n;
            }
            // a fixed subsample shared by all candidates of this round
            let subset = rng.sample_indices(n, size);
            let Xs = u.take_rows(Xa, subset);
            let ys = null;
            if y != null {
                let ya = core.to_1d(y, "fit");
                ys = u.from_list(labels_at_list(ya, subset));
            }
            let scored = list();
            let c = 0;
            while c < len(alive) {
                let cand = base.clone();
                cand.set_params(alive[c]);
                let scores = cross_val_score(cand, Xs, ys, self._params["cv"], self._params["scoring"], null);
                let mean = mean_of(scores);
                scored.push(map("params", alive[c], "score", mean, "resources", size));
                if mean > best_score {
                    best_score = mean;
                    best_map = alive[c];
                }
                c += 1;
            }
            history.push(map("round", round_no, "resources", size, "candidates", scored));
            // keep the best 1/factor
            let vals = list();
            let i = 0;
            while i < len(scored) {
                vals.push(scored[i]["score"]);
                i += 1;
            }
            let order = u.argsort_floats(vals, true);
            let keep = len(alive) / factor;
            if keep < 1 {
                keep = 1;
            }
            let nxt = list();
            let q = 0;
            while q < keep and q < len(order) {
                nxt.push(alive[order[q]]);
                q += 1;
            }
            alive = nxt;
            frac = frac * float(factor);
            if frac > maxfrac {
                frac = maxfrac;
            }
            round_no += 1;
            if size >= n {
                break;
            }
        }
        if len(alive) == 1 {
            let cand = base.clone();
            cand.set_params(alive[0]);
            let scores = cross_val_score(cand, Xa, y, self._params["cv"], self._params["scoring"], groups);
            let mean = mean_of(scores);
            if mean > best_score {
                best_score = mean;
                best_map = alive[0];
            }
        }
        self.cv_results_ = map("rounds", history);
        self.best_score_ = best_score;
        self.best_params_ = best_map;
        if combo_index.has(param_key(best_map)) {
            self.best_index_ = combo_index[param_key(best_map)];
        }
        if self._params["refit"] {
            let rt0 = now_us();
            let fitted = base.clone();
            fitted.set_params(best_map);
            if y == null {
                fitted.fit(Xa);
            } else {
                fitted.fit(Xa, y);
            }
            self.best_estimator_ = fitted;
            self.refit_time_ = float(now_us() - rt0) / 1000.0;
        }
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        return self.best_estimator_.predict(X);
    }

    public fn score(self, X, y) {
        return self.best_estimator_.score(X, y);
    }

    /// A search object inherits the family of the estimator it wraps.
    public fn family(self) -> string {
        return self._params["estimator"].family();
    }

    public fn clone(self) {
        return self._inherit_params(new HalvingGridSearchCV(null, map(), 3, null, 3, 0.3, 1.0, true, null));
    }
}

/// Sequential model-based search over continuous ranges.
///
/// A small random design is followed by expected-improvement-style proposals
/// scored by a Gaussian-process surrogate. With a handful of parameters and a
/// limited budget this is a genuine, if compact, Bayesian optimiser.
public class BayesianSearchCV extends BaseEstimator {
    public let best_params_: map;
    public let best_score_: float;
    public let best_estimator_: any;
    public let history_: list;
    /// Position of the winning combination in the evaluated sequence (-1 unfitted).
    public let best_index_: int;
    /// Milliseconds spent on the final refit (0 when refit is disabled).
    public let refit_time_: float;

    fn new(estimator, search_space: map, n_iter: int = 20, cv: int = 3,
           scoring = null, n_random: int = 5, refit: bool = true,
           random_state = null) {
        self._init("search");
        self._params = map(
            "estimator", estimator,
            "search_space", search_space,
            "n_iter", n_iter,
            "cv", cv,
            "scoring", scoring,
            "n_random", n_random,
            "refit", refit,
            "random_state", random_state
        );
        self.best_params_ = map();
        self.best_score_ = -1.0e18;
        self.best_estimator_ = null;
        self.history_ = list();
        self.best_index_ = -1;
        self.refit_time_ = 0.0;
    }

    public fn fit(self, X, y = null, groups = null) {
        core.note_feature_names(self, X);
        let Xa = core.check_X("BayesianSearchCV.fit", X);
        let space = self._params["search_space"];
        let keys = space.keys();
        let base = self._params["estimator"];
        let rng = u.random_state(self._params["random_state"]);
        let n_iter = int(self._params["n_iter"]);
        let n_rand = int(self._params["n_random"]);
        let seen = map();
        let xs = list();      // list of numeric vectors
        let ys = list();      // scores
        let combos = list();
        let best_score = -1.0e18;
        let best_map = map();
        let best_idx = -1;
        let t = 0;
        let total = n_rand + n_iter;
        while t < total {
            let combo = map();
            if t < n_rand or len(xs) < 3 {
                // random design
                let ki = 0;
                while ki < len(keys) {
                    combo[keys[ki]] = sample_param(space[keys[ki]], rng);
                    ki += 1;
                }
            } else {
                // propose from the surrogate
                combo = propose_bayes(space, keys, xs, ys, rng);
            }
            let key = param_key(combo);
            if seen.has(key) {
                t += 1;
                continue;
            }
            seen[key] = true;
            let cand = base.clone();
            cand.set_params(combo);
            let scores = cross_val_score(cand, Xa, y, self._params["cv"], self._params["scoring"], groups);
            let mean = mean_of(scores);
            xs.push(vectorise(combo, keys));
            ys.push(mean);
            combos.push(combo);
            self.history_.push(map("params", combo, "score", mean));
            if mean > best_score {
                best_score = mean;
                best_map = combo;
                best_idx = len(combos) - 1;
            }
            t += 1;
        }
        self.best_score_ = best_score;
        self.best_params_ = best_map;
        self.best_index_ = best_idx;
        if self._params["refit"] {
            let rt0 = now_us();
            let fitted = base.clone();
            fitted.set_params(best_map);
            if y == null {
                fitted.fit(Xa);
            } else {
                fitted.fit(Xa, y);
            }
            self.best_estimator_ = fitted;
            self.refit_time_ = float(now_us() - rt0) / 1000.0;
        }
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        return self.best_estimator_.predict(X);
    }

    public fn score(self, X, y) {
        return self.best_estimator_.score(X, y);
    }

    /// A search object inherits the family of the estimator it wraps.
    public fn family(self) -> string {
        return self._params["estimator"].family();
    }

    public fn clone(self) {
        return self._inherit_params(new BayesianSearchCV(null, map(), 20, 3, null, 5, true, null));
    }
}

/// Numeric encoding of a parameter combination (numeric ranges only).
public fn vectorise(combo: map, keys: list) -> list {
    let out = list();
    let i = 0;
    while i < len(keys) {
        let v = combo[keys[i]];
        if type_of(v) == "string" {
            out.push(float(len(v)));
        } else {
            out.push(float(v));
        }
        i += 1;
    }
    return out;
}

/// Propose the next point by maximising an expected-improvement proxy over a
/// random candidate pool scored by a squared-exponential kernel regressor.
public fn propose_bayes(space: map, keys: list, xs: list, ys: list, rng) -> map {
    let dim = len(keys);
    let pool = 200;
    let best_y = -1.0e18;
    let i = 0;
    while i < len(ys) {
        if ys[i] > best_y {
            best_y = ys[i];
        }
        i += 1;
    }
    let best_c = null;
    let best_ei = -1.0e18;
    let p = 0;
    while p < pool {
        let combo = map();
        let vec = list();
        let ki = 0;
        while ki < len(keys) {
            let v = sample_param(space[keys[ki]], rng);
            combo[keys[ki]] = v;
            vec.push(float(v));
            ki += 1;
        }
        let mu = gp_predict(xs, ys, vec);
        let sigma = gp_sigma(xs, vec);
        let improvement = mu - best_y - 0.01;
        let ei = improvement * sigma;
        if sigma > 0.0 {
            ei = improvement * sigma + sigma * sigma * 0.5;
        }
        if ei > best_ei {
            best_ei = ei;
            best_c = combo;
        }
        p += 1;
    }
    return best_c;
}

/// Kernel-weighted mean prediction.
public fn gp_predict(xs: list, ys: list, vec: list) -> float {
    let num = 0.0;
    let den = 0.0;
    let i = 0;
    while i < len(xs) {
        let w = exp(-0.5 * dist2(xs[i], vec));
        num += w * ys[i];
        den += w;
        i += 1;
    }
    if den <= 0.0 {
        return mean_of(ys);
    }
    return num / den;
}

/// Kernel-weighted predictive standard deviation.
public fn gp_sigma(xs: list, vec: list) -> float {
    let num = 0.0;
    let den = 0.0;
    let i = 0;
    while i < len(xs) {
        let w = exp(-0.5 * dist2(xs[i], vec));
        num += w * dist2(xs[i], vec);
        den += w;
        i += 1;
    }
    if den <= 0.0 {
        return 1.0;
    }
    return sqrt(num / den + 1.0e-9);
}

/// Squared Euclidean distance between two vectors.
public fn dist2(a: list, b: list) -> float {
    let s = 0.0;
    let i = 0;
    while i < len(a) {
        let dv = a[i] - b[i];
        s += dv * dv;
        i += 1;
    }
    return s;
}

// ---------------------------------------------------------------------------
// 6. diagnostics
// ---------------------------------------------------------------------------

/// Training and validation scores as the training set grows.
public fn learning_curve(est, X, y = null, cv: int = 5,
                         train_sizes = null, scoring = null) -> map {
    let Xa = core.check_X("learning_curve", X);
    let n = Xa.shape[0];
    let sc = scoring;
    if sc == null {
        sc = default_scoring(est, y);
    }
    let sizes = train_sizes;
    if sizes == null {
        sizes = list();
        let f = 0.1;
        while f <= 1.0 {
            let s = int(float(n) * f);
            if s >= 2 {
                sizes.push(s);
            }
            f += 0.1;
        }
    }
    let train_mean = list();
    let test_mean = list();
    let train_std = list();
    let test_std = list();
    let s2 = 0;
    while s2 < len(sizes) {
        let want = int(sizes[s2]);
        if want > n {
            want = n;
        }
        // draw folds inside a random subsample of the requested size
        let rng = u.random_state(seed_for(s2));
        let sub = rng.sample_indices(n, want);
        let Xs = u.take_rows(Xa, sub);
        let ys = null;
        if y != null {
            let ya = core.to_1d(y, "learning_curve");
            ys = u.from_list(labels_at_list(ya, sub));
        }
        let f2 = resolve_folds(cv, want, ys, null);
        let trs = list();
        let tes = list();
        let k = 0;
        while k < len(f2) {
            let tr = f2[k]["train_index"];
            let te = f2[k]["test_index"];
            let cand = est.clone();
            if ys == null {
                cand.fit(u.take_rows(Xs, tr));
                trs.push(score_estimator(cand, u.take_rows(Xs, tr), null, sc));
                tes.push(score_estimator(cand, u.take_rows(Xs, te), null, sc));
            } else {
                cand.fit(u.take_rows(Xs, tr), u.from_list(labels_at_list(ys, tr)));
                trs.push(score_estimator(cand, u.take_rows(Xs, tr), u.from_list(labels_at_list(ys, tr)), sc));
                tes.push(score_estimator(cand, u.take_rows(Xs, te), u.from_list(labels_at_list(ys, te)), sc));
            }
            k += 1;
        }
        train_mean.push(mean_of(trs));
        test_mean.push(mean_of(tes));
        train_std.push(std_of(trs));
        test_std.push(std_of(tes));
        s2 += 1;
    }
    return map(
        "train_sizes", sizes,
        "train_score_mean", train_mean,
        "train_score_std", train_std,
        "test_score_mean", test_mean,
        "test_score_std", test_std,
        "scoring", sc
    );
}

/// Score as a function of one hyper-parameter.
public fn validation_curve(est, X, y, param_name: string, param_range: list,
                           cv: int = 5, scoring = null) -> map {
    let Xa = core.check_X("validation_curve", X);
    let train_mean = list();
    let test_mean = list();
    let i = 0;
    while i < len(param_range) {
        let cand = est.clone();
        let m = map();
        m[param_name] = param_range[i];
        cand.set_params(m);
        let scores = cross_val_score(cand, Xa, y, cv, scoring, null);
        test_mean.push(mean_of(scores));
        // training score on the full data for reference
        let fitted = est.clone();
        fitted.set_params(m);
        fitted.fit(Xa, y);
        let sc = scoring;
        if sc == null {
            sc = default_scoring(fitted, y);
        }
        train_mean.push(score_estimator(fitted, Xa, y, sc));
        i += 1;
    }
    return map(
        "param_name", param_name,
        "param_range", param_range,
        "train_score", train_mean,
        "test_score", test_mean
    );
}

/// Cross-validated comparison of several estimators on the same folds.
public fn compare_models(estimators: list, X, y = null, cv: int = 5,
                         scoring = null) -> list {
    let Xa = core.check_X("compare_models", X);
    let out = list();
    let i = 0;
    while i < len(estimators) {
        let pair = estimators[i];
        let est = pair[1];
        let scores = cross_val_score(est, Xa, y, cv, scoring, null);
        out.push(map(
            "name", pair[0],
            "mean", mean_of(scores),
            "std", std_of(scores),
            "scores", scores
        ));
        i += 1;
    }
    return out;
}

/// Nested cross-validation: the inner loop tunes, the outer loop estimates the
/// generalisation error of the whole tuning procedure.
public fn nested_cross_validate(search, X, y, outer_cv: int = 5,
                                inner_cv: int = 3, scoring = null) -> map {
    let Xa = core.check_X("nested_cross_validate", X);
    let n = Xa.shape[0];
    let folds = resolve_folds(outer_cv, n, y, null);
    let scores = list();
    let best = list();
    let ya = core.to_1d(y, "nested_cross_validate");
    let f = 0;
    while f < len(folds) {
        let tr = folds[f]["train_index"];
        let te = folds[f]["test_index"];
        let inner = search.clone();
        inner.set_params(map("cv", inner_cv));
        inner.fit(u.take_rows(Xa, tr), u.from_list(labels_at_list(ya, tr)));
        let sc = scoring;
        if sc == null {
            sc = default_scoring(inner.best_estimator_, y);
        }
        scores.push(score_estimator(inner.best_estimator_,
                                    u.take_rows(Xa, te),
                                    u.from_list(labels_at_list(ya, te)), sc));
        best.push(inner.best_params_);
        f += 1;
    }
    return map(
        "scores", scores,
        "mean", mean_of(scores),
        "std", std_of(scores),
        "best_params", best
    );
}
