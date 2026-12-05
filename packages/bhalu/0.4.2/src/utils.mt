// utils.mt — shared numerical, random and validation utilities for the `ml`
// package.
//
// Everything here is deliberately dependency-light: only `landlord` is
// imported, so any other module in the package may use it without cycles.
//
// Layout
//   1. constants & tiny helpers
//   2. RandomState — a private, seedable PRNG
//   3. array helpers (row/column extraction, stacking, coercion)
//   4. distance metrics & pairwise distances
//   5. kernel functions & kernel matrices
//   6. numerical stability (safe_div, log_sum_exp, softmax, sigmoid)
//   7. sampling (bootstrap, shuffle, stratified indices)
//   8. class weights & label encoding utilities
//   9. convergence & progress helpers

import "landlord/lib" as ll;
import { NDArray } from "landlord/core";

public const ML_VERSION: string = "0.4.2";
public const SERIAL_FORMAT: string = "spid3r-ml";
public const SERIAL_VERSION: int = 1;
public const EPS: float = 1.0e-12;
/// Archimedes' constant, to double precision.
public const ML_PI: float = 3.141592653589793;

// ---------------------------------------------------------------------------
// 1. tiny helpers
// ---------------------------------------------------------------------------

/// Copy a map one entry at a time (maps are reference types).
public fn copy_map(m: map) -> map {
    let out = map();
    for k in m {
        out[k] = m[k];
    }
    return out;
}

/// Sorted, comma separated key list — used in error messages.
public fn join_keys(m: map) -> string {
    let ks = list();
    for k in m {
        ks.push(string(k));
    }
    ks = sort_strings(ks);
    let out = "";
    let i = 0;
    while i < len(ks) {
        if i > 0 {
            out += ", ";
        }
        out += ks[i];
        i += 1;
    }
    return out;
}

/// Fixed-decimal rendering of a float: `fmt_float(0.5, 3)` -> `"0.500"`.
///
/// Built with integer arithmetic on purpose — `string(x)` prints the full
/// binary expansion (`0.9888999999999991`), which destroys column alignment in
/// tables and reports.
public fn fmt_float(v: float, nd: int) -> string {
    let neg = v < 0.0;
    let a = abs(v);
    let f = 1;
    let i = 0;
    while i < nd {
        f = f * 10;
        i += 1;
    }
    let scaled = int(a * float(f) + 0.5);
    let whole = scaled / f;
    let frac = scaled % f;
    let s = string(whole);
    if nd > 0 {
        let fs = string(frac);
        while len(fs) < nd {
            fs = "0" + fs;
        }
        s = s + "." + fs;
    }
    if neg and scaled != 0 {
        s = "-" + s;
    }
    return s;
}

/// Right-align `s` in a field of `w` characters (numbers in a table column).
public fn pad_left(s: string, w: int) -> string {
    let out = s;
    while len(out) < w {
        out = " " + out;
    }
    return out;
}

/// Left-align `s` in a field of `w` characters (labels in a table column).
public fn pad_right(s: string, w: int) -> string {
    let out = s;
    while len(out) < w {
        out = out + " ";
    }
    return out;
}

/// Insertion sort on a list of strings (stable, tiny inputs only).
public fn sort_strings(xs: list) -> list {
    let out = list();
    let i = 0;
    while i < len(xs) {
        out.push(xs[i]);
        i += 1;
    }
    let a = 1;
    while a < len(out) {
        let key = out[a];
        let b = a - 1;
        while b >= 0 and out[b] > key {
            out[b + 1] = out[b];
            b -= 1;
        }
        out[b + 1] = key;
        a += 1;
    }
    return out;
}

/// Merge sort for a list of floats (ascending). Stable, O(n log n).
public fn sort_floats(xs: list) -> list {
    let n = len(xs);
    if n <= 1 {
        return copy_list_plain(xs);
    }
    let mid = n / 2;
    let left = list();
    let right = list();
    let i = 0;
    while i < mid {
        left.push(xs[i]);
        i += 1;
    }
    while i < n {
        right.push(xs[i]);
        i += 1;
    }
    return merge_floats(sort_floats(left), sort_floats(right));
}

fn merge_floats(a: list, b: list) -> list {
    let out = list();
    let i = 0;
    let j = 0;
    while i < len(a) and j < len(b) {
        if a[i] <= b[j] {
            out.push(a[i]);
            i += 1;
        } else {
            out.push(b[j]);
            j += 1;
        }
    }
    while i < len(a) {
        out.push(a[i]);
        i += 1;
    }
    while j < len(b) {
        out.push(b[j]);
        j += 1;
    }
    return out;
}

/// Stable merge sort of an index list ordered by a parallel key list.
public fn argsort_floats(xs: list, descending: bool = false) -> list {
    let idx = list();
    let i = 0;
    while i < len(xs) {
        idx.push(i);
        i += 1;
    }
    return merge_argsort(xs, idx, descending);
}

fn merge_argsort(xs: list, idx: list, descending: bool) -> list {
    let n = len(idx);
    if n <= 1 {
        return copy_list_plain(idx);
    }
    let mid = n / 2;
    let li = list();
    let ri = list();
    let i = 0;
    while i < mid {
        li.push(idx[i]);
        i += 1;
    }
    while i < n {
        ri.push(idx[i]);
        i += 1;
    }
    let a = merge_argsort(xs, li, descending);
    let b = merge_argsort(xs, ri, descending);
    let out = list();
    let p = 0;
    let q = 0;
    while p < len(a) and q < len(b) {
        let take_left = false;
        if descending {
            take_left = xs[a[p]] >= xs[b[q]];
        } else {
            take_left = xs[a[p]] <= xs[b[q]];
        }
        if take_left {
            out.push(a[p]);
            p += 1;
        } else {
            out.push(b[q]);
            q += 1;
        }
    }
    while p < len(a) {
        out.push(a[p]);
        p += 1;
    }
    while q < len(b) {
        out.push(b[q]);
        q += 1;
    }
    return out;
}

/// Copy a plain list of scalars.
public fn copy_list_plain(xs: list) -> list {
    let out = list();
    let i = 0;
    while i < len(xs) {
        out.push(xs[i]);
        i += 1;
    }
    return out;
}

/// True when `v` is a finite float (not NaN, not +-inf).
public fn is_finite(v) -> bool {
    if type_of(v) == "int" {
        return true;
    }
    if type_of(v) != "float" {
        return false;
    }
    if v != v {
        return false;
    }
    if v == inf() or v == -inf() {
        return false;
    }
    return true;
}

/// Guarded division: returns `fallback` instead of raising on /0.
public fn safe_div(a: float, b: float, fallback: float = 0.0) -> float {
    if b == 0.0 {
        return fallback;
    }
    return a / b;
}

/// Scalar exponentiation. landlord's `power` is a ufunc and always returns a
/// 0-d NDArray, so scalar code needs its own implementation.
public fn pow_scalar(base: float, e: float) -> float {
    if e == 0.0 {
        return 1.0;
    }
    if e == 1.0 {
        return base;
    }
    if e == 2.0 {
        return base * base;
    }
    if e == 3.0 {
        return base * base * base;
    }
    if base == 0.0 {
        if e > 0.0 {
            return 0.0;
        }
        return inf();
    }
    if base < 0.0 {
        let ei = int(e);
        if float(ei) == e {
            let mag = exp(e * ln(0.0 - base));
            let r = ei % 2;
            if r < 0 {
                r = 0 - r;
            }
            if r == 1 {
                return 0.0 - mag;
            }
            return mag;
        }
        return nan();
    }
    return exp(e * ln(base));
}

/// Hyperbolic tangent without a native builtin.
public fn tanh_scalar(x: float) -> float {
    if x > 20.0 {
        return 1.0;
    }
    if x < -20.0 {
        return -1.0;
    }
    let e = exp(2.0 * x);
    return (e - 1.0) / (e + 1.0);
}

/// log(1 + x) accurate for small x.
public fn log1p_stable(x: float) -> float {
    if abs(x) < 1.0e-4 {
        return x - x * x / 2.0 + x * x * x / 3.0;
    }
    return ln(1.0 + x);
}

/// exp(x) clipped so it cannot overflow to +inf.
public fn exp_clip(x: float) -> float {
    if x > 700.0 {
        return exp(700.0);
    }
    if x < -745.0 {
        return 0.0;
    }
    return exp(x);
}

// ---------------------------------------------------------------------------
// 2. RandomState — private deterministic PRNG (MINSTD, Lehmer 1988)
// ---------------------------------------------------------------------------
//
// We keep our own generator instead of landlord's global one so that
// `random_state=` on an estimator can never disturb the caller's random
// stream, and so that fit() is reproducible even when it raises.
// MINSTD is a 31-bit multiplicative congruential generator; it is more than
// adequate for shuffling, bootstrap resampling, tree feature subsampling and
// k-means++ seeding.

public class RandomState {
    public let state: int;
    public let spare: float;
    public let has_spare: bool;

    fn new(seed) {
        let s = 0;
        if seed == null {
            s = 20240101;
        } else {
            s = int(seed);
        }
        // fold any integer into [1, 2147483646]
        s = s % 2147483647;
        if s < 0 {
            s = -s;
        }
        if s == 0 {
            s = 1;
        }
        self.state = s;
        self.spare = 0.0;
        self.has_spare = false;
        // warm up so nearby seeds diverge quickly
        let i = 0;
        while i < 8 {
            self.next_int31();
            i += 1;
        }
    }

    /// Next raw 31-bit integer in [1, 2147483646].
    public fn next_int31(self) -> int {
        let s = (self.state * 16807) % 2147483647;
        self.state = s;
        return s;
    }

    /// Uniform float in [0, 1).
    public fn next_float(self) -> float {
        return float(self.next_int31() - 1) / 2147483646.0;
    }

    /// Uniform float in [lo, hi).
    public fn uniform(self, lo: float, hi: float) -> float {
        return lo + (hi - lo) * self.next_float();
    }

    /// Uniform integer in [0, n) (n > 0).
    public fn randint(self, n: int) -> int {
        if n <= 1 {
            return 0;
        }
        let r = self.next_int31() - 1;
        return r % n;
    }

    /// Standard normal via Box-Muller (cached second variate).
    public fn normal(self) -> float {
        if self.has_spare {
            self.has_spare = false;
            return self.spare;
        }
        let u1 = self.next_float();
        let u2 = self.next_float();
        if u1 < 1.0e-12 {
            u1 = 1.0e-12;
        }
        let r = sqrt(-2.0 * ln(u1));
        let theta = 6.283185307179586 * u2;
        self.spare = r * sin(theta);
        self.has_spare = true;
        return r * cos(theta);
    }

    /// Normal with mean/std.
    public fn normal_dist(self, mu: float, sigma: float) -> float {
        return mu + sigma * self.normal();
    }

    /// Fisher-Yates permutation of [0, n).
    public fn permutation(self, n: int) -> list {
        let out = list();
        let i = 0;
        while i < n {
            out.push(i);
            i += 1;
        }
        let k = n - 1;
        while k > 0 {
            let j = self.randint(k + 1);
            let tmp = out[k];
            out[k] = out[j];
            out[j] = tmp;
            k -= 1;
        }
        return out;
    }

    /// In-place Fisher-Yates shuffle of a list; returns it.
    public fn shuffle(self, xs: list) -> list {
        let k = len(xs) - 1;
        while k > 0 {
            let j = self.randint(k + 1);
            let tmp = xs[k];
            xs[k] = xs[j];
            xs[j] = tmp;
            k -= 1;
        }
        return xs;
    }

    /// `k` distinct indices from [0, n) without replacement.
    public fn sample_indices(self, n: int, k: int) -> list {
        if k > n {
            k = n;
        }
        let perm = self.permutation(n);
        let out = list();
        let i = 0;
        while i < k {
            out.push(perm[i]);
            i += 1;
        }
        return out;
    }

    /// `k` indices from [0, n), with replacement when `replace` is true.
    public fn choice_indices(self, n: int, k: int, replace: bool = true) -> list {
        let out = list();
        let i = 0;
        if replace {
            while i < k {
                out.push(self.randint(n));
                i += 1;
            }
            return out;
        }
        return self.sample_indices(n, k);
    }

    /// Binomial(n, p) by inversion (fine for the small n we need).
    public fn binomial(self, n: int, p: float) -> int {
        let c = 0;
        let i = 0;
        while i < n {
            if self.next_float() < p {
                c += 1;
            }
            i += 1;
        }
        return c;
    }
}

/// Convenience constructor.
public fn random_state(seed) -> RandomState {
    return new RandomState(seed);
}

// ---------------------------------------------------------------------------
// 3. array helpers
// ---------------------------------------------------------------------------

/// True when `x` is a 2-D NDArray.
public fn is_matrix(x) -> bool {
    if not ll.is_array(x) {
        return false;
    }
    return len(x.shape) == 2;
}

/// True when `x` is a 1-D NDArray.
public fn is_vector(x) -> bool {
    if not ll.is_array(x) {
        return false;
    }
    return len(x.shape) == 1;
}

/// Deep copy of an NDArray.
public fn clone_array(a) {
    return new NDArray(ll.copy_list(a.shape), ll.copy_list(a.data), a.dtype);
}

/// Row `i` of a 2-D array as a plain float list.
public fn row_list(a, i: int, d: int) -> list {
    let out = list();
    let base = i * d;
    let j = 0;
    while j < d {
        out.push(ll.to_float_safe(a.data[base + j]));
        j += 1;
    }
    return out;
}

/// Row `i` of a 2-D array as a fresh 1-D NDArray.
public fn row_array(a, i: int) {
    let d = a.shape[1];
    let out = list();
    let base = i * d;
    let j = 0;
    while j < d {
        out.push(ll.to_float_safe(a.data[base + j]));
        j += 1;
    }
    return new NDArray(list(d), out, "float");
}

/// Column `j` of a 2-D array as a fresh 1-D NDArray.
public fn col_array(a, j: int) {
    let n = a.shape[0];
    let d = a.shape[1];
    let out = list();
    let i = 0;
    while i < n {
        out.push(ll.to_float_safe(a.data[i * d + j]));
        i += 1;
    }
    return new NDArray(list(n), out, "float");
}

/// Gather the given rows of a 2-D array (or elements of a 1-D array).
public fn take_rows(a, idx: list) {
    let n = len(idx);
    if len(a.shape) == 1 {
        let out = list();
        let i = 0;
        while i < n {
            out.push(ll.to_float_safe(a.data[idx[i]]));
            i += 1;
        }
        return new NDArray(list(n), out, "float");
    }
    let d = a.shape[1];
    let out = list();
    let i = 0;
    while i < n {
        let base = idx[i] * d;
        let j = 0;
        while j < d {
            out.push(ll.to_float_safe(a.data[base + j]));
            j += 1;
        }
        i += 1;
    }
    return new NDArray(list(n, d), out, "float");
}

/// Gather the given columns of a 2-D array.
public fn take_cols(a, cols: list) {
    let n = a.shape[0];
    let d = a.shape[1];
    let k = len(cols);
    let out = list();
    let i = 0;
    while i < n {
        let base = i * d;
        let c = 0;
        while c < k {
            out.push(ll.to_float_safe(a.data[base + cols[c]]));
            c += 1;
        }
        i += 1;
    }
    return new NDArray(list(n, k), out, "float");
}

/// Build a 2-D array from a list of equal-length row lists.
public fn from_rows(rows: list, d: int) {
    let flat = list();
    let i = 0;
    while i < len(rows) {
        let r = rows[i];
        let j = 0;
        while j < d {
            flat.push(ll.to_float_safe(r[j]));
            j += 1;
        }
        i += 1;
    }
    return new NDArray(list(len(rows), d), flat, "float");
}

/// Build a 1-D float array from a list.
public fn from_list(xs: list) {
    let out = list();
    let i = 0;
    while i < len(xs) {
        out.push(ll.to_float_safe(xs[i]));
        i += 1;
    }
    return new NDArray(list(len(xs)), out, "float");
}

/// Column-wise mean of a 2-D array, as a plain list.
public fn col_means(a) -> list {
    let n = a.shape[0];
    let d = a.shape[1];
    let acc = list();
    let j = 0;
    while j < d {
        acc.push(0.0);
        j += 1;
    }
    let i = 0;
    while i < n {
        let base = i * d;
        let c = 0;
        while c < d {
            acc[c] += ll.to_float_safe(a.data[base + c]);
            c += 1;
        }
        i += 1;
    }
    let c2 = 0;
    while c2 < d {
        acc[c2] = safe_div(acc[c2], float(n));
        c2 += 1;
    }
    return acc;
}

/// Column-wise variance (population, ddof = 0) of a 2-D array.
public fn col_vars(a, ddof: int = 0) -> list {
    let n = a.shape[0];
    let d = a.shape[1];
    let mu = col_means(a);
    let acc = list();
    let j = 0;
    while j < d {
        acc.push(0.0);
        j += 1;
    }
    let i = 0;
    while i < n {
        let base = i * d;
        let c = 0;
        while c < d {
            let dv = ll.to_float_safe(a.data[base + c]) - mu[c];
            acc[c] += dv * dv;
            c += 1;
        }
        i += 1;
    }
    let denom = float(n - ddof);
    if denom <= 0.0 {
        denom = 1.0;
    }
    let c2 = 0;
    while c2 < d {
        acc[c2] = acc[c2] / denom;
        c2 += 1;
    }
    return acc;
}

/// Convert any numeric 2-D NDArray to float dtype (no copy when already float).
public fn as_float(a) {
    if a.dtype == "float" {
        return a;
    }
    return ll.astype(a, "float");
}

// ---------------------------------------------------------------------------
// 4. distance metrics
// ---------------------------------------------------------------------------

public fn euclidean(a: list, b: list) -> float {
    let s = 0.0;
    let i = 0;
    while i < len(a) {
        let d = a[i] - b[i];
        s += d * d;
        i += 1;
    }
    return sqrt(s);
}

public fn squared_euclidean(a: list, b: list) -> float {
    let s = 0.0;
    let i = 0;
    while i < len(a) {
        let d = a[i] - b[i];
        s += d * d;
        i += 1;
    }
    return s;
}

public fn manhattan(a: list, b: list) -> float {
    let s = 0.0;
    let i = 0;
    while i < len(a) {
        s += abs(a[i] - b[i]);
        i += 1;
    }
    return s;
}

public fn chebyshev(a: list, b: list) -> float {
    let s = 0.0;
    let i = 0;
    while i < len(a) {
        let d = abs(a[i] - b[i]);
        if d > s {
            s = d;
        }
        i += 1;
    }
    return s;
}

public fn minkowski(a: list, b: list, p: float = 2.0) -> float {
    if p == 1.0 {
        return manhattan(a, b);
    }
    if p == 2.0 {
        return euclidean(a, b);
    }
    let s = 0.0;
    let i = 0;
    while i < len(a) {
        s += pow_scalar(abs(a[i] - b[i]), p);
        i += 1;
    }
    return pow_scalar(s, 1.0 / p);
}

public fn cosine_distance(a: list, b: list) -> float {
    let dot = 0.0;
    let na = 0.0;
    let nb = 0.0;
    let i = 0;
    while i < len(a) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
        i += 1;
    }
    if na == 0.0 or nb == 0.0 {
        return 1.0;
    }
    return 1.0 - dot / (sqrt(na) * sqrt(nb));
}

public fn canberra(a: list, b: list) -> float {
    let s = 0.0;
    let i = 0;
    while i < len(a) {
        let num = abs(a[i] - b[i]);
        let den = abs(a[i]) + abs(b[i]);
        if den > 0.0 {
            s += num / den;
        }
        i += 1;
    }
    return s;
}

public fn bray_curtis(a: list, b: list) -> float {
    let num = 0.0;
    let den = 0.0;
    let i = 0;
    while i < len(a) {
        num += abs(a[i] - b[i]);
        den += abs(a[i] + b[i]);
        i += 1;
    }
    return safe_div(num, den);
}

public fn hamming(a: list, b: list) -> float {
    let c = 0;
    let i = 0;
    while i < len(a) {
        if a[i] != b[i] {
            c += 1;
        }
        i += 1;
    }
    return safe_div(float(c), float(len(a)));
}

public fn jaccard(a: list, b: list) -> float {
    let inter = 0.0;
    let uni = 0.0;
    let i = 0;
    while i < len(a) {
        let x = a[i];
        let y = b[i];
        if x != 0.0 or y != 0.0 {
            uni += 1.0;
            if x != 0.0 and y != 0.0 {
                inter += 1.0;
            }
        }
        i += 1;
    }
    if uni == 0.0 {
        return 0.0;
    }
    return 1.0 - inter / uni;
}

/// Squared Mahalanobis distance using a pre-computed inverse covariance.
public fn mahalanobis(a: list, b: list, inv_cov) -> float {
    let d = len(a);
    let diff = list();
    let i = 0;
    while i < d {
        diff.push(a[i] - b[i]);
        i += 1;
    }
    let s = 0.0;
    let r = 0;
    while r < d {
        let acc = 0.0;
        let c = 0;
        while c < d {
            acc += inv_cov.data[r * d + c] * diff[c];
            c += 1;
        }
        s += diff[r] * acc;
        r += 1;
    }
    if s < 0.0 {
        s = 0.0;
    }
    return sqrt(s);
}

/// Dispatch a named metric to its implementation.
public fn distance(a: list, b: list, metric: string = "euclidean") -> float {
    if metric == "euclidean" {
        return euclidean(a, b);
    }
    if metric == "sqeuclidean" {
        return squared_euclidean(a, b);
    }
    if metric == "manhattan" or metric == "cityblock" or metric == "l1" {
        return manhattan(a, b);
    }
    if metric == "chebyshev" {
        return chebyshev(a, b);
    }
    if metric == "cosine" {
        return cosine_distance(a, b);
    }
    if metric == "canberra" {
        return canberra(a, b);
    }
    if metric == "braycurtis" {
        return bray_curtis(a, b);
    }
    if metric == "hamming" {
        return hamming(a, b);
    }
    if metric == "jaccard" {
        return jaccard(a, b);
    }
    throw "distance: unknown metric '" + metric + "'";
}

/// n x m matrix of pairwise distances between the rows of X and Y.
/// When `Y` is null, the distances are computed from X to itself.
public fn pairwise_distances(X, Y = null, metric: string = "euclidean") {
    let n = X.shape[0];
    let d = X.shape[1];
    let YY = X;
    let m = n;
    if Y != null {
        YY = Y;
        m = Y.shape[0];
        if Y.shape[1] != d {
            throw "pairwise_distances: X has " + string(d) + " features, Y has " + string(Y.shape[1]);
        }
    }
    let out = list();
    let i = 0;
    while i < n * m {
        out.push(0.0);
        i += 1;
    }
    // fast path for euclidean: ||x-y||^2 = ||x||^2 + ||y||^2 - 2 x.y
    if metric == "euclidean" or metric == "sqeuclidean" {
        let nx = list();
        let r = 0;
        while r < n {
            let s = 0.0;
            let base = r * d;
            let c = 0;
            while c < d {
                let v = ll.to_float_safe(X.data[base + c]);
                s += v * v;
                c += 1;
            }
            nx.push(s);
            r += 1;
        }
        let ny = nx;
        if Y != null {
            ny = list();
            let r2 = 0;
            while r2 < m {
                let s = 0.0;
                let base = r2 * d;
                let c = 0;
                while c < d {
                    let v = ll.to_float_safe(YY.data[base + c]);
                    s += v * v;
                    c += 1;
                }
                ny.push(s);
                r2 += 1;
            }
        }
        let a = 0;
        while a < n {
            let abase = a * d;
            let b = 0;
            while b < m {
                let bbase = b * d;
                let dot = 0.0;
                let c = 0;
                while c < d {
                    dot += ll.to_float_safe(X.data[abase + c]) * ll.to_float_safe(YY.data[bbase + c]);
                    c += 1;
                }
                let v = nx[a] + ny[b] - 2.0 * dot;
                if v < 0.0 {
                    v = 0.0;
                }
                if metric == "euclidean" {
                    v = sqrt(v);
                }
                out[a * m + b] = v;
                b += 1;
            }
            a += 1;
        }
        return new NDArray(list(n, m), out, "float");
    }
    let i2 = 0;
    while i2 < n {
        let xr = row_list(X, i2, d);
        let j = 0;
        while j < m {
            let yr = row_list(YY, j, d);
            out[i2 * m + j] = distance(xr, yr, metric);
            j += 1;
        }
        i2 += 1;
    }
    return new NDArray(list(n, m), out, "float");
}

/// Indices of the k nearest neighbours of row `i` (ascending distance).
public fn kneighbors_rows(D, i: int, k: int, skip_self: bool = false) -> list {
    let m = D.shape[1];
    let dist = list();
    let idx = list();
    let j = 0;
    while j < m {
        if not (skip_self and j == i) {
            dist.push(D.data[i * m + j]);
            idx.push(j);
        }
        j += 1;
    }
    let order = argsort_floats(dist, false);
    let out = list();
    let t = 0;
    while t < k and t < len(order) {
        out.push(idx[order[t]]);
        t += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// 5. kernels
// ---------------------------------------------------------------------------

public fn kernel_linear(a: list, b: list, gamma: float = 0.0, coef0: float = 0.0, degree: int = 1) -> float {
    let _ = gamma;
    let _ = coef0;
    let _ = degree;
    let s = 0.0;
    let i = 0;
    while i < len(a) {
        s += a[i] * b[i];
        i += 1;
    }
    return s;
}

public fn kernel_poly(a: list, b: list, gamma: float = 1.0, coef0: float = 0.0, degree: int = 3) -> float {
    let s = 0.0;
    let i = 0;
    while i < len(a) {
        s += a[i] * b[i];
        i += 1;
    }
    let base = gamma * s + coef0;
    let out = 1.0;
    let k = 0;
    while k < degree {
        out *= base;
        k += 1;
    }
    return out;
}

public fn kernel_rbf(a: list, b: list, gamma: float = 1.0, coef0: float = 0.0, degree: int = 3) -> float {
    let _ = coef0;
    let _ = degree;
    return exp_clip(-gamma * squared_euclidean(a, b));
}

public fn kernel_laplacian(a: list, b: list, gamma: float = 1.0, coef0: float = 0.0, degree: int = 3) -> float {
    let _ = coef0;
    let _ = degree;
    return exp_clip(-gamma * manhattan(a, b));
}

public fn kernel_sigmoid(a: list, b: list, gamma: float = 1.0, coef0: float = 0.0, degree: int = 3) -> float {
    let _ = degree;
    let s = 0.0;
    let i = 0;
    while i < len(a) {
        s += a[i] * b[i];
        i += 1;
    }
    return tanh_scalar(gamma * s + coef0);
}

/// Dispatch a named kernel.
public fn kernel(a: list, b: list, kind: string = "rbf", gamma: float = 1.0, coef0: float = 0.0, degree: int = 3) -> float {
    if kind == "linear" {
        return kernel_linear(a, b, gamma, coef0, degree);
    }
    if kind == "poly" {
        return kernel_poly(a, b, gamma, coef0, degree);
    }
    if kind == "rbf" or kind == "gaussian" {
        return kernel_rbf(a, b, gamma, coef0, degree);
    }
    if kind == "laplacian" {
        return kernel_laplacian(a, b, gamma, coef0, degree);
    }
    if kind == "sigmoid" {
        return kernel_sigmoid(a, b, gamma, coef0, degree);
    }
    throw "kernel: unknown kernel '" + kind + "'";
}

/// Gram matrix K(X, Y) with K[i][j] = kernel(X_i, Y_j).
public fn kernel_matrix(X, Y = null, kind: string = "rbf", gamma: float = 1.0, coef0: float = 0.0, degree: int = 3) {
    let n = X.shape[0];
    let d = X.shape[1];
    let YY = X;
    let m = n;
    if Y != null {
        YY = Y;
        m = Y.shape[0];
    }
    let out = list();
    let i = 0;
    while i < n * m {
        out.push(0.0);
        i += 1;
    }
    let a = 0;
    while a < n {
        let xr = row_list(X, a, d);
        let b = 0;
        while b < m {
            let yr = row_list(YY, b, d);
            out[a * m + b] = kernel(xr, yr, kind, gamma, coef0, degree);
            b += 1;
        }
        a += 1;
    }
    return new NDArray(list(n, m), out, "float");
}

/// `gamma = 1 / (n_features * X.var())`, the libsvm default ("scale").
public fn compute_gamma_scale(X) -> float {
    let n = X.shape[0];
    let d = X.shape[1];
    let mu = col_means(X);
    let s = 0.0;
    let i = 0;
    while i < n {
        let base = i * d;
        let c = 0;
        while c < d {
            let dv = ll.to_float_safe(X.data[base + c]) - mu[c];
            s += dv * dv;
            c += 1;
        }
        i += 1;
    }
    let v = safe_div(s, float(n * d));
    if v <= 0.0 {
        return 1.0;
    }
    return 1.0 / (float(d) * v);
}

// ---------------------------------------------------------------------------
// 6. numerical stability
// ---------------------------------------------------------------------------

public fn sigmoid_scalar(z: float) -> float {
    if z >= 0.0 {
        return 1.0 / (1.0 + exp_clip(-z));
    }
    let e = exp_clip(z);
    return e / (1.0 + e);
}

public fn log_sigmoid(z: float) -> float {
    if z >= 0.0 {
        return -log1p_stable(exp_clip(-z));
    }
    return z - log1p_stable(exp_clip(z));
}

/// Numerically stable log(sum(exp(xs))).
public fn log_sum_exp(xs: list) -> float {
    let n = len(xs);
    if n == 0 {
        return -inf();
    }
    let mx = xs[0];
    let i = 1;
    while i < n {
        if xs[i] > mx {
            mx = xs[i];
        }
        i += 1;
    }
    if mx == -inf() {
        return -inf();
    }
    let s = 0.0;
    let j = 0;
    while j < n {
        s += exp_clip(xs[j] - mx);
        j += 1;
    }
    return mx + ln(s);
}

/// Softmax of a list (returns a new list summing to 1).
public fn softmax_list(xs: list) -> list {
    let n = len(xs);
    let out = list();
    if n == 0 {
        return out;
    }
    let mx = xs[0];
    let i = 1;
    while i < n {
        if xs[i] > mx {
            mx = xs[i];
        }
        i += 1;
    }
    let s = 0.0;
    let j = 0;
    while j < n {
        let v = exp_clip(xs[j] - mx);
        out.push(v);
        s += v;
        j += 1;
    }
    if s <= 0.0 {
        let k = 0;
        while k < n {
            out[k] = 1.0 / float(n);
            k += 1;
        }
        return out;
    }
    let k2 = 0;
    while k2 < n {
        out[k2] = out[k2] / s;
        k2 += 1;
    }
    return out;
}

/// logit(p) = log(p / (1 - p)), clipped away from 0 and 1.
public fn logit(p: float) -> float {
    let eps = 1.0e-12;
    let q = p;
    if q < eps {
        q = eps;
    }
    if q > 1.0 - eps {
        q = 1.0 - eps;
    }
    return ln(q / (1.0 - q));
}

/// Clip a probability into [eps, 1-eps].
public fn clip_prob(p: float, eps: float = 1.0e-15) -> float {
    if p != p {
        return 0.5;
    }
    if p < eps {
        return eps;
    }
    if p > 1.0 - eps {
        return 1.0 - eps;
    }
    return p;
}

// ---------------------------------------------------------------------------
// 7. sampling
// ---------------------------------------------------------------------------

/// Indices of a bootstrap resample of size n drawn from [0, n).
public fn bootstrap_indices(n: int, rng) -> list {
    let out = list();
    let i = 0;
    while i < n {
        out.push(rng.randint(n));
        i += 1;
    }
    return out;
}

/// Stratified index split preserving class proportions.
public fn stratified_indices(y: list, test_size: float, rng) -> map {
    let n = len(y);
    let classes = unique_floats(y);
    let test = list();
    let train = list();
    let c = 0;
    while c < len(classes) {
        let cls = classes[c];
        let members = list();
        let i = 0;
        while i < n {
            if y[i] == cls {
                members.push(i);
            }
            i += 1;
        }
        let shuffled = rng.shuffle(members);
        let n_test = int(float(len(shuffled)) * test_size);
        if n_test < 1 and len(shuffled) > 1 {
            n_test = 1;
        }
        if n_test >= len(shuffled) {
            n_test = len(shuffled) - 1;
        }
        let t = 0;
        while t < len(shuffled) {
            if t < n_test {
                test.push(shuffled[t]);
            } else {
                train.push(shuffled[t]);
            }
            t += 1;
        }
        c += 1;
    }
    return map("train", train, "test", test);
}

/// Sorted unique float values.
public fn unique_floats(xs: list) -> list {
    let s = sort_floats(xs);
    let out = list();
    let i = 0;
    while i < len(s) {
        if i == 0 or s[i] != s[i - 1] {
            out.push(s[i]);
        }
        i += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// 7b. cross-validation index generators
// ---------------------------------------------------------------------------

/// Contiguous or shuffled index blocks, one list per fold.
public fn kfold_indices(n: int, k: int, shuffle: bool = true, rng = null) -> list {
    if k < 2 {
        throw "kfold_indices: k must be >= 2";
    }
    let order = list();
    let i = 0;
    while i < n {
        order.push(i);
        i += 1;
    }
    if shuffle {
        let r = rng;
        if r == null {
            r = random_state(null);
        }
        order = r.permutation(n);
    }
    let folds = list();
    let f = 0;
    while f < k {
        folds.push(list());
        f += 1;
    }
    i = 0;
    while i < n {
        folds[i % k].push(order[i]);
        i += 1;
    }
    return folds;
}

/// Stratified fold assignment: every class is spread evenly over the folds.
public fn stratified_kfold_indices(y: list, k: int, shuffle: bool = true, rng = null) -> list {
    if k < 2 {
        throw "stratified_kfold_indices: k must be >= 2";
    }
    let r = rng;
    if r == null {
        r = random_state(null);
    }
    let groups = map();
    let order_keys = list();
    let i = 0;
    while i < len(y) {
        let key = string(y[i]);
        if groups.has(key) {
            groups[key].push(i);
        } else {
            let g = list();
            g.push(i);
            groups[key] = g;
            order_keys.push(key);
        }
        i += 1;
    }
    let folds = list();
    let f = 0;
    while f < k {
        folds.push(list());
        f += 1;
    }
    let next = 0;
    let ki = 0;
    while ki < len(order_keys) {
        let members = groups[order_keys[ki]];
        if shuffle {
            members = r.shuffle(members);
        }
        let m = 0;
        while m < len(members) {
            folds[next % k].push(members[m]);
            next += 1;
            m += 1;
        }
        ki += 1;
    }
    return folds;
}

/// Train/test index split (shuffled or not).
public fn split_indices(n: int, test_size: float = 0.25, shuffle: bool = true, rng = null) -> map {
    if test_size <= 0.0 or test_size >= 1.0 {
        throw "split_indices: test_size must be in (0, 1)";
    }
    let n_test = int(float(n) * test_size + 0.5);
    if n_test < 1 {
        n_test = 1;
    }
    if n_test > n - 1 {
        n_test = n - 1;
    }
    let order = list();
    let i = 0;
    while i < n {
        order.push(i);
        i += 1;
    }
    if shuffle {
        let r = rng;
        if r == null {
            r = random_state(null);
        }
        order = r.permutation(n);
    }
    let test = list();
    let train = list();
    i = 0;
    while i < n {
        if i < n_test {
            test.push(order[i]);
        } else {
            train.push(order[i]);
        }
        i += 1;
    }
    return map("train", train, "test", test);
}

/// Stratified train/test index split.
public fn stratified_split_indices(y: list, test_size: float = 0.25, rng = null) -> map {
    let r = rng;
    if r == null {
        r = random_state(null);
    }
    let groups = map();
    let order_keys = list();
    let i = 0;
    while i < len(y) {
        let key = string(y[i]);
        if groups.has(key) {
            groups[key].push(i);
        } else {
            let g = list();
            g.push(i);
            groups[key] = g;
            order_keys.push(key);
        }
        i += 1;
    }
    let train = list();
    let test = list();
    let ki = 0;
    while ki < len(order_keys) {
        let members = r.shuffle(groups[order_keys[ki]]);
        let n_test = int(float(len(members)) * test_size + 0.5);
        if n_test < 1 and len(members) > 1 {
            n_test = 1;
        }
        let m = 0;
        while m < len(members) {
            if m < n_test {
                test.push(members[m]);
            } else {
                train.push(members[m]);
            }
            m += 1;
        }
        ki += 1;
    }
    return map("train", train, "test", test);
}

/// Map from a class value to its integer index (insertion order preserved).
public fn build_class_index(classes: list) -> map {
    let m = map();
    let i = 0;
    while i < len(classes) {
        m[string(classes[i])] = i;
        i += 1;
    }
    return m;
}

/// Integer label index for a value using a class->index map.
public fn class_index_of(m: map, v: float) -> int {
    let key = string(v);
    if not m.has(key) {
        // tolerate float/int formatting differences by scanning
        for k in m {
            if float(k) == v {
                return m[k];
            }
        }
        throw "unknown class label " + key;
    }
    return m[key];
}

// ---------------------------------------------------------------------------
// 8. class weights & label encoding
// ---------------------------------------------------------------------------

/// Balanced class weights: n_samples / (n_classes * count_c).
public fn balanced_class_weight(y: list, classes: list) -> list {
    let n = len(y);
    let k = len(classes);
    let counts = list();
    let i = 0;
    while i < k {
        counts.push(0);
        i += 1;
    }
    let idx = build_class_index(classes);
    let j = 0;
    while j < n {
        counts[class_index_of(idx, y[j])] += 1;
        j += 1;
    }
    let out = list();
    let c = 0;
    while c < k {
        let cnt = counts[c];
        if cnt == 0 {
            out.push(0.0);
        } else {
            out.push(float(n) / (float(k) * float(cnt)));
        }
        c += 1;
    }
    return out;
}

/// Per-sample weights for a classification target.
public fn sample_weights_from_class_weight(y: list, classes: list, cw: list) -> list {
    let idx = build_class_index(classes);
    let out = list();
    let i = 0;
    while i < len(y) {
        out.push(cw[class_index_of(idx, y[i])]);
        i += 1;
    }
    return out;
}

/// Resolve a `class_weight` hyper-parameter into a per-class weight list.
/// Accepts null (all ones) or the string "balanced".
public fn resolve_class_weight(spec, y: list, classes: list) -> list {
    if spec == null {
        let out = list();
        let i = 0;
        while i < len(classes) {
            out.push(1.0);
            i += 1;
        }
        return out;
    }
    if type_of(spec) == "string" {
        if spec == "balanced" {
            return balanced_class_weight(y, classes);
        }
        throw "class_weight: expected null, \"balanced\" or a map of class -> weight";
    }
    if type_of(spec) == "map" {
        let out = list();
        let _idx = build_class_index(classes);
        let c = 0;
        while c < len(classes) {
            let key = string(classes[c]);
            if spec.has(key) {
                out.push(float(spec[key]));
            } else {
                out.push(1.0);
            }
            c += 1;
        }
        return out;
    }
    throw "class_weight: unsupported type " + type_of(spec);
}

// ---------------------------------------------------------------------------
// 9. convergence, chunking, progress
// ---------------------------------------------------------------------------

/// True when the max absolute difference between two equal-length lists is
/// below `tol`.
public fn has_converged(a: list, b: list, tol: float = 1.0e-6) -> bool {
    if len(a) != len(b) {
        return false;
    }
    let i = 0;
    while i < len(a) {
        if abs(a[i] - b[i]) > tol {
            return false;
        }
        i += 1;
    }
    return true;
}

/// L2 norm of the difference between two lists.
public fn delta_norm(a: list, b: list) -> float {
    let s = 0.0;
    let i = 0;
    while i < len(a) {
        let d = a[i] - b[i];
        s += d * d;
        i += 1;
    }
    return sqrt(s);
}

/// Split [0, n) into consecutive chunks of at most `size`.
public fn chunks(n: int, size: int) -> list {
    let out = list();
    if size < 1 {
        size = 1;
    }
    let start = 0;
    while start < n {
        let stop = start + size;
        if stop > n {
            stop = n;
        }
        out.push(map("start", start, "stop", stop));
        start = stop;
    }
    return out;
}

/// Number of logical CPUs (best effort; used only for documentation of the
/// parallel helpers, Spid3r itself is single threaded).
public fn cpu_count() -> int {
    return 1;
}

/// Progress reporter. `verbose > 0` prints one line per completed stage.
public class Progress {
    public let label: string;
    public let total: int;
    public let verbose: int;
    public let step: int;
    public let t0: int;

    fn new(label: string, total: int, verbose: int = 0) {
        self.label = label;
        self.total = total;
        self.verbose = verbose;
        self.step = 0;
        self.t0 = now_ms();
    }

    public fn tick(self, msg: string) {
        self.step += 1;
        if self.verbose > 0 {
            println("[" + self.label + "] " + string(self.step) + "/" + string(self.total) + " " + msg);
        }
    }

    public fn done(self) {
        if self.verbose > 0 {
            println("[" + self.label + "] done in " + string(now_ms() - self.t0) + " ms");
        }
    }
}
