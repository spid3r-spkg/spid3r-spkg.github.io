// aggx.mt — reductions, histograms and small numeric utilities.
//
// reduce.mt owns the NaN-aware engine (nansum, nanmean, nanstd, nanmedian,
// nanargmin ...) and stats.mt the descriptive layer. This module closes the
// remaining NumPy aggregation surface that has no owner yet:
//
//   nanquantile / nanpercentile_axis   quantiles that ignore NaN
//   nancumsum / nancumprod             NaN-tolerant running totals
//   average                            weighted mean, optionally returned
//   histogram / histogramdd            binned counts with edges
//   searchsorted                       binary search into a sorted array
//   ediff1d                            consecutive differences
//   trapezoid                          trapezoidal integration along an axis
//
// All of them accept NDArray inputs and never mutate their arguments.

import "core" as core;
import "reduce" as rd;
import { NDArray } from "core";

// ---------------------------------------------------------------------------
// NaN-aware quantiles
// ---------------------------------------------------------------------------

/// Linear-interpolated quantile of the non-NaN values (q in [0, 1]).
public fn nanquantile(a, q: float) {
    core.check_array_pub("nanquantile", a);
    if q < 0.0 or q > 1.0 {
        throw "nanquantile: q must be in [0, 1]";
    }
    let vals = valid_sorted(a);
    let n = len(vals);
    if n == 0 {
        return nan();
    }
    if n == 1 {
        return vals[0];
    }
    let rank = q * float(n - 1);
    let lo = int(floor(rank));
    let frac = rank - float(lo);
    if lo + 1 >= n {
        return vals[n - 1];
    }
    return vals[lo] + (vals[lo + 1] - vals[lo]) * frac;
}

/// Quantile per 1-D slice along `axis`, ignoring NaN.
public fn nanquantile_axis(a, q: float, axis = 0) {
    core.check_array_pub("nanquantile_axis", a);
    let lines = axis_lines(a, axis);
    let data = list();
    let i = 0;
    while i < len(lines) {
        data.push(nanquantile(new NDArray(list(len(lines[i])), lines[i], "float"), q));
        i += 1;
    }
    let out_shape = drop_axis(a.shape, axis);
    return new NDArray(out_shape, data, "float", "float64");
}

// Non-NaN values of `a` in ascending order.
fn valid_sorted(a) -> list {
    let vals = list();
    let i = 0;
    while i < len(a.data) {
        let v = core.to_float_safe(a.data[i]);
        if not is_nan(v) {
            vals.push(v);
        }
        i += 1;
    }
    let j = 1;
    while j < len(vals) {
        let key = vals[j];
        let k = j - 1;
        while k >= 0 and vals[k] > key {
            vals[k + 1] = vals[k];
            k -= 1;
        }
        vals[k + 1] = key;
        j += 1;
    }
    return vals;
}

// ---------------------------------------------------------------------------
// axis plumbing
// ---------------------------------------------------------------------------

fn norm_axis_of(who: string, nd: int, axis) -> int {
    let ax = axis;
    if ax == null {
        return nd - 1;
    }
    if ax < 0 {
        ax += nd;
    }
    if ax < 0 or ax >= nd {
        throw who + ": axis out of range";
    }
    return ax;
}

/// Every 1-D line along `axis`, in row-major order of the remaining axes.
fn axis_lines(a, axis) -> list {
    let nd = len(a.shape);
    let ax = norm_axis_of("axis_lines", nd, axis);
    let outer = 1;
    let i = 0;
    while i < ax {
        outer *= a.shape[i];
        i += 1;
    }
    let n = a.shape[ax];
    let inner = 1;
    i = ax + 1;
    while i < nd {
        inner *= a.shape[i];
        i += 1;
    }
    let lines = list();
    let o = 0;
    while o < outer {
        let j = 0;
        while j < inner {
            let line = list();
            let k = 0;
            while k < n {
                line.push(a.data[(o * n + k) * inner + j]);
                k += 1;
            }
            lines.push(line);
            j += 1;
        }
        o += 1;
    }
    return lines;
}

fn drop_axis(shape: list, axis) -> list {
    let ax = norm_axis_of("drop_axis", len(shape), axis);
    let out = list();
    let i = 0;
    while i < len(shape) {
        if i != ax {
            out.push(shape[i]);
        }
        i += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// NaN-tolerant running totals
// ---------------------------------------------------------------------------

/// Cumulative sum treating NaN as zero (numpy nancumsum).
public fn nancumsum(a, axis = null) {
    return nan_cumulative("nancumsum", a, axis, true);
}

/// Cumulative product treating NaN as one (numpy nancumprod).
public fn nancumprod(a, axis = null) {
    return nan_cumulative("nancumprod", a, axis, false);
}

fn nan_cumulative(who: string, a, axis, is_sum: bool) {
    core.check_array_pub(who, a);
    let nd = len(a.shape);
    let fill = 0.0;
    if not is_sum {
        fill = 1.0;
    }
    if axis == null {
        let flat = a.flatten();
        let data = list();
        let acc = fill;
        let i = 0;
        while i < len(flat.data) {
            let v = core.to_float_safe(flat.data[i]);
            if not is_nan(v) {
                if is_sum {
                    acc += v;
                } else {
                    acc *= v;
                }
            }
            data.push(acc);
            i += 1;
        }
        return new NDArray(list(len(data)), data, "float", "float64");
    }
    let ax = norm_axis_of(who, nd, axis);
    let outer = 1;
    let i = 0;
    while i < ax {
        outer *= a.shape[i];
        i += 1;
    }
    let n = a.shape[ax];
    let inner = 1;
    i = ax + 1;
    while i < nd {
        inner *= a.shape[i];
        i += 1;
    }
    let data = list();
    i = 0;
    while i < len(a.data) {
        data.push(0.0);
        i += 1;
    }
    let o = 0;
    while o < outer {
        let j = 0;
        while j < inner {
            let acc = fill;
            let k = 0;
            while k < n {
                let v = core.to_float_safe(a.data[(o * n + k) * inner + j]);
                if not is_nan(v) {
                    if is_sum {
                        acc += v;
                    } else {
                        acc *= v;
                    }
                }
                data[(o * n + k) * inner + j] = acc;
                k += 1;
            }
            j += 1;
        }
        o += 1;
    }
    return new NDArray(core.copy_list(a.shape), data, "float", "float64");
}

// ---------------------------------------------------------------------------
// weighted mean
// ---------------------------------------------------------------------------

/// Weighted arithmetic mean (numpy average).
///
/// `weights = null` is the plain mean. `returned = true` gives
/// map("average", value, "sum_of_weights", total).
public fn average(a, weights = null, axis = null, returned: bool = false) {
    core.check_array_pub("average", a);
    if weights == null {
        if axis == null {
            let m = rd.mean_axis(a, null, false);
            if returned {
                return map("average", m, "sum_of_weights", float(a.size()));
            }
            return m;
        }
        let m = rd.mean_axis(a, axis, false);
        if returned {
            return map("average", m, "sum_of_weights", float(a.shape[norm_axis_of("average", len(a.shape), axis)]));
        }
        return m;
    }
    let w = weights;
    if not core.is_array(w) {
        w = core.array(w, null);
    }
    if axis == null {
        if w.size() != a.size() {
            throw "average: weights have " + string(w.size()) + " entries for " + string(a.size()) + " values";
        }
        let num = 0.0;
        let den = 0.0;
        let i = 0;
        while i < len(a.data) {
            let wi = core.to_float_safe(w.data[i]);
            num += core.to_float_safe(a.data[i]) * wi;
            den += wi;
            i += 1;
        }
        let avg = nan();
        if den != 0.0 {
            avg = num / den;
        }
        if returned {
            return map("average", avg, "sum_of_weights", den);
        }
        return avg;
    }
    let ax = norm_axis_of("average", len(a.shape), axis);
    let lines = axis_lines(a, ax);
    let wlines = axis_lines(w, ax);
    let data = list();
    let i = 0;
    while i < len(lines) {
        let line = lines[i];
        let wl = wlines[i % len(wlines)];
        let num = 0.0;
        let den = 0.0;
        let k = 0;
        while k < len(line) {
            let wi = core.to_float_safe(wl[k]);
            num += core.to_float_safe(line[k]) * wi;
            den += wi;
            k += 1;
        }
        if den != 0.0 {
            data.push(num / den);
        } else {
            data.push(nan());
        }
        i += 1;
    }
    let out_shape = drop_axis(a.shape, ax);
    let res = new NDArray(out_shape, data, "float", "float64");
    if returned {
        return map("average", res, "sum_of_weights", nan());
    }
    return res;
}

// ---------------------------------------------------------------------------
// histograms
// ---------------------------------------------------------------------------

/// Binned counts of a 1-D array (numpy histogram).
///
/// bins: an int (that many equal bins over `range`) or an explicit edge list.
/// Returns map("hist", counts, "edges", edges). With density = true the counts
/// are scaled so that the integral over the bins is 1.
public fn histogram(a, bins = 10, bin_range = null, density: bool = false, weights = null) {
    core.check_array_pub("histogram", a);
    if type_of(bins) == "string" and weights != null {
        throw "histogram: automated estimation of the number of bins is not supported for weighted data";
    }
    let values = hist_values(a);
    let resolved = resolve_str_bins(bins, values, bin_range);
    let edges = build_edges(values, resolved, bin_range);
    let nb = len(edges) - 1;
    let counts = list();
    let i = 0;
    while i < nb {
        counts.push(0.0);
        i += 1;
    }
    let w = null;
    if weights != null {
        w = weights;
        if not core.is_array(w) {
            w = core.array(w, null);
        }
        if w.size() != a.size() {
            throw "histogram: weights must match the number of values";
        }
    }
    let src = a.flatten();
    i = 0;
    while i < len(src.data) {
        let v = core.to_float_safe(src.data[i]);
        if not is_nan(v) {
            let slot = slot_of(edges, v);
            if slot >= 0 and slot < nb {
                let inc = 1.0;
                if w != null {
                    inc = core.to_float_safe(w.data[i]);
                }
                counts[slot] += inc;
            }
        }
        i += 1;
    }
    if density {
        let total = 0.0;
        i = 0;
        while i < nb {
            total += counts[i];
            i += 1;
        }
        if total > 0.0 {
            i = 0;
            while i < nb {
                let width = edges[i + 1] - edges[i];
                if width > 0.0 {
                    counts[i] = counts[i] / (total * width);
                }
                i += 1;
            }
        }
    }
    return map(
        "hist", new NDArray(list(nb), counts, "float", "float64"),
        "edges", new NDArray(list(nb + 1), edges, "float", "float64")
    );
}

fn build_edges(values: list, bins, bin_range) -> list {
    let edges = list();
    if core.is_array(bins) {
        let i = 0;
        while i < len(bins.data) {
            edges.push(core.to_float_safe(bins.data[i]));
            i += 1;
        }
        if len(edges) < 2 {
            throw "histogram: need at least two bin edges";
        }
        return edges;
    }
    if type_of(bins) == "list" {
        let i = 0;
        while i < len(bins) {
            edges.push(core.to_float_safe(bins[i]));
            i += 1;
        }
        if len(edges) < 2 {
            throw "histogram: need at least two bin edges";
        }
        return edges;
    }
    let nb = bins;
    if nb < 1 {
        throw "histogram: bins must be >= 1";
    }
    let lo = 0.0;
    let hi = 1.0;
    if bin_range != null {
        lo = core.to_float_safe(bin_range[0]);
        hi = core.to_float_safe(bin_range[1]);
    } else {
        if len(values) > 0 {
            lo = values[0];
            hi = values[0];
            let i = 1;
            while i < len(values) {
                if values[i] < lo {
                    lo = values[i];
                }
                if values[i] > hi {
                    hi = values[i];
                }
                i += 1;
            }
        }
        if lo == hi {
            lo -= 0.5;
            hi += 0.5;
        }
    }
    let step = (hi - lo) / float(nb);
    let i = 0;
    while i <= nb {
        edges.push(lo + step * float(i));
        i += 1;
    }
    // pin the outer edges exactly (numpy builds edges with linspace, which
    // sets first/last verbatim; lo + step*nb can drift by an ulp)
    edges[nb] = hi;
    return edges;
}

// Index of the bin holding v (last bin is closed on the right, like numpy).
fn slot_of(edges: list, v: float) -> int {
    let nb = len(edges) - 1;
    if v < edges[0] or v > edges[nb] {
        return -1;
    }
    let lo = 0;
    let hi = nb - 1;
    while lo < hi {
        let mid = (lo + hi) / 2;
        if v < edges[mid + 1] {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
}

// ---------------------------------------------------------------------------
// bin strategies & histogram_bin_edges
// ---------------------------------------------------------------------------

/// Flattened non-NaN values of `a` — the range / bin-count data for histograms.
fn hist_values(a) -> list {
    let flat = a.flatten();
    let values = list();
    let i = 0;
    while i < len(flat.data) {
        let v = core.to_float_safe(flat.data[i]);
        if not is_nan(v) {
            values.push(v);
        }
        i += 1;
    }
    return values;
}

/// Linear-interpolated percentile of an ascending-sorted list (q in [0, 100]),
/// matching numpy's default `linear` method.
fn pctl_sorted(vals: list, q: float) -> float {
    let n = len(vals);
    let rank = q / 100.0 * float(n - 1);
    let lo = int(floor(rank));
    let hi = lo + 1;
    if hi >= n {
        return vals[n - 1];
    }
    let frac = rank - float(lo);
    return vals[lo] + (vals[hi] - vals[lo]) * frac;
}

/// Mean and population standard deviation of the values.
fn bin_mean_std(vals: list, n: int) -> list {
    let mu = 0.0;
    let i = 0;
    while i < n {
        mu += vals[i];
        i += 1;
    }
    mu /= float(n);
    let s2 = 0.0;
    i = 0;
    while i < n {
        let d = vals[i] - mu;
        s2 += d * d;
        i += 1;
    }
    return list(mu, sqrt(s2 / float(n)));
}

/// Freedman-Diaconis bin width: 2 * IQR / n^(1/3); 0 when the IQR is 0.
fn bin_width_fd(vals: list, n: int) -> float {
    let iqr = pctl_sorted(vals, 75.0) - pctl_sorted(vals, 25.0);
    return 2.0 * iqr * pow(float(n), -1.0 / 3.0);
}

/// Scott bin width: (24*pi/n)^(1/3) * population std (numpy's formula).
fn bin_width_scott(vals: list, n: int) -> float {
    let ms = bin_mean_std(vals, n);
    return pow(24.0 * pow(core.PI, 0.5) / float(n), 1.0 / 3.0) * ms[1];
}

/// Width estimate for a named numpy bin strategy over [lo, hi]. A width of
/// 0.0 (FD with zero IQR, Doane with <= 2 points or zero variance) means
/// "fall back to one bin".
fn bin_strategy_width(name: string, vals: list, n: int, lo: float, hi: float) -> float {
    let ptp = hi - lo;
    if name == "fd" {
        return bin_width_fd(vals, n);
    }
    if name == "scott" {
        return bin_width_scott(vals, n);
    }
    if name == "sturges" {
        return ptp / (log2(float(n)) + 1.0);
    }
    if name == "sqrt" {
        return ptp / sqrt(float(n));
    }
    if name == "rice" {
        return ptp / (2.0 * pow(float(n), 1.0 / 3.0));
    }
    if name == "doane" {
        if n > 2 {
            let ms = bin_mean_std(vals, n);
            let sigma = ms[1];
            if sigma > 0.0 {
                let sg1 = sqrt(6.0 * float(n - 2) / ((float(n) + 1.0) * float(n + 3)));
                let acc = 0.0;
                let i = 0;
                while i < n {
                    let d = (vals[i] - ms[0]) / sigma;
                    acc += d * d * d;
                    i += 1;
                }
                let g1 = acc / float(n);
                return ptp / (1.0 + log2(float(n)) + log2(1.0 + abs(g1) / sg1));
            }
        }
        return 0.0;
    }
    if name == "auto" {
        // numpy: relaxed FD width (never below half the sqrt width), capped
        // by the Sturges width
        let fdw = bin_width_fd(vals, n);
        let sqrtw = ptp / sqrt(float(n));
        let sturgesw = ptp / (log2(float(n)) + 1.0);
        let relaxed = fdw;
        if sqrtw / 2.0 > relaxed {
            relaxed = sqrtw / 2.0;
        }
        let outw = relaxed;
        if sturgesw < outw {
            outw = sturgesw;
        }
        return outw;
    }
    throw "histogram: '" + name + "' is not a valid estimator for bins";
}

/// Resolve a string bin strategy into an equal-bin count (numpy semantics:
/// the strategy yields a bin *width* and the count is ceil((last - first) /
/// width) over the outer edges). Non-string bins pass through unchanged.
fn resolve_str_bins(bins, values: list, bin_range) {
    if type_of(bins) != "string" {
        return bins;
    }
    let lo = 0.0;
    let hi = 1.0;
    let vals = values;
    if bin_range != null {
        lo = core.to_float_safe(bin_range[0]);
        hi = core.to_float_safe(bin_range[1]);
        if lo > hi {
            throw "histogram: max must be larger than min in range parameter";
        }
        // numpy truncates the data to the range before estimating
        let kept = list();
        let i = 0;
        while i < len(vals) {
            if vals[i] >= lo and vals[i] <= hi {
                kept.push(vals[i]);
            }
            i += 1;
        }
        vals = kept;
    } else if len(vals) > 0 {
        lo = vals[0];
        hi = vals[0];
        let i = 0;
        while i < len(vals) {
            if vals[i] < lo {
                lo = vals[i];
            }
            if vals[i] > hi {
                hi = vals[i];
            }
            i += 1;
        }
    }
    if lo == hi {
        lo -= 0.5;
        hi += 0.5;
    }
    let n = len(vals);
    if n == 0 {
        return 1;
    }
    // the strategy estimators need ascending order (percentiles, moments)
    vals = vals.sorted_by(fn(x, y) {
        if x < y {
            return -1;
        }
        if x > y {
            return 1;
        }
        return 0;
    });
    let width = bin_strategy_width(bins, vals, n, lo, hi);
    if width <= 0.0 {
        return 1;
    }
    let nb = int(ceil((hi - lo) / width));
    if nb < 1 {
        nb = 1;
    }
    return nb;
}

/// Bin edges only, without binning (numpy histogram_bin_edges). `bins` is an
/// int (that many equal bins), an explicit edge list/array, or a strategy
/// string: "auto" | "fd" | "sturges" | "scott" | "sqrt" | "doane" | "rice".
/// `weights` is unused, present for API consistency like numpy.
public fn histogram_bin_edges(a, bins = 10, bin_range = null, weights = null) {
    core.check_array_pub("histogram_bin_edges", a);
    if type_of(bins) == "string" and weights != null {
        throw "histogram_bin_edges: automated estimation of the number of bins is not supported for weighted data";
    }
    let values = hist_values(a);
    let resolved = resolve_str_bins(bins, values, bin_range);
    let edges = build_edges(values, resolved, bin_range);
    return new NDArray(list(len(edges)), edges, "float", "float64");
}

/// N-dimensional histogram of a set of points (numpy histogramdd).
///
/// `points` is (n_samples, n_dims). `bins` is an int or one int per dimension.
/// Returns map("hist", counts, "edges", list of edge arrays).
public fn histogramdd(points, bins = 4) {
    core.check_array_pub("histogramdd", points);
    if len(points.shape) != 2 {
        throw "histogramdd: points must be a 2-D (n_samples, n_dims) array";
    }
    let ns = points.shape[0];
    let ndim = points.shape[1];
    let per = list();
    if core.is_array(bins) {
        let i = 0;
        while i < ndim {
            per.push(int(bins.data[i]));
            i += 1;
        }
    } elif type_of(bins) == "list" {
        let i = 0;
        while i < ndim {
            per.push(bins[i]);
            i += 1;
        }
    } else {
        let i = 0;
        while i < ndim {
            per.push(bins);
            i += 1;
        }
    }
    // per-dimension edges from the point cloud
    let edge_sets = list();
    let d = 0;
    while d < ndim {
        let col = list();
        let s = 0;
        while s < ns {
            col.push(core.to_float_safe(points.data[s * ndim + d]));
            s += 1;
        }
        edge_sets.push(build_edges(col, per[d], null));
        d += 1;
    }
    let total = 1;
    d = 0;
    while d < ndim {
        total *= len(edge_sets[d]) - 1;
        d += 1;
    }
    let counts = list();
    let i = 0;
    while i < total {
        counts.push(0.0);
        i += 1;
    }
    let strides = core.compute_strides(counts_shape(edge_sets));
    let s2 = 0;
    while s2 < ns {
        let off = 0;
        let ok_row = true;
        d = 0;
        while d < ndim {
            let v = core.to_float_safe(points.data[s2 * ndim + d]);
            let slot = slot_of(edge_sets[d], v);
            if slot < 0 {
                ok_row = false;
            } else {
                off += slot * strides[d];
            }
            d += 1;
        }
        if ok_row {
            counts[off] += 1.0;
        }
        s2 += 1;
    }
    // edges come back as plain lists: a list of NDArrays nested inside a map
    // is flattened by the runtime, so the plain form is the honest one.
    let edge_lists = list();
    d = 0;
    while d < ndim {
        let plain = list();
        let q = 0;
        while q < len(edge_sets[d]) {
            plain.push(edge_sets[d][q]);
            q += 1;
        }
        edge_lists.push(plain);
        d += 1;
    }
    return map(
        "hist", new NDArray(counts_shape(edge_sets), counts, "float", "float64"),
        "edges", edge_lists
    );
}

fn counts_shape(edge_sets: list) -> list {
    let shape = list();
    let i = 0;
    while i < len(edge_sets) {
        shape.push(len(edge_sets[i]) - 1);
        i += 1;
    }
    return shape;
}

// ---------------------------------------------------------------------------
// search & differences
// ---------------------------------------------------------------------------

/// Insertion positions of `v` in the sorted 1-D array `a` (numpy searchsorted).
///
/// side: "left" (default) or "right".
public fn searchsorted(a, v, side: string = "left") {
    core.check_array_pub("searchsorted", a);
    if len(a.shape) != 1 {
        throw "searchsorted: array must be 1-D";
    }
    let n = a.shape[0];
    let want_right = side == "right";
    let probes = list();
    if core.is_array(v) {
        let i = 0;
        while i < len(v.data) {
            probes.push(core.to_float_safe(v.data[i]));
            i += 1;
        }
    } elif type_of(v) == "list" {
        let i = 0;
        while i < len(v) {
            probes.push(core.to_float_safe(v[i]));
            i += 1;
        }
    } else {
        probes.push(core.to_float_safe(v));
    }
    let out = list();
    let p = 0;
    while p < len(probes) {
        let key = probes[p];
        let lo = 0;
        let hi = n;
        while lo < hi {
            let mid = (lo + hi) / 2;
            let cur = core.to_float_safe(a.data[mid]);
            if cur < key or (want_right and cur == key) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        out.push(lo);
        p += 1;
    }
    if core.is_array(v) {
        return new NDArray(core.copy_list(v.shape), out, "int", "int64");
    }
    return new NDArray(list(len(out)), out, "int", "int64");
}

/// Consecutive differences of a flattened array, with optional end values.
public fn ediff1d(a, to_end = null, to_begin = null) {
    core.check_array_pub("ediff1d", a);
    let flat = a.flatten();
    let data = list();
    if to_begin != null {
        let pre = core.array(to_begin, null).flatten();
        let i = 0;
        while i < len(pre.data) {
            data.push(core.to_float_safe(pre.data[i]));
            i += 1;
        }
    }
    let i = 1;
    while i < len(flat.data) {
        data.push(core.to_float_safe(flat.data[i]) - core.to_float_safe(flat.data[i - 1]));
        i += 1;
    }
    if to_end != null {
        let post = core.array(to_end, null).flatten();
        let j = 0;
        while j < len(post.data) {
            data.push(core.to_float_safe(post.data[j]));
            j += 1;
        }
    }
    return new NDArray(list(len(data)), data, "float", "float64");
}

/// Trapezoidal integration along an axis (numpy trapezoid).
///
/// x = null uses a uniform spacing of `dx`; otherwise `x` gives the sample
/// positions (1-D, or one line per slice).
public fn trapezoid(y, x = null, dx: float = 1.0, axis = null) {
    core.check_array_pub("trapezoid", y);
    let nd = len(y.shape);
    if axis == null {
        let flat = y.flatten();
        let n = len(flat.data);
        if n < 2 {
            return 0.0;
        }
        let total = 0.0;
        let i = 1;
        while i < n {
            let y0 = core.to_float_safe(flat.data[i - 1]);
            let y1 = core.to_float_safe(flat.data[i]);
            let step = dx;
            if x != null {
                step = core.to_float_safe(x[i]) - core.to_float_safe(x[i - 1]);
            }
            total += 0.5 * (y0 + y1) * step;
            i += 1;
        }
        return total;
    }
    let ax = norm_axis_of("trapezoid", nd, axis);
    let lines = axis_lines(y, ax);
    let data = list();
    let i = 0;
    while i < len(lines) {
        let line = lines[i];
        let total = 0.0;
        let k = 1;
        while k < len(line) {
            let y0 = core.to_float_safe(line[k - 1]);
            let y1 = core.to_float_safe(line[k]);
            let step = dx;
            if x != null {
                step = core.to_float_safe(x[k]) - core.to_float_safe(x[k - 1]);
            }
            total += 0.5 * (y0 + y1) * step;
            k += 1;
        }
        data.push(total);
        i += 1;
    }
    let out_shape = drop_axis(y.shape, ax);
    return new NDArray(out_shape, data, "float", "float64");
}
