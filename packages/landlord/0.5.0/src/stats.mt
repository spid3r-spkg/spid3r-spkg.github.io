// stats.mt — statistical analysis for landlord.
//
// Reductions accept an optional `axis`: null collapses everything to a
// scalar, k reduces dimension k of any N-D array (negative axes count from
// the end), and `keepdims` leaves a length-1 axis behind. The axis engine
// lives in reduce.mt; this module supplies the statistical surface.
// Percentiles use numpy's linear interpolation; moment statistics use the
// population convention unless ddof says otherwise.

import "core" as core;
import { NDArray } from "core";
import "manip" as mn;
import "mathf" as mf;
import "reduce" as rd;
import "distributions" as dz;

// ---------------------------------------------------------------------------
// basic reductions (delegating to the general axis engine)
// ---------------------------------------------------------------------------

/// Sum over `axis` (null = every element).
public fn sum(a, axis = null, keepdims: bool = false) {
    return rd.sum_axis(a, axis, keepdims);
}

/// Product over `axis` (null = every element).
public fn prod(a, axis = null, keepdims: bool = false) {
    return rd.prod_axis(a, axis, keepdims);
}

/// Arithmetic mean over `axis` (null = every element).
public fn mean(a, axis = null, keepdims: bool = false) {
    return rd.mean_axis(a, axis, keepdims);
}

/// Minimum over `axis` (null = every element).
public fn min(a, axis = null, keepdims: bool = false) {
    return rd.min_axis(a, axis, keepdims);
}

/// Maximum over `axis` (null = every element).
public fn max(a, axis = null, keepdims: bool = false) {
    return rd.max_axis(a, axis, keepdims);
}

/// Index of the minimum (flat index when axis is null).
public fn argmin(a, axis = null) {
    return rd.argmin_axis(a, axis);
}

/// Index of the maximum (flat index when axis is null).
public fn argmax(a, axis = null) {
    return rd.argmax_axis(a, axis);
}

/// Peak to peak (max - min) over `axis`.
public fn ptp(a, axis = null) {
    return rd.ptp_axis(a, axis);
}

// ---------------------------------------------------------------------------
// dispersion & moments
// ---------------------------------------------------------------------------

/// Variance. ddof = 0 (population, default) or 1 (sample).
public fn var(a, ddof: int = 0, axis = null, keepdims: bool = false) {
    return rd.var_axis(a, axis, ddof, keepdims);
}

/// Standard deviation (sqrt of var).
public fn std(a, ddof: int = 0, axis = null, keepdims: bool = false) {
    return rd.std_axis(a, axis, ddof, keepdims);
}

/// Median (average of the two middle values for even counts).
public fn median(a, axis = null, keepdims: bool = false) {
    return rd.median_axis(a, axis, keepdims);
}

/// Most frequent value (smallest value wins ties). Requires a 1-D array.
public fn mode(a) {
    let res = mn.unique_with_counts(a);
    if res.is_err() {
        return res;
    }
    let u = res.unwrap();
    let counts = u["counts"];
    let values = u["values"];
    let best_i = 0;
    let i = 1;
    while i < len(counts.data) {
        if counts.data[i] > counts.data[best_i] {
            best_i = i;
        }
        i += 1;
    }
    return ok(values.data[best_i]);
}

/// Percentile with linear interpolation (q in [0, 100]).
public fn percentile(a, q: float) -> float {
    core.check_array_pub("percentile", a);
    if q < 0.0 {
        if q > 100.0 {
            throw "percentile: q must be in [0, 100]";
        }
    }
    if q > 100.0 {
        throw "percentile: q must be in [0, 100]";
    }
    let sorted = mn.sort(a, false);
    let n = len(sorted.data);
    if n == 0 {
        return nan();
    }
    if n == 1 {
        return core.to_float_safe(sorted.data[0]);
    }
    let rank = (q / 100.0) * float(n - 1);
    let lo = int(mf.m_floor(rank));
    let frac = rank - float(lo);
    let x = core.to_float_safe(sorted.data[lo]);
    let y = core.to_float_safe(sorted.data[lo + 1]);
    return x + (y - x) * frac;
}

/// Alias of percentile (q in [0, 1] for quantile like numpy).
public fn quantile(a, q: float) -> float {
    if q <= 1.0 {
        if q >= 0.0 {
            return percentile(a, q * 100.0);
        }
    }
    return percentile(a, q);
}

/// Skewness (population; 0 for perfectly symmetric data).
public fn skewness(a) -> float {
    core.check_array_pub("skewness", a);
    let n = float(len(a.data));
    if n < 2.0 {
        return nan();
    }
    let m = mean(a, null);
    let m2 = 0.0;
    let m3 = 0.0;
    let i = 0;
    while i < len(a.data) {
        let d = core.to_float_safe(a.data[i]) - m;
        m2 += d * d;
        m3 += d * d * d;
        i += 1;
    }
    m2 /= n;
    m3 /= n;
    if m2 == 0.0 {
        return 0.0;
    }
    return m3 / (mf.m_sqrt(m2) * m2);
}

/// Excess kurtosis (population; 0 for a normal distribution).
public fn kurtosis(a) -> float {
    core.check_array_pub("kurtosis", a);
    let n = float(len(a.data));
    if n < 2.0 {
        return nan();
    }
    let m = mean(a, null);
    let m2 = 0.0;
    let m4 = 0.0;
    let i = 0;
    while i < len(a.data) {
        let d = core.to_float_safe(a.data[i]) - m;
        m2 += d * d;
        m4 += d * d * d * d;
        i += 1;
    }
    m2 /= n;
    m4 /= n;
    if m2 == 0.0 {
        return 0.0;
    }
    return m4 / (m2 * m2) - 3.0;
}

/// Standardize to zero mean / unit standard deviation (population std).
public fn zscore(a) {
    core.check_array_pub("zscore", a);
    let m = mean(a, null);
    let s = std(a, 0);
    let data = list();
    let i = 0;
    while i < len(a.data) {
        if s == 0.0 {
            data.push(0.0);
        } else {
            data.push((core.to_float_safe(a.data[i]) - m) / s);
        }
        i += 1;
    }
    return new NDArray(core.copy_list(a.shape), data, "float");
}

/// Rescale into [0, 1] (constant arrays map to all zeros).
public fn minmax_normalize(a) {
    core.check_array_pub("minmax_normalize", a);
    let lo = min(a, null);
    let hi = max(a, null);
    let span = hi - lo;
    let data = list();
    let i = 0;
    while i < len(a.data) {
        if span == 0.0 {
            data.push(0.0);
        } else {
            data.push((core.to_float_safe(a.data[i]) - lo) / span);
        }
        i += 1;
    }
    return new NDArray(core.copy_list(a.shape), data, "float");
}

/// Summary map: count, mean, std, min, q25, q50, q75, max.
public fn describe(a) {
    core.check_array_pub("describe", a);
    return map(
        "count", len(a.data),
        "mean", mean(a, null),
        "std", std(a, 1),
        "min", min(a, null),
        "q25", percentile(a, 25.0),
        "q50", percentile(a, 50.0),
        "q75", percentile(a, 75.0),
        "max", max(a, null)
    );
}

// ---------------------------------------------------------------------------
// cumulative & differences
// ---------------------------------------------------------------------------

/// Running total along `axis` (null flattens first).
public fn cumsum(a, axis = null) {
    return rd.cumsum_axis(a, axis);
}

/// Running product along `axis` (null flattens first).
public fn cumprod(a, axis = null) {
    return rd.cumprod_axis(a, axis);
}

// n-th differences of a plain list.
fn diff_list(vals: list, n: int) -> list {
    let cur = core.copy_list(vals);
    let step = 0;
    while step < n {
        if len(cur) < 2 {
            throw "diff: array is too short for n = " + string(n);
        }
        let next = list();
        let i = 1;
        while i < len(cur) {
            next.push(core.to_float_safe(cur[i]) - core.to_float_safe(cur[i - 1]));
            i += 1;
        }
        cur = next;
        step += 1;
    }
    return cur;
}

// 1-D gradient of a plain list (edges one-sided, interior central).
fn gradient_list(vals: list) -> list {
    let n = len(vals);
    let out = list();
    if n == 1 {
        out.push(0.0);
        return out;
    }
    let i = 0;
    while i < n {
        if i == 0 {
            out.push(core.to_float_safe(vals[1]) - core.to_float_safe(vals[0]));
        } elif i == n - 1 {
            out.push(core.to_float_safe(vals[i]) - core.to_float_safe(vals[i - 1]));
        } else {
            out.push((core.to_float_safe(vals[i + 1]) - core.to_float_safe(vals[i - 1])) / 2.0);
        }
        i += 1;
    }
    return out;
}

/// n-th differences along `axis` (null = last axis; 1-D arrays as before).
public fn diff(a, n: int = 1, axis = null) {
    core.check_array_pub("diff", a);
    if n < 0 {
        throw "diff: n must be non-negative";
    }
    if n == 0 {
        return a.copy();
    }
    let nd = len(a.shape);
    if nd == 1 {
        if axis != null {
            rd.normalize_axis("diff", 1, axis);
        }
        let cur = diff_list(core.copy_list(a.data), n);
        return new NDArray(list(len(cur)), cur, "float");
    }
    if axis == null {
        axis = nd - 1;
    }
    let ax = rd.normalize_axis("diff", nd, axis);
    let split = rd.axis_split(a.shape, ax);
    let outer = split[0];
    let alen = split[1];
    let inner = split[2];
    if alen - n <= 0 {
        throw "diff: axis of length " + string(alen) + " is too short for n = " + string(n);
    }
    let out_shape = core.copy_list(a.shape);
    out_shape[ax] = alen - n;
    let data = list();
    let z = 0;
    while z < outer * (alen - n) * inner {
        data.push(0.0);
        z += 1;
    }
    let o = 0;
    while o < outer {
        let i = 0;
        while i < inner {
            let vals = list();
            let k = 0;
            while k < alen {
                vals.push(a.data[(o * alen + k) * inner + i]);
                k += 1;
            }
            let d = diff_list(vals, n);
            k = 0;
            while k < len(d) {
                data[(o * (alen - n) + k) * inner + i] = d[k];
                k += 1;
            }
            i += 1;
        }
        o += 1;
    }
    return new NDArray(out_shape, data, "float");
}

/// Central-difference gradient along `axis` (null = last axis; edges use
/// one-sided differences).
public fn gradient(a, axis = null) {
    core.check_array_pub("gradient", a);
    let nd = len(a.shape);
    if nd == 1 {
        if axis != null {
            rd.normalize_axis("gradient", 1, axis);
        }
        return new NDArray(list(a.shape[0]), gradient_list(core.copy_list(a.data)), "float");
    }
    if axis == null {
        axis = nd - 1;
    }
    let ax = rd.normalize_axis("gradient", nd, axis);
    let split = rd.axis_split(a.shape, ax);
    let outer = split[0];
    let alen = split[1];
    let inner = split[2];
    let data = list();
    let z = 0;
    while z < len(a.data) {
        data.push(0.0);
        z += 1;
    }
    let o = 0;
    while o < outer {
        let i = 0;
        while i < inner {
            let vals = list();
            let k = 0;
            while k < alen {
                vals.push(a.data[(o * alen + k) * inner + i]);
                k += 1;
            }
            let g = gradient_list(vals);
            k = 0;
            while k < alen {
                data[(o * alen + k) * inner + i] = g[k];
                k += 1;
            }
            i += 1;
        }
        o += 1;
    }
    return new NDArray(core.copy_list(a.shape), data, "float");
}

/// Simple moving average over `window` points (length n - window + 1).
public fn moving_average(a, window: int) {
    core.check_array_pub("moving_average", a);
    if window < 1 {
        throw "moving_average: window must be >= 1";
    }
    let n = len(a.data);
    if window > n {
        throw "moving_average: window larger than the array";
    }
    let data = list();
    let i = 0;
    while i + window <= n {
        let acc = 0.0;
        let k = 0;
        while k < window {
            acc += core.to_float_safe(a.data[i + k]);
            k += 1;
        }
        data.push(acc / float(window));
        i += 1;
    }
    return new NDArray(list(len(data)), data, "float");
}

/// Exponential moving average with smoothing factor alpha in (0, 1].
public fn ema(a, alpha: float) {
    core.check_array_pub("ema", a);
    if alpha <= 0.0 {
        if alpha > 1.0 {
            throw "ema: alpha must be in (0, 1]";
        }
    }
    if alpha > 1.0 {
        throw "ema: alpha must be in (0, 1]";
    }
    let data = list();
    let acc = core.to_float_safe(a.data[0]);
    data.push(acc);
    let i = 1;
    while i < len(a.data) {
        acc = alpha * core.to_float_safe(a.data[i]) + (1.0 - alpha) * acc;
        data.push(acc);
        i += 1;
    }
    return new NDArray(list(len(data)), data, "float");
}

// ---------------------------------------------------------------------------
// covariance & correlation
// ---------------------------------------------------------------------------

/// Sample covariance between two 1-D arrays (ddof = 1).
public fn cov(x, y) -> float {
    core.check_array_pub("cov", x);
    core.check_array_pub("cov", y);
    if len(x.shape) != 1 {
        if len(y.shape) != 1 {
            throw "cov: requires 1-D arrays";
        }
    }
    if len(x.shape) != 1 {
        throw "cov: requires 1-D arrays";
    }
    if len(y.shape) != 1 {
        throw "cov: requires 1-D arrays";
    }
    if x.shape[0] != y.shape[0] {
        throw "cov: arrays must have equal length";
    }
    let n = x.shape[0];
    if n < 2 {
        return nan();
    }
    let mx = mean(x, null);
    let my = mean(y, null);
    let acc = 0.0;
    let i = 0;
    while i < n {
        acc += (core.to_float_safe(x.data[i]) - mx) * (core.to_float_safe(y.data[i]) - my);
        i += 1;
    }
    return acc / float(n - 1);
}

/// Pearson correlation coefficient (-1..1).
public fn corrcoef(x, y) -> float {
    let sx = std(x, 1);
    let sy = std(y, 1);
    if sx == 0.0 {
        if sy == 0.0 {
            return nan();
        }
    }
    if sx == 0.0 {
        return nan();
    }
    if sy == 0.0 {
        return nan();
    }
    return cov(x, y) / (sx * sy);
}

/// Covariance matrix of a 2-D observation matrix (rows = observations,
/// cols = variables) with ddof = 1.
public fn cov_matrix(a) {
    check_obs("cov_matrix", a);
    let rows = a.shape[0];
    let cols = a.shape[1];
    // column means
    let means = list();
    let j = 0;
    while j < cols {
        let s = 0.0;
        let i = 0;
        while i < rows {
            s += core.to_float_safe(a.data[i * cols + j]);
            i += 1;
        }
        means.push(s / float(rows));
        j += 1;
    }
    let denom = float(rows - 1);
    if denom <= 0.0 {
        throw "cov_matrix: need at least 2 observations";
    }
    let data = list();
    let jc = 0;
    while jc < cols {
        let ic = 0;
        while ic < cols {
            let s2 = 0.0;
            let i2 = 0;
            while i2 < rows {
                s2 += (core.to_float_safe(a.data[i2 * cols + ic]) - means[ic]) * (core.to_float_safe(a.data[i2 * cols + jc]) - means[jc]);
                i2 += 1;
            }
            data.push(s2 / denom);
            ic += 1;
        }
        jc += 1;
    }
    return new NDArray(list(cols, cols), data, "float");
}

fn check_obs(who: string, a) {
    core.check_array_pub(who, a);
    if len(a.shape) != 2 {
        throw who + ": requires a 2-D (observations x variables) matrix";
    }
}

/// Spearman rank correlation (handles ties via average ranks).
public fn spearman(x, y) -> float {
    return corrcoef(rank_data(x), rank_data(y));
}

// Average ranks (1-based) with tie handling.
fn rank_data(a) {
    core.check_array_pub("rank", a);
    let order = mn.argsort(a, false);
    let n = len(order.data);
    let ranks = list();
    let i = 0;
    while i < n {
        ranks.push(0.0);
        i += 1;
    }
    i = 0;
    while i < n {
        let j = i;
        while j + 1 < n {
            if core.to_float_safe(a.data[order.data[j + 1]]) == core.to_float_safe(a.data[order.data[i]]) {
                j += 1;
            } else {
                break;
            }
        }
        // average 1-based ranks for the tie group i..j
        let r = (float(i) + float(j)) / 2.0 + 1.0;
        let k = i;
        while k <= j {
            ranks[order.data[k]] = r;
            k += 1;
        }
        i = j + 1;
    }
    return new NDArray(list(n), ranks, "float");
}

// ---------------------------------------------------------------------------
// histograms & binning
// ---------------------------------------------------------------------------

/// Histogram with `bins` uniform bins over [min, max] (or explicit edges).
/// Returns ok(map("counts", int NDArray, "edges", float NDArray)).
public fn hist(a, bins) {
    core.check_array_pub("hist", a);
    let edges = null;
    let nbins = bins;
    if type_of(bins) == "list" {
        let edge_arr = core.array(bins, "float");
        if len(edge_arr.data) < 2 {
            throw "hist: edges need at least 2 values";
        }
        edges = edge_arr;
        nbins = len(edges.data) - 1;
    } else {
        if nbins < 1 {
            throw "hist: bins must be >= 1";
        }
        let lo = min(a, null);
        let hi = max(a, null);
        let e = list();
        let k = 0;
        while k <= nbins {
            e.push(lo + (hi - lo) * float(k) / float(nbins));
            k += 1;
        }
        edges = new NDArray(list(nbins + 1), e, "float");
    }
    let counts = list();
    let k = 0;
    while k < nbins {
        counts.push(0);
        k += 1;
    }
    let i = 0;
    while i < len(a.data) {
        let v = core.to_float_safe(a.data[i]);
        if is_nan(v) {
            i += 1;
            continue;
        }
        // binary search for the bin
        let lo_i = 0;
        let hi_i = nbins;
        while lo_i < hi_i {
            let mid = (lo_i + hi_i) / 2;
            if v >= edges.data[mid + 1] {
                lo_i = mid + 1;
            } else {
                hi_i = mid;
            }
        }
        // v in [edges[lo_i], edges[lo_i + 1]) — right edge goes to last bin
        let bin = lo_i;
        if bin >= nbins {
            bin = nbins - 1;
        }
        if v == edges.data[0] {
            bin = 0;
        }
        if v == edges.data[nbins] {
            bin = nbins - 1;
        }
        counts[bin] += 1;
        i += 1;
    }
    return ok(map(
        "counts", new NDArray(list(nbins), counts, "int"),
        "edges", edges
    ));
}

/// Counts of integer values in [0, max_val] (numpy bincount).
public fn bincount(a, minlength: int = 0) {
    core.check_array_pub("bincount", a);
    let n = len(a.data);
    let max_val = -1;
    let i = 0;
    while i < n {
        let v = int(core.to_float_safe(a.data[i]));
        if v < 0 {
            throw "bincount: negative values are not allowed";
        }
        if v > max_val {
            max_val = v;
        }
        i += 1;
    }
    let size = max_val + 1;
    if minlength > size {
        size = minlength;
    }
    let counts = list();
    let k = 0;
    while k < size {
        counts.push(0);
        k += 1;
    }
    i = 0;
    while i < n {
        let v = int(core.to_float_safe(a.data[i]));
        counts[v] += 1;
        i += 1;
    }
    return new NDArray(list(size), counts, "int");
}

/// Bin index of each value against ascending edges (rightmost bin = nbins-1;
/// values outside range map to -1).
public fn digitize(a, edges) {
    core.check_array_pub("digitize", a);
    let e = edges;
    if not core.is_array(e) {
        e = core.array(edges, "float");
    }
    let ne = len(e.data);
    let data = list();
    let i = 0;
    while i < len(a.data) {
        let v = core.to_float_safe(a.data[i]);
        // numpy.digitize(x, edges) is the count of edges <= x, i.e. exactly
        // searchsorted(edges, x, side="right"). The previous 0-based bin
        // index disagreed with numpy by one on every in-range value.
        let bin = 0;
        let k = 0;
        while k < ne {
            if e.data[k] <= v {
                bin += 1;
            }
            k += 1;
        }
        data.push(bin);
        i += 1;
    }
    return new NDArray(list(len(data)), data, "int");
}

// ---------------------------------------------------------------------------
// missing data (NaN-aware reductions)
// ---------------------------------------------------------------------------

/// Sum ignoring NaN entries (all-NaN -> 0.0).
public fn nansum(a, axis = null, keepdims: bool = false) {
    return rd.nansum_axis(a, axis, keepdims);
}

/// Mean ignoring NaN entries (all-NaN -> nan).
public fn nanmean(a, axis = null, keepdims: bool = false) {
    return rd.nanmean_axis(a, axis, keepdims);
}

/// Variance ignoring NaN entries.
public fn nanvar(a, ddof: int = 0, axis = null, keepdims: bool = false) {
    return rd.nanvar_axis(a, axis, ddof, keepdims);
}

/// Standard deviation ignoring NaN entries.
public fn nanstd(a, ddof: int = 0, axis = null, keepdims: bool = false) {
    return rd.nanstd_axis(a, axis, ddof, keepdims);
}

/// Minimum ignoring NaN entries.
public fn nanmin(a, axis = null, keepdims: bool = false) {
    return rd.nanmin_axis(a, axis, keepdims);
}

/// Maximum ignoring NaN entries.
public fn nanmax(a, axis = null, keepdims: bool = false) {
    return rd.nanmax_axis(a, axis, keepdims);
}

/// Median ignoring NaN entries.
public fn nanmedian(a, axis = null, keepdims: bool = false) {
    return rd.nanmedian_axis(a, axis, keepdims);
}

/// Index of the minimum ignoring NaN entries (-1 when nothing is valid).
public fn nanargmin(a, axis = null) {
    return rd.nanargmin_axis(a, axis);
}

/// Index of the maximum ignoring NaN entries (-1 when nothing is valid).
public fn nanargmax(a, axis = null) {
    return rd.nanargmax_axis(a, axis);
}

/// Number of non-NaN entries.
public fn count_valid(a, axis = null) {
    return rd.count_valid_axis(a, axis);
}

/// Percentile ignoring NaN entries (1-D input, linear interpolation).
public fn nanpercentile(a, q: float) {
    core.check_array_pub("nanpercentile", a);
    let vals = list();
    let i = 0;
    while i < len(a.data) {
        let v = core.to_float_safe(a.data[i]);
        if not is_nan(v) {
            vals.push(v);
        }
        i += 1;
    }
    if len(vals) == 0 {
        return nan();
    }
    return percentile(new NDArray(list(len(vals)), vals, "float"), q);
}

/// Weighted mean: sum(a * w) / sum(w).
public fn weighted_mean(a, w) {
    core.check_array_pub("weighted_mean", a);
    core.check_array_pub("weighted_mean", w);
    if a.size() != w.size() {
        throw "weighted_mean: value and weight arrays must have the same size";
    }
    let num = 0.0;
    let den = 0.0;
    let i = 0;
    while i < len(a.data) {
        let wv = core.to_float_safe(w.data[i]);
        num += core.to_float_safe(a.data[i]) * wv;
        den += wv;
        i += 1;
    }
    return safe_div(num, den);
}

// ---------------------------------------------------------------------------
// standard errors & confidence intervals
// ---------------------------------------------------------------------------

/// IEEE-safe division (Spid3r's `/` throws on a zero divisor).
fn safe_div(x: float, y: float) -> float {
    if y == 0.0 {
        if x == 0.0 {
            return nan();
        }
        if x > 0.0 {
            return inf();
        }
        return -inf();
    }
    return x / y;
}

/// Standard error of the mean (sample standard deviation / sqrt(n)).
public fn sem(a) {
    let n = rd.count_valid_axis(a, null);
    if n < 2 {
        return nan();
    }
    let s = rd.nanstd_axis(a, null, 1);
    return safe_div(s, mf.m_sqrt(float(n)));
}

/// Mean with a t-based confidence interval.
/// Returns ok(map("mean","se","lo","hi","df","n","level")).
public fn mean_ci(a, level: float = 0.95) {
    core.check_array_pub("mean_ci", a);
    if level <= 0.0 {
        throw "mean_ci: level must be in (0, 1)";
    }
    if level >= 1.0 {
        throw "mean_ci: level must be in (0, 1)";
    }
    let n = rd.count_valid_axis(a, null);
    let m = rd.nanmean_axis(a, null, false);
    let se = sem(a);
    let df = float(n - 1);
    let half = dz.t_interval_half(se, df, level);
    return ok(map(
        "mean", m,
        "se", se,
        "lo", m - half,
        "hi", m + half,
        "df", n - 1,
        "n", n,
        "level", level
    ));
}

// ---------------------------------------------------------------------------
// hypothesis tests
// ---------------------------------------------------------------------------

/// One-sample t-test of H0: mean(a) == mu.
/// Returns ok(map("t","df","p","mean","se","n","diff")).
public fn t_test_1samp(a, mu: float = 0.0) {
    core.check_array_pub("t_test_1samp", a);
    let n = rd.count_valid_axis(a, null);
    if n < 2 {
        return err("t_test_1samp: needs at least two observations");
    }
    let m = rd.nanmean_axis(a, null, false);
    let se = sem(a);
    let df = float(n - 1);
    let t = safe_div(m - mu, se);
    return ok(map(
        "t", t,
        "df", n - 1,
        "p", dz.p_t(t, df),
        "mean", m,
        "se", se,
        "n", n,
        "diff", m - mu
    ));
}

/// Welch's two-sample t-test (unequal variances).
/// Returns ok(map("t","df","p","mean1","mean2","diff","se")).
public fn t_test_ind(a, b) {
    core.check_array_pub("t_test_ind", a);
    core.check_array_pub("t_test_ind", b);
    let n1 = rd.count_valid_axis(a, null);
    let n2 = rd.count_valid_axis(b, null);
    if n1 < 2 {
        return err("t_test_ind: first sample needs at least two observations");
    }
    if n2 < 2 {
        return err("t_test_ind: second sample needs at least two observations");
    }
    let m1 = rd.nanmean_axis(a, null, false);
    let m2 = rd.nanmean_axis(b, null, false);
    let v1 = rd.nanvar_axis(a, null, 1, false);
    let v2 = rd.nanvar_axis(b, null, 1, false);
    let s1 = safe_div(v1, float(n1));
    let s2 = safe_div(v2, float(n2));
    let se = mf.m_sqrt(s1 + s2);
    let t = safe_div(m1 - m2, se);
    // Welch-Satterthwaite degrees of freedom
    let num = (s1 + s2) * (s1 + s2);
    let den = safe_div(s1 * s1, float(n1 - 1)) + safe_div(s2 * s2, float(n2 - 1));
    let df = safe_div(num, den);
    if is_nan(df) {
        df = float(n1 + n2 - 2);
    }
    return ok(map(
        "t", t,
        "df", df,
        "p", dz.p_t(t, df),
        "mean1", m1,
        "mean2", m2,
        "diff", m1 - m2,
        "se", se,
        "n1", n1,
        "n2", n2
    ));
}

/// Pearson correlation with a significance test.
/// Returns ok(map("r","t","df","p","n")).
public fn pearson_test(a, b) {
    core.check_array_pub("pearson_test", a);
    core.check_array_pub("pearson_test", b);
    if a.size() != b.size() {
        throw "pearson_test: arrays must have the same length";
    }
    let n = a.size();
    if n < 3 {
        return err("pearson_test: needs at least three pairs");
    }
    let r = corrcoef(a, b);
    let df = float(n - 2);
    let rr = r;
    if rr > 0.9999999999 {
        rr = 0.9999999999;
    }
    if rr < -0.9999999999 {
        rr = -0.9999999999;
    }
    let t = safe_div(rr * mf.m_sqrt(df), mf.m_sqrt(1.0 - rr * rr));
    return ok(map(
        "r", r,
        "t", t,
        "df", n - 2,
        "p", dz.p_t(t, df),
        "n", n
    ));
}

/// Two-sided p-value for a Pearson correlation observed on n pairs.
public fn corr_pvalue(r: float, n: int) {
    return dz.p_corr(r, n);
}

/// Chi-square test of independence on a contingency table (2-D counts).
/// Returns ok(map("chi2","df","p","expected","n")).
public fn chi2_contingency(table) {
    core.check_array_pub("chi2_contingency", table);
    if len(table.shape) != 2 {
        throw "chi2_contingency: table must be 2-D (rows x columns)";
    }
    let rows = table.shape[0];
    let cols = table.shape[1];
    if rows < 2 {
        return err("chi2_contingency: needs at least two rows");
    }
    if cols < 2 {
        return err("chi2_contingency: needs at least two columns");
    }
    let row_tot = list();
    let col_tot = list();
    let i = 0;
    while i < rows {
        row_tot.push(0.0);
        i += 1;
    }
    let j = 0;
    while j < cols {
        col_tot.push(0.0);
        j += 1;
    }
    let total = 0.0;
    i = 0;
    while i < rows {
        j = 0;
        while j < cols {
            let v = core.to_float_safe(table.data[i * cols + j]);
            row_tot[i] += v;
            col_tot[j] += v;
            total += v;
            j += 1;
        }
        i += 1;
    }
    if total <= 0.0 {
        return err("chi2_contingency: table has no observations");
    }
    let chi2 = 0.0;
    let exp_data = list();
    i = 0;
    while i < rows {
        j = 0;
        while j < cols {
            let obs = core.to_float_safe(table.data[i * cols + j]);
            let e = safe_div(row_tot[i] * col_tot[j], total);
            exp_data.push(e);
            if e > 0.0 {
                let d = obs - e;
                chi2 += d * d / e;
            }
            j += 1;
        }
        i += 1;
    }
    let df = (rows - 1) * (cols - 1);
    return ok(map(
        "chi2", chi2,
        "df", df,
        "p", dz.p_chi2(chi2, float(df)),
        "expected", new NDArray(list(rows, cols), exp_data, "float"),
        "n", total
    ));
}

// ---------------------------------------------------------------------------
// location: means that resist outliers
// ---------------------------------------------------------------------------

/// Geometric mean: exp(mean(ln x)). All values must be positive.
public fn geometric_mean(a) {
    core.check_array_pub("geometric_mean", a);
    let n = 0;
    let acc = 0.0;
    let i = 0;
    while i < len(a.data) {
        let v = core.to_float_safe(a.data[i]);
        if not is_nan(v) {
            if v <= 0.0 {
                return nan();
            }
            acc += mf.m_ln(v);
            n += 1;
        }
        i += 1;
    }
    if n == 0 {
        return nan();
    }
    return mf.m_exp(acc / float(n));
}

/// Harmonic mean: n / sum(1/x). All values must be positive.
public fn harmonic_mean(a) {
    core.check_array_pub("harmonic_mean", a);
    let n = 0;
    let acc = 0.0;
    let i = 0;
    while i < len(a.data) {
        let v = core.to_float_safe(a.data[i]);
        if not is_nan(v) {
            if v <= 0.0 {
                return nan();
            }
            acc += 1.0 / v;
            n += 1;
        }
        i += 1;
    }
    if n == 0 {
        return nan();
    }
    return float(n) / acc;
}

/// Trimmed mean: drop `proportion` of the values from each tail, then average.
public fn trimmed_mean(a, proportion: float = 0.1) {
    core.check_array_pub("trimmed_mean", a);
    if proportion < 0.0 {
        throw "trimmed_mean: proportion must be in [0, 0.5)";
    }
    if proportion >= 0.5 {
        throw "trimmed_mean: proportion must be in [0, 0.5)";
    }
    let sorted = mn.sort(a, false);
    let n = len(sorted.data);
    let cut = int(mf.m_floor(float(n) * proportion));
    if cut * 2 >= n {
        return nan();
    }
    let acc = 0.0;
    let i = cut;
    while i < n - cut {
        acc += core.to_float_safe(sorted.data[i]);
        i += 1;
    }
    return acc / float(n - 2 * cut);
}

/// Winsorized mean: clamp the tails at the `proportion` quantiles, then average.
public fn winsorized_mean(a, proportion: float = 0.1) {
    core.check_array_pub("winsorized_mean", a);
    let w = winsorize(a, proportion);
    return mean(w, null);
}

/// Winsorize a copy of the data (clamp at the lower/upper `proportion` tails).
public fn winsorize(a, proportion: float = 0.1) {
    core.check_array_pub("winsorize", a);
    if proportion < 0.0 {
        throw "winsorize: proportion must be in [0, 0.5)";
    }
    if proportion >= 0.5 {
        throw "winsorize: proportion must be in [0, 0.5)";
    }
    let lo = percentile(a, 100.0 * proportion);
    let hi = percentile(a, 100.0 * (1.0 - proportion));
    let data = list();
    let i = 0;
    while i < len(a.data) {
        let v = core.to_float_safe(a.data[i]);
        if is_nan(v) {
            data.push(v);
        } elif v < lo {
            data.push(lo);
        } elif v > hi {
            data.push(hi);
        } else {
            data.push(v);
        }
        i += 1;
    }
    return new NDArray(core.copy_list(a.shape), data, "float");
}

// ---------------------------------------------------------------------------
// spread & shape
// ---------------------------------------------------------------------------

/// Median absolute deviation: median(|x - median(x)|).
public fn mad(a) {
    core.check_array_pub("mad", a);
    let med = median(a);
    let dev = list();
    let i = 0;
    while i < len(a.data) {
        let v = core.to_float_safe(a.data[i]);
        dev.push(mf.m_abs(v - med));
        i += 1;
    }
    return percentile(new NDArray(list(len(dev)), dev, "float"), 50.0);
}

/// MAD scaled for normal data (consistency constant 1.4826).
public fn mad_normal(a) {
    return mad(a) * 1.482602218505602;
}

/// Interquartile range (Q3 - Q1).
public fn iqr(a) {
    core.check_array_pub("iqr", a);
    return percentile(a, 75.0) - percentile(a, 25.0);
}

/// Coefficient of variation (sample std / mean).
public fn cv(a) {
    core.check_array_pub("cv", a);
    let m = mean(a, null);
    if m == 0.0 {
        return nan();
    }
    return std(a, 1) / m;
}

/// k-th central moment (k = 2 gives the population variance).
public fn central_moment(a, k: int) {
    core.check_array_pub("central_moment", a);
    if k < 1 {
        throw "central_moment: k must be >= 1";
    }
    let m = mean(a, null);
    let acc = 0.0;
    let i = 0;
    while i < len(a.data) {
        let d = core.to_float_safe(a.data[i]) - m;
        acc += mf.m_pow(d, float(k));
        i += 1;
    }
    return acc / float(len(a.data));
}

/// Skewness with the small-sample bias correction (scipy bias=False).
public fn skewness_corrected(a) {
    core.check_array_pub("skewness_corrected", a);
    let n = float(len(a.data));
    if n < 3.0 {
        return nan();
    }
    return skewness(a) * mf.m_sqrt(n * (n - 1.0)) / (n - 2.0);
}

/// Excess kurtosis with the small-sample bias correction (scipy bias=False).
public fn kurtosis_corrected(a) {
    core.check_array_pub("kurtosis_corrected", a);
    let n = float(len(a.data));
    if n < 4.0 {
        return nan();
    }
    let g2 = kurtosis(a);
    return ((n + 1.0) * g2 + 6.0) * (n - 1.0) / ((n - 2.0) * (n - 3.0));
}

/// Pearson's second skewness coefficient: 3 (mean - median) / std.
public fn skewness_pearson(a) {
    core.check_array_pub("skewness_pearson", a);
    let s = std(a, 1);
    if s == 0.0 {
        return nan();
    }
    return 3.0 * (mean(a, null) - median(a)) / s;
}

/// Shannon entropy in nats. Discrete when `bins` is null, histogram-based
/// (equal-width bins) otherwise.
public fn entropy(a, bins = null) {
    core.check_array_pub("entropy", a);
    if bins == null {
        // treat the values as discrete symbols
        let counts = map();
        let order = list();
        let i = 0;
        while i < len(a.data) {
            let v = core.to_float_safe(a.data[i]);
            if not is_nan(v) {
                let key = string(v);
                if counts.has(key) {
                    counts[key] += 1;
                } else {
                    counts.set(key, 1);
                    order.push(key);
                }
            }
            i += 1;
        }
        let n = 0;
        let k = 0;
        while k < len(order) {
            n += counts[order[k]];
            k += 1;
        }
        if n == 0 {
            return nan();
        }
        let h = 0.0;
        k = 0;
        while k < len(order) {
            let p = float(counts[order[k]]) / float(n);
            h -= p * mf.m_ln(p);
            k += 1;
        }
        return h;
    }
    if bins <= 0 {
        throw "entropy: bins must be positive";
    }
    let res = hist(a, bins);
    let counts = res.unwrap()["counts"];
    let total = 0;
    let i = 0;
    while i < counts.size() {
        total += counts.data[i];
        i += 1;
    }
    if total == 0 {
        return nan();
    }
    let h = 0.0;
    i = 0;
    while i < counts.size() {
        if counts.data[i] > 0 {
            let p = float(counts.data[i]) / float(total);
            h -= p * mf.m_ln(p);
        }
        i += 1;
    }
    return h;
}

// ---------------------------------------------------------------------------
// quantiles, ranks & summaries
// ---------------------------------------------------------------------------

/// Percentile along `axis` (null = whole array), linear interpolation.
public fn quantile_axis(a, q: float, axis) {
    core.check_array_pub("quantile_axis", a);
    let nd = len(a.shape);
    if axis == null {
        return percentile(a, q);
    }
    let ax = rd.normalize_axis("quantile_axis", nd, axis);
    let split = rd.axis_split(a.shape, ax);
    let outer = split[0];
    let n = split[1];
    let inner = split[2];
    let out_shape = rd.reduced_shape(a.shape, ax, false);
    let out = list();
    let o = 0;
    while o < outer {
        let i = 0;
        while i < inner {
            let vals = list();
            let k = 0;
            while k < n {
                vals.push(core.to_float_safe(a.data[(o * n + k) * inner + i]));
                k += 1;
            }
            let arr = new NDArray(list(len(vals)), vals, "float");
            out.push(percentile(arr, q));
            i += 1;
        }
        o += 1;
    }
    if len(out_shape) == 0 {
        return out[0];
    }
    return new NDArray(out_shape, out, "float");
}

/// Fraction of values at or below `v`, as a percentage.
public fn percentile_rank(a, v: float) {
    core.check_array_pub("percentile_rank", a);
    let below = 0;
    let equal = 0;
    let n = 0;
    let i = 0;
    while i < len(a.data) {
        let x = core.to_float_safe(a.data[i]);
        if not is_nan(x) {
            n += 1;
            if x < v {
                below += 1;
            } elif x == v {
                equal += 1;
            }
        }
        i += 1;
    }
    if n == 0 {
        return nan();
    }
    return 100.0 * (float(below) + 0.5 * float(equal)) / float(n);
}

/// Five-number summary plus IQR and the outlier fences.
public fn five_number(a) {
    core.check_array_pub("five_number", a);
    let q1 = percentile(a, 25.0);
    let q3 = percentile(a, 75.0);
    let spread = q3 - q1;
    return map(
        "min", min(a, null),
        "q1", q1,
        "median", percentile(a, 50.0),
        "q3", q3,
        "max", max(a, null),
        "iqr", spread,
        "lower_fence", q1 - 1.5 * spread,
        "upper_fence", q3 + 1.5 * spread
    );
}

/// Ranks (1-based) with ties averaged, as a float array.
public fn rankdata(a) {
    core.check_array_pub("rankdata", a);
    let n = len(a.data);
    let order = list();
    let i = 0;
    while i < n {
        order.push(i);
        i += 1;
    }
    let sorted = order.sorted_by(fn(x, y) {
        let vx = core.to_float_safe(a.data[x]);
        let vy = core.to_float_safe(a.data[y]);
        if vx < vy {
            return -1;
        }
        if vx > vy {
            return 1;
        }
        if x < y {
            return -1;
        }
        if x > y {
            return 1;
        }
        return 0;
    });
    let out = list();
    i = 0;
    while i < n {
        out.push(0.0);
        i += 1;
    }
    let k = 0;
    while k < n {
        let start = k;
        let v = core.to_float_safe(a.data[sorted[k]]);
        let j = k + 1;
        while j < n {
            let w = core.to_float_safe(a.data[sorted[j]]);
            if w != v {
                break;
            }
            j += 1;
        }
        let avg = float(start + j + 1) / 2.0;
        let r = start;
        while r < j {
            out[sorted[r]] = avg;
            r += 1;
        }
        k = j;
    }
    return new NDArray(core.copy_list(a.shape), out, "float");
}

/// Robust z-score using the median and the scaled MAD.
public fn robust_zscore(a) {
    core.check_array_pub("robust_zscore", a);
    let med = median(a);
    let scale = mad_normal(a);
    let data = list();
    let i = 0;
    while i < len(a.data) {
        if scale == 0.0 {
            data.push(0.0);
        } else {
            data.push((core.to_float_safe(a.data[i]) - med) / scale);
        }
        i += 1;
    }
    return new NDArray(core.copy_list(a.shape), data, "float");
}

/// All modal values (ties included) with their counts.
public fn modes(a) {
    let res = mn.unique_with_counts(a);
    if res.is_err() {
        return res;
    }
    let u = res.unwrap();
    let values = u["values"];
    let counts = u["counts"];
    let best = 0;
    let i = 1;
    while i < len(counts.data) {
        if counts.data[i] > counts.data[best] {
            best = i;
        }
        i += 1;
    }
    let vals = list();
    let cnts = list();
    i = 0;
    while i < len(counts.data) {
        if counts.data[i] == counts.data[best] {
            vals.push(values.data[i]);
            cnts.push(counts.data[i]);
        }
        i += 1;
    }
    return ok(map(
        "values", new NDArray(list(len(vals)), vals, values.dtype),
        "counts", new NDArray(list(len(cnts)), cnts, "int")
    ));
}

/// Weighted bincount: sum of weights per non-negative integer value.
public fn bincount_weighted(a, weights, minlength: int = 0) {
    core.check_array_pub("bincount_weighted", a);
    core.check_array_pub("bincount_weighted", weights);
    if a.size() != weights.size() {
        throw "bincount_weighted: values and weights must have the same size";
    }
    let top = -1;
    let i = 0;
    while i < len(a.data) {
        let v = int(a.data[i]);
        if v > top {
            top = v;
        }
        i += 1;
    }
    let size = top + 1;
    if minlength > size {
        size = minlength;
    }
    let out = list();
    let z = 0;
    while z < size {
        out.push(0.0);
        z += 1;
    }
    i = 0;
    while i < len(a.data) {
        let v = int(a.data[i]);
        if v < 0 {
            throw "bincount_weighted: values must be non-negative";
        }
        out[v] += core.to_float_safe(weights.data[i]);
        i += 1;
    }
    return new NDArray(list(size), out, "float");
}

/// 2-D histogram of paired samples.
/// Returns ok(map("counts" (bins x bins), "xedges", "yedges")).
public fn histogram2d(x, y, bins: int = 10) {
    core.check_array_pub("histogram2d", x);
    core.check_array_pub("histogram2d", y);
    if x.size() != y.size() {
        throw "histogram2d: x and y must have the same size";
    }
    if bins <= 0 {
        throw "histogram2d: bins must be positive";
    }
    let xmin = min(x, null);
    let xmax = max(x, null);
    let ymin = min(y, null);
    let ymax = max(y, null);
    let xw = (xmax - xmin) / float(bins);
    let yw = (ymax - ymin) / float(bins);
    if xw == 0.0 {
        xw = 1.0;
    }
    if yw == 0.0 {
        yw = 1.0;
    }
    let counts = list();
    let z = 0;
    while z < bins * bins {
        counts.push(0);
        z += 1;
    }
    let i = 0;
    while i < len(x.data) {
        let bx = int((core.to_float_safe(x.data[i]) - xmin) / xw);
        let by = int((core.to_float_safe(y.data[i]) - ymin) / yw);
        if bx < 0 {
            bx = 0;
        }
        if bx >= bins {
            bx = bins - 1;
        }
        if by < 0 {
            by = 0;
        }
        if by >= bins {
            by = bins - 1;
        }
        counts[bx * bins + by] += 1;
        i += 1;
    }
    let xedges = list();
    let yedges = list();
    z = 0;
    while z <= bins {
        xedges.push(xmin + float(z) * xw);
        yedges.push(ymin + float(z) * yw);
        z += 1;
    }
    return ok(map(
        "counts", new NDArray(list(bins, bins), counts, "int"),
        "xedges", new NDArray(list(bins + 1), xedges, "float"),
        "yedges", new NDArray(list(bins + 1), yedges, "float")
    ));
}
