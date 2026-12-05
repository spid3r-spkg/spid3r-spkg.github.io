// reduce.mt — general N-dimensional axis reductions.
//
// Every reduction walks the flat row-major buffer as
//
//     offset = (outer_index * n_axis + k) * inner + inner_index
//
// so a single engine serves any dimensionality and any axis: `axis = null`
// collapses the whole array, `axis = k` reduces dimension k, and `keepdims`
// leaves a length-1 axis behind (numpy semantics). Negative axes count from
// the end.
//
// The scalar reductions in stats.mt delegate here, so `ll.sum(a, 1)` works on
// a 3-D array just like it does on a matrix.

import "core" as core;
import { NDArray } from "core";
import "mathf" as mf;

// reduction modes
const M_SUM: int = 1;
const M_PROD: int = 2;
const M_MEAN: int = 3;
const M_MIN: int = 4;
const M_MAX: int = 5;
const M_ARGMIN: int = 6;
const M_ARGMAX: int = 7;
const M_VAR: int = 8;
const M_STD: int = 9;
const M_ANY: int = 10;
const M_ALL: int = 11;
const M_MEDIAN: int = 12;
const M_PTP: int = 13;
const M_COUNT: int = 14;

// ---------------------------------------------------------------------------
// shape helpers
// ---------------------------------------------------------------------------

/// Normalize a (possibly negative) axis against ndim, validating the range.
public fn normalize_axis(who: string, nd: int, axis) -> int {
    if axis == null {
        throw who + ": axis must not be null here";
    }
    if type_of(axis) != "int" {
        throw who + ": axis must be an integer";
    }
    let ax = axis;
    if ax < 0 {
        ax += nd;
    }
    if ax < 0 {
        throw who + ": axis " + string(axis) + " is out of range for a " + string(nd) + "-D array";
    }
    if ax >= nd {
        throw who + ": axis " + string(axis) + " is out of range for a " + string(nd) + "-D array";
    }
    return ax;
}

/// (outer, n, inner) split of `shape` around `axis`.
public fn axis_split(shape: list, axis: int) -> list {
    let outer = 1;
    let i = 0;
    while i < axis {
        outer *= shape[i];
        i += 1;
    }
    let n = shape[axis];
    let inner = 1;
    i = axis + 1;
    while i < len(shape) {
        inner *= shape[i];
        i += 1;
    }
    return list(outer, n, inner);
}

/// Output shape for a reduction: drop `axis`, or keep it as size 1.
/// An empty result means "a single scalar" (numpy's 0-d result).
public fn reduced_shape(shape: list, axis: int, keepdims: bool) -> list {
    let out = list();
    let i = 0;
    while i < len(shape) {
        if i == axis {
            if keepdims {
                out.push(1);
            }
        } else {
            out.push(shape[i]);
        }
        i += 1;
    }
    return out;
}

fn out_dtype(mode: int) -> string {
    if mode == M_COUNT {
        return "int";
    }
    if mode == M_ARGMIN {
        return "int";
    }
    if mode == M_ARGMAX {
        return "int";
    }
    if mode == M_ANY {
        return "bool";
    }
    if mode == M_ALL {
        return "bool";
    }
    return "float";
}

// ---------------------------------------------------------------------------
// the block reducer
// ---------------------------------------------------------------------------

/// Sort a list of floats ascending (insertion sort — axis blocks are short).
fn sort_floats(vals: list) -> list {
    let out = core.copy_list(vals);
    let i = 1;
    while i < len(out) {
        let v = out[i];
        let j = i - 1;
        while j >= 0 {
            if out[j] > v {
                out[j + 1] = out[j];
                j -= 1;
            } else {
                break;
            }
        }
        out[j + 1] = v;
        i += 1;
    }
    return out;
}

/// Median of a sorted block with numpy's linear interpolation.
fn median_sorted(sorted: list) -> float {
    let n = len(sorted);
    if n == 0 {
        return nan();
    }
    if n == 1 {
        return sorted[0];
    }
    let rank = 0.5 * float(n - 1);
    let lo = int(mf.m_floor(rank));
    let frac = rank - float(lo);
    let x = sorted[lo];
    let y = sorted[lo + 1];
    return x + (y - x) * frac;
}

/// Reduce `n` elements starting at `base`, striding `step`, to one scalar.
fn reduce_block(data: list, base: int, step: int, n: int, mode: int, ddof: int) {
    if n == 0 {
        if mode == M_SUM {
            return 0.0;
        }
        if mode == M_PROD {
            return 1.0;
        }
        if mode == M_MIN {
            return inf();
        }
        if mode == M_MAX {
            return -inf();
        }
        if mode == M_ANY {
            return false;
        }
        if mode == M_ALL {
            return true;
        }
        if mode == M_ARGMIN {
            return -1;
        }
        if mode == M_ARGMAX {
            return -1;
        }
        return nan();
    }
    if mode == M_SUM {
        let acc = 0.0;
        let k = 0;
        while k < n {
            acc += core.to_float_safe(data[base + k * step]);
            k += 1;
        }
        return acc;
    }
    if mode == M_PROD {
        let acc = 1.0;
        let k = 0;
        while k < n {
            acc *= core.to_float_safe(data[base + k * step]);
            k += 1;
        }
        return acc;
    }
    if mode == M_MEAN {
        let acc = 0.0;
        let k = 0;
        while k < n {
            acc += core.to_float_safe(data[base + k * step]);
            k += 1;
        }
        return acc / float(n);
    }
    if mode == M_MIN {
        let acc = inf();
        let k = 0;
        while k < n {
            let v = core.to_float_safe(data[base + k * step]);
            if v < acc {
                acc = v;
            }
            k += 1;
        }
        return acc;
    }
    if mode == M_MAX {
        let acc = -inf();
        let k = 0;
        while k < n {
            let v = core.to_float_safe(data[base + k * step]);
            if v > acc {
                acc = v;
            }
            k += 1;
        }
        return acc;
    }
    if mode == M_ARGMIN {
        let best = inf();
        let best_i = 0;
        let k = 0;
        while k < n {
            let v = core.to_float_safe(data[base + k * step]);
            if v < best {
                best = v;
                best_i = k;
            }
            k += 1;
        }
        return best_i;
    }
    if mode == M_ARGMAX {
        let best = -inf();
        let best_i = 0;
        let k = 0;
        while k < n {
            let v = core.to_float_safe(data[base + k * step]);
            if v > best {
                best = v;
                best_i = k;
            }
            k += 1;
        }
        return best_i;
    }
    if mode == M_VAR {
        let acc = 0.0;
        let k = 0;
        while k < n {
            acc += core.to_float_safe(data[base + k * step]);
            k += 1;
        }
        let m = acc / float(n);
        let sq = 0.0;
        k = 0;
        while k < n {
            let d = core.to_float_safe(data[base + k * step]) - m;
            sq += d * d;
            k += 1;
        }
        if ddof > 0 {
            if n <= ddof {
                return nan();
            }
            return sq / float(n - ddof);
        }
        return sq / float(n);
    }
    if mode == M_STD {
        let v = reduce_block(data, base, step, n, M_VAR, ddof);
        return mf.m_sqrt(v);
    }
    if mode == M_ANY {
        let k = 0;
        while k < n {
            if core.truthy(data[base + k * step]) {
                return true;
            }
            k += 1;
        }
        return false;
    }
    if mode == M_ALL {
        let k = 0;
        while k < n {
            if not core.truthy(data[base + k * step]) {
                return false;
            }
            k += 1;
        }
        return true;
    }
    if mode == M_MEDIAN {
        let vals = list();
        let k = 0;
        while k < n {
            vals.push(core.to_float_safe(data[base + k * step]));
            k += 1;
        }
        return median_sorted(sort_floats(vals));
    }
    if mode == M_PTP {
        let lo = reduce_block(data, base, step, n, M_MIN, 0);
        let hi = reduce_block(data, base, step, n, M_MAX, 0);
        return hi - lo;
    }
    throw "reduce: unknown mode " + string(mode);
}

/// Reduce a block while ignoring NaN entries (missing data).
///
/// All-missing slices follow numpy's nan* conventions: nansum -> 0,
/// nanprod -> 1, everything else -> nan. nanargmin/nanargmax return the
/// position in the ORIGINAL block (-1 when nothing is valid).
fn reduce_block_nan(data: list, base: int, step: int, n: int, mode: int, ddof: int) {
    if mode == M_ARGMIN {
        let best = inf();
        let best_i = -1;
        let k = 0;
        while k < n {
            let v = core.to_float_safe(data[base + k * step]);
            if not is_nan(v) {
                if v < best {
                    best = v;
                    best_i = k;
                }
            }
            k += 1;
        }
        return best_i;
    }
    if mode == M_ARGMAX {
        let best2 = -inf();
        let best_j = -1;
        let j = 0;
        while j < n {
            let v2 = core.to_float_safe(data[base + j * step]);
            if not is_nan(v2) {
                if v2 > best2 {
                    best2 = v2;
                    best_j = j;
                }
            }
            j += 1;
        }
        return best_j;
    }
    let vals = list();
    let k2 = 0;
    while k2 < n {
        let v3 = core.to_float_safe(data[base + k2 * step]);
        if not is_nan(v3) {
            vals.push(v3);
        }
        k2 += 1;
    }
    if mode == M_COUNT {
        return len(vals);
    }
    if len(vals) == 0 {
        if mode == M_SUM {
            return 0.0;
        }
        if mode == M_PROD {
            return 1.0;
        }
        if mode == M_ANY {
            return false;
        }
        if mode == M_ALL {
            return true;
        }
        return nan();
    }
    return reduce_block(vals, 0, 1, len(vals), mode, ddof);
}

// ---------------------------------------------------------------------------
// driver
// ---------------------------------------------------------------------------

/// Reduce `a` over `axis` (null = every element) with the given mode.
/// Returns a scalar when axis is null and keepdims is false, otherwise an
/// NDArray (float / int for arg* / bool for any|all).
public fn reduce_axis(a, axis, mode: int, keepdims: bool, ddof: int, skip_nan: bool = false) {
    core.check_array_pub("reduce", a);
    let nd = len(a.shape);
    if axis == null {
        let v = block_value(a.data, 0, 1, len(a.data), mode, ddof, skip_nan);
        if keepdims {
            let shape = list();
            let i = 0;
            while i < nd {
                shape.push(1);
                i += 1;
            }
            if len(shape) == 0 {
                shape.push(1);
            }
            return new NDArray(shape, list(v), out_dtype(mode));
        }
        return v;
    }
    let ax = normalize_axis("reduce", nd, axis);
    let split = axis_split(a.shape, ax);
    let outer = split[0];
    let n = split[1];
    let inner = split[2];
    let out_shape = reduced_shape(a.shape, ax, keepdims);
    let out_data = list();
    let o = 0;
    while o < outer {
        let base0 = o * n * inner;
        let i = 0;
        while i < inner {
            out_data.push(block_value(a.data, base0 + i, inner, n, mode, ddof, skip_nan));
            i += 1;
        }
        o += 1;
    }
    if len(out_shape) == 0 {
        // reducing the only axis of a 1-D array yields a scalar, like numpy
        return out_data[0];
    }
    return new NDArray(out_shape, out_data, out_dtype(mode));
}

// Route one block to the plain or the NaN-skipping reducer.
fn block_value(data: list, base: int, step: int, n: int, mode: int, ddof: int, skip_nan: bool) {
    if skip_nan {
        return reduce_block_nan(data, base, step, n, mode, ddof);
    }
    return reduce_block(data, base, step, n, mode, ddof);
}

// ---------------------------------------------------------------------------
// cumulative transforms along an axis
// ---------------------------------------------------------------------------

/// Running total along `axis` (axis null flattens first). Float output.
public fn cumsum_axis(a, axis) {
    core.check_array_pub("cumsum", a);
    if axis == null {
        let flat = a.flatten();
        return cumsum_axis(flat, 0);
    }
    let ax = normalize_axis("cumsum", len(a.shape), axis);
    let split = axis_split(a.shape, ax);
    let outer = split[0];
    let n = split[1];
    let inner = split[2];
    let out = list();
    let i = 0;
    while i < len(a.data) {
        out.push(0.0);
        i += 1;
    }
    let o = 0;
    while o < outer {
        let idx = 0;
        while idx < inner {
            let acc = 0.0;
            let k = 0;
            while k < n {
                acc += core.to_float_safe(a.data[(o * n + k) * inner + idx]);
                out[(o * n + k) * inner + idx] = acc;
                k += 1;
            }
            idx += 1;
        }
        o += 1;
    }
    return new NDArray(core.copy_list(a.shape), out, "float");
}

/// Running product along `axis` (axis null flattens first). Float output.
public fn cumprod_axis(a, axis) {
    core.check_array_pub("cumprod", a);
    if axis == null {
        let flat = a.flatten();
        return cumprod_axis(flat, 0);
    }
    let ax = normalize_axis("cumprod", len(a.shape), axis);
    let split = axis_split(a.shape, ax);
    let outer = split[0];
    let n = split[1];
    let inner = split[2];
    let out = list();
    let i = 0;
    while i < len(a.data) {
        out.push(1.0);
        i += 1;
    }
    let o = 0;
    while o < outer {
        let idx = 0;
        while idx < inner {
            let acc = 1.0;
            let k = 0;
            while k < n {
                acc *= core.to_float_safe(a.data[(o * n + k) * inner + idx]);
                out[(o * n + k) * inner + idx] = acc;
                k += 1;
            }
            idx += 1;
        }
        o += 1;
    }
    return new NDArray(core.copy_list(a.shape), out, "float");
}

// ---------------------------------------------------------------------------
// named entry points
// ---------------------------------------------------------------------------

/// Sum over `axis` (null = all elements). keepdims keeps a length-1 axis.
public fn sum_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_SUM, keepdims, 0);
}

/// Product over `axis` (null = all elements).
public fn prod_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_PROD, keepdims, 0);
}

/// Arithmetic mean over `axis` (null = all elements).
public fn mean_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_MEAN, keepdims, 0);
}

/// Minimum over `axis` (null = all elements).
public fn min_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_MIN, keepdims, 0);
}

/// Maximum over `axis` (null = all elements).
public fn max_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_MAX, keepdims, 0);
}

/// Variance over `axis` with `ddof` (0 = population, 1 = sample).
public fn var_axis(a, axis, ddof: int = 0, keepdims: bool = false) {
    return reduce_axis(a, axis, M_VAR, keepdims, ddof);
}

/// Standard deviation over `axis`.
public fn std_axis(a, axis, ddof: int = 0, keepdims: bool = false) {
    return reduce_axis(a, axis, M_STD, keepdims, ddof);
}

/// Median over `axis` (linear interpolation, like percentile 50).
public fn median_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_MEDIAN, keepdims, 0);
}

/// Peak-to-peak (max - min) over `axis`.
public fn ptp_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_PTP, keepdims, 0);
}

/// Index of the minimum along `axis` (flat index when axis is null).
public fn argmin_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_ARGMIN, keepdims, 0);
}

/// Index of the maximum along `axis` (flat index when axis is null).
public fn argmax_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_ARGMAX, keepdims, 0);
}

/// True when any element along `axis` is truthy.
public fn any_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_ANY, keepdims, 0);
}

/// True when every element along `axis` is truthy.
public fn all_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_ALL, keepdims, 0);
}

// ---------------------------------------------------------------------------
// NaN-skipping entry points (missing data)
// ---------------------------------------------------------------------------

/// Sum ignoring NaN entries (all-NaN -> 0.0).
public fn nansum_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_SUM, keepdims, 0, true);
}

/// Product ignoring NaN entries (all-NaN -> 1.0).
public fn nanprod_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_PROD, keepdims, 0, true);
}

/// Mean ignoring NaN entries (all-NaN -> nan).
public fn nanmean_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_MEAN, keepdims, 0, true);
}

/// Minimum ignoring NaN entries.
public fn nanmin_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_MIN, keepdims, 0, true);
}

/// Maximum ignoring NaN entries.
public fn nanmax_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_MAX, keepdims, 0, true);
}

/// Variance ignoring NaN entries.
public fn nanvar_axis(a, axis, ddof: int = 0, keepdims: bool = false) {
    return reduce_axis(a, axis, M_VAR, keepdims, ddof, true);
}

/// Standard deviation ignoring NaN entries.
public fn nanstd_axis(a, axis, ddof: int = 0, keepdims: bool = false) {
    return reduce_axis(a, axis, M_STD, keepdims, ddof, true);
}

/// Median ignoring NaN entries.
public fn nanmedian_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_MEDIAN, keepdims, 0, true);
}

/// Index of the minimum ignoring NaN entries (-1 when nothing is valid).
public fn nanargmin_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_ARGMIN, keepdims, 0, true);
}

/// Index of the maximum ignoring NaN entries (-1 when nothing is valid).
public fn nanargmax_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_ARGMAX, keepdims, 0, true);
}

/// Number of non-NaN entries along `axis`.
public fn count_valid_axis(a, axis, keepdims: bool = false) {
    return reduce_axis(a, axis, M_COUNT, keepdims, 0, true);
}
