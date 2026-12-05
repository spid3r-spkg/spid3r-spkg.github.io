// indexing.mt — advanced indexing, slicing and masking for NDArray.
//
// numpy-style indexing without the bracket sugar: a *spec* is one entry per
// axis, each entry being
//
//   null                    -> every index on that axis
//   list(start, stop, step) -> a slice (any of the three may be null)
//   int                     -> a single index; the axis is dropped
//
//   let a = ll.arange(0.0, 12.0, 1.0).reshape(list(3, 4));
//   ll.slice(a, list(list(0, 2), null)).str();     // rows 0..1
//   ll.slice(a, list(1, list(null, null, -1)));    // row 1, reversed
//
// Slices follow Python semantics exactly: negative indices wrap, bounds are
// clamped, negative steps walk backwards, and out-of-range never throws.
// Single-index and mask forms throw when shapes disagree — silent truncation
// is the one behaviour we refuse to copy.

import "core" as core;
import { NDArray } from "core";

// ---------------------------------------------------------------------------
// slice normalization
// ---------------------------------------------------------------------------

/// Normalize one Python slice against a dimension length.
fn slice_indices(who: string, dim: int, spec) -> list {
    if spec == null {
        let full = list();
        let f = 0;
        while f < dim {
            full.push(f);
            f += 1;
        }
        return full;
    }
    if type_of(spec) != "list" {
        throw who + ": axis spec must be null, an int or a list(start, stop, step)";
    }
    if len(spec) > 3 {
        throw who + ": axis spec takes at most 3 values (start, stop, step)";
    }
    let start = null;
    let stop = null;
    let step = 1;
    if len(spec) >= 1 {
        start = spec[0];
    }
    if len(spec) >= 2 {
        stop = spec[1];
    }
    if len(spec) >= 3 {
        step = spec[2];
    }
    if step == null {
        step = 1;
    }
    if type_of(step) != "int" {
        throw who + ": slice step must be an integer";
    }
    if step == 0 {
        throw who + ": slice step must not be zero";
    }
    if start != null {
        if type_of(start) != "int" {
            throw who + ": slice start must be an integer or null";
        }
    }
    if stop != null {
        if type_of(stop) != "int" {
            throw who + ": slice stop must be an integer or null";
        }
    }
    let out = list();
    if step > 0 {
        let s = 0;
        if start != null {
            s = start;
            if s < 0 {
                s += dim;
            }
            if s < 0 {
                s = 0;
            }
            if s > dim {
                s = dim;
            }
        }
        let e = dim;
        if stop != null {
            e = stop;
            if e < 0 {
                e += dim;
            }
            if e < 0 {
                e = 0;
            }
            if e > dim {
                e = dim;
            }
        }
        let i = s;
        while i < e {
            out.push(i);
            i += step;
        }
        return out;
    }
    // negative step: default start is the last index, default stop is "before 0"
    let s2 = dim - 1;
    if start != null {
        s2 = start;
        if s2 < 0 {
            s2 += dim;
        }
        if s2 < 0 {
            s2 = -1;
        }
        if s2 >= dim {
            s2 = dim - 1;
        }
    }
    let e2 = -1;
    if stop != null {
        e2 = stop;
        if e2 < 0 {
            e2 += dim;
        }
        if e2 < 0 {
            e2 = -1;
        }
        if e2 >= dim {
            e2 = dim - 1;
        }
    }
    let i2 = s2;
    while i2 > e2 {
        out.push(i2);
        i2 += step;
    }
    return out;
}

/// Normalize a single (possibly negative) index against a dimension.
fn one_index(who: string, dim: int, ix) -> int {
    if type_of(ix) != "int" {
        throw who + ": single-axis index must be an integer";
    }
    let v = ix;
    if v < 0 {
        v += dim;
    }
    if v < 0 {
        throw who + ": index " + string(ix) + " is out of bounds for axis of size " + string(dim);
    }
    if v >= dim {
        throw who + ": index " + string(ix) + " is out of bounds for axis of size " + string(dim);
    }
    return v;
}

// ---------------------------------------------------------------------------
// slice planning
// ---------------------------------------------------------------------------

// A plan holds, per OUTPUT axis, the source axis and its chosen indices.
// Axes selected with an int are folded into `fixed_off` (a flat offset).
fn plan_slice(who: string, a, spec) {
    core.check_array_pub(who, a);
    let nd = len(a.shape);
    if type_of(spec) != "list" {
        throw who + ": spec must be a list with one entry per axis";
    }
    if len(spec) != nd {
        throw who + ": spec has " + string(len(spec)) + " entries for a " + string(nd) + "-D array";
    }
    let strides = core.compute_strides(a.shape);
    let src_axes = list();
    let per = list();
    let fixed_off = 0;
    let k = 0;
    while k < nd {
        let entry = spec[k];
        if type_of(entry) == "int" {
            fixed_off += one_index(who, a.shape[k], entry) * strides[k];
        } else {
            let idxs = slice_indices(who, a.shape[k], entry);
            src_axes.push(k);
            per.push(idxs);
        }
        k += 1;
    }
    let out_shape = list();
    let i = 0;
    while i < len(per) {
        out_shape.push(len(per[i]));
        i += 1;
    }
    return map(
        "src_axes", src_axes,
        "per", per,
        "out_shape", out_shape,
        "fixed_off", fixed_off,
        "strides", strides
    );
}

// Walk the output shape and emit source offsets in C order.
fn plan_offsets(plan: map) -> list {
    let out_shape = plan["out_shape"];
    let per = plan["per"];
    let src_axes = plan["src_axes"];
    let strides = plan["strides"];
    let fixed = plan["fixed_off"];
    let nd = len(out_shape);
    let total = 1;
    let i = 0;
    while i < nd {
        total *= out_shape[i];
        i += 1;
    }
    let offsets = list();
    if nd == 0 {
        offsets.push(fixed);
        return offsets;
    }
    let idx = list();
    i = 0;
    while i < nd {
        idx.push(0);
        i += 1;
    }
    let flat = 0;
    while flat < total {
        let off = fixed;
        let k = 0;
        while k < nd {
            off += per[k][idx[k]] * strides[src_axes[k]];
            k += 1;
        }
        offsets.push(off);
        let d = nd - 1;
        while d >= 0 {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
            d -= 1;
        }
        flat += 1;
    }
    return offsets;
}

// ---------------------------------------------------------------------------
// slicing
// ---------------------------------------------------------------------------

/// Select a sub-array with a per-axis spec (null | list(start, stop, step) |
/// int). Returns a fresh array; a spec made only of ints yields a 0-D array.
public fn slice(a, spec) {
    let plan = plan_slice("slice", a, spec);
    let offsets = plan_offsets(plan);
    let data = list();
    let i = 0;
    while i < len(offsets) {
        data.push(a.data[offsets[i]]);
        i += 1;
    }
    return new NDArray(plan["out_shape"], data, a.dtype);
}

/// Write `v` into the region selected by `spec` (in place).
/// `v` may be a scalar (broadcast) or an NDArray matching the region.
public fn set_slice(a, spec, v) {
    let plan = plan_slice("set_slice", a, spec);
    let offsets = plan_offsets(plan);
    if core.is_array(v) {
        if v.size() != len(offsets) {
            throw "set_slice: source has " + string(v.size()) + " elements, region has " + string(len(offsets));
        }
        let i = 0;
        while i < len(offsets) {
            a.data[offsets[i]] = core.coerce_one(v.data[i], a.dtype);
            i += 1;
        }
        return a;
    }
    let coerced = core.coerce_one(v, a.dtype);
    let j = 0;
    while j < len(offsets) {
        a.data[offsets[j]] = coerced;
        j += 1;
    }
    return a;
}

/// Convenience: rows [start, stop) of the first axis.
public fn slice_rows(a, start, stop) {
    let plan = plan_slice("slice_rows", a, first_axis_spec(a, start, stop));
    let offsets = plan_offsets(plan);
    let data = list();
    let i = 0;
    while i < len(offsets) {
        data.push(a.data[offsets[i]]);
        i += 1;
    }
    return new NDArray(plan["out_shape"], data, a.dtype);
}

fn first_axis_spec(a, start, stop) -> list {
    let spec = list(list(start, stop));
    let k = 1;
    while k < len(a.shape) {
        spec.push(null);
        k += 1;
    }
    return spec;
}

// ---------------------------------------------------------------------------
// gathering along an axis
// ---------------------------------------------------------------------------

/// Pick entries along `axis` by index (negative indices wrap, repeats allowed).
public fn take_axis(a, indices, axis) {
    core.check_array_pub("take_axis", a);
    let ax = norm_axis("take_axis", len(a.shape), axis);
    let idx = index_list("take_axis", indices);
    let out_shape = core.copy_list(a.shape);
    out_shape[ax] = len(idx);
    let split = axis_split_of(a.shape, ax);
    let outer = split[0];
    let inner = split[2];
    let n_src = a.shape[ax];
    let norm = list();
    let i = 0;
    while i < len(idx) {
        let v = idx[i];
        if v < 0 {
            v += n_src;
        }
        if v < 0 {
            throw "take_axis: index " + string(idx[i]) + " is out of bounds for axis of size " + string(n_src);
        }
        if v >= n_src {
            throw "take_axis: index " + string(idx[i]) + " is out of bounds for axis of size " + string(n_src);
        }
        norm.push(v);
        i += 1;
    }
    let data = list();
    let o = 0;
    while o < outer {
        let j = 0;
        while j < len(norm) {
            let k = 0;
            while k < inner {
                data.push(a.data[(o * n_src + norm[j]) * inner + k]);
                k += 1;
            }
            j += 1;
        }
        o += 1;
    }
    return new NDArray(out_shape, data, a.dtype);
}

/// Rows by index (axis 0).
public fn select_rows(a, indices) {
    return take_axis(a, indices, 0);
}

/// Columns by index (axis 1).
public fn select_cols(a, indices) {
    core.check_array_pub("select_cols", a);
    if len(a.shape) != 2 {
        throw "select_cols: requires a 2-D array";
    }
    return take_axis(a, indices, 1);
}

/// Keep the entries along `axis` where `mask` is truthy.
public fn compress_axis(a, mask, axis) {
    core.check_array_pub("compress_axis", a);
    let ax = norm_axis("compress_axis", len(a.shape), axis);
    let m = as_mask_list("compress_axis", mask);
    if len(m) != a.shape[ax] {
        throw "compress_axis: mask has " + string(len(m)) + " entries for an axis of size " + string(a.shape[ax]);
    }
    let keep = list();
    let i = 0;
    while i < len(m) {
        if core.truthy(m[i]) {
            keep.push(i);
        }
        i += 1;
    }
    return take_axis(a, keep, ax);
}

/// Flat gather with wrap-around indices (1-D output).
public fn gather(a, indices) {
    core.check_array_pub("gather", a);
    let idx = index_list("gather", indices);
    let n = len(a.data);
    let data = list();
    let i = 0;
    while i < len(idx) {
        let v = idx[i];
        if v < 0 {
            v += n;
        }
        if v < 0 {
            throw "gather: index out of bounds";
        }
        if v >= n {
            throw "gather: index out of bounds";
        }
        data.push(a.data[v]);
        i += 1;
    }
    return new NDArray(list(len(data)), data, a.dtype);
}

// ---------------------------------------------------------------------------
// masks
// ---------------------------------------------------------------------------

/// Elements selected by a boolean mask of the same shape (1-D output).
public fn boolean_index(a, mask) {
    core.check_array_pub("boolean_index", a);
    let m = mask_values("boolean_index", a, mask);
    let data = list();
    let i = 0;
    while i < len(m) {
        if m[i] {
            data.push(a.data[i]);
        }
        i += 1;
    }
    return new NDArray(list(len(data)), data, a.dtype);
}

/// Copy of `a` with `v` where the mask is truthy.
public fn masked_fill(a, mask, v) {
    core.check_array_pub("masked_fill", a);
    let m = mask_values("masked_fill", a, mask);
    let out = core.copy_list(a.data);
    let coerced = core.coerce_one(v, a.dtype);
    let i = 0;
    while i < len(m) {
        if m[i] {
            out[i] = coerced;
        }
        i += 1;
    }
    return new NDArray(core.copy_list(a.shape), out, a.dtype);
}

/// Write `v` where the mask is truthy (in place).
public fn put_mask(a, mask, v) {
    core.check_array_pub("put_mask", a);
    let m = mask_values("put_mask", a, mask);
    let coerced = core.coerce_one(v, a.dtype);
    let i = 0;
    while i < len(m) {
        if m[i] {
            a.data[i] = coerced;
        }
        i += 1;
    }
    return a;
}

/// Number of truthy entries in a mask.
public fn mask_count(mask) -> int {
    core.check_array_pub("mask_count", mask);
    let n = 0;
    let i = 0;
    while i < len(mask.data) {
        if core.truthy(mask.data[i]) {
            n += 1;
        }
        i += 1;
    }
    return n;
}

// ---------------------------------------------------------------------------
// diagonals, broadcast, index arithmetic
// ---------------------------------------------------------------------------

/// Main diagonal (k = 0), or the k-th diagonal above (k > 0) / below (k < 0).
public fn diagonal(a, k: int = 0) {
    core.check_array_pub("diagonal", a);
    if len(a.shape) != 2 {
        throw "diagonal: requires a 2-D array";
    }
    let rows = a.shape[0];
    let cols = a.shape[1];
    let r0 = 0;
    let c0 = 0;
    if k > 0 {
        c0 = k;
    } else {
        r0 = -k;
    }
    let n = rows - r0;
    if cols - c0 < n {
        n = cols - c0;
    }
    let data = list();
    let i = 0;
    while i < n {
        data.push(a.data[(r0 + i) * cols + (c0 + i)]);
        i += 1;
    }
    return new NDArray(list(len(data)), data, a.dtype);
}

/// Broadcast an array to `shape` (numpy rules: right-aligned, size-1 stretch).
public fn broadcast_to(a, shape: list) {
    core.check_array_pub("broadcast_to", a);
    let nd_src = len(a.shape);
    let nd_out = len(shape);
    if nd_out < nd_src {
        throw "broadcast_to: cannot broadcast " + core.shape_str(a.shape) + " to " + core.shape_str(shape);
    }
    let src_strides = core.compute_strides(a.shape);
    let strides = list();
    let k = 0;
    while k < nd_out {
        let src_i = nd_src - nd_out + k;
        if src_i < 0 {
            strides.push(0);
        } else {
            if a.shape[src_i] == 1 {
                if shape[k] != 1 {
                    strides.push(0);
                } else {
                    strides.push(src_strides[src_i]);
                }
            } elif a.shape[src_i] == shape[k] {
                strides.push(src_strides[src_i]);
            } else {
                throw "broadcast_to: shapes " + core.shape_str(a.shape) + " and " + core.shape_str(shape) + " are incompatible";
            }
        }
        k += 1;
    }
    let total = 1;
    let i = 0;
    while i < nd_out {
        total *= shape[i];
        i += 1;
    }
    let data = list();
    if nd_out == 0 {
        data.push(a.data[0]);
        return new NDArray(list(), data, a.dtype);
    }
    let idx = list();
    i = 0;
    while i < nd_out {
        idx.push(0);
        i += 1;
    }
    let flat = 0;
    while flat < total {
        let off = 0;
        let j = 0;
        while j < nd_out {
            off += idx[j] * strides[j];
            j += 1;
        }
        data.push(a.data[off]);
        let d = nd_out - 1;
        while d >= 0 {
            idx[d] += 1;
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
            d -= 1;
        }
        flat += 1;
    }
    return new NDArray(core.copy_list(shape), data, a.dtype);
}

/// Flat offset of a multi-index in a row-major array of `shape`.
public fn ravel_multi_index(idx: list, shape: list) -> int {
    if len(idx) != len(shape) {
        throw "ravel_multi_index: index has " + string(len(idx)) + " entries for " + string(len(shape)) + " dims";
    }
    let strides = core.compute_strides(shape);
    let off = 0;
    let i = 0;
    while i < len(idx) {
        let v = idx[i];
        if v < 0 {
            v += shape[i];
        }
        if v < 0 {
            throw "ravel_multi_index: index out of bounds";
        }
        if v >= shape[i] {
            throw "ravel_multi_index: index out of bounds";
        }
        off += v * strides[i];
        i += 1;
    }
    return off;
}

/// Multi-index of a flat offset (inverse of ravel_multi_index).
public fn unravel_index(flat: int, shape: list) -> list {
    let total = 1;
    let i = 0;
    while i < len(shape) {
        total *= shape[i];
        i += 1;
    }
    let v = flat;
    if v < 0 {
        v += total;
    }
    if v < 0 {
        throw "unravel_index: index out of bounds";
    }
    if v >= total {
        throw "unravel_index: index out of bounds";
    }
    let strides = core.compute_strides(shape);
    let out = list();
    let k = 0;
    while k < len(shape) {
        out.push(v / strides[k]);
        v = v % strides[k];
        k += 1;
    }
    return out;
}

/// View as at least 1-D (scalars become length-1 vectors).
public fn at_least_1d(a) {
    core.check_array_pub("at_least_1d", a);
    if len(a.shape) >= 1 {
        return a;
    }
    return a.reshape(list(1));
}

/// View as at least 2-D (vectors become 1 x n rows).
public fn at_least_2d(a) {
    core.check_array_pub("at_least_2d", a);
    if len(a.shape) >= 2 {
        return a;
    }
    if len(a.shape) == 1 {
        return a.reshape(list(1, a.shape[0]));
    }
    return a.reshape(list(1, 1));
}

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------

fn norm_axis(who: string, nd: int, axis) -> int {
    if axis == null {
        throw who + ": axis is required";
    }
    if type_of(axis) != "int" {
        throw who + ": axis must be an integer";
    }
    let ax = axis;
    if ax < 0 {
        ax += nd;
    }
    if ax < 0 {
        throw who + ": axis out of range";
    }
    if ax >= nd {
        throw who + ": axis out of range";
    }
    return ax;
}

fn axis_split_of(shape: list, axis: int) -> list {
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

fn index_list(who: string, indices) -> list {
    if core.is_array(indices) {
        if len(indices.shape) != 1 {
            throw who + ": index array must be 1-D";
        }
        return core.copy_list(indices.data);
    }
    if type_of(indices) != "list" {
        throw who + ": indices must be a list or 1-D NDArray";
    }
    let out = list();
    let i = 0;
    while i < len(indices) {
        let v = indices[i];
        if type_of(v) != "int" {
            throw who + ": indices must be integers";
        }
        out.push(v);
        i += 1;
    }
    return out;
}

fn as_mask_list(who: string, mask) -> list {
    if core.is_array(mask) {
        if len(mask.shape) != 1 {
            throw who + ": mask must be 1-D";
        }
        return core.copy_list(mask.data);
    }
    if type_of(mask) != "list" {
        throw who + ": mask must be a list or 1-D NDArray";
    }
    return core.copy_list(mask);
}

// Boolean view of a mask that must match `a` element for element.
fn mask_values(who: string, a, mask) -> list {
    let vals = list();
    if core.is_array(mask) {
        if mask.size() != a.size() {
            throw who + ": mask has " + string(mask.size()) + " entries, array has " + string(a.size());
        }
        let i = 0;
        while i < len(mask.data) {
            vals.push(core.truthy(mask.data[i]));
            i += 1;
        }
        return vals;
    }
    if type_of(mask) != "list" {
        throw who + ": mask must be an NDArray or a nested list";
    }
    let arr = core.array(mask, "bool");
    if arr.size() != a.size() {
        throw who + ": mask has " + string(arr.size()) + " entries, array has " + string(a.size());
    }
    let j = 0;
    while j < len(arr.data) {
        vals.push(core.truthy(arr.data[j]));
        j += 1;
    }
    return vals;
}
