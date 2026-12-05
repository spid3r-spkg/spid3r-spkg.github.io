// advanced.mt — NumPy advanced indexing, mask writing and array assembly.
//
// The basics live in indexing.mt (slice, take_axis, boolean_index, put_mask)
// and manip.mt (concatenate, stack, split). This module adds the pieces numpy
// users reach for when they index *with* an array of indices:
//
//   take_along_axis / put_along_axis   per-position gather/scatter along an axis
//   ix_                                open mesh for cross-product indexing
//   choose_index                       pick from a stack of arrays by index
//   extract / place / putmask          mask-driven read and in-place writes
//   broadcast_arrays                   expand several arrays to one shape
//   block / column_stack               assemble blocks into one array
//   hsplit / vsplit / dsplit           convenience splits by axis
//
// Every function validates shapes and throws with a numpy-style message
// instead of silently truncating.

import "core" as core;
import "ops" as ops;
import "indexing" as ix;
import "manip" as manip;
import { NDArray } from "core";

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// (outer, n, inner) decomposition of `shape` around `ax`.
fn axis_info(shape: list, ax: int) -> list {
    let outer = 1;
    let i = 0;
    while i < ax {
        outer *= shape[i];
        i += 1;
    }
    let n = shape[ax];
    let inner = 1;
    i = ax + 1;
    while i < len(shape) {
        inner *= shape[i];
        i += 1;
    }
    return list(outer, n, inner);
}

fn norm_axis_of(who: string, nd: int, axis) -> int {
    if axis == null {
        throw who + ": axis is required";
    }
    let ax = axis;
    if ax < 0 {
        ax += nd;
    }
    if ax < 0 or ax >= nd {
        throw who + ": axis " + string(axis) + " is out of range for a " + string(nd) + "-D array";
    }
    return ax;
}

/// Multi-index of flat position `flat` for `shape`.
fn coords_of(flat: int, shape: list) -> list {
    let nd = len(shape);
    let out = list();
    let i = 0;
    while i < nd {
        out.push(0);
        i += 1;
    }
    let rem = flat;
    let k = nd - 1;
    while k >= 0 {
        out[k] = rem % shape[k];
        rem = rem / shape[k];
        k -= 1;
    }
    return out;
}

fn as_int_array(who: string, v) {
    if core.is_array(v) {
        if v.dtype == "float" {
            throw who + ": indices must be integers, got a float array";
        }
        return v;
    }
    return core.array(v, "int");
}

/// Flat boolean list of `mask` (array or nested list) checked against `a`.
fn mask_flat(who: string, a, mask) -> list {
    let m = mask;
    if not core.is_array(m) {
        m = core.array(m, "bool");
    }
    if m.size() != a.size() {
        throw who + ": mask has " + string(m.size()) + " entries, array has " + string(a.size());
    }
    let out = list();
    let i = 0;
    while i < len(m.data) {
        out.push(core.truthy(m.data[i]));
        i += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// along-axis gather / scatter
// ---------------------------------------------------------------------------

/// Gather values by an index array shaped like the output (numpy take_along_axis).
///
/// `indices` must have as many dimensions as `a`; every dimension except
/// `axis` may be 1 (broadcast) or match `a`.
public fn take_along_axis(a, indices, axis) {
    core.check_array_pub("take_along_axis", a);
    let idx = as_int_array("take_along_axis", indices);
    let nd = len(a.shape);
    if len(idx.shape) != nd {
        throw "take_along_axis: indices have " + string(len(idx.shape)) + " dimensions, array has " + string(nd);
    }
    let ax = norm_axis_of("take_along_axis", nd, axis);
    let k = 0;
    while k < nd {
        if k != ax {
            if idx.shape[k] != 1 and idx.shape[k] != a.shape[k] {
                throw "take_along_axis: dimension " + string(k) + " of indices is " + string(idx.shape[k]) + ", expected 1 or " + string(a.shape[k]);
            }
        }
        k += 1;
    }
    let out_shape = core.copy_list(idx.shape);
    let total = 1;
    k = 0;
    while k < nd {
        total *= out_shape[k];
        k += 1;
    }
    let a_strides = core.compute_strides(a.shape);
    let i_strides = core.compute_strides(idx.shape);
    let data = list();
    let flat = 0;
    while flat < total {
        let co = coords_of(flat, out_shape);
        let i_off = 0;
        let a_off = 0;
        k = 0;
        while k < nd {
            let ci = co[k];
            if ci >= idx.shape[k] {
                ci = idx.shape[k] - 1;
            }
            i_off += ci * i_strides[k];
            if k == ax {
                let pick = int(idx.data[i_off]);
                if pick < 0 {
                    pick += a.shape[ax];
                }
                if pick < 0 or pick >= a.shape[ax] {
                    throw "take_along_axis: index " + string(idx.data[i_off]) + " is out of bounds for axis " + string(ax) + " of size " + string(a.shape[ax]);
                }
                a_off += pick * a_strides[k];
            } else {
                let ca = co[k];
                if ca >= a.shape[k] {
                    ca = a.shape[k] - 1;
                }
                a_off += ca * a_strides[k];
            }
            k += 1;
        }
        data.push(a.data[a_off]);
        flat += 1;
    }
    return new NDArray(out_shape, data, a.dtype, core.dtype_of(a));
}

/// Scatter `values` into `a` at positions given by `indices` (in place).
public fn put_along_axis(a, indices, values, axis) {
    core.check_array_pub("put_along_axis", a);
    let idx = as_int_array("put_along_axis", indices);
    let nd = len(a.shape);
    if len(idx.shape) != nd {
        throw "put_along_axis: indices have " + string(len(idx.shape)) + " dimensions, array has " + string(nd);
    }
    let ax = norm_axis_of("put_along_axis", nd, axis);
    let vals = values;
    if not core.is_array(vals) {
        vals = core.array(list(list(vals)), null);
    }
    let a_strides = core.compute_strides(a.shape);
    let i_strides = core.compute_strides(idx.shape);
    let total = 1;
    let k = 0;
    while k < nd {
        total *= idx.shape[k];
        k += 1;
    }
    let flat = 0;
    while flat < total {
        let co = coords_of(flat, idx.shape);
        let i_off = 0;
        let a_off = 0;
        k = 0;
        while k < nd {
            let ci = co[k];
            i_off += ci * i_strides[k];
            if k == ax {
                let pick = int(idx.data[i_off]);
                if pick < 0 {
                    pick += a.shape[ax];
                }
                if pick < 0 or pick >= a.shape[ax] {
                    throw "put_along_axis: index out of bounds for axis " + string(ax);
                }
                a_off += pick * a_strides[k];
            } else {
                a_off += ci * a_strides[k];
            }
            k += 1;
        }
        let v = 0.0;
        if core.is_array(vals) {
            v = vals.data[flat % vals.size()];
        } else {
            v = vals;
        }
        a.data[a_off] = core.coerce_one(v, a.dtype);
        flat += 1;
    }
    return a;
}

// ---------------------------------------------------------------------------
// index helpers
// ---------------------------------------------------------------------------

/// Open mesh of index arrays for cross-product indexing (numpy ix_).
///
/// Entry k is reshaped so that it varies along axis k and is length 1
/// everywhere else, which is exactly what makes `a[ix_[i, j]]` address the
/// outer product of the two index sets.
public fn ix_(arrays: list) -> list {
    let out = list();
    let k = 0;
    while k < len(arrays) {
        let a = as_int_array("ix_", arrays[k]);
        if len(a.shape) != 1 {
            throw "ix_: every argument must be 1-D";
        }
        let shape = list();
        let i = 0;
        while i < len(arrays) {
            if i == k {
                shape.push(a.shape[0]);
            } else {
                shape.push(1);
            }
            i += 1;
        }
        out.push(a.reshape(shape));
        k += 1;
    }
    return out;
}

/// Pick values from `choices` using an integer index array (numpy choose).
///
/// Named `choose_index` because landlord already exports `choose` as the
/// binomial coefficient (n C k) from distributions.mt.
public fn choose_index(index, choices: list) {
    let idx = as_int_array("choose_index", index);
    if len(choices) == 0 {
        throw "choose_index: choices must not be empty";
    }
    let n = idx.size();
    let k = 0;
    while k < len(choices) {
        let c = choices[k];
        if core.is_array(c) {
            ix.broadcast_to(c, idx.shape);
        }
        k += 1;
    }
    let out = list();
    let flat = 0;
    while flat < n {
        let pick = int(idx.data[flat]);
        if pick < 0 {
            pick += len(choices);
        }
        if pick < 0 or pick >= len(choices) {
            throw "choose_index: index " + string(idx.data[flat]) + " is out of bounds for " + string(len(choices)) + " choices";
        }
        let c = choices[pick];
        if core.is_array(c) {
            let b = ix.broadcast_to(c, idx.shape);
            out.push(core.to_float_safe(b.data[flat]));
        } else {
            out.push(core.to_float_safe(c));
        }
        flat += 1;
    }
    return core.astype(new NDArray(core.copy_list(idx.shape), out, "float"), "float64");
}

/// 1-D array of the entries of `a` where `condition` is true (numpy extract).
public fn extract(condition, a) {
    core.check_array_pub("extract", a);
    let mask = mask_flat("extract", a, condition);
    let data = list();
    let i = 0;
    while i < len(a.data) {
        if mask[i] {
            data.push(a.data[i]);
        }
        i += 1;
    }
    return new NDArray(list(len(data)), data, a.dtype, core.dtype_of(a));
}

/// Write `vals` into the positions of `a` where `mask` is true (in place).
///
/// `vals` is cycled when it is shorter than the selection, matching numpy's
/// `place` and `putmask`.
public fn place(a, mask, vals) {
    return write_where("place", a, mask, vals);
}

/// Alias of `place` with numpy's alternative name (in place).
public fn putmask(a, mask, vals) {
    return write_where("putmask", a, mask, vals);
}

fn write_where(who: string, a, mask, vals) {
    core.check_array_pub(who, a);
    let m = mask_flat(who, a, mask);
    let src = vals;
    if core.is_array(src) {
        src = src.data;
    }
    if type_of(src) != "list" {
        src = list(src);
    }
    if len(src) == 0 {
        throw who + ": values must not be empty";
    }
    let picked = list();
    let i = 0;
    while i < len(m) {
        if m[i] {
            picked.push(i);
        }
        i += 1;
    }
    let j = 0;
    while j < len(picked) {
        a.data[picked[j]] = core.coerce_one(src[j % len(src)], a.dtype);
        j += 1;
    }
    return a;
}

// ---------------------------------------------------------------------------
// broadcasting
// ---------------------------------------------------------------------------

/// Broadcast every input to one common shape (numpy broadcast_arrays).
public fn broadcast_arrays(arrays: list) -> list {
    if len(arrays) == 0 {
        throw "broadcast_arrays: empty input list";
    }
    let common = core.copy_list(arrays[0].shape);
    let i = 1;
    while i < len(arrays) {
        common = ops.broadcast_shapes(common, arrays[i].shape);
        i += 1;
    }
    let out = list();
    i = 0;
    while i < len(arrays) {
        out.push(ix.broadcast_to(arrays[i], common));
        i += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// assembly
// ---------------------------------------------------------------------------

/// Assemble nested blocks of arrays into one array (numpy block).
///
/// Depth 0 (a flat list of arrays) concatenates along the last axis; depth 1
/// (a list of rows) stacks the rows vertically, each row itself assembled by
/// the same rule.
public fn block(nested) {
    let parts = list();
    let has_list = false;
    let i = 0;
    while i < len(nested) {
        let item = nested[i];
        if type_of(item) == "list" {
            has_list = true;
        }
        parts.push(item);
        i += 1;
    }
    if has_list {
        let rows = list();
        i = 0;
        while i < len(parts) {
            let row = parts[i];
            if type_of(row) != "list" {
                throw "block: mixing arrays and lists at the same depth is not supported";
            }
            rows.push(block(row));
            i += 1;
        }
        return manip.vstack(rows);
    }
    let arrays = list();
    i = 0;
    while i < len(parts) {
        let item = parts[i];
        if core.is_array(item) {
            arrays.push(item);
        } else {
            arrays.push(core.array(item, null));
        }
        i += 1;
    }
    if len(arrays) == 0 {
        throw "block: empty block list";
    }
    let nd = len(arrays[0].shape);
    if nd == 1 {
        return manip.concatenate(arrays, 0);
    }
    return manip.concatenate(arrays, nd - 1);
}

/// Stack 1-D arrays as columns of a 2-D array (numpy column_stack).
public fn column_stack(arrays: list) {
    if len(arrays) == 0 {
        throw "column_stack: empty array list";
    }
    let all_1d = true;
    let i = 0;
    while i < len(arrays) {
        if len(arrays[i].shape) != 1 {
            all_1d = false;
        }
        i += 1;
    }
    if not all_1d {
        return manip.hstack(arrays);
    }
    let cols = list();
    i = 0;
    while i < len(arrays) {
        let a = arrays[i];
        cols.push(a.reshape(list(a.shape[0], 1)));
        i += 1;
    }
    return manip.concatenate(cols, 1);
}

/// Split along axis 1 into `n` equal parts.
public fn hsplit(a, n: int) {
    return manip.split(a, n, 1);
}

/// Split along axis 0 into `n` equal parts.
public fn vsplit(a, n: int) {
    return manip.split(a, n, 0);
}

/// Split along axis 2 into `n` equal parts.
public fn dsplit(a, n: int) {
    return manip.split(a, n, 2);
}
