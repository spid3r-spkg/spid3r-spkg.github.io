// manip.mt — shape manipulation, joining, selection and ordering.
//
// Everything here works on the flat row-major storage of NDArray, so all
// routines are O(n) walks or index shuffles with fresh output storage.

import "core" as core;
import { NDArray } from "core";
import "indexing" as ix;

// ---------------------------------------------------------------------------
// shape transforms
// ---------------------------------------------------------------------------

/// Reshape (total size must match). A single -1 dimension is inferred.
public fn reshape(a, shape: list) {
    core.check_array_pub("reshape", a);
    let dims = core.copy_list(shape);
    let neg_at = -1;
    let known = 1;
    let i = 0;
    while i < len(dims) {
        if dims[i] == -1 {
            if neg_at >= 0 {
                throw "reshape: only one -1 dimension is allowed";
            }
            neg_at = i;
        } else {
            known *= dims[i];
        }
        i += 1;
    }
    if neg_at >= 0 {
        if known == 0 {
            throw "reshape: cannot infer -1 with a zero-sized dimension";
        }
        let rest = a.size() / known;
        dims[neg_at] = rest;
    }
    return a.reshape(dims);
}

/// Flatten to 1-D (fresh copy).
public fn ravel(a) {
    core.check_array_pub("ravel", a);
    return a.flatten();
}

/// Alias of ravel().
public fn flatten(a) {
    return ravel(a);
}

/// Remove all size-1 dimensions.
public fn squeeze(a) {
    core.check_array_pub("squeeze", a);
    let dims = list();
    let i = 0;
    while i < len(a.shape) {
        if a.shape[i] != 1 {
            dims.push(a.shape[i]);
        }
        i += 1;
    }
    if len(dims) == 0 {
        dims.push(1);
    }
    return a.reshape(dims);
}

/// Insert a size-1 axis at position `axis` (0-based, may equal ndim).
public fn expand_dims(a, axis: int) {
    core.check_array_pub("expand_dims", a);
    if axis < 0 {
        axis += len(a.shape) + 1;
    }
    if axis < 0 {
        if axis > len(a.shape) {
            throw "expand_dims: axis out of range";
        }
    }
    if axis > len(a.shape) {
        throw "expand_dims: axis out of range";
    }
    let dims = list();
    let i = 0;
    while i <= len(a.shape) {
        if i == axis {
            dims.push(1);
        }
        if i < len(a.shape) {
            dims.push(a.shape[i]);
        }
        i += 1;
    }
    return a.reshape(dims);
}

/// General axis permutation: axes[k] gives the source axis for output axis k.
public fn transpose_axes(a, axes: list) {
    core.check_array_pub("transpose", a);
    let nd = len(a.shape);
    if len(axes) != nd {
        throw "transpose: axes must list all " + string(nd) + " dimensions";
    }
    let seen = list();
    let i = 0;
    while i < nd {
        let ax = axes[i];
        if ax < 0 {
            ax += nd;
        }
        if ax < 0 {
            if ax >= nd {
                throw "transpose: axis out of range";
            }
        }
        if ax >= nd {
            throw "transpose: axis out of range";
        }
        let j = 0;
        while j < len(seen) {
            if seen[j] == ax {
                throw "transpose: repeated axis " + string(axes[i]);
            }
            j += 1;
        }
        seen.push(ax);
        i += 1;
    }
    let out_shape = list();
    i = 0;
    while i < nd {
        out_shape.push(a.shape[axes[i]]);
        i += 1;
    }
    let src_strides = core.compute_strides(a.shape);
    let total = a.size();
    let data = list();
    let idx = list();
    i = 0;
    while i < nd {
        idx.push(0);
        i += 1;
    }
    let flat = 0;
    while flat < total {
        let src_off = 0;
        let k = 0;
        while k < nd {
            src_off += idx[k] * src_strides[axes[k]];
            k += 1;
        }
        data.push(a.data[src_off]);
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
    return new NDArray(out_shape, data, a.dtype);
}

/// Swap two axes.
public fn swapaxes(a, axis1: int, axis2: int) {
    core.check_array_pub("swapaxes", a);
    let nd = len(a.shape);
    let a1 = axis1;
    let a2 = axis2;
    if a1 < 0 {
        a1 += nd;
    }
    if a2 < 0 {
        a2 += nd;
    }
    if a1 < 0 {
        if a1 >= nd {
            throw "swapaxes: axis out of range";
        }
    }
    if a1 >= nd {
        throw "swapaxes: axis out of range";
    }
    if a2 < 0 {
        if a2 >= nd {
            throw "swapaxes: axis out of range";
        }
    }
    if a2 >= nd {
        throw "swapaxes: axis out of range";
    }
    let axes = list();
    let i = 0;
    while i < nd {
        if i == a1 {
            axes.push(a2);
        } elif i == a2 {
            axes.push(a1);
        } else {
            axes.push(i);
        }
        i += 1;
    }
    return transpose_axes(a, axes);
}

// ---------------------------------------------------------------------------
// joining & splitting
// ---------------------------------------------------------------------------

/// Concatenate arrays along axis 0 (vstack semantics). All arrays must share
/// every dimension except axis 0.
public fn concatenate(arrays: list, axis: int = 0) {
    if len(arrays) == 0 {
        throw "concatenate: empty array list";
    }
    if axis != 0 {
        // general axis: move axis to 0, concat, move back
        let parts = list();
        let i = 0;
        while i < len(arrays) {
            parts.push(moveaxis(arrays[i], axis, 0));
            i += 1;
        }
        let joined = concatenate(parts, 0);
        return moveaxis(joined, 0, axis);
    }
    let dtype = arrays[0].dtype;
    let lead = 0;
    let tail_shape = list();
    let first_shape = arrays[0].shape;
    let nd = len(first_shape);
    let k = 1;
    while k < nd {
        tail_shape.push(first_shape[k]);
        k += 1;
    }
    let i = 0;
    while i < len(arrays) {
        let a = arrays[i];
        if len(a.shape) != nd {
            throw "concatenate: all arrays must have the same rank";
        }
        if a.dtype != dtype {
            dtype = core.promote_dt(dtype, a.dtype);
        }
        lead += a.shape[0];
        let k = 1;
        while k < nd {
            if a.shape[k] != tail_shape[k - 1] {
                throw "concatenate: dimension mismatch on axis " + string(k);
            }
            k += 1;
        }
        i += 1;
    }
    let out_shape = list();
    out_shape.push(lead);
    k = 0;
    while k < len(tail_shape) {
        out_shape.push(tail_shape[k]);
        k += 1;
    }
    let data = list();
    i = 0;
    while i < len(arrays) {
        let a = arrays[i];
        let j = 0;
        while j < len(a.data) {
            data.push(a.data[j]);
            j += 1;
        }
        i += 1;
    }
    return new NDArray(out_shape, data, dtype);
}

/// Stack 1-D arrays as rows of a matrix (or 2-D+ arrays along a new axis 0).
public fn vstack(arrays: list) {
    if len(arrays) == 0 {
        throw "vstack: empty array list";
    }
    let lifted = list();
    let i = 0;
    while i < len(arrays) {
        let a = arrays[i];
        if len(a.shape) == 1 {
            lifted.push(a.reshape(list(1, a.shape[0])));
        } else {
            lifted.push(a);
        }
        i += 1;
    }
    return concatenate(lifted, 0);
}

/// Stack 1-D arrays as columns of a matrix (or 2-D+ along axis 1).
public fn hstack(arrays: list) {
    if len(arrays) == 0 {
        throw "hstack: empty array list";
    }
    if len(arrays[0].shape) == 1 {
        // numpy hstack of 1-D arrays concatenates into one 1-D array
        let flat = list();
        let i2 = 0;
        while i2 < len(arrays) {
            let a = arrays[i2];
            if len(a.shape) != 1 {
                throw "hstack: mixing 1-D and N-D arrays is not supported";
            }
            let j = 0;
            while j < len(a.data) {
                flat.push(a.data[j]);
                j += 1;
            }
            i2 += 1;
        }
        return new NDArray(list(len(flat)), flat, arrays[0].dtype);
    }
    return concatenate(arrays, 1);
}

/// Stack arrays along a new axis (0 = rows, 1 = columns for 1-D inputs).
public fn stack(arrays: list, axis: int = 0) {
    if len(arrays) == 0 {
        throw "stack: empty array list";
    }
    // promote every array to a common shape and add a leading axis
    let lifted = list();
    let i = 0;
    while i < len(arrays) {
        let a = arrays[i];
        if len(a.shape) == 1 {
            if axis == 0 {
                lifted.push(a.reshape(list(1, a.shape[0])));
            } else {
                lifted.push(a.reshape(list(a.shape[0], 1)));
            }
        } else {
            lifted.push(expand_dims(a, axis));
        }
        i += 1;
    }
    return concatenate(lifted, 0);
}

/// Split into `n` equal parts along `axis` (default 0; throws when the axis
/// length does not divide evenly).
public fn split(a, n: int, axis: int = 0) {
    core.check_array_pub("split", a);
    if n <= 0 {
        throw "split: n must be positive";
    }
    let info = axis_dims("split", a.shape, axis);
    let ax = info[0];
    let len = info[2];
    if len % n != 0 {
        throw "split: " + string(len) + " entries do not divide into " + string(n) + " equal parts";
    }
    let chunk = len / n;
    let parts = list();
    let p = 0;
    while p < n {
        let idxs = list();
        let k = 0;
        while k < chunk {
            idxs.push(p * chunk + k);
            k += 1;
        }
        parts.push(ix.take_axis(a, idxs, ax));
        p += 1;
    }
    return parts;
}

// ---------------------------------------------------------------------------
// tiling & repetition
// ---------------------------------------------------------------------------

/// Tile the whole array `reps` times along each dimension.
public fn tile(a, reps: list) {
    core.check_array_pub("tile", a);
    let nd_a = len(a.shape);
    let nd_r = len(reps);
    let nd = nd_a;
    if nd_r > nd {
        nd = nd_r;
    }
    // pad shapes to common rank
    let src_shape = list();
    let rep_shape = list();
    let k = 0;
    while k < nd {
        let ia = nd_a - nd + k;
        let ir = nd_r - nd + k;
        if ia >= 0 {
            src_shape.push(a.shape[ia]);
        } else {
            src_shape.push(1);
        }
        if ir >= 0 {
            rep_shape.push(reps[ir]);
        } else {
            rep_shape.push(1);
        }
        k += 1;
    }
    let base = a.reshape(src_shape);
    let out_shape = list();
    k = 0;
    while k < nd {
        out_shape.push(src_shape[k] * rep_shape[k]);
        k += 1;
    }
    let total = 1;
    k = 0;
    while k < nd {
        total *= out_shape[k];
        k += 1;
    }
    // walk the output odometer and index into the tiled source
    let src_strides = core.compute_strides(src_shape);
    let idx = list();
    k = 0;
    while k < nd {
        idx.push(0);
        k += 1;
    }
    let data = list();
    let flat = 0;
    while flat < total {
        let off = 0;
        k = 0;
        while k < nd {
            off += (idx[k] % src_shape[k]) * src_strides[k];
            k += 1;
        }
        data.push(base.data[off]);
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
    return new NDArray(out_shape, data, a.dtype);
}

/// Repeat each element `n` times. With `axis`, repeats each slice along that
/// axis (null = flatten, the 1-D behaviour).
public fn repeat(a, n: int, axis = null) {
    core.check_array_pub("repeat", a);
    if n < 0 {
        throw "repeat: n must be >= 0";
    }
    if axis != null {
        let info = axis_dims("repeat", a.shape, axis);
        let ax = info[0];
        let outer = info[1];
        let len = info[2];
        let inner = info[3];
        let out_shape = core.copy_list(a.shape);
        out_shape[ax] = len * n;
        let data = list();
        let z = 0;
        while z < outer * len * n * inner {
            data.push(0.0);
            z += 1;
        }
        let o = 0;
        while o < outer {
            let i = 0;
            while i < inner {
                let k = 0;
                while k < len {
                    let r = 0;
                    while r < n {
                        data[(o * (len * n) + k * n + r) * inner + i] = a.data[(o * len + k) * inner + i];
                        r += 1;
                    }
                    k += 1;
                }
                i += 1;
            }
            o += 1;
        }
        return new NDArray(out_shape, data, a.dtype);
    }
    let data = list();
    let i = 0;
    while i < len(a.data) {
        let k = 0;
        while k < n {
            data.push(a.data[i]);
            k += 1;
        }
        i += 1;
    }
    return new NDArray(list(len(data)), data, a.dtype);
}

// ---------------------------------------------------------------------------
// padding / flipping / rolling
// ---------------------------------------------------------------------------

// Map an out-of-range coordinate back into [0, n) for the padding modes.
fn fold_index(i: int, n: int, mode: string) -> int {
    if n <= 1 {
        return 0;
    }
    if mode == "edge" {
        if i < 0 {
            return 0;
        }
        if i >= n {
            return n - 1;
        }
        return i;
    }
    if mode == "wrap" {
        let r = i % n;
        if r < 0 {
            r += n;
        }
        return r;
    }
    let period = 2 * n - 2;
    if mode == "symmetric" {
        period = 2 * n;
    }
    let r = i % period;
    if r < 0 {
        r += period;
    }
    if mode == "reflect" {
        if r >= n {
            r = period - r;
        }
        return r;
    }
    // symmetric
    if r >= n {
        r = period - 1 - r;
    }
    return r;
}

/// Pad on every side. pads[k] = (before, after) for axis k; a single int
/// pads all axes uniformly.
///
/// mode: "constant" (default, uses `value`) | "edge" | "reflect" |
/// "symmetric" | "wrap" — the numpy padding modes.
public fn pad(a, pads, value, mode: string = "constant") {
    core.check_array_pub("pad", a);
    if mode != "constant" {
        if mode != "edge" {
            if mode != "reflect" {
                if mode != "symmetric" {
                    if mode != "wrap" {
                        throw "pad: unknown mode '" + mode + "' (constant/edge/reflect/symmetric/wrap)";
                    }
                }
            }
        }
    }
    let nd = len(a.shape);
    let before = list();
    let after = list();
    if type_of(pads) == "int" {
        let k = 0;
        while k < nd {
            before.push(pads);
            after.push(pads);
            k += 1;
        }
    } else {
        if len(pads) != nd {
            throw "pad: expected " + string(nd) + " (before, after) pairs, got " + string(len(pads));
        }
        let k = 0;
        while k < nd {
            let pair = pads[k];
            before.push(pair[0]);
            after.push(pair[1]);
            k += 1;
        }
    }
    let out_shape = list();
    let k = 0;
    while k < nd {
        out_shape.push(a.shape[k] + before[k] + after[k]);
        k += 1;
    }
    let total = 1;
    k = 0;
    while k < nd {
        total *= out_shape[k];
        k += 1;
    }
    let fill = core.coerce_one(value, a.dtype);
    let data = list();
    let src_strides = core.compute_strides(a.shape);
    let idx = list();
    k = 0;
    while k < nd {
        idx.push(0);
        k += 1;
    }
    let flat = 0;
    while flat < total {
        let inside = true;
        let src_off = 0;
        k = 0;
        while k < nd {
            let src_i = idx[k] - before[k];
            if mode == "constant" {
                if src_i < 0 {
                    inside = false;
                }
                if src_i >= a.shape[k] {
                    inside = false;
                }
                if inside {
                    src_off += src_i * src_strides[k];
                }
            } else {
                src_off += fold_index(src_i, a.shape[k], mode) * src_strides[k];
            }
            k += 1;
        }
        if inside {
            data.push(a.data[src_off]);
        } else {
            data.push(fill);
        }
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
    return new NDArray(out_shape, data, a.dtype);
}

/// Flip along the last axis (1-D reversal, 2-D left/right).
public fn fliplr(a) {
    core.check_array_pub("fliplr", a);
    if len(a.shape) == 1 {
        return flip_axis(a, 0);
    }
    return flip_axis(a, len(a.shape) - 1);
}

/// Flip along the first axis (2-D up/down).
public fn flipud(a) {
    core.check_array_pub("flipud", a);
    return flip_axis(a, 0);
}

/// Reverse along `axis` (default 0; fliplr/flipud cover the 2-D cases).
public fn flip(a, axis: int = 0) {
    core.check_array_pub("flip", a);
    return flip_axis(a, axis);
}

fn flip_axis(a, axis: int) {
    let nd = len(a.shape);
    let ax = axis;
    if ax < 0 {
        ax += nd;
    }
    let out_shape = core.copy_list(a.shape);
    let src_strides = core.compute_strides(a.shape);
    let total = a.size();
    let idx = list();
    let k = 0;
    while k < nd {
        idx.push(0);
        k += 1;
    }
    let data = list();
    let flat = 0;
    while flat < total {
        let off = 0;
        k = 0;
        while k < nd {
            let src_i = idx[k];
            if k == ax {
                src_i = a.shape[k] - 1 - idx[k];
            }
            off += src_i * src_strides[k];
            k += 1;
        }
        data.push(a.data[off]);
        let d = nd - 1;
        while d >= 0 {
            idx[d] += 1;
            if idx[d] < a.shape[d] {
                break;
            }
            idx[d] = 0;
            d -= 1;
        }
        flat += 1;
    }
    return new NDArray(out_shape, data, a.dtype);
}

/// Circular shift by `shift` positions along `axis` (default 0).
public fn roll(a, shift: int, axis: int = 0) {
    core.check_array_pub("roll", a);
    let info = axis_dims("roll", a.shape, axis);
    let outer = info[1];
    let n = info[2];
    let inner = info[3];
    if n == 0 {
        return a.copy();
    }
    let sft = shift % n;
    if sft < 0 {
        sft += n;
    }
    let data = list();
    let z = 0;
    while z < len(a.data) {
        data.push(a.data[z]);
        z += 1;
    }
    let o = 0;
    while o < outer {
        let i = 0;
        while i < inner {
            let k = 0;
            while k < n {
                let src = (k - sft + n) % n;
                data[(o * n + k) * inner + i] = a.data[(o * n + src) * inner + i];
                k += 1;
            }
            i += 1;
        }
        o += 1;
    }
    return new NDArray(core.copy_list(a.shape), data, a.dtype);
}

// ---------------------------------------------------------------------------
// selection
// ---------------------------------------------------------------------------

/// Elementwise select: out[i] = cond[i] ? x[i] : y[i]. cond may be a bool
/// array; x and y may be arrays or scalars (broadcasting applies).
public fn where(cond, x, y) {
    core.check_array_pub("where", cond);
    if cond.dtype != "bool" {
        throw "where: condition must be a bool array";
    }
    let xv = as_operand(x, cond.dtype);
    let yv = as_operand(y, cond.dtype);
    // broadcast cond, x, y to a common shape
    let cshape = cond.shape;
    let xshape = xv.shape;
    let yshape = yv.shape;
    let s1 = core_ops_broadcast(cshape, xshape);
    let s2 = core_ops_broadcast(s1, yshape);
    let total = 1;
    let k = 0;
    while k < len(s2) {
        total *= s2[k];
        k += 1;
    }
    let c_str = broadcast_strides_for(cond.shape, s2);
    let x_str = broadcast_strides_for(xv.shape, s2);
    let y_str = broadcast_strides_for(yv.shape, s2);
    let nd = len(s2);
    let idx = list();
    k = 0;
    while k < nd {
        idx.push(0);
        k += 1;
    }
    let out_dtype = "float";
    if xv.dtype != "bool" {
        if yv.dtype != "bool" {
            out_dtype = core.promote_dt(xv.dtype, yv.dtype);
        }
    }
    let data = list();
    let flat = 0;
    while flat < total {
        let oc = 0;
        let ox = 0;
        let oy = 0;
        k = 0;
        while k < nd {
            oc += idx[k] * c_str[k];
            ox += idx[k] * x_str[k];
            oy += idx[k] * y_str[k];
            k += 1;
        }
        let v = yv.data[oy];
        if cond.data[oc] {
            v = xv.data[ox];
        }
        data.push(v);
        let d = nd - 1;
        while d >= 0 {
            idx[d] += 1;
            if idx[d] < s2[d] {
                break;
            }
            idx[d] = 0;
            d -= 1;
        }
        flat += 1;
    }
    return new NDArray(s2, data, out_dtype);
}

fn as_operand(x, cond_dt: string) {
    if core.is_array(x) {
        return x;
    }
    let dt = "float";
    let t = type_of(x);
    if t == "int" {
        dt = "int";
    }
    if t == "bool" {
        dt = "bool";
    }
    if dt == "bool" {
        if cond_dt == "bool" {
            // x/y scalars of bool type keep bool dtype
            let data = list();
            data.push(x);
            return new NDArray(list(), data, "bool");
        }
        dt = "int";
    }
    let data = list();
    data.push(core.coerce_one(x, dt));
    return new NDArray(list(), data, dt);
}

fn core_ops_broadcast(s1: list, s2: list) -> list {
    let n1 = len(s1);
    let n2 = len(s2);
    let nd = n1;
    if n2 > nd {
        nd = n2;
    }
    let out = list();
    let k = 0;
    while k < nd {
        let d1 = 1;
        let d2 = 1;
        let i1 = n1 - nd + k;
        let i2 = n2 - nd + k;
        if i1 >= 0 {
            d1 = s1[i1];
        }
        if i2 >= 0 {
            d2 = s2[i2];
        }
        if d1 == d2 {
            out.push(d1);
        } elif d1 == 1 {
            out.push(d2);
        } elif d2 == 1 {
            out.push(d1);
        } else {
            throw "where: shapes are incompatible";
        }
        k += 1;
    }
    return out;
}

fn broadcast_strides_for(shape: list, out_shape: list) -> list {
    let strides = core.compute_strides(shape);
    let n_old = len(shape);
    let n_out = len(out_shape);
    let out = list();
    let k = 0;
    while k < n_out {
        let i_old = n_old - n_out + k;
        if i_old < 0 {
            out.push(0);
        } else {
            if shape[i_old] == 1 {
                if out_shape[k] != 1 {
                    out.push(0);
                } else {
                    out.push(strides[i_old]);
                }
            } else {
                out.push(strides[i_old]);
            }
        }
        k += 1;
    }
    return out;
}

/// Move an axis to another position.
public fn moveaxis(a, src: int, dst: int) {
    core.check_array_pub("moveaxis", a);
    let nd = len(a.shape);
    let s = src;
    let d = dst;
    if s < 0 {
        s += nd;
    }
    if d < 0 {
        d += nd;
    }
    if s < 0 {
        if s >= nd {
            throw "moveaxis: axis out of range";
        }
    }
    if s >= nd {
        throw "moveaxis: axis out of range";
    }
    if d < 0 {
        if d >= nd {
            throw "moveaxis: axis out of range";
        }
    }
    if d >= nd {
        throw "moveaxis: axis out of range";
    }
    let rest = list();
    let i = 0;
    while i < nd {
        if i != s {
            rest.push(i);
        }
        i += 1;
    }
    let axes = list();
    i = 0;
    while i <= len(rest) {
        if i == d {
            axes.push(s);
        }
        if i < len(rest) {
            axes.push(rest[i]);
        }
        i += 1;
    }
    return transpose_axes(a, axes);
}

/// Take elements at the given integer indices along axis 0 (1-D: elements).
public fn take(a, indices, axis = null) {
    core.check_array_pub("take", a);
    if axis != null {
        return ix.take_axis(a, indices, axis);
    }
    let idx_arr = indices;
    if not core.is_array(idx_arr) {
        idx_arr = core.array(indices, null);
    }
    if len(a.shape) == 1 {
        let data = list();
        let i = 0;
        while i < len(idx_arr.data) {
            let ix = int(idx_arr.data[i]);
            let n = a.shape[0];
            if ix < 0 {
                ix += n;
            }
            if ix < 0 {
                if ix >= n {
                    throw "take: index out of bounds";
                }
            }
            if ix >= n {
                throw "take: index out of bounds";
            }
            data.push(a.data[ix]);
            i += 1;
        }
        let dt = a.dtype;
        return new NDArray(list(len(data)), data, dt);
    }
    // 2-D+: select rows
    let rows = len(idx_arr.data);
    let row_len = 1;
    let k = 1;
    while k < len(a.shape) {
        row_len *= a.shape[k];
        k += 1;
    }
    let data = list();
    let i = 0;
    while i < rows {
        let ix = int(idx_arr.data[i]);
        let n = a.shape[0];
        if ix < 0 {
            ix += n;
        }
        if ix < 0 {
            if ix >= n {
                throw "take: index out of bounds";
            }
        }
        if ix >= n {
            throw "take: index out of bounds";
        }
        let base = ix * row_len;
        let j = 0;
        while j < row_len {
            data.push(a.data[base + j]);
            j += 1;
        }
        i += 1;
    }
    let dims = list();
    dims.push(rows);
    k = 1;
    while k < len(a.shape) {
        dims.push(a.shape[k]);
        k += 1;
    }
    return new NDArray(dims, data, a.dtype);
}

/// Compress: keep elements/rows where mask is true (1-D mask on axis 0).
public fn compress(a, mask, axis = null) {
    core.check_array_pub("compress", a);
    if axis != null {
        return ix.compress_axis(a, mask, axis);
    }
    let m = mask;
    if not core.is_array(m) {
        m = core.array(mask, null);
    }
    if len(m.shape) != 1 {
        throw "compress: mask must be 1-D";
    }
    if a.shape[0] != m.shape[0] {
        throw "compress: mask length must match axis 0";
    }
    let row_len = 1;
    let k = 1;
    while k < len(a.shape) {
        row_len *= a.shape[k];
        k += 1;
    }
    let data = list();
    let picked = 0;
    let i = 0;
    while i < a.shape[0] {
        if core.truthy(m.data[i]) {
            let base = i * row_len;
            let j = 0;
            while j < row_len {
                data.push(a.data[base + j]);
                j += 1;
            }
            picked += 1;
        }
        i += 1;
    }
    let dims = list();
    dims.push(picked);
    k = 1;
    while k < len(a.shape) {
        dims.push(a.shape[k]);
        k += 1;
    }
    return new NDArray(dims, data, a.dtype);
}

/// Indices of non-zero (truthy) elements (1-D) -> int array.
public fn nonzero(a) {
    core.check_array_pub("nonzero", a);
    if len(a.shape) != 1 {
        throw "nonzero: only 1-D arrays are supported";
    }
    let data = list();
    let i = 0;
    while i < len(a.data) {
        if core.truthy(a.data[i]) {
            data.push(i);
        }
        i += 1;
    }
    return new NDArray(list(len(data)), data, "int");
}

/// Count of non-zero (truthy) elements.
public fn count_nonzero(a) -> int {
    core.check_array_pub("count_nonzero", a);
    let n = 0;
    let i = 0;
    while i < len(a.data) {
        if core.truthy(a.data[i]) {
            n += 1;
        }
        i += 1;
    }
    return n;
}

// ---------------------------------------------------------------------------
// axis plumbing
// ---------------------------------------------------------------------------

/// Resolve `axis` (null = last) into (axis, outer, n, inner) for a shape.
fn axis_dims(who: string, shape: list, axis) -> list {
    let nd = len(shape);
    if nd == 0 {
        throw who + ": requires at least one dimension";
    }
    let ax = axis;
    if ax == null {
        ax = nd - 1;
    }
    if type_of(ax) != "int" {
        throw who + ": axis must be an integer or null";
    }
    if ax < 0 {
        ax += nd;
    }
    if ax < 0 {
        throw who + ": axis " + string(axis) + " is out of range";
    }
    if ax >= nd {
        throw who + ": axis " + string(axis) + " is out of range";
    }
    let outer = 1;
    let i = 0;
    while i < ax {
        outer *= shape[i];
        i += 1;
    }
    let n = shape[ax];
    let inner = 1;
    i = ax + 1;
    while i < nd {
        inner *= shape[i];
        i += 1;
    }
    return list(ax, outer, n, inner);
}

// ---------------------------------------------------------------------------
// ordering
// ---------------------------------------------------------------------------

/// Ascending three-way compare of two floats with NaN routed last, matching
/// NumPy's sort convention.
///
/// NaN must never reach a relational operator: Spid3r's `<`/`>` reject the
/// comparison outright, which made `unique`, `argsort` and `sort_rows` throw
/// on NaN data instead of ordering it.
fn cmp_nan_last(xf: float, yf: float) -> int {
    let xn = is_nan(xf);
    let yn = is_nan(yf);
    if xn {
        if yn {
            return 0;
        }
        return 1;
    }
    if yn {
        return -1;
    }
    if xf < yf {
        return -1;
    }
    if xf > yf {
        return 1;
    }
    return 0;
}

/// Stable index order of a plain list of values.
fn argsort_list(vals: list, desc: bool) -> list {
    let n = len(vals);
    let pairs = list();
    let i = 0;
    while i < n {
        pairs.push(list(vals[i], i));
        i += 1;
    }
    let sp = pairs.sorted_by(fn(p, q) {
        let x = p[0];
        let y = q[0];
        if desc {
            let t = x;
            x = y;
            y = t;
        }
        let xf = core.to_float_safe(x);
        let yf = core.to_float_safe(y);
        let s = cmp_nan_last(xf, yf);
        if s != 0 {
            return s;
        }
        if p[1] < q[1] {
            return -1;
        }
        if p[1] > q[1] {
            return 1;
        }
        return 0;
    });
    let out = list();
    let k = 0;
    while k < len(sp) {
        out.push(sp[k][1]);
        k += 1;
    }
    return out;
}

/// Indices that would sort `a` along `axis` (null = last axis).
public fn argsort(a, descending: bool = false, axis = null) {
    core.check_array_pub("argsort", a);
    let nd = len(a.shape);
    if nd == 1 {
        if axis != null {
            let ax = axis;
            if ax < 0 {
                ax += 1;
            }
            if ax != 0 {
                throw "argsort: axis out of range for a 1-D array";
            }
        }
        return new NDArray(list(a.shape[0]), argsort_list(core.copy_list(a.data), descending), "int");
    }
    let info = axis_dims("argsort", a.shape, axis);
    let outer = info[1];
    let n = info[2];
    let inner = info[3];
    let data = list();
    let z = 0;
    while z < len(a.data) {
        data.push(0);
        z += 1;
    }
    let o = 0;
    while o < outer {
        let i = 0;
        while i < inner {
            let vals = list();
            let k = 0;
            while k < n {
                vals.push(a.data[(o * n + k) * inner + i]);
                k += 1;
            }
            let order = argsort_list(vals, descending);
            let k2 = 0;
            while k2 < n {
                data[(o * n + k2) * inner + i] = order[k2];
                k2 += 1;
            }
            i += 1;
        }
        o += 1;
    }
    return new NDArray(core.copy_list(a.shape), data, "int");
}

/// Sorted copy along `axis` (null = last axis; 1-D arrays sort normally).
public fn sort(a, descending: bool = false, axis = null) {
    core.check_array_pub("sort", a);
    let nd = len(a.shape);
    if nd == 1 {
        return take(a, argsort(a, descending, null));
    }
    let info = axis_dims("sort", a.shape, axis);
    let outer = info[1];
    let n = info[2];
    let inner = info[3];
    let data = list();
    let z = 0;
    while z < len(a.data) {
        data.push(a.data[z]);
        z += 1;
    }
    let o = 0;
    while o < outer {
        let i = 0;
        while i < inner {
            let vals = list();
            let k = 0;
            while k < n {
                vals.push(a.data[(o * n + k) * inner + i]);
                k += 1;
            }
            let order = argsort_list(vals, descending);
            let k2 = 0;
            while k2 < n {
                data[(o * n + k2) * inner + i] = vals[order[k2]];
                k2 += 1;
            }
            i += 1;
        }
        o += 1;
    }
    return new NDArray(core.copy_list(a.shape), data, a.dtype);
}

/// Sort the rows of a 2-D array by the values in column `col` (stable).
public fn sort_rows(a, col: int, descending: bool = false) {
    core.check_array_pub("sort_rows", a);
    if len(a.shape) != 2 {
        throw "sort_rows: requires a 2-D array";
    }
    let cols = a.shape[1];
    let c = col;
    if c < 0 {
        c += cols;
    }
    if c < 0 {
        if c >= cols {
            throw "sort_rows: column out of range";
        }
    }
    if c >= cols {
        throw "sort_rows: column out of range";
    }
    let rows = a.shape[0];
    let pairs = list();
    let i = 0;
    while i < rows {
        pairs.push(list(a.data[i * cols + c], i));
        i += 1;
    }
    let desc = descending;
    let sorted_pairs = pairs.sorted_by(fn(p, q) {
        let x = p[0];
        let y = q[0];
        if desc {
            let t = x;
            x = y;
            y = t;
        }
        let xf = core.to_float_safe(x);
        let yf = core.to_float_safe(y);
        let s = cmp_nan_last(xf, yf);
        if s != 0 {
            return s;
        }
        if p[1] < q[1] {
            return -1;
        }
        if p[1] > q[1] {
            return 1;
        }
        return 0;
    });
    let row_len = cols;
    let data = list();
    let r = 0;
    while r < len(sorted_pairs) {
        let base = sorted_pairs[r][1] * row_len;
        let j = 0;
        while j < row_len {
            data.push(a.data[base + j]);
            j += 1;
        }
        r += 1;
    }
    return new NDArray(core.copy_list(a.shape), data, a.dtype);
}

// ---------------------------------------------------------------------------
// unique & sets
// ---------------------------------------------------------------------------

/// Distinct values of a 1-D array, sorted ascending, with occurrence counts.
/// Returns ok(map("values", NDArray, "counts", NDArray)).
public fn unique_with_counts(a) {
    core.check_array_pub("unique_with_counts", a);
    if len(a.shape) != 1 {
        throw "unique: only 1-D arrays are supported";
    }
    // sorted key + index pairs give stable grouping
    let order = argsort(a, false);
    let values = list();
    let counts = list();
    let prev = null;
    let i = 0;
    while i < len(order.data) {
        let v = a.data[order.data[i]];
        let is_new = true;
        if i > 0 {
            let xf = core.to_float_safe(v);
            let yf = core.to_float_safe(prev);
            if is_nan(xf) {
                // NumPy >= 1.21 collapses all NaNs into a single group that
                // sorts last; the old code gave each NaN its own group.
                if is_nan(yf) {
                    is_new = false;
                }
            } elif xf == yf {
                is_new = false;
            }
        }
        if is_new {
            values.push(v);
            counts.push(1);
        } else {
            let last = counts[len(counts) - 1];
            counts[len(counts) - 1] = last + 1;
        }
        prev = v;
        i += 1;
    }
    let dt = a.dtype;
    return ok(map(
        "values", new NDArray(list(len(values)), values, dt),
        "counts", new NDArray(list(len(counts)), counts, "int")
    ));
}

/// Distinct values of a 1-D array, sorted ascending. With `axis`, distinct
/// slices along that axis (unique rows for axis 0), sorted lexicographically.
public fn unique(a, axis = null) {
    core.check_array_pub("unique", a);
    if axis == null {
        let res = unique_with_counts(a);
        if res.is_err() {
            return res;
        }
        return ok(res.unwrap()["values"]);
    }
    let info = axis_dims("unique", a.shape, axis);
    let ax = info[0];
    let before = info[1];
    let n = info[2];
    let after = info[3];
    // an "element" is the sub-array at one axis coordinate: before * after
    // values, in row-major order over the remaining dimensions
    let width = before * after;
    let seen = map();
    let slices = list();
    let k = 0;
    while k < n {
        let key = "";
        let vals = list();
        let b = 0;
        while b < before {
            let a2 = 0;
            while a2 < after {
                let v = core.to_float_safe(a.data[(b * n + k) * after + a2]);
                if v == 0.0 {
                    v = 0.0;
                }
                key = key + string(v) + "|";
                vals.push(a.data[(b * n + k) * after + a2]);
                a2 += 1;
            }
            b += 1;
        }
        if not seen.has(key) {
            seen.set(key, true);
            slices.push(vals);
        }
        k += 1;
    }
    let ordered = slices.sorted_by(fn(x, y) {
        let j = 0;
        while j < len(x) {
            let s = cmp_nan_last(core.to_float_safe(x[j]), core.to_float_safe(y[j]));
            if s != 0 {
                return s;
            }
            j += 1;
        }
        return 0;
    });
    let count = len(ordered);
    let out_shape = core.copy_list(a.shape);
    out_shape[ax] = count;
    let data = list();
    let z = 0;
    while z < before * count * after {
        data.push(0.0);
        z += 1;
    }
    let b2 = 0;
    while b2 < before {
        let u = 0;
        while u < count {
            let a3 = 0;
            while a3 < after {
                data[(b2 * count + u) * after + a3] = ordered[u][b2 * after + a3];
                a3 += 1;
            }
            u += 1;
        }
        b2 += 1;
    }
    return ok(new NDArray(out_shape, data, a.dtype));
}

// ---------------------------------------------------------------------------
// set operations
// ---------------------------------------------------------------------------

/// Accept an NDArray or a plain list; return an NDArray.
fn set_as_array(who: string, x) {
    let a = x;
    if not core.is_array(a) {
        a = core.array(a, null);
    }
    core.check_array_pub(who, a);
    return a;
}

/// Flattened values of `a` as floats, sorted ascending.
fn set_sorted_values(a) -> list {
    let flat = a.flatten();
    let vals = list();
    let i = 0;
    while i < len(flat.data) {
        vals.push(core.to_float_safe(flat.data[i]));
        i += 1;
    }
    return vals.sorted_by(fn(x, y) {
        return cmp_nan_last(x, y);
    });
}

/// Binary search for `v` in an ascending-sorted float list.
///
/// NaN sorts last and the relational operators reject it, so both the probe
/// value and the probed elements are routed around `<`/`>` explicitly.
/// NumPy's `isin` reports a NaN as present in a list containing one.
fn set_contains(sorted_vals: list, v: float) -> bool {
    // NumPy's np.isin / np.setdiff1d treat NaN as never equal to anything,
    // including itself; NaN in `a` is therefore never found in `b`.
    if is_nan(v) {
        return false;
    }
    let lo = 0;
    let hi = len(sorted_vals) - 1;
    while lo <= hi {
        let mid = (lo + hi) / 2;
        let u = sorted_vals[mid];
        let un = is_nan(u);
        if un {
            hi = mid - 1;
        } else {
            if u == v {
                return true;
            }
            if u > v {
                hi = mid - 1;
            } else {
                lo = mid + 1;
            }
        }
    }
    return false;
}

/// Shared result dtype for two-operand set ops (numpy result_type).
fn set_out_dtype(a, b) -> string {
    if a.dtype == b.dtype {
        return a.dtype;
    }
    return "float";
}

/// Pack sorted float values into an NDArray honouring the result dtype.
fn set_pack(out: list, dtype: string) {
    let data = list();
    let i = 0;
    while i < len(out) {
        if dtype == "int" {
            data.push(int(out[i]));
        } else if dtype == "bool" {
            data.push(out[i] != 0.0);
        } else {
            data.push(out[i]);
        }
        i += 1;
    }
    return new NDArray(list(len(data)), data, dtype);
}

/// Boolean mask over the flattened elements of `a`: true where the value
/// appears in `b`. `invert` negates the mask (numpy in1d).
public fn in1d(a, b, invert = false) {
    let fa = set_as_array("in1d", a);
    let fb = set_as_array("in1d", b);
    let vals = set_sorted_values(fb);
    let flat = fa.flatten();
    let data = list();
    let i = 0;
    while i < len(flat.data) {
        let found = set_contains(vals, core.to_float_safe(flat.data[i]));
        if invert {
            found = not found;
        }
        data.push(found);
        i += 1;
    }
    return new NDArray(list(len(data)), data, "bool");
}

/// Sorted common values of two arrays (numpy intersect1d). Without
/// assume_unique both operands are reduced to their unique values first, so
/// each common value appears once; with assume_unique the raw multisets are
/// intersected, matching numpy's count semantics.
public fn intersect1d(a, b, assume_unique = false) {
    let fa = set_as_array("intersect1d", a);
    let fb = set_as_array("intersect1d", b);
    let ua = fa;
    let ub = fb;
    if not assume_unique {
        ua = unique(fa, null).unwrap();
        ub = unique(fb, null).unwrap();
    }
    let s = set_sorted_values(ua);
    let t = set_sorted_values(ub);
    let both = list();
    let i = 0;
    while i < len(s) {
        both.push(s[i]);
        i += 1;
    }
    i = 0;
    while i < len(t) {
        both.push(t[i]);
        i += 1;
    }
    let sorted = both.sorted_by(fn(x, y) {
        return cmp_nan_last(core.to_float_safe(x), core.to_float_safe(y));
    });
    let out = list();
    i = 1;
    while i < len(sorted) {
        if sorted[i] == sorted[i - 1] {
            out.push(sorted[i]);
        }
        i += 1;
    }
    return set_pack(out, set_out_dtype(fa, fb));
}

/// Sorted union of the unique values of two arrays (numpy union1d).
public fn union1d(a, b) {
    let fa = set_as_array("union1d", a);
    let fb = set_as_array("union1d", b);
    let s = set_sorted_values(fa);
    let t = set_sorted_values(fb);
    let both = list();
    let i = 0;
    while i < len(s) {
        both.push(s[i]);
        i += 1;
    }
    i = 0;
    while i < len(t) {
        both.push(t[i]);
        i += 1;
    }
    let cat = core.array(both, "float");
    let u = unique(cat, null).unwrap();
    let out = list();
    let j = 0;
    while j < len(u.data) {
        out.push(u.data[j]);
        j += 1;
    }
    return set_pack(out, set_out_dtype(fa, fb));
}

/// Values of `a` that do not appear in `b` (numpy setdiff1d). Sorted when
/// assume_unique is false (numpy does not sort the assume_unique=true path).
public fn setdiff1d(a, b, assume_unique = false) {
    let fa = set_as_array("setdiff1d", a);
    let fb = set_as_array("setdiff1d", b);
    let vals = set_sorted_values(fb);
    let ua = fa;
    if not assume_unique {
        ua = unique(fa, null).unwrap();
    }
    let flat = ua.flatten();
    let out = list();
    let i = 0;
    while i < len(flat.data) {
        let v = core.to_float_safe(flat.data[i]);
        if not set_contains(vals, v) {
            out.push(v);
        }
        i += 1;
    }
    return set_pack(out, fa.dtype);
}

/// Symmetric difference of two arrays, sorted (numpy setxor1d): values that
/// appear in exactly one of the two inputs.
public fn setxor1d(a, b, assume_unique = false) {
    let fa = set_as_array("setxor1d", a);
    let fb = set_as_array("setxor1d", b);
    let ua = fa;
    let ub = fb;
    if not assume_unique {
        ua = unique(fa, null).unwrap();
        ub = unique(fb, null).unwrap();
    }
    let s = set_sorted_values(ua);
    let t = set_sorted_values(ub);
    let both = list();
    let i = 0;
    while i < len(s) {
        both.push(s[i]);
        i += 1;
    }
    i = 0;
    while i < len(t) {
        both.push(t[i]);
        i += 1;
    }
    let sorted = both.sorted_by(fn(x, y) {
        return cmp_nan_last(core.to_float_safe(x), core.to_float_safe(y));
    });
    let out = list();
    i = 0;
    while i < len(sorted) {
        let prev_diff = true;
        if i > 0 {
            prev_diff = sorted[i] != sorted[i - 1];
        }
        let next_diff = true;
        if i < len(sorted) - 1 {
            next_diff = sorted[i] != sorted[i + 1];
        }
        if prev_diff and next_diff {
            out.push(sorted[i]);
        }
        i += 1;
    }
    return set_pack(out, set_out_dtype(fa, fb));
}

/// Apply a closure to every 1-D slice along `axis` (null = last axis).
///
/// The closure receives a list of values and returns one scalar, so the
/// result has one fewer dimension. For elementwise work use `map_fn`.
public fn apply_along_axis(a, fn_1, axis = null) {
    core.check_array_pub("apply_along_axis", a);
    let info = axis_dims("apply_along_axis", a.shape, axis);
    let ax = info[0];
    let outer = info[1];
    let n = info[2];
    let inner = info[3];
    let out_shape = list();
    let k = 0;
    while k < len(a.shape) {
        if k != ax {
            out_shape.push(a.shape[k]);
        }
        k += 1;
    }
    let data = list();
    let saw_float = false;
    let saw_int = false;
    let saw_bool = false;
    let o = 0;
    while o < outer {
        let i = 0;
        while i < inner {
            let vals = list();
            let j = 0;
            while j < n {
                vals.push(a.data[(o * n + j) * inner + i]);
                j += 1;
            }
            let r = fn_1(vals);
            let t = type_of(r);
            if t == "float" {
                saw_float = true;
            } elif t == "int" {
                saw_int = true;
            } elif t == "bool" {
                saw_bool = true;
            } else {
                throw "apply_along_axis: closure must return a number or bool";
            }
            data.push(r);
            i += 1;
        }
        o += 1;
    }
    let dt = "float";
    if saw_float {
        dt = "float";
    } elif saw_int {
        dt = "int";
    } elif saw_bool {
        dt = "bool";
    }
    if len(out_shape) == 0 {
        if len(data) == 0 {
            return nan();
        }
        return data[0];
    }
    return new NDArray(out_shape, data, dt);
}

/// True when every element of a appears in b (1-D sets).
public fn isin(a, b) {
    core.check_array_pub("isin", a);
    let bset = map();
    let bb = b;
    if not core.is_array(bb) {
        bb = core.array(b, null);
    }
    let i = 0;
    while i < len(bb.data) {
        bset.set(string(core.to_float_safe(bb.data[i])), true);
        i += 1;
    }
    let data = list();
    i = 0;
    while i < len(a.data) {
        let k = string(core.to_float_safe(a.data[i]));
        if bset.has(k) {
            data.push(true);
        } else {
            data.push(false);
        }
        i += 1;
    }
    return new NDArray(core.copy_list(a.shape), data, "bool");
}

// ---------------------------------------------------------------------------
// triangles & diagonal helpers
// ---------------------------------------------------------------------------

/// Lower triangle of a matrix (elements above the k-th diagonal zeroed).
public fn tril(a, k: int = 0) {
    core.check_array_pub("tril", a);
    if len(a.shape) != 2 {
        throw "tril: requires a 2-D array";
    }
    let rows = a.shape[0];
    let cols = a.shape[1];
    let data = list();
    let i = 0;
    while i < rows {
        let j = 0;
        while j < cols {
            if j <= i + k {
                data.push(a.data[i * cols + j]);
            } else {
                data.push(0);
            }
            j += 1;
        }
        i += 1;
    }
    return new NDArray(list(rows, cols), data, a.dtype);
}

/// Upper triangle of a matrix (elements below the k-th diagonal zeroed).
public fn triu(a, k: int = 0) {
    core.check_array_pub("triu", a);
    if len(a.shape) != 2 {
        throw "triu: requires a 2-D array";
    }
    let rows = a.shape[0];
    let cols = a.shape[1];
    let data = list();
    let i = 0;
    while i < rows {
        let j = 0;
        while j < cols {
            if j >= i + k {
                data.push(a.data[i * cols + j]);
            } else {
                data.push(0);
            }
            j += 1;
        }
        i += 1;
    }
    return new NDArray(list(rows, cols), data, a.dtype);
}

/// 2-D grid of coordinate matrices: returns ok(map("x", arr, "y", arr)).
public fn meshgrid(x, y) {
    core.check_array_pub("meshgrid", x);
    core.check_array_pub("meshgrid", y);
    if len(x.shape) != 1 {
        throw "meshgrid: inputs must be 1-D";
    }
    if len(y.shape) != 1 {
        throw "meshgrid: inputs must be 1-D";
    }
    let nx = x.shape[0];
    let ny = y.shape[0];
    let xdata = list();
    let ydata = list();
    let i = 0;
    while i < ny {
        let j = 0;
        while j < nx {
            xdata.push(x.data[j]);
            ydata.push(y.data[i]);
            j += 1;
        }
        i += 1;
    }
    let dt = "float";
    if x.dtype == "int" {
        if y.dtype == "int" {
            dt = "int";
        }
    }
    return ok(map(
        "x", new NDArray(list(ny, nx), xdata, dt),
        "y", new NDArray(list(ny, nx), ydata, dt)
    ));
}

/// Set the diagonal of a (copy of the) matrix to `value`.
public fn fill_diagonal(a, value) {
    core.check_array_pub("fill_diagonal", a);
    if len(a.shape) != 2 {
        throw "fill_diagonal: requires a 2-D array";
    }
    let rows = a.shape[0];
    let cols = a.shape[1];
    let v = core.coerce_one(value, a.dtype);
    let data = core.copy_list(a.data);
    let n = rows;
    if cols < n {
        n = cols;
    }
    let i = 0;
    while i < n {
        data[i * cols + i] = v;
        i += 1;
    }
    return new NDArray(core.copy_list(a.shape), data, a.dtype);
}

/// Append a scalar or array to the end of a 1-D array.
public fn append(a, values) {
    core.check_array_pub("append", a);
    if len(a.shape) != 1 {
        throw "append: only 1-D arrays are supported";
    }
    let vals = values;
    if not core.is_array(vals) {
        vals = core.array(values, null);
    }
    let data = core.copy_list(a.data);
    let i = 0;
    while i < len(vals.data) {
        data.push(vals.data[i]);
        i += 1;
    }
    return new NDArray(list(len(data)), data, a.dtype);
}

/// Insert a value at position `index` of a 1-D array (negative wraps).
public fn insert_at(a, index: int, value) {
    core.check_array_pub("insert_at", a);
    if len(a.shape) != 1 {
        throw "insert_at: only 1-D arrays are supported";
    }
    let n = a.shape[0];
    let ix = index;
    if ix < 0 {
        ix += n + 1;
    }
    if ix < 0 {
        if ix > n {
            throw "insert_at: index out of range";
        }
    }
    if ix > n {
        throw "insert_at: index out of range";
    }
    let data = list();
    let i = 0;
    while i <= n {
        if i == ix {
            data.push(core.coerce_one(value, a.dtype));
        }
        if i < n {
            data.push(a.data[i]);
        }
        i += 1;
    }
    return new NDArray(list(n + 1), data, a.dtype);
}

/// Remove (and return) the element at `index` of a 1-D array.
public fn delete_at(a, index: int) {
    core.check_array_pub("delete_at", a);
    if len(a.shape) != 1 {
        throw "delete_at: only 1-D arrays are supported";
    }
    let n = a.shape[0];
    let ix = index;
    if ix < 0 {
        ix += n;
    }
    if ix < 0 {
        if ix >= n {
            throw "delete_at: index out of range";
        }
    }
    if ix >= n {
        throw "delete_at: index out of range";
    }
    let data = list();
    let removed = a.data[ix];
    let i = 0;
    while i < n {
        if i != ix {
            data.push(a.data[i]);
        }
        i += 1;
    }
    let out = new NDArray(list(n - 1), data, a.dtype);
    return ok(map("array", out, "removed", removed));
}

// ---------------------------------------------------------------------------
// chunked processing (memory-bounded)
// ---------------------------------------------------------------------------

/// Apply a closure to consecutive chunks of the flat buffer and collect one
/// scalar per chunk. Keeps peak memory at one chunk instead of a full copy.
public fn chunked_apply(a, chunk_size: int, fn_1) {
    core.check_array_pub("chunked_apply", a);
    if chunk_size <= 0 {
        throw "chunked_apply: chunk_size must be positive";
    }
    let n = len(a.data);
    let out = list();
    let start = 0;
    while start < n {
        let end = start + chunk_size;
        let stop = end;
        if stop > n {
            stop = n;
        }
        let buf = list();
        let i = start;
        while i < stop {
            buf.push(a.data[i]);
            i += 1;
        }
        out.push(fn_1(new NDArray(list(len(buf)), buf, a.dtype)));
        start = stop;
    }
    let dt = "float";
    if len(out) > 0 {
        if type_of(out[0]) == "int" {
            dt = "int";
        } elif type_of(out[0]) == "bool" {
            dt = "bool";
        }
    }
    return new NDArray(list(len(out)), out, dt);
}

/// Fold a two-argument closure over consecutive chunks:
///   chunked_fold(a, 100000, 0.0, fn(acc, chunk) { ... })
public fn chunked_fold(a, chunk_size: int, init, fn_2) {
    core.check_array_pub("chunked_fold", a);
    if chunk_size <= 0 {
        throw "chunked_fold: chunk_size must be positive";
    }
    let n = len(a.data);
    let acc = init;
    let start = 0;
    while start < n {
        let stop = start + chunk_size;
        if stop > n {
            stop = n;
        }
        let buf = list();
        let i = start;
        while i < stop {
            buf.push(a.data[i]);
            i += 1;
        }
        acc = fn_2(acc, new NDArray(list(len(buf)), buf, a.dtype));
        start = stop;
    }
    return acc;
}
