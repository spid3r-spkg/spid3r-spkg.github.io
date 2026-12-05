// creation.mt — the rest of the NumPy array-construction surface.
//
// core.mt owns the primitives (array, zeros, ones, full, eye, arange,
// linspace, logspace). This module adds the constructors numpy users reach
// for next: empty/identity, diagonal helpers (diagflat, tri, triu_indices,
// tril_indices), coordinate grids (indices, fromfunction), buffer conversion
// (fromiter, frombuffer) and the geometric progression geomspace.
//
// Nothing here duplicates core: every function either builds on those
// primitives or decodes a buffer that core has no notion of.

import "core" as core;
import { NDArray } from "core";

// ---------------------------------------------------------------------------
// shape helpers
// ---------------------------------------------------------------------------

/// Product of a shape list.
public fn shape_size(shape: list) -> int {
    let n = 1;
    let i = 0;
    while i < len(shape) {
        n *= shape[i];
        i += 1;
    }
    return n;
}

/// Array of the given shape filled with zeros, cast to `dtype`.
///
/// numpy's `empty` leaves memory uninitialised; landlord always zeroes it so
/// that results stay reproducible across the tree, VM and native backends.
public fn empty(shape: list, dtype: string = "float64") {
    return core.astype(core.zeros(shape), dtype);
}

/// Zero-filled array with the shape of `a` and dtype `dtype` (default: a's).
public fn empty_like(a, dtype = null) {
    core.check_array_pub("empty_like", a);
    let dt = dtype;
    if dt == null {
        dt = core.dtype_of(a);
    }
    return core.astype(core.zeros(a.shape), dt);
}

/// n x n identity matrix.
public fn identity(n: int, dtype: string = "float64") {
    return core.astype(core.eye(n, null), dtype);
}

// ---------------------------------------------------------------------------
// diagonal family
// ---------------------------------------------------------------------------

/// Flatten the input, then place it on the k-th diagonal of a square matrix.
public fn diagflat(v, k: int = 0) {
    let flat = as_flat(v);
    let n = flat.size() + abs(k);
    let data = list();
    let i = 0;
    while i < n * n {
        data.push(0.0);
        i += 1;
    }
    let row0 = 0;
    if k < 0 {
        row0 = -k;
    }
    let col0 = 0;
    if k > 0 {
        col0 = k;
    }
    let j = 0;
    while j < flat.size() {
        data[(row0 + j) * n + (col0 + j)] = core.to_float_safe(flat.data[j]);
        j += 1;
    }
    return new NDArray(list(n, n), data, "float");
}

/// Array with ones on and below the k-th diagonal, zeros above (numpy tri).
public fn tri(n: int, m = null, k: int = 0, dtype: string = "float64") {
    let cols = n;
    if m != null {
        cols = m;
    }
    let data = list();
    let i = 0;
    while i < n {
        let j = 0;
        while j < cols {
            if j <= i + k {
                data.push(1.0);
            } else {
                data.push(0.0);
            }
            j += 1;
        }
        i += 1;
    }
    return core.astype(new NDArray(list(n, cols), data, "float"), dtype);
}

/// Row/column indices of the entries on and above the k-th diagonal.
///
/// numpy returns a tuple; landlord returns `list(rows, cols)` of int arrays.
public fn triu_indices(n: int, k: int = 0, m = null) {
    return tri_indices_of(n, k, m, true);
}

/// Row/column indices of the entries on and below the k-th diagonal.
public fn tril_indices(n: int, k: int = 0, m = null) {
    return tri_indices_of(n, k, m, false);
}

fn tri_indices_of(n: int, k: int, m, upper: bool) -> list {
    let cols = n;
    if m != null {
        cols = m;
    }
    let rows_out = list();
    let cols_out = list();
    let i = 0;
    while i < n {
        let j = 0;
        while j < cols {
            let keep = false;
            if upper {
                keep = j >= i + k;
            } else {
                keep = j <= i + k;
            }
            if keep {
                rows_out.push(i);
                cols_out.push(j);
            }
            j += 1;
        }
        i += 1;
    }
    return list(
        new NDArray(list(len(rows_out)), rows_out, "int"),
        new NDArray(list(len(cols_out)), cols_out, "int")
    );
}

// ---------------------------------------------------------------------------
// coordinate grids
// ---------------------------------------------------------------------------

/// Grid of index values with shape (len(dims), *dims).
///
/// `indices(list(2, 3))[0]` is the row coordinate of every cell, `[1]` the
/// column coordinate — the numpy layout, flattened into one array here.
public fn indices(dims: list, dtype: string = "int64") {
    let total = shape_size(dims);
    let nd = len(dims);
    let out = list();
    let k = 0;
    while k < nd * total {
        out.push(0);
        k += 1;
    }
    let flat = 0;
    while flat < total {
        let rem = flat;
        let axis = nd - 1;
        while axis >= 0 {
            let d = dims[axis];
            let coord = rem % d;
            rem = rem / d;
            out[axis * total + flat] = coord;
            axis -= 1;
        }
        flat += 1;
    }
    let shape = list(nd);
    let i = 0;
    while i < nd {
        shape.push(dims[i]);
        i += 1;
    }
    return core.astype(new NDArray(shape, out, "int"), dtype);
}

/// Build an array by calling `f` with the index list of every position.
///
/// Spid3r closures take a fixed arity, so `f` receives one argument — the
/// index list — rather than numpy's splatted coordinates.
public fn fromfunction(f, shape: list, dtype: string = "float64") {
    let total = shape_size(shape);
    let nd = len(shape);
    let data = list();
    let flat = 0;
    while flat < total {
        let idx = list();
        let rem = flat;
        let axis = nd - 1;
        let parts = list();
        while axis >= 0 {
            parts.push(rem % shape[axis]);
            rem = rem / shape[axis];
            axis -= 1;
        }
        let k = len(parts) - 1;
        while k >= 0 {
            idx.push(parts[k]);
            k -= 1;
        }
        data.push(f(idx));
        flat += 1;
    }
    return core.astype(new NDArray(core.copy_list(shape), data, "float"), dtype);
}

// ---------------------------------------------------------------------------
// conversions
// ---------------------------------------------------------------------------

/// 1-D array from a list of scalars (numpy fromiter).
public fn fromiter(values, dtype: string = "float64", count = null) {
    if not is_iterable(values) {
        throw "fromiter: expected a list of scalars";
    }
    let n = len(values);
    if count != null {
        if count < n {
            n = count;
        }
    }
    let data = list();
    let i = 0;
    while i < n {
        data.push(values[i]);
        i += 1;
    }
    return core.astype(new NDArray(list(n), data, "float"), dtype);
}

fn is_iterable(v) -> bool {
    let t = type_of(v);
    return t == "list" or t == "vector";
}

/// 1-D array decoded from a raw little-endian buffer (numpy frombuffer).
///
/// `buf` is a bytes value (see `hex_decode`) or a list of byte values.
/// Supports bool, int8/16/32/64, uint8/16/32/64, float32 and float64.
public fn frombuffer(buf, dtype: string = "float64", count = null, offset: int = 0) {
    let canon = core.resolve_dtype(dtype);
    let width = core.dtype_bits(canon) / 8;
    let nbytes = buffer_length(buf);
    if offset < 0 {
        throw "frombuffer: offset must be >= 0";
    }
    let avail = (nbytes - offset) / width;
    let n = avail;
    if count != null {
        if count < avail {
            n = count;
        }
    }
    let data = list();
    let i = 0;
    while i < n {
        data.push(decode_at(buf, offset + i * width, canon));
        i += 1;
    }
    let arr = new NDArray(list(n), data, storage_of(canon), canon);
    return arr;
}

fn buffer_length(buf) -> int {
    let t = type_of(buf);
    if t == "bytes" {
        return len(buf);
    }
    if t == "list" or t == "vector" {
        return len(buf);
    }
    throw "frombuffer: expected a bytes value or a list of byte values";
}

fn byte_at(buf, i: int) -> int {
    let t = type_of(buf);
    if t == "bytes" or t == "vector" {
        return buf[i];
    }
    return buf[i];
}

/// Decode one little-endian scalar of `canon` starting at byte `at`.
public fn decode_at(buf, at: int, canon: string) {
    let width = core.dtype_bits(canon) / 8;
    if canon == "bool" {
        if byte_at(buf, at) != 0 {
            return true;
        }
        return false;
    }
    if canon == "int8" {
        return core.wrap_int(byte_at(buf, at), 8, true);
    }
    if canon == "uint8" {
        return byte_at(buf, at);
    }
    if canon == "float32" {
        let bits = assemble(buf, at, 4);
        return bits_float32(bits);
    }
    if canon == "float16" {
        let bits = assemble(buf, at, 2);
        return half_bits_to_float(bits);
    }
    let bits = assemble(buf, at, width);
    if canon == "float64" {
        return bits_float(bits);
    }
    // signed / unsigned integers of 16, 32 or 64 bits
    if canon[0] == "u" {
        return bits;
    }
    if width >= 8 {
        // already a signed 64-bit two's complement value
        return bits;
    }
    let limit = shl(1, width * 8 - 1);
    if bits >= limit {
        return bits - shl(1, width * 8);
    }
    return bits;
}

// Little-endian assembly of `width` bytes into an int (two's complement).
fn assemble(buf, at: int, width: int) -> int {
    let lo = 0;
    let hi = 0;
    if width <= 4 {
        let k = width - 1;
        while k >= 0 {
            lo = bit_or(shl(lo, 8), byte_at(buf, at + k));
            k -= 1;
        }
        return lo;
    }
    let k2 = 3;
    while k2 >= 0 {
        lo = bit_or(shl(lo, 8), byte_at(buf, at + k2));
        k2 -= 1;
    }
    k2 = width - 1;
    while k2 >= 4 {
        hi = bit_or(shl(hi, 8), byte_at(buf, at + k2));
        k2 -= 1;
    }
    let hi_signed = hi;
    if hi >= 2147483648 {
        hi_signed = hi - 4294967296;
    }
    return bit_or(shl(hi_signed, 32), lo);
}

/// IEEE-754 binary16 bit pattern -> float.
public fn half_bits_to_float(bits: int) -> float {
    let sign = 1.0;
    if bit_and(bits, 32768) != 0 {
        sign = -1.0;
    }
    let expo = bit_and(shr(bits, 10), 31);
    let mant = bit_and(bits, 1023);
    if expo == 0 {
        return sign * float(mant) * 5.960464477539063e-08;
    }
    if expo == 31 {
        if mant == 0 {
            return sign * inf();
        }
        return nan();
    }
    return sign * (1.0 + float(mant) / 1024.0) * pow(2.0, float(expo) - 15.0);
}

/// Storage kind for a canonical dtype name (cross-module accessor).
public fn storage_of(canon: string) -> string {
    let kind = canon;
    if kind == "bool" {
        return "bool";
    }
    if kind[0] == "f" {
        return "float";
    }
    return "int";
}

// ---------------------------------------------------------------------------
// geometric spacing & convenience casts
// ---------------------------------------------------------------------------

/// `num` samples spaced geometrically between start and stop (numpy geomspace).
public fn geomspace(start: float, stop: float, num: int, endpoint: bool = true) {
    if num < 0 {
        throw "geomspace: num must be >= 0";
    }
    let data = list();
    if num == 0 {
        return new NDArray(list(0), data, "float");
    }
    if num == 1 {
        data.push(float(start));
        return new NDArray(list(1), data, "float");
    }
    if start == 0.0 or stop == 0.0 {
        throw "geomspace: start and stop must be non-zero";
    }
    if (start < 0.0) != (stop < 0.0) {
        throw "geomspace: start and stop must have the same sign";
    }
    let sign = 1.0;
    if start < 0.0 {
        sign = -1.0;
    }
    let a = abs(start);
    let b = abs(stop);
    let denom = num - 1;
    if not endpoint {
        denom = num;
    }
    // computed in log10 space so exact decades stay exact (numpy does the same)
    let lo = log10(a);
    let hi = log10(b);
    let step = 0.0;
    if denom > 0 {
        step = (hi - lo) / float(denom);
    }
    let i = 0;
    while i < num {
        data.push(sign * pow(10.0, lo + step * float(i)));
        i += 1;
    }
    return new NDArray(list(num), data, "float");
}

/// NDArray view of an array-like value; casts when `dtype` is given.
public fn asarray(a, dtype = null) {
    let base = a;
    if not core.is_array(a) {
        base = core.array(a, null);
    }
    if dtype == null {
        return base;
    }
    if core.dtype_of(base) == core.resolve_dtype(dtype) {
        return base;
    }
    return core.astype(base, dtype);
}

/// View with at least three dimensions (numpy atleast_3d).
public fn atleast_3d(a) {
    let base = asarray(a, null);
    let nd = len(base.shape);
    if nd == 0 {
        return base.reshape(list(1, 1, 1));
    }
    if nd == 1 {
        return base.reshape(list(1, base.shape[0], 1));
    }
    if nd == 2 {
        return base.reshape(list(base.shape[0], base.shape[1], 1));
    }
    return base;
}

/// Flatten any array-like into a 1-D NDArray.
fn as_flat(v) {
    let base = asarray(v, null);
    return base.flatten();
}
