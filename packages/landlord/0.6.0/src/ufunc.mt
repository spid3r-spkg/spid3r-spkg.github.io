// ufunc.mt — the remaining universal-function surface.
//
// ops.mt already provides the elementwise engine (add, multiply, sqrt, exp,
// comparisons, clip, select ...). What numpy exposes on top of that engine is
// the *method* layer — reduce, accumulate, outer, at — plus a handful of
// decomposing ufuncs that return more than one output (frexp, modf, divmod).
// That is what this module adds:
//
//   frexp / ldexp      split a float into mantissa and exponent
//   modf / divmod      split into integer and fractional / quotient parts
//   fmax / fmin        NaN-ignoring maximum and minimum
//   ufunc_reduce       fold along an axis with a named binary op
//   ufunc_accumulate   running fold (cumsum/cumprod/cummax/cummin)
//   ufunc_outer        outer product under any binary op
//   ufunc_at           in-place indexed update under any binary op
//
// The named ops are: add, subtract, multiply, divide, maximum, minimum,
// logical_and, logical_or, logical_xor, hypot.

import "core" as core;
import "ops" as ops;
import "indexing" as ix;
import { NDArray } from "core";

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Array view of any array-like value (scalars become 0-d arrays).
fn to_array(v) {
    if core.is_array(v) {
        return v;
    }
    return core.array(v, null);
}

// ---------------------------------------------------------------------------
// decomposing ufuncs
// ---------------------------------------------------------------------------

/// Split every element into mantissa and exponent: x = m * 2**e, 0.5<=|m|<1.
public fn frexp(a) {
    core.check_array_pub("frexp", a);
    let mant = list();
    let expo = list();
    let i = 0;
    while i < len(a.data) {
        let x = core.to_float_safe(a.data[i]);
        if x == 0.0 or is_nan(x) or is_inf(x) {
            mant.push(x);
            expo.push(0);
        } else {
            let ax = abs(x);
            let e = int(floor(ln(ax) / ln(2.0))) + 1;
            let m = x / pow(2.0, float(e));
            // guard the exact powers of two against log rounding
            if abs(m) >= 1.0 {
                m = m / 2.0;
                e += 1;
            } elif abs(m) < 0.5 {
                m = m * 2.0;
                e -= 1;
            }
            mant.push(m);
            expo.push(e);
        }
        i += 1;
    }
    return map(
        "mantissa", new NDArray(core.copy_list(a.shape), mant, "float", "float64"),
        "exponent", new NDArray(core.copy_list(a.shape), expo, "int", "int64")
    );
}

/// Multiply by 2**exponent elementwise (inverse of frexp).
public fn ldexp(a, exponent) {
    core.check_array_pub("ldexp", a);
    let ex = exponent;
    if not core.is_array(ex) {
        ex = core.array(list(list(ex)), "int");
    }
    let data = list();
    let i = 0;
    while i < len(a.data) {
        let e = core.to_float_safe(ex.data[i % ex.size()]);
        data.push(core.to_float_safe(a.data[i]) * pow(2.0, e));
        i += 1;
    }
    return new NDArray(core.copy_list(a.shape), data, "float", "float64");
}

/// Split every element into fractional and integral parts (both keep the sign).
public fn modf(a) {
    core.check_array_pub("modf", a);
    let frac = list();
    let whole = list();
    let i = 0;
    while i < len(a.data) {
        let x = core.to_float_safe(a.data[i]);
        let t = 0.0;
        if is_nan(x) or is_inf(x) {
            t = x;
        } else {
            t = float(int(x));
        }
        whole.push(t);
        frac.push(x - t);
        i += 1;
    }
    return map(
        "fractional", new NDArray(core.copy_list(a.shape), frac, "float", "float64"),
        "integral", new NDArray(core.copy_list(a.shape), whole, "float", "float64")
    );
}

/// Elementwise floor-division and remainder, both in one pass (numpy divmod).
public fn divmod(a, b) {
    let left = to_array(a);
    let right = to_array(b);
    let shape = ops.broadcast_shapes(left.shape, right.shape);
    let l = broadcast_values(left, shape);
    let r = broadcast_values(right, shape);
    let quot = list();
    let rem = list();
    let i = 0;
    while i < len(l) {
        let d = r[i];
        if d == 0.0 {
            quot.push(nan());
            rem.push(nan());
        } else {
            let q = floor(l[i] / d);
            quot.push(q);
            rem.push(l[i] - q * d);
        }
        i += 1;
    }
    return map(
        "quotient", new NDArray(core.copy_list(shape), quot, "float", "float64"),
        "remainder", new NDArray(core.copy_list(shape), rem, "float", "float64")
    );
}

// Flatten an array broadcast to `shape` into a plain float list.
fn broadcast_values(a, shape: list) -> list {
    let b = a;
    if b.shape != shape {
        b = ix.broadcast_to(a, shape);
    }
    let out = list();
    let i = 0;
    while i < len(b.data) {
        out.push(core.to_float_safe(b.data[i]));
        i += 1;
    }
    return out;
}

/// Elementwise maximum that ignores NaNs (returns the other operand).
public fn fmax(a, b) {
    return nan_aware(a, b, true);
}

/// Elementwise minimum that ignores NaNs (returns the other operand).
public fn fmin(a, b) {
    return nan_aware(a, b, false);
}

fn nan_aware(a, b, want_max: bool) {
    let left = to_array(a);
    let right = to_array(b);
    let shape = ops.broadcast_shapes(left.shape, right.shape);
    let l = broadcast_values(left, shape);
    let r = broadcast_values(right, shape);
    let data = list();
    let i = 0;
    while i < len(l) {
        let x = l[i];
        let y = r[i];
        if is_nan(x) {
            data.push(y);
        } elif is_nan(y) {
            data.push(x);
        } elif want_max {
            if x >= y {
                data.push(x);
            } else {
                data.push(y);
            }
        } else {
            if x <= y {
                data.push(x);
            } else {
                data.push(y);
            }
        }
        i += 1;
    }
    return new NDArray(core.copy_list(shape), data, "float", "float64");
}

// ---------------------------------------------------------------------------
// ufunc methods: reduce / accumulate / outer / at
// ---------------------------------------------------------------------------

/// One step of a named binary op.
fn step(op: string, x, y) {
    if op == "add" {
        return x + y;
    }
    if op == "subtract" {
        return x - y;
    }
    if op == "multiply" {
        return x * y;
    }
    if op == "divide" {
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
    if op == "maximum" {
        if x >= y {
            return x;
        }
        return y;
    }
    if op == "minimum" {
        if x <= y {
            return x;
        }
        return y;
    }
    if op == "logical_and" {
        return core.truthy(x) and core.truthy(y);
    }
    if op == "logical_or" {
        return core.truthy(x) or core.truthy(y);
    }
    if op == "logical_xor" {
        return core.truthy(x) != core.truthy(y);
    }
    if op == "hypot" {
        return hypot(core.to_float_safe(x), core.to_float_safe(y));
    }
    throw "ufunc: unknown op '" + op + "'";
}

fn identity_of(op: string) {
    if op == "add" {
        return 0.0;
    }
    if op == "multiply" {
        return 1.0;
    }
    return null;
}

fn is_logical(op: string) -> bool {
    return op == "logical_and" or op == "logical_or" or op == "logical_xor";
}

fn result_dtype(op: string) -> string {
    if is_logical(op) {
        return "bool";
    }
    return "float";
}

/// Fold `a` with a named binary op (numpy ufunc.reduce).
///
/// axis = null folds the whole array to a scalar, matching landlord's
/// sum/prod/max conventions.
public fn ufunc_reduce(a, op: string, axis = null) {
    core.check_array_pub("ufunc_reduce", a);
    if axis == null {
        if len(a.data) == 0 {
            let id = identity_of(op);
            if id == null {
                throw "ufunc_reduce: zero-size array has no identity for op '" + op + "'";
            }
            return id;
        }
        let acc = a.data[0];
        let i = 1;
        while i < len(a.data) {
            acc = step(op, acc, a.data[i]);
            i += 1;
        }
        return acc;
    }
    let nd = len(a.shape);
    let ax = axis;
    if ax < 0 {
        ax += nd;
    }
    if ax < 0 or ax >= nd {
        throw "ufunc_reduce: axis out of range";
    }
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
    let o = 0;
    while o < outer {
        let j = 0;
        while j < inner {
            let acc = a.data[(o * n) * inner + j];
            let k = 1;
            while k < n {
                acc = step(op, acc, a.data[(o * n + k) * inner + j]);
                k += 1;
            }
            data.push(core.to_float_safe(acc));
            j += 1;
        }
        o += 1;
    }
    let out_shape = list();
    i = 0;
    while i < nd {
        if i != ax {
            out_shape.push(a.shape[i]);
        }
        i += 1;
    }
    return new NDArray(out_shape, data, result_dtype(op));
}

/// Running fold along an axis (numpy ufunc.accumulate); axis null flattens.
public fn ufunc_accumulate(a, op: string, axis = null) {
    core.check_array_pub("ufunc_accumulate", a);
    let flat = a;
    let nd = len(a.shape);
    if axis == null {
        flat = a.flatten();
        let data = list();
        let i = 0;
        let acc = null;
        while i < len(flat.data) {
            if acc == null {
                acc = flat.data[i];
            } else {
                acc = step(op, acc, flat.data[i]);
            }
            data.push(core.to_float_safe(acc));
            i += 1;
        }
        return new NDArray(list(len(data)), data, result_dtype(op));
    }
    let ax = axis;
    if ax < 0 {
        ax += nd;
    }
    if ax < 0 or ax >= nd {
        throw "ufunc_accumulate: axis out of range";
    }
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
            let acc = a.data[(o * n) * inner + j];
            data[(o * n) * inner + j] = acc;
            let k = 1;
            while k < n {
                acc = step(op, acc, a.data[(o * n + k) * inner + j]);
                data[(o * n + k) * inner + j] = core.to_float_safe(acc);
                k += 1;
            }
            j += 1;
        }
        o += 1;
    }
    return new NDArray(core.copy_list(a.shape), data, result_dtype(op));
}

/// Outer product of two 1-D inputs under a named binary op (numpy ufunc.outer).
public fn ufunc_outer(a, b, op: string = "multiply") {
    let x = to_array(a).flatten();
    let y = to_array(b).flatten();
    let data = list();
    let i = 0;
    while i < len(x.data) {
        let j = 0;
        while j < len(y.data) {
            data.push(core.to_float_safe(step(op, x.data[i], y.data[j])));
            j += 1;
        }
        i += 1;
    }
    return new NDArray(list(len(x.data), len(y.data)), data, result_dtype(op));
}

/// In-place indexed update: a[idx] = op(a[idx], values) (numpy ufunc.at).
///
/// Indices are 1-D and may repeat; repeats apply the op in order.
public fn ufunc_at(a, indices, values, op: string = "add") {
    core.check_array_pub("ufunc_at", a);
    let idx = indices;
    if not core.is_array(idx) {
        idx = core.array(idx, "int");
    }
    let vals = values;
    if not core.is_array(vals) {
        vals = core.array(list(list(vals)), null);
    }
    let n = len(a.data);
    let i = 0;
    while i < idx.size() {
        let p = int(idx.data[i]);
        if p < 0 {
            p += n;
        }
        if p < 0 or p >= n {
            throw "ufunc_at: index out of bounds";
        }
        a.data[p] = core.coerce_one(step(op, a.data[p], vals.data[i % vals.size()]), a.dtype);
        i += 1;
    }
    return a;
}
