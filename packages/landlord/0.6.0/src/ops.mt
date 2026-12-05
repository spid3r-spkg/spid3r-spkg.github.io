// ops.mt — vectorized elementwise operations with numpy-style broadcasting.
//
// Every function accepts (array, array), (array, scalar) or (scalar, array).
// Scalars broadcast as 0-d arrays; shapes align on the right (numpy rules).
// Division is IEEE-faithful: x/0 -> inf/-inf/nan instead of a crash, because
// the Spid3r `/` operator throws on zero divisors.
//
// Hot paths avoid per-element closure calls: operations are selected with
// integer op-codes and dispatched inside tight while loops.

import "core" as core;
import "mathf" as mf;
import { NDArray } from "core";

// op codes for the binary engine
const OP_ADD: int = 1;
const OP_SUB: int = 2;
const OP_MUL: int = 3;
const OP_DIV: int = 4;
const OP_POW: int = 5;
const OP_MOD: int = 6;
const OP_FLOORDIV: int = 7;
const OP_MAX: int = 8;
const OP_MIN: int = 9;
const OP_HYPOT: int = 10;
const OP_ATAN2: int = 11;
const OP_EQ: int = 12;
const OP_NE: int = 13;
const OP_LT: int = 14;
const OP_LE: int = 15;
const OP_GT: int = 16;
const OP_GE: int = 17;
const OP_LAND: int = 18;
const OP_LOR: int = 19;
const OP_LXOR: int = 20;

// ---------------------------------------------------------------------------
// dtype promotion
// ---------------------------------------------------------------------------

/// numpy-like arithmetic promotion (delegates to core.promote_dt).
public fn promote(dt1: string, dt2: string) -> string {
    return core.promote_dt(dt1, dt2);
}

fn dtype_of_scalar(v) -> string {
    let t = type_of(v);
    if t == "float" {
        return "float";
    }
    if t == "int" {
        return "int";
    }
    if t == "bool" {
        return "bool";
    }
    return "float";
}

// ---------------------------------------------------------------------------
// broadcasting
// ---------------------------------------------------------------------------

/// numpy broadcast shape of two shapes (right-aligned, size-1 dims stretch).
/// Throws when the shapes are incompatible.
public fn broadcast_shapes(s1: list, s2: list) -> list {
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
            throw "broadcast: shapes " + core.shape_str(s1) + " and " + core.shape_str(s2) + " are incompatible";
        }
        k += 1;
    }
    return out;
}

// Strides of an array re-expressed for a broadcast output shape: dimensions
// that are stretched (size 1 against a larger target) get stride 0.
fn broadcast_strides(strides: list, old_shape: list, out_shape: list) -> list {
    let n_old = len(old_shape);
    let n_out = len(out_shape);
    let out = list();
    let k = 0;
    while k < n_out {
        let i_old = n_old - n_out + k;
        if i_old < 0 {
            out.push(0);
        } else {
            if old_shape[i_old] == 1 {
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

fn total_size(shape: list) -> int {
    let n = 1;
    let i = 0;
    while i < len(shape) {
        n *= shape[i];
        i += 1;
    }
    return n;
}

// Wrap a scalar operand as a 0-d array so both operands share one code path.
fn as_array(x) {
    if core.is_array(x) {
        return x;
    }
    return core.array(x, null);
}

// ---------------------------------------------------------------------------
// binary elementwise engine
// ---------------------------------------------------------------------------

fn apply2(code: int, x, y) {
    if code == OP_ADD {
        return x + y;
    }
    if code == OP_SUB {
        return x - y;
    }
    if code == OP_MUL {
        return x * y;
    }
    if code == OP_DIV {
        return div_ieee(x, y);
    }
    if code == OP_POW {
        return pow_vals(x, y);
    }
    if code == OP_MOD {
        return mod_vals(x, y);
    }
    if code == OP_FLOORDIV {
        return floordiv_vals(x, y);
    }
    if code == OP_MAX {
        if x >= y {
            return x;
        }
        return y;
    }
    if code == OP_MIN {
        if x <= y {
            return x;
        }
        return y;
    }
    if code == OP_HYPOT {
        let xf = core.to_float_safe(x);
        let yf = core.to_float_safe(y);
        return mf.m_sqrt(xf * xf + yf * yf);
    }
    if code == OP_ATAN2 {
        return atan2(core.to_float_safe(x), core.to_float_safe(y));
    }
    if code == OP_EQ {
        return x == y;
    }
    if code == OP_NE {
        return x != y;
    }
    if code == OP_LT {
        return x < y;
    }
    if code == OP_LE {
        return x <= y;
    }
    if code == OP_GT {
        return x > y;
    }
    if code == OP_GE {
        return x >= y;
    }
    if code == OP_LAND {
        return core.truthy(x) and core.truthy(y);
    }
    if code == OP_LOR {
        return core.truthy(x) or core.truthy(y);
    }
    if code == OP_LXOR {
        let a1 = core.truthy(x);
        let b1 = core.truthy(y);
        if a1 == b1 {
            return false;
        }
        return true;
    }
    throw "internal: unknown binary op code " + string(code);
}

/// IEEE division: guard the zero divisor (Spid3r's `/` throws on 0/0).
public fn div_ieee(x, y) -> float {
    let xf = core.to_float_safe(x);
    let yf = core.to_float_safe(y);
    if yf == 0.0 {
        if xf == 0.0 {
            return nan();
        }
        if xf > 0.0 {
            return inf();
        }
        return -inf();
    }
    return xf / yf;
}

fn pow_vals(x, y) {
    // int ** non-negative int stays int (like numpy)
    if type_of(x) == "int" {
        if type_of(y) == "int" {
            if y >= 0 {
                let acc = 1;
                let k = 0;
                while k < y {
                    acc *= x;
                    k += 1;
                }
                return acc;
            }
        }
    }
    return mf.m_pow(core.to_float_safe(x), core.to_float_safe(y));
}

fn mod_vals(x, y) {
    // float modulo never throws; int modulo by zero is a hard error
    if type_of(x) == "int" {
        if type_of(y) == "int" {
            if y == 0 {
                throw "modulo by zero";
            }
            // numpy.mod is floor-based: the result carries the sign of the
            // divisor, not of the dividend (that would be fmod). The runtime's
            // `%` truncates, so shift the remainder into the divisor's half.
            let r = x % y;
            if r != 0 {
                if (r < 0) != (y < 0) {
                    r += y;
                }
            }
            return r;
        }
    }
    let xf = core.to_float_safe(x);
    let yf = core.to_float_safe(y);
    if yf == 0.0 {
        return nan();
    }
    return xf - yf * mf.m_floor(xf / yf);
}

fn floordiv_vals(x, y) {
    if type_of(x) == "int" {
        if type_of(y) == "int" {
            if y == 0 {
                throw "floor division by zero";
            }
            let q = x / y;
            let r = x % y;
            if r != 0 {
                let neg_mix = false;
                if x < 0 {
                    if y > 0 {
                        neg_mix = true;
                    }
                }
                if y < 0 {
                    if x > 0 {
                        neg_mix = true;
                    }
                }
                if neg_mix {
                    q -= 1;
                }
            }
            return q;
        }
    }
    let q2 = div_ieee(x, y);
    return floor(q2);
}

fn out_dtype_for(code: int, dt1: string, dt2: string) -> string {
    if code == OP_DIV {
        return "float";
    }
    if code >= OP_EQ {
        if code <= OP_LXOR {
            return "bool";
        }
    }
    if code == OP_HYPOT {
        return "float";
    }
    if code == OP_ATAN2 {
        return "float";
    }
    return promote(dt1, dt2);
}

// Spid3r bools are strictly typed (bool + int throws, bool < bool throws),
// so arithmetic and ordered comparisons on bool arrays go through int.
// bool == bool and the truthiness-based logical ops work natively.
// Mutates nothing — astype returns fresh arrays.
fn coerce_bool_side(x, other, code: int) {
    if x.dtype != "bool" {
        return x;
    }
    if code >= OP_LAND {
        return x;
    }
    if code >= OP_LT {
        if code <= OP_GE {
            return core.astype(x, "int");
        }
    }
    if other.dtype == "bool" {
        // == / != between two bool arrays work natively
        if code == OP_EQ {
            return x;
        }
        if code == OP_NE {
            return x;
        }
    }
    return core.astype(x, "int");
}

// The general broadcast engine: odometer walk over the output shape.
fn binop_arrays(a, b, code: int) {
    let out_shape = broadcast_shapes(a.shape, b.shape);
    let total = total_size(out_shape);
    let sa = broadcast_strides(core.compute_strides(a.shape), a.shape, out_shape);
    let sb = broadcast_strides(core.compute_strides(b.shape), b.shape, out_shape);
    let nd = len(out_shape);
    let idx = list();
    let i = 0;
    while i < nd {
        idx.push(0);
        i += 1;
    }
    let dt_out = out_dtype_for(code, a.dtype, b.dtype);
    let data = list();
    let flat = 0;
    while flat < total {
        let off_a = 0;
        let off_b = 0;
        let k = 0;
        while k < nd {
            off_a += idx[k] * sa[k];
            off_b += idx[k] * sb[k];
            k += 1;
        }
        data.push(apply2(code, a.data[off_a], b.data[off_b]));
        // odometer increment (last axis fastest)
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
    return new NDArray(out_shape, data, dt_out);
}

fn binop(a, b, code: int) {
    let aa = as_array(a);
    let bb = as_array(b);
    aa = coerce_bool_side(aa, bb, code);
    bb = coerce_bool_side(bb, aa, code);
    if len(aa.shape) == 1 {
        if len(bb.shape) == 1 {
            if aa.shape[0] == bb.shape[0] {
                return binop_1d(aa, bb, code);
            }
        }
    }
    // identical shapes never need strides or an odometer: walk the buffers
    if core.same_shape(aa, bb) {
        return binop_flat(aa, bb, code);
    }
    return binop_arrays(aa, bb, code);
}

// Same-shape fast path: output element i is f(a[i], b[i]) for every ndim.
fn binop_flat(a, b, code: int) {
    let n = len(a.data);
    let dt_out = out_dtype_for(code, a.dtype, b.dtype);
    let data = list();
    let i = 0;
    while i < n {
        data.push(apply2(code, a.data[i], b.data[i]));
        i += 1;
    }
    return new NDArray(core.copy_list(a.shape), data, dt_out);
}

// Same-length 1-D fast path.
fn binop_1d(a, b, code: int) {
    let n = len(a.data);
    let dt_out = out_dtype_for(code, a.dtype, b.dtype);
    let data = list();
    let i = 0;
    while i < n {
        data.push(apply2(code, a.data[i], b.data[i]));
        i += 1;
    }
    return new NDArray(list(n), data, dt_out);
}

// ---------------------------------------------------------------------------
// public binary operations
// ---------------------------------------------------------------------------

/// Elementwise a + b (broadcasting).
public fn add(a, b) {
    return binop(a, b, OP_ADD);
}

/// Elementwise a - b.
public fn subtract(a, b) {
    return binop(a, b, OP_SUB);
}

/// Elementwise a * b.
public fn multiply(a, b) {
    return binop(a, b, OP_MUL);
}

/// Elementwise a / b — always float, IEEE semantics on zero divisors.
public fn divide(a, b) {
    return binop(a, b, OP_DIV);
}

/// Elementwise a ** b (int ** non-negative int stays int).
public fn power(a, b) {
    return binop(a, b, OP_POW);
}

/// Elementwise a % b (float mod by zero -> nan, int mod by zero throws).
public fn modulo(a, b) {
    return binop(a, b, OP_MOD);
}

/// Elementwise floor division (rounds toward -inf, unlike int truncation).
public fn floor_divide(a, b) {
    return binop(a, b, OP_FLOORDIV);
}

/// Elementwise maximum.
public fn maximum(a, b) {
    return binop(a, b, OP_MAX);
}

/// Elementwise minimum.
public fn minimum(a, b) {
    return binop(a, b, OP_MIN);
}

/// Elementwise hypotenuse sqrt(x^2 + y^2).
public fn hypot(a, b) {
    return binop(a, b, OP_HYPOT);
}

/// Elementwise atan2(y, x) with the argument order (y, x).
public fn arctan2(a, b) {
    return binop(a, b, OP_ATAN2);
}

/// Elementwise equality -> bool array.
public fn equal(a, b) {
    return binop(a, b, OP_EQ);
}

/// Elementwise inequality -> bool array.
public fn not_equal(a, b) {
    return binop(a, b, OP_NE);
}

/// Elementwise a < b -> bool array.
public fn less(a, b) {
    return binop(a, b, OP_LT);
}

/// Elementwise a <= b -> bool array.
public fn less_equal(a, b) {
    return binop(a, b, OP_LE);
}

/// Elementwise a > b -> bool array.
public fn greater(a, b) {
    return binop(a, b, OP_GT);
}

/// Elementwise a >= b -> bool array.
public fn greater_equal(a, b) {
    return binop(a, b, OP_GE);
}

/// Elementwise logical AND (truthiness) -> bool array.
public fn logical_and(a, b) {
    return binop(a, b, OP_LAND);
}

/// Elementwise logical OR -> bool array.
public fn logical_or(a, b) {
    return binop(a, b, OP_LOR);
}

/// Elementwise logical XOR -> bool array.
public fn logical_xor(a, b) {
    return binop(a, b, OP_LXOR);
}

// ---------------------------------------------------------------------------
// unary engine
// ---------------------------------------------------------------------------

fn apply1(code: int, x, arg) {
    if code == 1 {
        return -x;
    }
    if code == 2 {
        let f = core.to_float_safe(x);
        return mf.m_abs(f);
    }
    if code == 3 {
        return mf.m_sqrt(core.to_float_safe(x));
    }
    if code == 4 {
        return mf.m_exp(core.to_float_safe(x));
    }
    if code == 5 {
        return mf.m_ln(core.to_float_safe(x));
    }
    if code == 6 {
        return mf.m_log2(core.to_float_safe(x));
    }
    if code == 7 {
        return mf.m_log10(core.to_float_safe(x));
    }
    if code == 8 {
        return mf.m_sin(core.to_float_safe(x));
    }
    if code == 9 {
        return mf.m_cos(core.to_float_safe(x));
    }
    if code == 10 {
        return mf.m_tan(core.to_float_safe(x));
    }
    if code == 11 {
        return asin(core.to_float_safe(x));
    }
    if code == 12 {
        return acos(core.to_float_safe(x));
    }
    if code == 13 {
        return atan(core.to_float_safe(x));
    }
    if code == 14 {
        return sinh_vals(core.to_float_safe(x));
    }
    if code == 15 {
        return cosh_vals(core.to_float_safe(x));
    }
    if code == 16 {
        return tanh_vals(core.to_float_safe(x));
    }
    if code == 17 {
        return mf.m_floor(core.to_float_safe(x));
    }
    if code == 18 {
        return mf.m_ceil(core.to_float_safe(x));
    }
    if code == 19 {
        return trunc_vals(x);
    }
    if code == 20 {
        return round_to_vals(x, arg);
    }
    if code == 21 {
        return sign_vals(x);
    }
    if code == 22 {
        let f = core.to_float_safe(x);
        if f == 0.0 {
            return nan();
        }
        return 1.0 / f;
    }
    if code == 23 {
        return x * x;
    }
    if code == 24 {
        return x * x * x;
    }
    if code == 25 {
        return cbrt_vals(x);
    }
    if code == 26 {
        return mf.m_exp2(core.to_float_safe(x));
    }
    if code == 27 {
        let f = core.to_float_safe(x);
        return exp(f) - 1.0;
    }
    if code == 28 {
        let f = core.to_float_safe(x);
        return mf.m_ln(f + 1.0);
    }
    if code == 29 {
        // U_RAD2DEG
        return core.to_float_safe(x) * (180.0 / core.PI);
    }
    if code == 30 {
        // U_DEG2RAD
        return core.to_float_safe(x) * (core.PI / 180.0);
    }
    if code == 31 {
        let f = core.to_float_safe(x);
        return is_nan(f);
    }
    if code == 32 {
        let f = core.to_float_safe(x);
        if f == inf() {
            return true;
        }
        if f == -inf() {
            return true;
        }
        return false;
    }
    if code == 33 {
        let f = core.to_float_safe(x);
        if is_nan(f) {
            return false;
        }
        if f == inf() {
            return false;
        }
        if f == -inf() {
            return false;
        }
        return true;
    }
    if code == 34 {
        return not core.truthy(x);
    }
    if code == 35 {
        // clip: arg = list(lo, hi)
        let lo = arg[0];
        let hi = arg[1];
        if x < lo {
            return lo;
        }
        if x > hi {
            return hi;
        }
        return x;
    }
    if code == 36 {
        return expm1_alt(core.to_float_safe(x));
    }
    if code == 37 {
        return x;
    }
    throw "internal: unknown unary op code " + string(code);
}

fn ln_vals(x) -> float {
    return ln(core.to_float_safe(x));
}

fn trunc_vals(x) -> float {
    return float(int(core.to_float_safe(x)));
}

/// Scalar round-half-to-even (banker's rounding), matching numpy's `rint`.
/// The builtin `round` is shadowed by the array-level round() in this module,
/// so rounding is done explicitly from floor/ceil.
fn round_scalar(f: float) -> float {
    let fl = mf.m_floor(f);
    let frac = f - fl;
    if frac < 0.5 {
        return fl;
    }
    if frac > 0.5 {
        return fl + 1.0;
    }
    // exact tie: prefer the even neighbour
    if fl == mf.m_floor(fl / 2.0) * 2.0 {
        return fl;
    }
    return fl + 1.0;
}

fn round_to_vals(x, digits) -> float {
    let f = core.to_float_safe(x);
    if is_nan(f) {
        return f;
    }
    if f == inf() {
        return f;
    }
    if f == -inf() {
        return f;
    }
    let d = digits;
    if d == null {
        d = 0;
    }
    if d == 0 {
        return round_scalar(f);
    }
    let scale = mf.m_pow(10.0, float(d));
    return round_scalar(f * scale) / scale;
}

fn sign_vals(x) {
    if type_of(x) == "bool" {
        if core.truthy(x) {
            return true;
        }
        return false;
    }
    let f = core.to_float_safe(x);
    if is_nan(f) {
        return f;
    }
    if f > 0.0 {
        return 1.0;
    }
    if f < 0.0 {
        return -1.0;
    }
    return 0.0;
}

fn cbrt_vals(x) -> float {
    let f = core.to_float_safe(x);
    let a = mf.m_abs(f);
    let r = mf.m_pow(a, 1.0 / 3.0);
    if f < 0.0 {
        return -r;
    }
    return r;
}

fn expm1_alt(x: float) -> float {
    // more accurate exp(x)-1 for small |x|
    if mf.m_abs(x) < 1.0e-5 {
        return x + x * x / 2.0;
    }
    return mf.m_exp(x) - 1.0;
}

/// sinh with overflow guards (exp saturates to inf naturally, but huge
/// intermediate exp values are avoided for large |x|).
fn sinh_vals(x: float) -> float {
    if x > 710.0 {
        return inf();
    }
    if x < -710.0 {
        return -inf();
    }
    let ex = mf.m_exp(x);
    return (ex - mf.m_exp(-x)) / 2.0;
}

fn cosh_vals(x: float) -> float {
    if x > 710.0 {
        return inf();
    }
    if x < -710.0 {
        return inf();
    }
    let ex = mf.m_exp(x);
    return (ex + mf.m_exp(-x)) / 2.0;
}

fn tanh_vals(x: float) -> float {
    if x > 20.0 {
        return 1.0;
    }
    if x < -20.0 {
        return -1.0;
    }
    let t = mf.m_exp(2.0 * x);
    return (t - 1.0) / (t + 1.0);
}

// unary op codes
const U_NEG: int = 1;
const U_ABS: int = 2;
const U_SQRT: int = 3;
const U_EXP: int = 4;
const U_LN: int = 5;
const U_LOG2: int = 6;
const U_LOG10: int = 7;
const U_SIN: int = 8;
const U_COS: int = 9;
const U_TAN: int = 10;
const U_ASIN: int = 11;
const U_ACOS: int = 12;
const U_ATAN: int = 13;
const U_SINH: int = 14;
const U_COSH: int = 15;
const U_TANH: int = 16;
const U_FLOOR: int = 17;
const U_CEIL: int = 18;
const U_TRUNC: int = 19;
const U_ROUND: int = 20;
const U_SIGN: int = 21;
const U_RECIP: int = 22;
const U_SQUARE: int = 23;
const U_CUBE: int = 24;
const U_CBRT: int = 25;
const U_EXP2: int = 26;
const U_EXPM1: int = 27;
const U_LOG1P: int = 28;
const U_RAD2DEG: int = 29;
const U_DEG2RAD: int = 30;
const U_ISNAN: int = 31;
const U_ISINF: int = 32;
const U_ISFINITE: int = 33;
const U_LNOT: int = 34;
const U_CLIP: int = 35;
const U_EXPM1_ACC: int = 36;
const U_ID: int = 37;

fn unary_out_dtype(code: int, dt: string) -> string {
    if code == U_NEG {
        return dt;
    }
    if code == U_ABS {
        return dt;
    }
    if code == U_SIGN {
        return dt;
    }
    if code == U_SQUARE {
        return dt;
    }
    if code == U_CUBE {
        return dt;
    }
    if code == U_ISNAN {
        return "bool";
    }
    if code == U_ISINF {
        return "bool";
    }
    if code == U_ISFINITE {
        return "bool";
    }
    if code == U_LNOT {
        return "bool";
    }
    if code == U_CLIP {
        return dt;
    }
    return "float";
}

fn unop_engine(a, code: int, arg) {
    let aa = a;
    // dtype-preserving numeric ops need ints when the array holds bools
    // (Spid3r cannot negate/compare bool values)
    if aa.dtype == "bool" {
        let numeric_op = false;
        if code == U_NEG {
            numeric_op = true;
        }
        if code == U_ABS {
            numeric_op = true;
        }
        if code == U_SIGN {
            numeric_op = true;
        }
        if code == U_SQUARE {
            numeric_op = true;
        }
        if code == U_CUBE {
            numeric_op = true;
        }
        if code == U_CLIP {
            numeric_op = true;
        }
        if numeric_op {
            aa = core.astype(aa, "int");
        }
    }
    let dt_out = unary_out_dtype(code, aa.dtype);
    let data = list();
    let i = 0;
    while i < len(aa.data) {
        data.push(apply1(code, aa.data[i], arg));
        i += 1;
    }
    return new NDArray(core.copy_list(aa.shape), data, dt_out);
}

fn unop(x, code: int, arg) {
    let a = as_array(x);
    return unop_engine(a, code, arg);
}

// ---------------------------------------------------------------------------
// public unary operations
// ---------------------------------------------------------------------------

/// Elementwise negation (dtype preserved).
public fn negative(a) {
    return unop(a, U_NEG, null);
}

/// Elementwise identity (returns a copy with values unchanged).
public fn positive(a) {
    return unop(a, U_ID, null);
}

/// Elementwise absolute value (dtype preserved).
public fn abs(a) {
    return unop(a, U_ABS, null);
}

/// Alias of abs().
public fn fabs(a) {
    return unop(a, U_ABS, null);
}

/// Elementwise square root -> float array.
public fn sqrt(a) {
    return unop(a, U_SQRT, null);
}

/// Elementwise e**x.
public fn exp(a) {
    return unop(a, U_EXP, null);
}

/// Elementwise 2**x.
public fn exp2(a) {
    return unop(a, U_EXP2, null);
}

/// Elementwise exp(x) - 1 (accurate for small x).
public fn expm1(a) {
    return unop(a, U_EXPM1_ACC, null);
}

/// Elementwise natural logarithm.
public fn ln(a) {
    return unop(a, U_LN, null);
}

/// Alias of ln().
public fn log(a) {
    return unop(a, U_LN, null);
}

/// Elementwise base-2 logarithm.
public fn log2(a) {
    return unop(a, U_LOG2, null);
}

/// Elementwise base-10 logarithm.
public fn log10(a) {
    return unop(a, U_LOG10, null);
}

/// Elementwise ln(1 + x) (accurate for small x).
public fn log1p(a) {
    return unop(a, U_LOG1P, null);
}

/// Elementwise sine.
public fn sin(a) {
    return unop(a, U_SIN, null);
}

/// Elementwise cosine.
public fn cos(a) {
    return unop(a, U_COS, null);
}

/// Elementwise tangent.
public fn tan(a) {
    return unop(a, U_TAN, null);
}

/// Elementwise arcsine.
public fn arcsin(a) {
    return unop(a, U_ASIN, null);
}

/// Elementwise arccosine.
public fn arccos(a) {
    return unop(a, U_ACOS, null);
}

/// Elementwise arctangent.
public fn arctan(a) {
    return unop(a, U_ATAN, null);
}

/// Elementwise hyperbolic sine.
public fn sinh(a) {
    return unop(a, U_SINH, null);
}

/// Elementwise hyperbolic cosine.
public fn cosh(a) {
    return unop(a, U_COSH, null);
}

/// Elementwise hyperbolic tangent.
public fn tanh(a) {
    return unop(a, U_TANH, null);
}

/// Elementwise floor -> float array.
public fn floor(a) {
    return unop(a, U_FLOOR, null);
}

/// Elementwise ceiling -> float array.
public fn ceil(a) {
    return unop(a, U_CEIL, null);
}

/// Elementwise truncation toward zero -> float array.
public fn trunc(a) {
    return unop(a, U_TRUNC, null);
}

/// Elementwise round; `digits` decimals (default: nearest integer).
public fn round(a, digits) {
    let d = digits;
    if d == null {
        d = 0;
    }
    return unop(a, U_ROUND, d);
}

/// Elementwise sign (-1 / 0 / 1, dtype preserved).
public fn sign(a) {
    return unop(a, U_SIGN, null);
}

/// Elementwise 1/x (0 -> nan).
public fn reciprocal(a) {
    return unop(a, U_RECIP, null);
}

/// Elementwise x**2 (dtype preserved).
public fn square(a) {
    return unop(a, U_SQUARE, null);
}

/// Elementwise x**3 (dtype preserved).
public fn cube(a) {
    return unop(a, U_CUBE, null);
}

/// Elementwise cube root.
public fn cbrt(a) {
    return unop(a, U_CBRT, null);
}

/// Elementwise radians -> degrees.
public fn degrees(a) {
    return unop(a, U_RAD2DEG, null);
}

/// Elementwise degrees -> radians.
public fn radians(a) {
    return unop(a, U_DEG2RAD, null);
}

/// Elementwise NaN test -> bool array.
public fn isnan(a) {
    return unop(a, U_ISNAN, null);
}

/// Elementwise infinity test -> bool array.
public fn isinf(a) {
    return unop(a, U_ISINF, null);
}

/// Elementwise finite test -> bool array.
public fn isfinite(a) {
    return unop(a, U_ISFINITE, null);
}

/// Elementwise logical NOT -> bool array.
public fn logical_not(a) {
    return unop(a, U_LNOT, null);
}

/// Elementwise clamp into [lo, hi] (dtype preserved).
public fn clip(a, lo, hi) {
    core.check_array_pub("clip", a);
    // array bounds broadcast like maximum/minimum; scalar bounds keep the
    // single-pass fast path
    let lo_arr = core.is_array(lo);
    let hi_arr = core.is_array(hi);
    if lo_arr or hi_arr {
        let out = a;
        if lo_arr {
            out = binop(out, lo, OP_MAX);
        } elif lo != null {
            out = binop(out, lo, OP_MAX);
        }
        if hi_arr {
            out = binop(out, hi, OP_MIN);
        } elif hi != null {
            out = binop(out, hi, OP_MIN);
        }
        return out;
    }
    return unop(a, U_CLIP, list(lo, hi));
}

/// Elementwise choice from the first condition that is true.
/// condlist and choicelist are parallel lists of arrays; `default` fills the
/// rest. This is numpy.select.
public fn select(condlist: list, choicelist: list, default = 0.0) {
    if len(condlist) == 0 {
        throw "select: need at least one condition";
    }
    if len(condlist) != len(choicelist) {
        throw "select: condlist and choicelist must be the same length";
    }
    let first = as_array(condlist[0]);
    let n = first.size();
    let k = 0;
    while k < len(condlist) {
        let c = as_array(condlist[k]);
        if c.size() != n {
            throw "select: every condition must have the same size";
        }
        let ch = as_array(choicelist[k]);
        if ch.size() != 1 {
            if ch.size() != n {
                throw "select: choice " + string(k) + " has the wrong size";
            }
        }
        k += 1;
    }
    let data = list();
    let i = 0;
    while i < n {
        let v = default;
        let taken = false;
        k = 0;
        while k < len(condlist) {
            let c = as_array(condlist[k]);
            if not taken {
                if core.truthy(c.data[i]) {
                    let ch = as_array(choicelist[k]);
                    if ch.size() == 1 {
                        v = ch.data[0];
                    } else {
                        v = ch.data[i];
                    }
                    taken = true;
                }
            }
            k += 1;
        }
        data.push(v);
        i += 1;
    }
    let dt = "float";
    if type_of(default) == "int" {
        dt = "int";
    }
    if type_of(default) == "bool" {
        dt = "bool";
    }
    return new NDArray(core.copy_list(first.shape), data, dt);
}

/// Apply a different function (or constant) per region, first match wins.
/// This is numpy.piecewise; the callbacks take a scalar and return a scalar.
public fn piecewise(a, condlist: list, funclist: list) {
    core.check_array_pub("piecewise", a);
    if len(condlist) != len(funclist) {
        throw "piecewise: condlist and funclist must be the same length";
    }
    let data = list();
    let i = 0;
    while i < len(a.data) {
        let v = a.data[i];
        let k = 0;
        while k < len(condlist) {
            let c = as_array(condlist[k]);
            if core.truthy(c.data[i]) {
                let f = funclist[k];
                if type_of(f) == "function" {
                    v = f(v);
                } else {
                    v = f;
                }
                break;
            }
            k += 1;
        }
        data.push(v);
        i += 1;
    }
    return new NDArray(core.copy_list(a.shape), data, "float");
}

/// Apply a function to every element (numpy vectorize). The callback takes
/// one scalar and returns a scalar; the output dtype is inferred from the
/// results (float/int/bool).
public fn map_fn(a, fn_1) {
    let data = list();
    let saw_float = false;
    let saw_bool = false;
    let saw_int = false;
    let i = 0;
    while i < len(a.data) {
        let r = fn_1(a.data[i]);
        let t = type_of(r);
        if t == "float" {
            saw_float = true;
        } elif t == "int" {
            saw_int = true;
        } elif t == "bool" {
            saw_bool = true;
        } else {
            throw "map_fn(): callback must return numeric or bool values";
        }
        data.push(r);
        i += 1;
    }
    let dt = "float";
    if saw_float {
        dt = "float";
    } elif saw_int {
        dt = "int";
    } elif saw_bool {
        dt = "bool";
    }
    return new NDArray(core.copy_list(a.shape), data, dt);
}

// ---------------------------------------------------------------------------
// reductions over truthiness
// ---------------------------------------------------------------------------

/// True when every element is truthy.
public fn all(a) -> bool {
    let x = as_array(a);
    let i = 0;
    while i < len(x.data) {
        if not core.truthy(x.data[i]) {
            return false;
        }
        i += 1;
    }
    return true;
}

/// True when at least one element is truthy.
public fn any(a) -> bool {
    let x = as_array(a);
    let i = 0;
    while i < len(x.data) {
        if core.truthy(x.data[i]) {
            return true;
        }
        i += 1;
    }
    return false;
}

/// Number of truthy elements.
public fn count_true(a) -> int {
    let x = as_array(a);
    let n = 0;
    let i = 0;
    while i < len(x.data) {
        if core.truthy(x.data[i]) {
            n += 1;
        }
        i += 1;
    }
    return n;
}

/// Elementwise x == scalar/allclose helpers live in numerics.mt (allclose).
