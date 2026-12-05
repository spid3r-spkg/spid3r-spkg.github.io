// core.mt — NDArray: landlord's multidimensional array engine.
//
// An NDArray stores a flat, row-major list of scalars plus a shape vector and
// a dtype tag ("float", "int" or "bool"). Everything else in the package
// (ops, linalg, stats, manip, numerics, dataframe) is built on this layout,
// mirroring numpy's ndarray model:
//
//   let a = ll.array(list(list(1, 2), list(3, 4)));   // 2x3? no — 2x2
//   ll.get2(a, 1, 0);                                  // -> 3
//   let b = a.reshape(list(4));
//
// Storage is row-major: element (i, j) lives at data[i * ncols + j].
//
// Only numeric dtypes are supported here — text belongs to Series/DataFrame
// (see dataframe.mt), exactly like numpy keeps strings in np.char/pandas.

import "format" as fmt;

public const LL_VERSION: string = "0.6.0";
public const PI: float = 3.14159265358979323846264338327950288;
public const TAU: float = 6.28318530717958647692528676655900577;
public const E: float = 2.71828182845904523536028747135266250;

// ---------------------------------------------------------------------------
// NDArray class
// ---------------------------------------------------------------------------

public class NDArray {
    public let shape: list;     // dimension sizes, e.g. list(2, 3)
    public let data: list;      // flat row-major element storage
    public let dtype: string;   // storage kind: "float" | "int" | "bool"
    public let dname: string;   // numpy dtype name ("uint8", "float32", ...) or null

    fn new(shape: list, data: list, dtype: string, dname = null) {
        self.shape = shape;
        self.data = data;
        self.dtype = dtype;
        self.dname = dname;
    }

    /// numpy-style dtype name: "float64" when no narrower type was requested.
    public fn dtype_name(self) -> string {
        return dtype_of(self);
    }

    /// Total element count.
    public fn size(self) -> int {
        let n = 1;
        let i = 0;
        while i < len(self.shape) {
            n *= self.shape[i];
            i += 1;
        }
        return n;
    }

    /// Number of dimensions.
    public fn ndim(self) -> int {
        return len(self.shape);
    }

    /// Row-major strides (in elements, not bytes).
    public fn strides(self) -> list {
        return compute_strides(self.shape);
    }

    /// The single element of a size-1 array.
    public fn item(self) {
        if self.size() != 1 {
            throw "item(): array has " + string(self.size()) + " elements (need exactly 1)";
        }
        return self.data[0];
    }

    /// Read an element by multi-index (negative indices wrap per axis).
    public fn at(self, idx: list) {
        return array_at(self, idx);
    }

    /// Write an element by multi-index (negative indices wrap per axis).
    public fn set_at(self, idx: list, v) {
        array_set(self, idx, v);
    }

    /// Fill every element with v (in place).
    public fn fill(self, v) {
        let coerced = coerce_one(v, self.dtype);
        let i = 0;
        while i < len(self.data) {
            self.data[i] = coerced;
            i += 1;
        }
    }

    /// Reshape into a new array (total size must match).
    public fn reshape(self, shape: list) {
        return array_reshape(self, shape);
    }

    /// Flatten to a fresh 1-D copy.
    public fn flatten(self) {
        return new NDArray(list(len(self.data)), copy_list(self.data), self.dtype, self.dname);
    }

    /// 2-D transpose (rows <-> columns). General axis permutation: manip.transpose.
    public fn transpose(self) {
        return array_transpose2(self);
    }

    /// Deep copy.
    public fn copy(self) {
        return new NDArray(copy_list(self.shape), copy_list(self.data), self.dtype, self.dname);
    }

    /// Nested-list rendering of the values.
    public fn to_list(self) {
        return array_to_list(self);
    }

    /// True for 1-D arrays.
    public fn is_vector(self) -> bool {
        return len(self.shape) == 1;
    }

    /// True for 2-D arrays.
    public fn is_matrix(self) -> bool {
        return len(self.shape) == 2;
    }

    /// numpy-style pretty printing with ellipsis for large arrays.
    public fn str(self, precision: int = 4) -> string {
        return array_str(self, precision);
    }
}

// ---------------------------------------------------------------------------
// type detection & low-level helpers
// ---------------------------------------------------------------------------

/// True when x is an NDArray instance.
///
/// Spid3r 1.5.5 changed `type_of(instance)` to return the class name instead
/// of the generic `"instance"`, which makes this check exact — and cheaper
/// than the old duck-typing probe, which cost one exception per scalar.
public fn is_array(x) -> bool {
    return type_of(x) == "NDArray";
}

/// Row-major strides for a shape.
public fn compute_strides(shape: list) -> list {
    let nd = len(shape);
    let strides = list();
    let i = 0;
    while i < nd {
        strides.push(0);
        i += 1;
    }
    let acc = 1;
    let k = nd - 1;
    while k >= 0 {
        strides[k] = acc;
        acc *= shape[k];
        k -= 1;
    }
    return strides;
}

/// Copy a list one element at a time (lists are reference types).
public fn copy_list(xs: list) -> list {
    let out = list();
    let i = 0;
    while i < len(xs) {
        out.push(xs[i]);
        i += 1;
    }
    return out;
}

/// Coerce one scalar into the target dtype ("float"/"int"/"bool").
public fn coerce_one(v, dtype: string) {
    if v == null {
        throw "landlord arrays do not accept null elements (use nan() for missing floats)";
    }
    if dtype == "float" {
        let f = to_float_safe(v);
        return f;
    }
    if dtype == "int" {
        try {
            return int(v);
        } catch (_e) {
            throw "cannot coerce value into int dtype: " + string(v);
        }
    }
    if dtype == "bool" {
        return truthy(v);
    }
    throw "unknown dtype: " + dtype;
}

/// float() that never throws (nan() on failure).
public fn to_float_safe(v) -> float {
    if v == null {
        return nan();
    }
    if v == true {
        return 1.0;
    }
    if v == false {
        return 0.0;
    }
    try {
        return float(v);
    } catch (_e) {
        return nan();
    }
}

/// Spid3r truthiness that never throws.
public fn truthy(v) -> bool {
    if v == null {
        return false;
    }
    if v == true {
        return true;
    }
    if v == false {
        return false;
    }
    try {
        if type_of(v) == "string" {
            return len(v) > 0;
        }
        return float(v) != 0.0;
    } catch (_e) {
        return false;
    }
}

// ---------------------------------------------------------------------------
// constructors
// ---------------------------------------------------------------------------

/// Create an NDArray from (possibly nested) lists.
///
/// dtype: optional "float" / "int" / "bool" override. When omitted the dtype
/// is inferred: any float -> "float", else all bool -> "bool", else "int".
/// Strings and nulls are rejected (use DataFrame for text).
public fn array(xs, dtype) {
    let shape = list();
    if not infer_shape(xs, shape, 0) {
        throw "array(): input is not rectangular (all rows at each level must have equal length)";
    }
    let info = infer_dtype(xs);
    if info == "mixed" {
        throw "array(): cannot mix strings with numeric elements";
    }
    let chosen = info;
    if chosen == "empty" {
        chosen = "float";
    }
    let canon = default_name(chosen);
    if dtype != null {
        canon = resolve_dtype(dtype);
    }
    let kind = storage_kind(canon);
    let flat = list();
    flatten_into(xs, flat, kind);
    let out = new NDArray(shape, flat, kind, canon);
    if canon != default_name(kind) {
        return astype(out, canon);
    }
    return out;
}

/// Infer the rectangular shape of nested lists into `out`.
fn infer_shape(xs, out: list, depth: int) -> bool {
    if not is_list_val(xs) {
        return true;
    }
    if len(out) <= depth {
        out.push(len(xs));
    } else {
        if out[depth] != len(xs) {
            return false;
        }
    }
    if len(xs) == 0 {
        return true;
    }
    let i = 0;
    while i < len(xs) {
        if not infer_shape(xs[i], out, depth + 1) {
            return false;
        }
        i += 1;
    }
    return true;
}

fn is_list_val(x) -> bool {
    return type_of(x) == "list";
}

/// Infer dtype from leaf values: "float" | "int" | "bool" | "mixed" | "empty".
fn infer_dtype(xs) -> string {
    let saw_float = false;
    let saw_int = false;
    let saw_bool = false;
    let saw_bad = false;
    let n = scan_leaves(xs);
    let i = 0;
    while i < len(n) {
        let v = n[i];
        let t = type_of(v);
        if t == "float" {
            saw_float = true;
        } elif t == "int" {
            saw_int = true;
        } elif t == "bool" {
            saw_bool = true;
        } elif t == "null" {
            saw_bad = true;
        } else {
            saw_bad = true;
        }
        i += 1;
    }
    if saw_bad {
        return "mixed";
    }
    if len(n) == 0 {
        return "empty";
    }
    if saw_float {
        return "float";
    }
    if saw_int {
        return "int";
    }
    if saw_bool {
        return "bool";
    }
    return "empty";
}

/// Collect leaf scalars of nested lists (shallow scan, no deep copies).
fn scan_leaves(xs) -> list {
    let out = list();
    collect_leaves(xs, out);
    return out;
}

fn collect_leaves(xs, out: list) {
    if not is_list_val(xs) {
        out.push(xs);
        return;
    }
    let i = 0;
    while i < len(xs) {
        collect_leaves(xs[i], out);
        i += 1;
    }
}

/// Flatten nested lists into `out`, coercing every element to `dtype`.
fn flatten_into(xs, out: list, dtype: string) {
    if not is_list_val(xs) {
        out.push(coerce_one(xs, dtype));
        return;
    }
    let i = 0;
    while i < len(xs) {
        flatten_into(xs[i], out, dtype);
        i += 1;
    }
}

/// Array of zeros with the given shape (shape: list of ints, e.g. list(2, 3)).
public fn zeros(shape: list) {
    return filled(shape, 0.0, "float");
}

/// Array of ones with the given shape.
public fn ones(shape: list) {
    return filled(shape, 1.0, "float");
}

/// Array filled with a constant value.
public fn full(shape: list, v, dtype: string = "float") {
    return filled(shape, v, dtype);
}

fn filled(shape: list, v, dtype: string) {
    let total = 1;
    let i = 0;
    while i < len(shape) {
        if shape[i] < 0 {
            throw "zeros(): negative dimension in shape";
        }
        total *= shape[i];
        i += 1;
    }
    let coerced = coerce_one(v, dtype);
    let data = list();
    i = 0;
    while i < total {
        data.push(coerced);
        i += 1;
    }
    return new NDArray(copy_list(shape), data, dtype);
}

/// Square (or rectangular) identity matrix.
public fn eye(n: int, m) {
    let cols = n;
    if m != null {
        cols = m;
    }
    let data = list();
    let zero = 0.0;
    let one = 1.0;
    let i = 0;
    while i < n {
        let j = 0;
        while j < cols {
            if i == j {
                data.push(one);
            } else {
                data.push(zero);
            }
            j += 1;
        }
        i += 1;
    }
    return new NDArray(list(n, cols), data, "float");
}

/// Half-open range [start, stop) with a step. All-int inputs yield an int
/// array; any float input yields a float array. The float path follows numpy:
/// the length is ceil((stop - start) / step) and element i is start + i*step,
/// so rounding of the step never shifts the endpoint semantics.
public fn arange(start, stop, step) {
    let s = step;
    if s == null {
        s = 1;
    }
    if s == 0 {
        throw "arange(): step must not be zero";
    }
    let all_int = type_of(start) == "int" and type_of(stop) == "int" and type_of(s) == "int";
    let data = list();
    if all_int {
        // exact integer arithmetic: accumulation and ceil agree
        if s > 0 {
            let v = start;
            while v < stop {
                data.push(v);
                v += s;
            }
        } else {
            let v = start;
            while v > stop {
                data.push(v);
                v += s;
            }
        }
    } else {
        // numpy float semantics, matching its arange fill loop bit for bit:
        // the length is ceil((stop - start) / step) using the original step,
        // element 1 is start + step, and elements i >= 2 are
        // start + i*delta where delta = (start + step) - start (the
        // reconstructed spacing numpy derives from its first two samples)
        let sf = float(s);
        let v0 = float(start);
        let n = int(ceil((float(stop) - v0) / sf));
        if n > 0 {
            data.push(v0);
        }
        if n > 1 {
            data.push(v0 + sf);
        }
        let delta = (v0 + sf) - v0;
        let i = 2;
        while i < n {
            data.push(v0 + float(i) * delta);
            i += 1;
        }
    }
    let dt = "float";
    if all_int {
        dt = "int";
    }
    return new NDArray(list(len(data)), data, dt);
}

/// `num` evenly spaced samples over [start, stop] (endpoint included by
/// default). Always produces a float array.
public fn linspace(start: float, stop: float, num: int, endpoint: bool = true) {
    if num < 0 {
        throw "linspace(): num must be >= 0";
    }
    let data = list();
    if num == 0 {
        return new NDArray(list(0), data, "float");
    }
    if num == 1 {
        data.push(float(start));
        return new NDArray(list(1), data, "float");
    }
    let step = 0.0;
    if endpoint {
        step = (stop - start) / float(num - 1);
    } else {
        step = (stop - start) / float(num);
    }
    let i = 0;
    while i < num {
        if endpoint and i == num - 1 {
            // numpy pins the final sample to `stop` exactly, avoiding the
            // last-ulp drift of start + step*(num-1)
            data.push(stop);
        } else {
            data.push(start + step * float(i));
        }
        i += 1;
    }
    return new NDArray(list(num), data, "float");
}

/// log-spaced samples over [start, stop] in log10 space (numpy logspace).
public fn logspace(start: float, stop: float, num: int, endpoint: bool = true) {
    let pows = linspace(start, stop, num, endpoint);
    let data = list();
    let i = 0;
    while i < len(pows.data) {
        data.push(pow(10.0, pows.data[i]));
        i += 1;
    }
    return new NDArray(list(len(data)), data, "float");
}

/// zeros with the shape and dtype of `a`.
public fn zeros_like(a) {
    check_array("zeros_like", a);
    return filled(a.shape, 0, a.dtype);
}

/// ones with the shape and dtype of `a`.
public fn ones_like(a) {
    check_array("ones_like", a);
    return filled(a.shape, 1, a.dtype);
}

/// constant-filled with the shape and dtype of `a`.
public fn full_like(a, v) {
    check_array("full_like", a);
    return filled(a.shape, v, a.dtype);
}

/// Deep copy of an array.
public fn copy(a) {
    check_array("copy", a);
    return a.copy();
}

/// Change the dtype of an array.
///
/// Accepts every numpy dtype name landlord knows (bool, int8..int64,
/// uint8..uint64, float16/32/64) plus the aliases in `resolve_dtype`.
/// float->int truncates toward zero, anything->bool uses nonzero truthiness,
/// and integer narrowing wraps two's-complement exactly like numpy's unsafe
/// cast (`astype(uint8)` maps 300 to 44, -1 to 255).
public fn astype(a, dtype: string) {
    check_array("astype", a);
    let canon = resolve_dtype(dtype);
    if canon == dtype_of(a) {
        return a.copy();
    }
    let kind = storage_kind(canon);
    let data = list();
    let i = 0;
    while i < len(a.data) {
        data.push(cast_scalar(a.data[i], canon, kind));
        i += 1;
    }
    return new NDArray(copy_list(a.shape), data, kind, canon);
}

/// One scalar through a dtype conversion.
fn cast_scalar(v, canon: string, kind: string) {
    if kind == "bool" {
        return truthy(v);
    }
    if kind == "int" {
        let iv = 0;
        try {
            iv = int(v);
        } catch (_e) {
            iv = 0;
        }
        if canon == "int64" {
            return iv;
        }
        return wrap_int(iv, dtype_bits(canon), canon[0] != "u");
    }
    let f = to_float_safe(v);
    if canon == "float32" {
        return bits_float32(float32_bits(f));
    }
    if canon == "float16" {
        return round_f16(f);
    }
    return f;
}

/// Round to the nearest float16-representable value (10-bit mantissa,
/// 5-bit exponent). Written out because the runtime has no f16 primitive.
fn round_f16(x: float) -> float {
    if is_nan(x) {
        return x;
    }
    if is_inf(x) {
        return x;
    }
    if x == 0.0 {
        return x;
    }
    let neg = x < 0.0;
    let ax = abs(x);
    if ax > 65504.0 {
        if neg {
            return -inf();
        }
        return inf();
    }
    let out = 0.0;
    if ax < 6.103515625e-05 {
        // subnormal: quantize to 2^-24
        let step = 5.960464477539063e-08;
        out = round(ax / step) * step;
    } else {
        let e = floor(ln(ax) / ln(2.0));
        let step = pow(2.0, e - 10.0);
        out = round(ax / step) * step;
    }
    if neg {
        return -out;
    }
    return out;
}

// ---------------------------------------------------------------------------
// indexing
// ---------------------------------------------------------------------------

fn check_array(who: string, a) {
    if not is_array(a) {
        throw who + ": expected an NDArray, got " + type_name_of(a);
    }
}

fn type_name_of(x) -> string {
    let t = type_of(x);
    if t == "null" {
        return "null";
    }
    return t;
}

/// Normalized (non-negative) index list + bounds validation.
fn norm_indices(a, idx: list) -> list {
    let nd = len(a.shape);
    if len(idx) != nd {
        throw "index expects " + string(nd) + " indices, got " + string(len(idx));
    }
    let out = list();
    let i = 0;
    while i < nd {
        let ix = idx[i];
        if type_of(ix) != "int" {
            throw "index expects integer indices, got " + type_of(ix);
        }
        let dim = a.shape[i];
        let v = ix;
        if v < 0 {
            v += dim;
        }
        if v < 0 {
            throw "index " + string(ix) + " is out of bounds for axis " + string(i) + " with size " + string(dim);
        }
        if v >= dim {
            throw "index " + string(ix) + " is out of bounds for axis " + string(i) + " with size " + string(dim);
        }
        out.push(v);
        i += 1;
    }
    return out;
}

/// Read an element by multi-index.
public fn array_at(a, idx: list) {
    check_array("at", a);
    let norm = norm_indices(a, idx);
    let strides = compute_strides(a.shape);
    return a.data[ravel_index(norm, strides)];
}

/// Write an element by multi-index.
public fn array_set(a, idx: list, v) {
    check_array("set", a);
    let norm = norm_indices(a, idx);
    let strides = compute_strides(a.shape);
    a.data[ravel_index(norm, strides)] = coerce_one(v, a.dtype);
}

/// 1-D element read (negative index wraps).
public fn get1(a, i: int) {
    check_array("get1", a);
    if len(a.shape) != 1 {
        throw "get1(): array is not 1-D (shape has " + string(len(a.shape)) + " dimensions)";
    }
    let n = a.shape[0];
    let v = i;
    if v < 0 {
        v += n;
    }
    if v < 0 {
        throw "get1(): index out of bounds (" + string(i) + " of " + string(n) + ")";
    }
    if v >= n {
        throw "get1(): index out of bounds (" + string(i) + " of " + string(n) + ")";
    }
    return a.data[v];
}

/// 1-D element write (negative index wraps).
public fn set1(a, i: int, v) {
    check_array("set1", a);
    if len(a.shape) != 1 {
        throw "set1(): array is not 1-D";
    }
    let n = a.shape[0];
    let w = i;
    if w < 0 {
        w += n;
    }
    if w < 0 {
        throw "set1(): index out of bounds";
    }
    if w >= n {
        throw "set1(): index out of bounds";
    }
    a.data[w] = coerce_one(v, a.dtype);
}

/// 2-D element read.
public fn get2(a, i: int, j: int) {
    return array_at(a, list(i, j));
}

/// 2-D element write.
public fn set2(a, i: int, j: int, v) {
    array_set(a, list(i, j), v);
}

/// Copy row `i` of a 2-D array as a fresh 1-D array.
public fn row(a, i: int) {
    check_array("row", a);
    if len(a.shape) != 2 {
        throw "row(): array is not 2-D";
    }
    let cols = a.shape[1];
    let base = i * cols;
    let data = list();
    let j = 0;
    while j < cols {
        data.push(a.data[base + j]);
        j += 1;
    }
    return new NDArray(list(cols), data, a.dtype);
}

/// Copy column `j` of a 2-D array as a fresh 1-D array.
public fn col(a, j: int) {
    check_array("col", a);
    if len(a.shape) != 2 {
        throw "col(): array is not 2-D";
    }
    let rows_n = a.shape[0];
    let cols = a.shape[1];
    if j < 0 {
        j += cols;
    }
    if j < 0 {
        throw "col(): index out of bounds";
    }
    if j >= cols {
        throw "col(): index out of bounds";
    }
    let data = list();
    let i = 0;
    while i < rows_n {
        data.push(a.data[i * cols + j]);
        i += 1;
    }
    return new NDArray(list(rows_n), data, a.dtype);
}

fn ravel_index(idx: list, strides: list) -> int {
    let off = 0;
    let i = 0;
    while i < len(idx) {
        off += idx[i] * strides[i];
        i += 1;
    }
    return off;
}

fn array_reshape(a, shape: list) {
    let total = 1;
    let i = 0;
    while i < len(shape) {
        if shape[i] < 0 {
            throw "reshape(): negative dimension";
        }
        total *= shape[i];
        i += 1;
    }
    if total != a.size() {
        throw "reshape(): cannot reshape " + shape_str(a.shape) + " (size " + string(a.size()) + ") into " + shape_str(shape) + " (size " + string(total) + ")";
    }
    return new NDArray(copy_list(shape), copy_list(a.data), a.dtype);
}

fn array_transpose2(a) {
    if len(a.shape) != 2 {
        throw "transpose(): 2-D transpose needs a matrix, got shape " + shape_str(a.shape);
    }
    let rows_n = a.shape[0];
    let cols = a.shape[1];
    let data = list();
    let j = 0;
    while j < cols {
        let i = 0;
        while i < rows_n {
            data.push(a.data[i * cols + j]);
            i += 1;
        }
        j += 1;
    }
    return new NDArray(list(cols, rows_n), data, a.dtype);
}

fn array_to_list(a) {
    if len(a.shape) == 0 {
        return a.data[0];
    }
    return build_nested(a.data, a.shape, 0, 0);
}

// Build nested lists for data[offset ...] at a given nesting depth.
fn build_nested(data: list, shape: list, depth: int, offset: int) {
    if depth == len(shape) - 1 {
        let out = list();
        let i = 0;
        while i < shape[depth] {
            out.push(data[offset + i]);
            i += 1;
        }
        return out;
    }
    let out = list();
    let stride = 1;
    let k = depth + 1;
    while k < len(shape) {
        stride *= shape[k];
        k += 1;
    }
    let i = 0;
    while i < shape[depth] {
        out.push(build_nested(data, shape, depth + 1, offset + i * stride));
        i += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// shape queries & rendering
// ---------------------------------------------------------------------------

/// The shape of an array (fresh copy).
public fn shape_of(a) {
    check_array("shape_of", a);
    return copy_list(a.shape);
}

/// Total element count of an array.
public fn size_of(a) -> int {
    check_array("size_of", a);
    return a.size();
}

/// Number of dimensions of an array.
public fn ndim_of(a) -> int {
    check_array("ndim_of", a);
    return len(a.shape);
}

/// numpy dtype name of an array ("float64" when nothing narrower was asked for).
///
/// Also accepts dtype names and scalars, so `dtype_of("uint8")` and
/// `dtype_of(1.5)` work — the dtype API uses this everywhere.
public fn dtype_of(a) -> string {
    if not is_array(a) {
        let t = type_of(a);
        if t == "float" {
            return "float64";
        }
        if t == "int" {
            return "int64";
        }
        if t == "bool" {
            return "bool";
        }
        return resolve_dtype(a);
    }
    if a.dname != null {
        return a.dname;
    }
    return default_name(a.dtype);
}

/// Public validation helper for sibling modules (throws when not an NDArray).
public fn check_array_pub(who: string, a) {
    check_array(who, a);
}

/// numpy-like dtype promotion: bool -> int -> float.
public fn promote_dt(dt1: string, dt2: string) -> string {
    if dt1 == "float" {
        return "float";
    }
    if dt2 == "float" {
        return "float";
    }
    if dt1 == "int" {
        return "int";
    }
    if dt2 == "int" {
        return "int";
    }
    return "bool";
}

/// True when both arrays have identical shapes.
public fn same_shape(a, b) -> bool {
    if not is_array(a) {
        if not is_array(b) {
            return true;
        }
    }
    if not is_array(a) {
        return false;
    }
    if not is_array(b) {
        return false;
    }
    if len(a.shape) != len(b.shape) {
        return false;
    }
    let i = 0;
    while i < len(a.shape) {
        if a.shape[i] != b.shape[i] {
            return false;
        }
        i += 1;
    }
    return true;
}

/// "(2, 3)" style shape rendering.
public fn shape_str(shape: list) -> string {
    let out = "(";
    let i = 0;
    while i < len(shape) {
        if i > 0 {
            out = out + ", ";
        }
        out = out + string(shape[i]);
        i += 1;
    }
    if len(shape) == 1 {
        out = out + ",";
    }
    return out + ")";
}

// ---------------------------------------------------------------------------
// pretty printing (numpy-style, with ellipsis caps)
// ---------------------------------------------------------------------------

public const PRINT_MAX_ITEMS: int = 40;   // per 1-D display line
public const PRINT_MAX_ROWS: int = 20;    // rows per 2-D block

/// numpy-style array rendering. Floats use `precision` decimals (trailing
/// zeros trimmed to one decimal place), ints render bare, bools as
/// true/false. Large arrays are capped with "..." exactly like numpy.
public fn array_str(a, precision: int = 4) -> string {
    check_array("str", a);
    if a.size() == 0 {
        return "[]";
    }
    if len(a.shape) == 0 {
        return scalar_str(a.data[0], a.dtype, precision);
    }
    let lines = list();
    render_block(a.data, a.shape, 0, 0, a.dtype, precision, 0, lines);
    return lines.join("\n");
}

fn scalar_str(v, dtype: string, precision: int) -> string {
    if dtype == "bool" {
        if truthy(v) {
            return "true";
        }
        return "false";
    }
    if dtype == "int" {
        return string(v);
    }
    return trim_cell(v, precision);
}

fn trim_cell(v: float, precision: int) -> string {
    if is_nan(v) {
        return "nan";
    }
    if v == inf() {
        return "inf";
    }
    if v == -inf() {
        return "-inf";
    }
    return fmt.trim_float(fmt.fmt_float(v, precision));
}

fn spaces(n: int) -> string {
    if n <= 0 {
        return "";
    }
    return fmt.rep(" ", n);
}

// Remove leading spaces from a rendered sub-block's first line so a parent
// block can re-indent it (the sub's own "[" is kept).
fn strip_lead(s: string) -> string {
    let i = 0;
    while i < len(s) {
        if s.slice(i, i + 1) != " " {
            break;
        }
        i += 1;
    }
    return s.slice(i, len(s));
}

// Render the sub-block rooted at (depth, offset). `ind` is the absolute
// column where this block's opening bracket sits. Lines carry their own
// indentation — nothing is re-indented downstream.
fn render_block(data: list, shape: list, depth: int, offset: int, dtype: string, precision: int, ind: int, lines: list) {
    let nd = len(shape);
    if depth == nd - 1 {
        lines.push(spaces(ind) + render_1d(data, shape[depth], offset, dtype, precision, null));
        return;
    }
    // rows of a 2-D block share column widths so cells align vertically
    if depth == nd - 2 {
        let widths = row_widths(data, shape, offset, dtype, precision);
        let k2 = depth + 1;
        let stride2 = shape[depth + 1];
        let dim2 = shape[depth];
        let head2 = 0;
        let tail2 = 0;
        if dim2 > PRINT_MAX_ROWS {
            head2 = PRINT_MAX_ROWS / 2;
            tail2 = PRINT_MAX_ROWS - head2;
        }
        let sub_ind2 = ind + 1;
        let i2 = 0;
        while i2 < dim2 {
            if dim2 > PRINT_MAX_ROWS {
                if i2 == head2 {
                    lines.push(spaces(sub_ind2) + "...");
                    i2 = dim2 - tail2;
                    continue;
                }
            }
            let row_line = strip_lead(render_1d(data, stride2, offset + i2 * stride2, dtype, precision, widths));
            if i2 == 0 {
                lines.push(spaces(ind) + "[" + row_line);
            } else {
                lines.push(spaces(sub_ind2) + row_line);
            }
            i2 += 1;
        }
        let last_i2 = len(lines) - 1;
        lines[last_i2] = lines[last_i2] + "]";
        return;
    }
    let stride = 1;
    let k = depth + 1;
    while k < nd {
        stride *= shape[k];
        k += 1;
    }
    let dim = shape[depth];
    let head = 0;
    let tail = 0;
    if dim > PRINT_MAX_ROWS {
        head = PRINT_MAX_ROWS / 2;
        tail = PRINT_MAX_ROWS - head;
    }
    let sub_ind = ind + 1;
    let i = 0;
    while i < dim {
        if dim > PRINT_MAX_ROWS {
            if i == head {
                lines.push(spaces(sub_ind) + "...");
                i = dim - tail;
                continue;
            }
        }
        let sub = list();
        render_block(data, shape, depth + 1, offset + i * stride, dtype, precision, sub_ind, sub);
        if i == 0 {
            // this block's "[" opens right before the sub-block's own "["
            lines.push(spaces(ind) + "[" + strip_lead(sub[0]));
        } else {
            // subsequent elements sit at the sub-element column, re-indented
            lines.push(spaces(sub_ind) + strip_lead(sub[0]));
        }
        let j = 1;
        while j < len(sub) {
            lines.push(sub[j]);
            j += 1;
        }
        i += 1;
    }
    // close this block's bracket on the final rendered line
    let last_i = len(lines) - 1;
    lines[last_i] = lines[last_i] + "]";
}

// Number of leading/trailing cells shown when a row exceeds PRINT_MAX_ITEMS.
fn display_head(n: int) -> int {
    if n > PRINT_MAX_ITEMS {
        return PRINT_MAX_ITEMS / 2;
    }
    return n;
}

fn display_tail(n: int) -> int {
    if n > PRINT_MAX_ITEMS {
        return PRINT_MAX_ITEMS - PRINT_MAX_ITEMS / 2;
    }
    return 0;
}

// Collect the display cells of one row: scalar strings plus a "..." marker
// in the middle when the row is capped.
fn row_cells(data: list, n: int, offset: int, dtype: string, precision: int) -> list {
    let head = display_head(n);
    let tail = display_tail(n);
    let cells = list();
    let i = 0;
    while i < n {
        if n > PRINT_MAX_ITEMS {
            if i == head {
                cells.push("...");
                i = n - tail;
                continue;
            }
        }
        cells.push(scalar_str(data[offset + i], dtype, precision));
        i += 1;
    }
    return cells;
}

// Column widths (over shown cells) for a 2-D block so all rows align.
fn row_widths(data: list, shape: list, base: int, dtype: string, precision: int) -> list {
    let n = shape[len(shape) - 1];
    let rows_n = shape[len(shape) - 2];
    let widths = list();
    let r = 0;
    while r < rows_n {
        let cells = row_cells(data, n, base + r * n, dtype, precision);
        let c = 0;
        while c < len(cells) {
            let w = len(cells[c]);
            if c >= len(widths) {
                widths.push(w);
            } else {
                if w > widths[c] {
                    widths[c] = w;
                }
            }
            c += 1;
        }
        r += 1;
    }
    return widths;
}

// Render one row (last axis) with pre-computed cell widths (null = local).
fn render_1d(data: list, n: int, offset: int, dtype: string, precision: int, widths) -> string {
    let cells = row_cells(data, n, offset, dtype, precision);
    let widths_local = widths;
    if widths_local == null {
        widths_local = list();
        let c = 0;
        while c < len(cells) {
            widths_local.push(len(cells[c]));
            c += 1;
        }
    }
    let out = "[";
    let c = 0;
    while c < len(cells) {
        if c > 0 {
            out = out + ", ";
        }
        out = out + fmt.pad_l(cells[c], widths_local[c]);
        c += 1;
    }
    return out + "]";
}

// ---------------------------------------------------------------------------
// dtype introspection
// ---------------------------------------------------------------------------

/// Canonical numpy dtype name for an alias or short code.
///
/// Aliases: float->float64, int->int64, double->float64, single->float32,
/// half->float16, byte/ubyte/short/ushort/intc/uintc/longlong/ulonglong,
/// bool_/b1, and the one-letter codes i1..i8/u1..u8/f2/f4/f8.
/// Throws on anything landlord does not implement.
public fn resolve_dtype(name) -> string {
    let n = string(name);
    if n == "bool" {
        return "bool";
    }
    if n == "bool_" {
        return "bool";
    }
    if n == "b1" {
        return "bool";
    }
    if n == "float" {
        return "float64";
    }
    if n == "int" {
        return "int64";
    }
    if n == "double" {
        return "float64";
    }
    if n == "float_" {
        return "float64";
    }
    if n == "single" {
        return "float32";
    }
    if n == "half" {
        return "float16";
    }
    if n == "byte" {
        return "int8";
    }
    if n == "ubyte" {
        return "uint8";
    }
    if n == "short" {
        return "int16";
    }
    if n == "ushort" {
        return "uint16";
    }
    if n == "intc" {
        return "int32";
    }
    if n == "uintc" {
        return "uint32";
    }
    if n == "longlong" {
        return "int64";
    }
    if n == "ulonglong" {
        return "uint64";
    }
    if n == "i1" {
        return "int8";
    }
    if n == "i2" {
        return "int16";
    }
    if n == "i4" {
        return "int32";
    }
    if n == "i8" {
        return "int64";
    }
    if n == "u1" {
        return "uint8";
    }
    if n == "u2" {
        return "uint16";
    }
    if n == "u4" {
        return "uint32";
    }
    if n == "u8" {
        return "uint64";
    }
    if n == "f2" {
        return "float16";
    }
    if n == "f4" {
        return "float32";
    }
    if n == "f8" {
        return "float64";
    }
    if dtype_kind(n) == "?" {
        throw "unknown dtype '" + n + "' (known: bool, int8/16/32/64, uint8/16/32/64, float16/32/64)";
    }
    return n;
}

/// "bool" | "int" | "uint" | "float" | "?" for a canonical dtype name.
fn dtype_kind(name: string) -> string {
    if name == "bool" {
        return "bool";
    }
    if name == "int8" {
        return "int";
    }
    if name == "int16" {
        return "int";
    }
    if name == "int32" {
        return "int";
    }
    if name == "int64" {
        return "int";
    }
    if name == "uint8" {
        return "uint";
    }
    if name == "uint16" {
        return "uint";
    }
    if name == "uint32" {
        return "uint";
    }
    if name == "uint64" {
        return "uint";
    }
    if name == "float16" {
        return "float";
    }
    if name == "float32" {
        return "float";
    }
    if name == "float64" {
        return "float";
    }
    return "?";
}

/// Storage kind ("float"/"int"/"bool") used by NDArray.dtype.
fn storage_kind(canon: string) -> string {
    let k = dtype_kind(canon);
    if k == "uint" {
        return "int";
    }
    return k;
}

/// Default numpy name for a storage kind.
fn default_name(kind: string) -> string {
    if kind == "int" {
        return "int64";
    }
    if kind == "bool" {
        return "bool";
    }
    return "float64";
}

/// Bit width of a canonical dtype.
public fn dtype_bits(name: string) -> int {
    let n = resolve_dtype(name);
    if n == "bool" {
        return 8;
    }
    if n == "int8" {
        return 8;
    }
    if n == "int16" {
        return 16;
    }
    if n == "int32" {
        return 32;
    }
    if n == "int64" {
        return 64;
    }
    if n == "uint8" {
        return 8;
    }
    if n == "uint16" {
        return 16;
    }
    if n == "uint32" {
        return 32;
    }
    if n == "uint64" {
        return 64;
    }
    if n == "float16" {
        return 16;
    }
    if n == "float32" {
        return 32;
    }
    return 64;
}

/// Two's-complement wrap of an int into a `bits`-wide signed/unsigned range.
public fn wrap_int(v: int, bits: int, signed: bool) -> int {
    if bits >= 64 {
        return v;
    }
    let span = shl(1, bits);
    let r = v % span;
    if r < 0 {
        r += span;
    }
    if signed {
        let half = span / 2;
        if r >= half {
            r -= span;
        }
    }
    return r;
}

/// Full description of a dtype: name, kind, bits, itemsize, signed and limits.
public fn dtype_info(dtype = null) -> map {
    let d = dtype;
    if d == null {
        d = "float64";
    }
    let canon = resolve_dtype(d);
    let kind = dtype_kind(canon);
    let bits = dtype_bits(canon);
    let signed = kind == "int";
    let lo = 0;
    let hi = 0;
    if kind == "bool" {
        lo = 0;
        hi = 1;
    } elif kind == "float" {
        if canon == "float16" {
            lo = -65504.0;
            hi = 65504.0;
        } elif canon == "float32" {
            lo = -3.4028234663852886e38;
            hi = 3.4028234663852886e38;
        } else {
            lo = -1.7976931348623157e308;
            hi = 1.7976931348623157e308;
        }
    } elif signed {
        if bits >= 64 {
            lo = -9223372036854775807 - 1;
            hi = 9223372036854775807;
        } else {
            let span = shl(1, bits - 1);
            lo = -span;
            hi = span - 1;
        }
    } else {
        if bits >= 64 {
            // int64 cannot hold 2^64-1; report the exact float value instead
            hi = 1.8446744073709552e19;
        } else {
            hi = shl(1, bits) - 1;
        }
    }
    return map(
        "name", canon,
        "kind", kind,
        "bits", bits,
        "itemsize", bits / 8,
        "signed", signed,
        "min", lo,
        "max", hi
    );
}

/// Machine limits for a floating-point dtype (numpy finfo).
public fn finfo(dtype = null) {
    let d = dtype;
    if d == null {
        d = "float";
    }
    let canon = resolve_dtype(d);
    if dtype_kind(canon) != "float" {
        throw "finfo: " + canon + " is not a floating-point dtype";
    }
    if canon == "float16" {
        return map(
            "dtype", canon,
            "bits", 16,
            "eps", 0.0009765625,
            "max", 65504.0,
            "min", -65504.0,
            "tiny", 6.103515625e-05
        );
    }
    if canon == "float32" {
        return map(
            "dtype", canon,
            "bits", 32,
            "eps", 1.1920928955078125e-07,
            "max", 3.4028234663852886e38,
            "min", -3.4028234663852886e38,
            "tiny", 1.1754943508222875e-38
        );
    }
    return map(
        "dtype", "float64",
        "bits", 64,
        "eps", 2.220446049250313e-16,
        "max", 1.7976931348623157e308,
        "min", -1.7976931348623157e308,
        "tiny", 2.2250738585072014e-308
    );
}

/// Machine limits for an integer dtype (numpy iinfo).
public fn iinfo(dtype = null) {
    let d = dtype;
    if d == null {
        d = "int";
    }
    let canon = resolve_dtype(d);
    let kind = dtype_kind(canon);
    if kind == "bool" {
        return map("dtype", "bool", "bits", 8, "min", 0, "max", 1);
    }
    if kind == "float" {
        throw "iinfo: " + canon + " is not an integer dtype";
    }
    let info = dtype_info(canon);
    return map(
        "dtype", canon,
        "bits", info["bits"],
        "min", info["min"],
        "max", info["max"]
    );
}

// Relative order used by promotion: narrower integer kinds first.
fn dtype_rank(dtype: string) -> int {
    let n = resolve_dtype(dtype);
    if n == "bool" {
        return 0;
    }
    if n == "int8" {
        return 1;
    }
    if n == "uint8" {
        return 2;
    }
    if n == "int16" {
        return 3;
    }
    if n == "uint16" {
        return 4;
    }
    if n == "int32" {
        return 5;
    }
    if n == "uint32" {
        return 6;
    }
    if n == "int64" {
        return 7;
    }
    if n == "uint64" {
        return 8;
    }
    if n == "float16" {
        return 9;
    }
    if n == "float32" {
        return 10;
    }
    return 11;
}

/// numpy promote_types: the smallest dtype that holds both operands.
public fn promote_types(t1, t2) -> string {
    let a = resolve_dtype(t1);
    let b = resolve_dtype(t2);
    if a == b {
        return a;
    }
    let ka = dtype_kind(a);
    let kb = dtype_kind(b);
    if ka == "bool" {
        return b;
    }
    if kb == "bool" {
        return a;
    }
    if ka == "float" {
        if kb == "float" {
            if dtype_bits(a) >= dtype_bits(b) {
                return a;
            }
            return b;
        }
        // int/uint + float: float32 only when the integer fits its mantissa
        if a == "float64" {
            return "float64";
        }
        if a == "float32" {
            if dtype_bits(b) >= 32 {
                return "float64";
            }
            return "float32";
        }
        if dtype_bits(b) >= 16 {
            return "float32";
        }
        return "float16";
    }
    if kb == "float" {
        return promote_types(b, a);
    }
    // both integer kinds
    let ba = dtype_bits(a);
    let bb = dtype_bits(b);
    if ka == kb {
        if ba >= bb {
            return a;
        }
        return b;
    }
    // signed vs unsigned: keep the signed value representable
    let signed_bits = ba;
    let unsigned_bits = bb;
    if ka == "uint" {
        signed_bits = bb;
        unsigned_bits = ba;
    }
    if signed_bits > unsigned_bits {
        return "int" + string(signed_bits);
    }
    if unsigned_bits == 64 {
        return "float64";
    }
    return "int" + string(unsigned_bits * 2);
}

/// The dtype that results from combining two arrays or dtype names.
public fn result_type(a, b) {
    return promote_types(dtype_of(a), dtype_of(b));
}

/// True when values of `a` can be cast to dtype `b` under `casting`.
///
/// casting: "safe" (default) | "same_kind" | "unsafe" | "no" | "equiv"
public fn can_cast(a, b, casting: string = "safe") -> bool {
    let from = dtype_of(a);
    let to = dtype_of(b);
    if casting == "no" {
        return from == to;
    }
    if casting == "equiv" {
        return from == to;
    }
    if casting == "unsafe" {
        return true;
    }
    if from == to {
        return true;
    }
    let kf = dtype_kind(from);
    let kt = dtype_kind(to);
    if casting == "same_kind" {
        if kt == "bool" {
            return kf == "bool";
        }
        if kf == "bool" {
            return true;
        }
        if kf == "float" {
            return kt == "float";
        }
        // int/uint -> float is same-kind in numpy; int <-> uint is not
        if kt == "float" {
            return true;
        }
        return kf == kt;
    }
    // safe
    if kt == "bool" {
        return false;
    }
    if kf == "bool" {
        return true;
    }
    let bf = dtype_bits(from);
    let bt = dtype_bits(to);
    if kf == "float" {
        if kt == "float" {
            return bt >= bf;
        }
        return false;
    }
    if kt == "float" {
        if bt == 64 {
            return true;
        }
        if bt == 32 {
            return bf <= 16;
        }
        return bf <= 8;
    }
    // integer -> integer
    if kf == kt {
        return bt >= bf;
    }
    if kf == "uint" {
        if kt == "int" {
            return bt > bf;
        }
        return false;
    }
    // signed -> unsigned needs room for the sign bit
    return bt > bf;
}
