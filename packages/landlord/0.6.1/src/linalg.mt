// linalg.mt — matrix & vector algebra for landlord.
//
// Dense algorithms implemented directly on the flat row-major storage:
//   * LU decomposition with partial pivoting (det, solve, inv, rank)
//   * Householder QR decomposition
//   * Cholesky factorization (symmetric positive definite)
//   * Jacobi eigenvalue iteration for symmetric matrices
//
// Divisions are always guarded: singular systems raise descriptive errors
// instead of crashing the runtime.

import "core" as core;
import { NDArray } from "core";
import "mathf" as mf;

// ---------------------------------------------------------------------------
// element access helpers (fast paths on flat storage)
// ---------------------------------------------------------------------------

fn mget(a, i: int, j: int) {
    let cols = a.shape[1];
    return a.data[i * cols + j];
}

fn mset(a, i: int, j: int, v) {
    let cols = a.shape[1];
    a.data[i * cols + j] = v;
}

fn check_square(who: string, a) {
    core.check_array_pub(who, a);
    if len(a.shape) != 2 {
        throw who + ": requires a 2-D matrix";
    }
    if a.shape[0] != a.shape[1] {
        throw who + ": requires a square matrix, got " + core.shape_str(a.shape);
    }
}

fn check_matrix(who: string, a) {
    core.check_array_pub(who, a);
    if len(a.shape) != 2 {
        throw who + ": requires a 2-D matrix";
    }
}

// ---------------------------------------------------------------------------
// products
// ---------------------------------------------------------------------------

/// Matrix product (2-D x 2-D), matrix-vector (2-D x 1-D), vector-matrix
/// (1-D x 2-D) or dot product (1-D x 1-D).
public fn matmul(a, b) {
    // batched matmul: (..., n, k) x (..., k, m) -> (..., n, m)
    if len(a.shape) > 2 {
        if len(b.shape) < 2 {
            throw "matmul: batched left operand needs a 2-D right operand";
        }
        let batch = 1;
        let i = 0;
        while i < len(a.shape) - 2 {
            batch *= a.shape[i];
            i += 1;
        }
        let rows = a.shape[len(a.shape) - 2];
        let kdim = a.shape[len(a.shape) - 1];
        let b_rows = b.shape[len(b.shape) - 2];
        let cols = b.shape[len(b.shape) - 1];
        if kdim != b_rows {
            throw "matmul: dimension mismatch " + core.shape_str(a.shape) + " x " + core.shape_str(b.shape);
        }
        let per_a = rows * kdim;
        let per_b = b_rows * cols;
        let per_c = rows * cols;
        let data = list();
        let z = 0;
        while z < batch * per_c {
            data.push(0.0);
            z += 1;
        }
        let bi = 0;
        while bi < batch {
            let aoff = bi * per_a;
            let boff = bi * per_b;
            let coff = bi * per_c;
            let r = 0;
            while r < rows {
                let p = 0;
                while p < kdim {
                    let av = core.to_float_safe(a.data[aoff + r * kdim + p]);
                    if av != 0.0 {
                        let c = 0;
                        while c < cols {
                            data[coff + r * cols + c] += av * core.to_float_safe(b.data[boff + p * cols + c]);
                            c += 1;
                        }
                    }
                    p += 1;
                }
                r += 1;
            }
            bi += 1;
        }
        let out_shape = core.copy_list(a.shape);
        out_shape[len(out_shape) - 1] = cols;
        return new NDArray(out_shape, data, "float");
    }
    core.check_array_pub("matmul", a);
    core.check_array_pub("matmul", b);
    let ra = len(a.shape);
    let rb = len(b.shape);
    if ra == 1 {
        if rb == 1 {
            return dot(a, b);
        }
        if rb == 2 {
            // (n,) x (n, m) -> (m,)
            if a.shape[0] != b.shape[0] {
                throw "matmul: dimension mismatch " + core.shape_str(a.shape) + " x " + core.shape_str(b.shape);
            }
            let m = b.shape[1];
            let data = list();
            let j = 0;
            while j < m {
                let acc = 0.0;
                let i = 0;
                while i < a.shape[0] {
                    acc += core.to_float_safe(a.data[i]) * core.to_float_safe(b.data[i * m + j]);
                    i += 1;
                }
                data.push(acc);
                j += 1;
            }
            return new NDArray(list(m), data, "float");
        }
        throw "matmul: operands must be 1-D or 2-D";
    }
    if ra == 2 {
        if rb == 1 {
            // (n, m) x (m,) -> (n,)
            if a.shape[1] != b.shape[0] {
                throw "matmul: dimension mismatch " + core.shape_str(a.shape) + " x " + core.shape_str(b.shape);
            }
            let n = a.shape[0];
            let mcols = a.shape[1];
            let data = list();
            let i = 0;
            while i < n {
                let acc = 0.0;
                let j = 0;
                while j < mcols {
                    acc += core.to_float_safe(a.data[i * mcols + j]) * core.to_float_safe(b.data[j]);
                    j += 1;
                }
                data.push(acc);
                i += 1;
            }
            return new NDArray(list(n), data, "float");
        }
        if rb == 2 {
            // (n, k) x (k, m) -> (n, m)
            if a.shape[1] != b.shape[0] {
                throw "matmul: dimension mismatch " + core.shape_str(a.shape) + " x " + core.shape_str(b.shape);
            }
            let n = a.shape[0];
            let kdim = a.shape[1];
            let mcols = b.shape[1];
            let data = list();
            let z = 0;
            while z < n * mcols {
                data.push(0.0);
                z += 1;
            }
            // i-k-j ordering: each update is a contiguous row of C, which is
            // far friendlier to the interpreter's list cache than i-j-k.
            let i = 0;
            while i < n {
                let arow = i * kdim;
                let p = 0;
                while p < kdim {
                    let av = core.to_float_safe(a.data[arow + p]);
                    if av != 0.0 {
                        let brow = p * mcols;
                        let crow = i * mcols;
                        let j = 0;
                        while j < mcols {
                            data[crow + j] += av * core.to_float_safe(b.data[brow + j]);
                            j += 1;
                        }
                    }
                    p += 1;
                }
                i += 1;
            }
            return new NDArray(list(n, mcols), data, "float");
        }
        throw "matmul: operands must be 1-D or 2-D";
    }
    throw "matmul: operands must be 1-D or 2-D";
}

/// Dot product with numpy semantics.
///
/// 1-D x 1-D -> scalar, 2-D x 2-D -> matrix, 2-D x 1-D -> 1-D and
/// 1-D x 2-D -> 1-D. Everything except the vector case delegates to
/// `matmul`. The old flattened scalar form is still available as `vdot`
/// (linalgx.mt).
public fn dot(a, b) {
    core.check_array_pub("dot", a);
    core.check_array_pub("dot", b);
    let ra = len(a.shape);
    let rb = len(b.shape);
    if ra == 1 and rb == 1 {
        if a.shape[0] != b.shape[0] {
            throw "dot: vectors must have equal length";
        }
        let acc = 0.0;
        let i = 0;
        while i < a.shape[0] {
            acc += core.to_float_safe(a.data[i]) * core.to_float_safe(b.data[i]);
            i += 1;
        }
        return acc;
    }
    return matmul(a, b);
}

/// Outer product of two 1-D vectors -> matrix (n, m).
public fn outer(a, b) {
    core.check_array_pub("outer", a);
    core.check_array_pub("outer", b);
    if len(a.shape) != 1 {
        if len(b.shape) != 1 {
            throw "outer: requires 1-D vectors";
        }
    }
    if len(a.shape) != 1 {
        throw "outer: requires 1-D vectors";
    }
    if len(b.shape) != 1 {
        throw "outer: requires 1-D vectors";
    }
    let n = a.shape[0];
    let m = b.shape[0];
    let data = list();
    let i = 0;
    while i < n {
        let j = 0;
        while j < m {
            data.push(core.to_float_safe(a.data[i]) * core.to_float_safe(b.data[j]));
            j += 1;
        }
        i += 1;
    }
    return new NDArray(list(n, m), data, "float");
}

/// Cross product of two 3-element vectors.
public fn cross(a, b) {
    core.check_array_pub("cross", a);
    core.check_array_pub("cross", b);
    if a.shape[0] != 3 {
        if b.shape[0] != 3 {
            throw "cross: requires two 3-element vectors";
        }
    }
    if a.shape[0] != 3 {
        throw "cross: requires two 3-element vectors";
    }
    if b.shape[0] != 3 {
        throw "cross: requires two 3-element vectors";
    }
    let a0 = core.to_float_safe(a.data[0]);
    let a1 = core.to_float_safe(a.data[1]);
    let a2 = core.to_float_safe(a.data[2]);
    let b0 = core.to_float_safe(b.data[0]);
    let b1 = core.to_float_safe(b.data[1]);
    let b2 = core.to_float_safe(b.data[2]);
    let data = list(
        a1 * b2 - a2 * b1,
        a2 * b0 - a0 * b2,
        a0 * b1 - a1 * b0
    );
    return new NDArray(list(3), data, "float");
}

/// Kronecker product of two matrices.
public fn kron(a, b) {
    check_matrix("kron", a);
    check_matrix("kron", b);
    let na = a.shape[0];
    let ma = a.shape[1];
    let nb = b.shape[0];
    let mb = b.shape[1];
    let data = list();
    let i = 0;
    while i < na {
        let k = 0;
        while k < nb {
            let j = 0;
            while j < ma {
                let l = 0;
                while l < mb {
                    data.push(core.to_float_safe(mget(a, i, j)) * core.to_float_safe(mget(b, k, l)));
                    l += 1;
                }
                j += 1;
            }
            k += 1;
        }
        i += 1;
    }
    return new NDArray(list(na * nb, ma * mb), data, "float");
}

// ---------------------------------------------------------------------------
// diagonals & traces
// ---------------------------------------------------------------------------

/// Diagonal of a matrix (2-D -> 1-D) or diagonal matrix (1-D -> 2-D).
public fn diag(a) {
    core.check_array_pub("diag", a);
    if len(a.shape) == 1 {
        let n = a.shape[0];
        let data = list();
        let i = 0;
        while i < n {
            let j = 0;
            while j < n {
                if i == j {
                    data.push(a.data[i]);
                } else {
                    data.push(0.0);
                }
                j += 1;
            }
            i += 1;
        }
        return new NDArray(list(n, n), data, "float");
    }
    if len(a.shape) == 2 {
        let rows = a.shape[0];
        let cols = a.shape[1];
        let n = rows;
        if cols < n {
            n = cols;
        }
        let data = list();
        let i = 0;
        while i < n {
            data.push(mget(a, i, i));
            i += 1;
        }
        return new NDArray(list(n), data, a.dtype);
    }
    throw "diag: requires a 1-D or 2-D array";
}

/// Sum of the main diagonal.
public fn trace(a) -> float {
    check_matrix("trace", a);
    let rows = a.shape[0];
    let cols = a.shape[1];
    let n = rows;
    if cols < n {
        n = cols;
    }
    let acc = 0.0;
    let i = 0;
    while i < n {
        acc += core.to_float_safe(mget(a, i, i));
        i += 1;
    }
    return acc;
}

// ---------------------------------------------------------------------------
// norms
// ---------------------------------------------------------------------------

/// Normalise a numpy-style ord argument to a stable string token.
fn norm_kind(o) -> string {
    if o == null {
        return "2";
    }
    if o == 0 or o == 0.0 {
        return "0";
    }
    if o == 1 or o == 1.0 {
        return "1";
    }
    if o == -1 or o == -1.0 {
        return "-1";
    }
    if o == 2 or o == 2.0 {
        return "2";
    }
    if o == -2 or o == -2.0 {
        return "-2";
    }
    if type_of(o) == "float" {
        if o == inf() {
            return "inf";
        }
        if o == -inf() {
            return "-inf";
        }
    }
    return string(o);
}

/// Norm of `n` elements starting at `off` with stride `step` (row/column norms).
fn vector_norm_strided(data, off: int, step: int, n: int, kind: string) -> float {
    let i = 0;
    if kind == "0" {
        let c = 0.0;
        while i < n {
            if core.to_float_safe(data[off + i * step]) != 0.0 {
                c += 1.0;
            }
            i += 1;
        }
        return c;
    }
    if kind == "1" {
        let acc = 0.0;
        while i < n {
            acc += mf.m_abs(core.to_float_safe(data[off + i * step]));
            i += 1;
        }
        return acc;
    }
    if kind == "-1" {
        // numpy: (sum |x|^-1)^-1, not min(|x|); a zero entry gives 0
        let acc = 0.0;
        while i < n {
            let v = mf.m_abs(core.to_float_safe(data[off + i * step]));
            if v == 0.0 {
                return 0.0;
            }
            acc += 1.0 / v;
            i += 1;
        }
        return 1.0 / acc;
    }
    if kind == "-inf" {
        let small = inf();
        while i < n {
            let v = mf.m_abs(core.to_float_safe(data[off + i * step]));
            if v < small {
                small = v;
            }
            i += 1;
        }
        if small == inf() {
            return 0.0;
        }
        return small;
    }
    if kind == "inf" {
        let big = 0.0;
        while i < n {
            let v = mf.m_abs(core.to_float_safe(data[off + i * step]));
            if v > big {
                big = v;
            }
            i += 1;
        }
        return big;
    }
    if kind == "2" {
        let acc = 0.0;
        while i < n {
            let v = mf.m_abs(core.to_float_safe(data[off + i * step]));
            acc += v * v;
            i += 1;
        }
        return mf.m_sqrt(acc);
    }
    if kind == "-2" {
        let acc = 0.0;
        while i < n {
            let v = mf.m_abs(core.to_float_safe(data[off + i * step]));
            if v == 0.0 {
                return 0.0;
            }
            acc += 1.0 / (v * v);
            i += 1;
        }
        return 1.0 / mf.m_sqrt(acc);
    }
    throw "norm: unsupported ord for vectors (" + kind + ")";
}

/// Matrix norm; `kind` is already normalised by norm_kind.
fn matrix_norm(a, kind: string) -> float {
    let rows = a.shape[0];
    let cols = a.shape[1];
    if kind == "2" or kind == "-2" or kind == "nuc" {
        let s = svd(a).unwrap()["s"];
        if kind == "2" {
            return core.to_float_safe(s.data[0]);
        }
        if kind == "-2" {
            return core.to_float_safe(s.data[len(s.data) - 1]);
        }
        let acc = 0.0;
        let i = 0;
        while i < len(s.data) {
            acc += core.to_float_safe(s.data[i]);
            i += 1;
        }
        return acc;
    }
    if kind == "0" {
        throw "norm: invalid order for matrices";
    }
    if kind == "1" or kind == "-1" {
        let best = 0.0;
        if kind == "-1" {
            best = inf();
        }
        let j = 0;
        while j < cols {
            let s = 0.0;
            let i = 0;
            while i < rows {
                s += mf.m_abs(core.to_float_safe(mget(a, i, j)));
                i += 1;
            }
            if kind == "1" {
                if s > best {
                    best = s;
                }
            } else if s < best {
                best = s;
            }
            j += 1;
        }
        return best;
    }
    if kind == "inf" or kind == "-inf" {
        let best = 0.0;
        if kind == "-inf" {
            best = inf();
        }
        let i = 0;
        while i < rows {
            let s = 0.0;
            let j = 0;
            while j < cols {
                s += mf.m_abs(core.to_float_safe(mget(a, i, j)));
                j += 1;
            }
            if kind == "inf" {
                if s > best {
                    best = s;
                }
            } else if s < best {
                best = s;
            }
            i += 1;
        }
        return best;
    }
    if kind == "fro" {
        let acc = 0.0;
        let i = 0;
        while i < rows * cols {
            let v = core.to_float_safe(a.data[i]);
            acc += v * v;
            i += 1;
        }
        return mf.m_sqrt(acc);
    }
    throw "norm: unsupported ord for matrices (" + kind + ")";
}

/// Vector/matrix norm, optionally along one axis of a 2-D array.
///
///   ord = null / "fro"  Euclidean for vectors, Frobenius for matrices
///   ord = 0              number of non-zero entries (vectors only)
///   ord = 1 / -1         sum(|x|) / min(|x|); max / min column sum for matrices
///   ord = 2 / -2         Euclidean / reciprocal sqrt; spectral / smallest
///                        singular value for matrices
///   ord = "inf"/"-inf"   max / min(|x|); max / min row sum for matrices
///   ord = "nuc"          sum of singular values (matrices only)
public fn norm(a, ord, axis = null) {
    core.check_array_pub("norm", a);
    let kind = norm_kind(ord);
    if ord == null {
        kind = "2";
    }
    if axis != null {
        let ax = axis;
        if ax < 0 {
            ax += len(a.shape);
        }
        if len(a.shape) == 1 {
            if ax != 0 {
                throw "norm: axis out of range";
            }
            return vector_norm_strided(a.data, 0, 1, a.shape[0], kind);
        }
        if len(a.shape) == 2 {
            let out = list();
            let i = 0;
            if ax == 0 {
                while i < a.shape[1] {
                    out.push(vector_norm_strided(a.data, i, a.shape[1], a.shape[0], kind));
                    i += 1;
                }
                return new NDArray(list(a.shape[1]), out, "float");
            }
            if ax == 1 {
                while i < a.shape[0] {
                    out.push(vector_norm_strided(a.data, i * a.shape[1], 1, a.shape[1], kind));
                    i += 1;
                }
                return new NDArray(list(a.shape[0]), out, "float");
            }
            throw "norm: axis out of range";
        }
        throw "norm: axis requires a 1-D or 2-D array";
    }
    if len(a.shape) == 1 {
        return vector_norm_strided(a.data, 0, 1, a.shape[0], kind);
    }
    if len(a.shape) == 2 {
        if ord == null {
            kind = "fro";
        }
        return matrix_norm(a, kind);
    }
    throw "norm: requires a 1-D or 2-D array";
}

// ---------------------------------------------------------------------------
// LU decomposition (partial pivoting)
// ---------------------------------------------------------------------------

// In-place style LU on a copied matrix. Returns:
//   ok(map("lu", data (packed L\U), "piv", permutation list, "sign", int, "singular", bool))
fn lu_factor(a) {
    let n = a.shape[0];
    let cols = a.shape[1];
    // work on a fresh float copy
    let lu = list();
    let i = 0;
    while i < n * cols {
        lu.push(core.to_float_safe(a.data[i]));
        i += 1;
    }
    let piv = list();
    i = 0;
    while i < n {
        piv.push(i);
        i += 1;
    }
    let sign = 1;
    let singular = false;
    let k = 0;
    while k < n {
        // pivot: largest |value| in column k at or below row k
        let best = k;
        let best_v = mf.m_abs(lu[k * cols + k]);
        let i2 = k + 1;
        while i2 < n {
            let v = mf.m_abs(lu[i2 * cols + k]);
            if v > best_v {
                best_v = v;
                best = i2;
            }
            i2 += 1;
        }
        if best_v == 0.0 {
            singular = true;
            k += 1;
            continue;
        }
        if best != k {
            // swap rows best and k
            let j = 0;
            while j < cols {
                let t = lu[k * cols + j];
                lu[k * cols + j] = lu[best * cols + j];
                lu[best * cols + j] = t;
                j += 1;
            }
            let tp = piv[k];
            piv[k] = piv[best];
            piv[best] = tp;
            sign = -sign;
        }
        let pivot = lu[k * cols + k];
        let i3 = k + 1;
        while i3 < n {
            let factor = lu[i3 * cols + k] / pivot;
            lu[i3 * cols + k] = factor;
            let j2 = k + 1;
            while j2 < cols {
                lu[i3 * cols + j2] -= factor * lu[k * cols + j2];
                j2 += 1;
            }
            i3 += 1;
        }
        k += 1;
    }
    return ok(map(
        "lu", lu,
        "piv", piv,
        "sign", sign,
        "singular", singular
    ));
}

/// Determinant via LU with partial pivoting (0 for singular matrices).
public fn det(a) -> float {
    check_square("det", a);
    let n = a.shape[0];
    if n == 0 {
        return 1.0;
    }
    let f = lu_factor(a);
    let fac = f.unwrap();
    if fac["singular"] {
        return 0.0;
    }
    let lu = fac["lu"];
    let cols = a.shape[1];
    let d = 1.0;
    let k = 0;
    while k < n {
        d *= lu[k * cols + k];
        k += 1;
    }
    return float(fac["sign"]) * d;
}

/// Solve A x = b. b may be a 1-D vector or a 2-D matrix of stacked columns.
public fn solve(a, b) {
    check_square("solve", a);
    core.check_array_pub("solve", b);
    let n = a.shape[0];
    if len(b.shape) == 1 {
        if b.shape[0] != n {
            throw "solve: right-hand side length mismatch";
        }
        let f = lu_factor(a);
        let fac = f.unwrap();
        if fac["singular"] {
            throw "solve: matrix is singular";
        }
        let lu = fac["lu"];
        let piv = fac["piv"];
        // forward substitution with unit lower triangle (packed factors)
        let x = list();
        let i = 0;
        while i < n {
            let v = core.to_float_safe(b.data[piv[i]]);
            let j = 0;
            while j < i {
                v -= lu[i * n + j] * x[j];
                j += 1;
            }
            x.push(v);
            i += 1;
        }
        // back substitution
        let i2 = n - 1;
        while i2 >= 0 {
            let v2 = x[i2];
            let j2 = i2 + 1;
            while j2 < n {
                v2 -= lu[i2 * n + j2] * x[j2];
                j2 += 1;
            }
            x[i2] = v2 / lu[i2 * n + i2];
            i2 -= 1;
        }
        return new NDArray(list(n), x, "float");
    }
    if len(b.shape) == 2 {
        if b.shape[0] != n {
            throw "solve: right-hand side row count mismatch";
        }
        // solve column by column; output storage is row-major so each solved
        // column lands at data[i * cols + j]
        let cols = b.shape[1];
        let data = list();
        let z = 0;
        while z < n * cols {
            data.push(0.0);
            z += 1;
        }
        let j = 0;
        while j < cols {
            let colv = list();
            let i = 0;
            while i < n {
                colv.push(mget(b, i, j));
                i += 1;
            }
            let colarr = new NDArray(list(n), colv, "float");
            let xs = solve(a, colarr);
            let i2 = 0;
            while i2 < n {
                data[i2 * cols + j] = xs.data[i2];
                i2 += 1;
            }
            j += 1;
        }
        return new NDArray(list(n, cols), data, "float");
    }
    throw "solve: right-hand side must be a vector or matrix";
}

/// Inverse via LU solve against the identity (singular matrices throw).
public fn inv(a) {
    check_square("inv", a);
    let n = a.shape[0];
    let ident = core.eye(n, null);
    return solve(a, ident);
}

/// Raise a square matrix to an integer power (negative powers invert).
public fn matrix_power(a, p: int) {
    check_square("matrix_power", a);
    let n = a.shape[0];
    if p == 0 {
        return core.eye(n, null);
    }
    let base = a;
    let times = p;
    if p < 0 {
        base = inv(a);
        times = -p;
    }
    let result = core.eye(n, null);
    let k = 0;
    while k < times {
        result = matmul(result, base);
        k += 1;
    }
    return result;
}

/// Numerical rank via LU pivots (rows/cols of a rectangular matrix rank =
/// min(rows, cols) pivots).
public fn matrix_rank(a) -> int {
    check_matrix("matrix_rank", a);
    let rows = a.shape[0];
    let cols = a.shape[1];
    let n = rows;
    if cols < n {
        n = cols;
    }
    // gaussian elimination on a float copy (rectangular safe)
    let w = list();
    let i = 0;
    while i < rows * cols {
        w.push(core.to_float_safe(a.data[i]));
        i += 1;
    }
    let scale = 0.0;
    i = 0;
    while i < rows * cols {
        let v = mf.m_abs(w[i]);
        if v > scale {
            scale = v;
        }
        i += 1;
    }
    let tol = 1.0e-12 * float(n) * scale;
    if scale == 0.0 {
        return 0;
    }
    let rank = 0;
    let r = 0;
    let c = 0;
    while r < rows {
        if c >= cols {
            break;
        }
        // pivot search
        let best = r;
        let best_v = mf.m_abs(w[r * cols + c]);
        let i2 = r + 1;
        while i2 < rows {
            let v = mf.m_abs(w[i2 * cols + c]);
            if v > best_v {
                best_v = v;
                best = i2;
            }
            i2 += 1;
        }
        if best_v <= tol {
            c += 1;
            continue;
        }
        rank += 1;
        // swap rows
        if best != r {
            let j = 0;
            while j < cols {
                let t = w[r * cols + j];
                w[r * cols + j] = w[best * cols + j];
                w[best * cols + j] = t;
                j += 1;
            }
        }
        let pivot = w[r * cols + c];
        let i3 = r + 1;
        while i3 < rows {
            let factor = w[i3 * cols + c] / pivot;
            if factor != 0.0 {
                let j2 = c;
                while j2 < cols {
                    w[i3 * cols + j2] -= factor * w[r * cols + j2];
                    j2 += 1;
                }
            }
            i3 += 1;
        }
        r += 1;
        c += 1;
    }
    return rank;
}

// ---------------------------------------------------------------------------
// QR decomposition (Householder)
// ---------------------------------------------------------------------------

/// QR factorization: A = Q R with Q orthogonal (m x m) and R upper
/// triangular (m x n). Returns ok(map("q", ..., "r", ...)).
public fn qr(a) {
    check_matrix("qr", a);
    let m = a.shape[0];
    let n = a.shape[1];
    // R starts as a float copy of A
    let r = list();
    let i = 0;
    while i < m * n {
        r.push(core.to_float_safe(a.data[i]));
        i += 1;
    }
    // Q starts as identity (m x m), applied as Q <- Q H
    let q = list();
    i = 0;
    while i < m * m {
        if i % (m + 1) == 0 {
            q.push(1.0);
        } else {
            q.push(0.0);
        }
        i += 1;
    }
    let kmax = m;
    if n < kmax {
        kmax = n;
    }
    let k = 0;
    while k < kmax {
        // column x = R[k..m-1][k]
        let normx = 0.0;
        let i2 = k;
        while i2 < m {
            let v = r[i2 * n + k];
            normx += v * v;
            i2 += 1;
        }
        normx = mf.m_sqrt(normx);
        if normx == 0.0 {
            k += 1;
            continue;
        }
        let x0 = r[k * n + k];
        let alpha = -normx;
        if x0 < 0.0 {
            alpha = normx;
        }
        // v = x - alpha e1
        let vv = list();
        let i3 = k;
        while i3 < m {
            let vi = r[i3 * n + k];
            if i3 == k {
                vi -= alpha;
            }
            vv.push(vi);
            i3 += 1;
        }
        let vnorm2 = 0.0;
        i3 = 0;
        while i3 < len(vv) {
            vnorm2 += vv[i3] * vv[i3];
            i3 += 1;
        }
        if vnorm2 == 0.0 {
            k += 1;
            continue;
        }
        // R <- H R, H = I - 2 v v^T / v^T v  (applied to rows k..m-1)
        let i4 = k;
        while i4 < m {
            let dotv = 0.0;
            let t = 0;
            while t < len(vv) {
                dotv += vv[t] * r[(k + t) * n + i4];
                t += 1;
            }
            let coef = 2.0 * dotv / vnorm2;
            let t2 = 0;
            while t2 < len(vv) {
                r[(k + t2) * n + i4] -= coef * vv[t2];
                t2 += 1;
            }
            i4 += 1;
        }
        // Q <- Q H  (applied to columns)
        let i5 = 0;
        while i5 < m {
            let dotq = 0.0;
            let t3 = 0;
            while t3 < len(vv) {
                dotq += vv[t3] * q[i5 * m + (k + t3)];
                t3 += 1;
            }
            let coef2 = 2.0 * dotq / vnorm2;
            let t4 = 0;
            while t4 < len(vv) {
                q[i5 * m + (k + t4)] -= coef2 * vv[t4];
                t4 += 1;
            }
            i5 += 1;
        }
        k += 1;
    }
    let rarr = new NDArray(list(m, n), r, "float");
    let qarr = new NDArray(list(m, m), q, "float");
    return ok(map("q", qarr, "r", rarr));
}

// ---------------------------------------------------------------------------
// Cholesky (lower triangular L with A = L L^T)
// ---------------------------------------------------------------------------

/// Cholesky factorization of a symmetric positive-definite matrix.
/// Returns the lower-triangular L (throws when not PD).
public fn cholesky(a) {
    check_square("cholesky", a);
    let n = a.shape[0];
    let data = list();
    let i = 0;
    while i < n * n {
        data.push(0.0);
        i += 1;
    }
    let j = 0;
    while j < n {
        let d = core.to_float_safe(mget(a, j, j));
        let k = 0;
        while k < j {
            let ljk = data[j * n + k];
            d -= ljk * ljk;
            k += 1;
        }
        if d <= 0.0 {
            throw "cholesky: matrix is not positive definite";
        }
        let ljj = mf.m_sqrt(d);
        data[j * n + j] = ljj;
        let i2 = j + 1;
        while i2 < n {
            let s = core.to_float_safe(mget(a, i2, j));
            let k2 = 0;
            while k2 < j {
                s -= data[i2 * n + k2] * data[j * n + k2];
                k2 += 1;
            }
            data[i2 * n + j] = s / ljj;
            i2 += 1;
        }
        j += 1;
    }
    return new NDArray(list(n, n), data, "float");
}

// ---------------------------------------------------------------------------
// eigenvalues & eigenvectors (symmetric matrices, Jacobi method)
// ---------------------------------------------------------------------------

/// Eigendecomposition of a symmetric matrix via the Jacobi rotation method.
/// Returns ok(map("values", 1-D NDArray, "vectors", 2-D NDArray whose COLUMNS
/// are unit eigenvectors)). Throws when the matrix is not symmetric.
public fn eig(a) {
    check_square("eig", a);
    let n = a.shape[0];
    // symmetry check
    let i = 0;
    while i < n {
        let j = 0;
        while j < n {
            let x = core.to_float_safe(mget(a, i, j));
            let y = core.to_float_safe(mget(a, j, i));
            let scale = mf.m_abs(x) + mf.m_abs(y);
            if scale > 0.0 {
                if mf.m_abs(x - y) / scale > 1.0e-8 {
                    throw "eig: matrix is not symmetric (use eig_general for approximate results)";
                }
            }
            j += 1;
        }
        i += 1;
    }
    // work copies
    let w = list();
    i = 0;
    while i < n * n {
        w.push(core.to_float_safe(a.data[i]));
        i += 1;
    }
    let v = list();
    i = 0;
    while i < n * n {
        if i % (n + 1) == 0 {
            v.push(1.0);
        } else {
            v.push(0.0);
        }
        i += 1;
    }
    let sweep = 0;
    while sweep < 100 {
        // off-diagonal magnitude
        let off = 0.0;
        i = 0;
        while i < n {
            let j2 = i + 1;
            while j2 < n {
                off += w[i * n + j2] * w[i * n + j2];
                j2 += 1;
            }
            i += 1;
        }
        if off < 1.0e-24 {
            break;
        }
        let p = 0;
        while p < n - 1 {
            let q = p + 1;
            while q < n {
                let apq = w[p * n + q];
                if mf.m_abs(apq) > 1.0e-300 {
                    let theta = (w[q * n + q] - w[p * n + p]) / (2.0 * apq);
                    let t = 0.0;
                    if theta >= 0.0 {
                        t = 1.0 / (theta + mf.m_sqrt(theta * theta + 1.0));
                    } else {
                        t = -1.0 / (-theta + mf.m_sqrt(theta * theta + 1.0));
                    }
                    let c = 1.0 / mf.m_sqrt(t * t + 1.0);
                    let s = t * c;
                    // rotate rows/cols p, q of w
                    i = 0;
                    while i < n {
                        let wip = w[i * n + p];
                        let wiq = w[i * n + q];
                        w[i * n + p] = c * wip - s * wiq;
                        w[i * n + q] = s * wip + c * wiq;
                        i += 1;
                    }
                    i = 0;
                    while i < n {
                        let wpi = w[p * n + i];
                        let wqi = w[q * n + i];
                        w[p * n + i] = c * wpi - s * wqi;
                        w[q * n + i] = s * wpi + c * wqi;
                        i += 1;
                    }
                    // accumulate eigenvectors
                    i = 0;
                    while i < n {
                        let vip = v[i * n + p];
                        let viq = v[i * n + q];
                        v[i * n + p] = c * vip - s * viq;
                        v[i * n + q] = s * vip + c * viq;
                        i += 1;
                    }
                }
                q += 1;
            }
            p += 1;
        }
        sweep += 1;
    }
    let vals = list();
    i = 0;
    while i < n {
        vals.push(w[i * n + i]);
        i += 1;
    }
    return ok(map(
        "values", new NDArray(list(n), vals, "float"),
        "vectors", new NDArray(list(n, n), v, "float")
    ));
}

/// Condition number (2-norm) of a symmetric matrix via eigenvalues of the
/// matrix itself: max|eig| / min|eig|. Non-symmetric matrices throw.
public fn cond(a) -> float {
    check_square("cond", a);
    let res = eig(a);
    if res.is_err() {
        return res;
    }
    let vals = res.unwrap()["values"];
    let big = 0.0;
    let small = inf();
    let i = 0;
    while i < len(vals.data) {
        let v = mf.m_abs(vals.data[i]);
        if v > big {
            big = v;
        }
        if v < small {
            small = v;
        }
        i += 1;
    }
    if small == 0.0 {
        return inf();
    }
    return big / small;
}

// ---------------------------------------------------------------------------
// LU decomposition (rectangular, partial pivoting)
// ---------------------------------------------------------------------------

/// LU factorization with partial pivoting: P A = L U.
/// Returns ok(map("p", m x m permutation, "l", m x r unit-lower, "u", r x n
/// upper, "sign", permutation parity, "singular", bool)) with r = min(m, n).
public fn lu(a) {
    check_matrix("lu", a);
    let m = a.shape[0];
    let n = a.shape[1];
    let r = m;
    if n < r {
        r = n;
    }
    let w = list();
    let i = 0;
    while i < m * n {
        w.push(core.to_float_safe(a.data[i]));
        i += 1;
    }
    let perm = list();
    i = 0;
    while i < m {
        perm.push(i);
        i += 1;
    }
    let sign = 1;
    let singular = false;
    let k = 0;
    while k < r {
        let best = k;
        let best_v = mf.m_abs(w[k * n + k]);
        let i2 = k + 1;
        while i2 < m {
            let v = mf.m_abs(w[i2 * n + k]);
            if v > best_v {
                best_v = v;
                best = i2;
            }
            i2 += 1;
        }
        if best_v == 0.0 {
            singular = true;
            k += 1;
            continue;
        }
        if best != k {
            let j = 0;
            while j < n {
                let t = w[k * n + j];
                w[k * n + j] = w[best * n + j];
                w[best * n + j] = t;
                j += 1;
            }
            let tp = perm[k];
            perm[k] = perm[best];
            perm[best] = tp;
            sign = -sign;
        }
        let pivot = w[k * n + k];
        let i3 = k + 1;
        while i3 < m {
            let factor = w[i3 * n + k] / pivot;
            w[i3 * n + k] = factor;
            let j2 = k + 1;
            while j2 < n {
                w[i3 * n + j2] -= factor * w[k * n + j2];
                j2 += 1;
            }
            i3 += 1;
        }
        k += 1;
    }
    // L: unit lower trapezoid (m x r)
    let ldata = list();
    i = 0;
    while i < m * r {
        ldata.push(0.0);
        i += 1;
    }
    i = 0;
    while i < m {
        let j = 0;
        while j < r {
            if i == j {
                ldata[i * r + j] = 1.0;
            } elif j < i {
                ldata[i * r + j] = w[i * n + j];
            }
            j += 1;
        }
        i += 1;
    }
    // U: upper trapezoid (r x n)
    let udata = list();
    i = 0;
    while i < r * n {
        udata.push(0.0);
        i += 1;
    }
    i = 0;
    while i < r {
        let j = 0;
        while j < n {
            if j >= i {
                udata[i * n + j] = w[i * n + j];
            }
            j += 1;
        }
        i += 1;
    }
    // P: P A = L U  ->  P[i, perm[i]] = 1
    let pdata = list();
    i = 0;
    while i < m * m {
        pdata.push(0.0);
        i += 1;
    }
    i = 0;
    while i < m {
        pdata[i * m + perm[i]] = 1.0;
        i += 1;
    }
    return ok(map(
        "p", new NDArray(list(m, m), pdata, "float"),
        "l", new NDArray(list(m, r), ldata, "float"),
        "u", new NDArray(list(r, n), udata, "float"),
        "sign", sign,
        "singular", singular
    ));
}

// ---------------------------------------------------------------------------
// triangular solve
// ---------------------------------------------------------------------------

/// Solve a triangular system A x = b (lower by default). b may be 1-D or 2-D.
public fn solve_triangular(a, b, lower: bool = true) {
    check_square("solve_triangular", a);
    core.check_array_pub("solve_triangular", b);
    let n = a.shape[0];
    let cols = 1;
    let is_mat = false;
    if len(b.shape) == 2 {
        if b.shape[0] != n {
            throw "solve_triangular: right-hand side row count mismatch";
        }
        is_mat = true;
        cols = b.shape[1];
    } elif len(b.shape) == 1 {
        if b.shape[0] != n {
            throw "solve_triangular: right-hand side length mismatch";
        }
    } else {
        throw "solve_triangular: right-hand side must be 1-D or 2-D";
    }
    let out = list();
    let z = 0;
    while z < n * cols {
        out.push(0.0);
        z += 1;
    }
    let j = 0;
    while j < cols {
        if lower {
            let i = 0;
            while i < n {
                let acc = core.to_float_safe(bget(b, is_mat, i, j, cols));
                let k = 0;
                while k < i {
                    acc -= core.to_float_safe(mget(a, i, k)) * out[k * cols + j];
                    k += 1;
                }
                let d = core.to_float_safe(mget(a, i, i));
                if d == 0.0 {
                    throw "solve_triangular: zero diagonal at " + string(i);
                }
                out[i * cols + j] = acc / d;
                i += 1;
            }
        } else {
            let i = n - 1;
            while i >= 0 {
                let acc = core.to_float_safe(bget(b, is_mat, i, j, cols));
                let k = i + 1;
                while k < n {
                    acc -= core.to_float_safe(mget(a, i, k)) * out[k * cols + j];
                    k += 1;
                }
                let d = core.to_float_safe(mget(a, i, i));
                if d == 0.0 {
                    throw "solve_triangular: zero diagonal at " + string(i);
                }
                out[i * cols + j] = acc / d;
                i -= 1;
            }
        }
        j += 1;
    }
    if is_mat {
        return new NDArray(list(n, cols), out, "float");
    }
    return new NDArray(list(n), out, "float");
}

fn bget(b, is_mat: bool, i: int, j: int, cols: int) {
    if is_mat {
        return b.data[i * cols + j];
    }
    return b.data[i];
}

// ---------------------------------------------------------------------------
// singular value decomposition (one-sided Jacobi)
// ---------------------------------------------------------------------------

/// Column norms, sums of squares and cross products of two columns.
fn col_stats(b: list, m: int, n: int, p: int, q: int) -> list {
    let alpha = 0.0;
    let beta = 0.0;
    let gamma = 0.0;
    let i = 0;
    while i < m {
        let x = b[i * n + p];
        let y = b[i * n + q];
        alpha += x * x;
        beta += y * y;
        gamma += x * y;
        i += 1;
    }
    return list(alpha, beta, gamma);
}

// Rotate columns p and q of a row-major m x n block by the Givens (c, s).
fn rotate_cols(block: list, m: int, n: int, p: int, q: int, c: float, s: float) {
    let i = 0;
    while i < m {
        let x = block[i * n + p];
        let y = block[i * n + q];
        block[i * n + p] = c * x - s * y;
        block[i * n + q] = s * x + c * y;
        i += 1;
    }
}

// Thin SVD for m >= n: returns map(u, s, vt).
fn svd_tall(a) {
    let m = a.shape[0];
    let n = a.shape[1];
    let b = list();
    let i = 0;
    while i < m * n {
        b.push(core.to_float_safe(a.data[i]));
        i += 1;
    }
    let v = list();
    i = 0;
    while i < n * n {
        if i % (n + 1) == 0 {
            v.push(1.0);
        } else {
            v.push(0.0);
        }
        i += 1;
    }
    let sweep = 0;
    while sweep < 60 {
        let converged = true;
        let p = 0;
        while p < n - 1 {
            let q = p + 1;
            while q < n {
                let st = col_stats(b, m, n, p, q);
                let alpha = st[0];
                let beta = st[1];
                let gamma = st[2];
                if alpha > 0.0 {
                    if beta > 0.0 {
                        let lim = 1.0e-15 * mf.m_sqrt(alpha * beta);
                        if mf.m_abs(gamma) > lim {
                            converged = false;
                            let zeta = (beta - alpha) / (2.0 * gamma);
                            let t = 0.0;
                            if zeta >= 0.0 {
                                t = 1.0 / (zeta + mf.m_sqrt(1.0 + zeta * zeta));
                            } else {
                                t = -1.0 / (-zeta + mf.m_sqrt(1.0 + zeta * zeta));
                            }
                            let c = 1.0 / mf.m_sqrt(1.0 + t * t);
                            let s = c * t;
                            rotate_cols(b, m, n, p, q, c, s);
                            rotate_cols(v, n, n, p, q, c, s);
                        }
                    }
                }
                q += 1;
            }
            p += 1;
        }
        if converged {
            break;
        }
        sweep += 1;
    }
    // column norms = singular values
    let sv = list();
    let p2 = 0;
    while p2 < n {
        let acc = 0.0;
        let i2 = 0;
        while i2 < m {
            let x = b[i2 * n + p2];
            acc += x * x;
            i2 += 1;
        }
        sv.push(mf.m_sqrt(acc));
        p2 += 1;
    }
    // sort descending (stable: first maximum wins)
    let perm = list();
    let used = list();
    p2 = 0;
    while p2 < n {
        used.push(false);
        p2 += 1;
    }
    let taken = 0;
    while taken < n {
        let best = -1;
        let best_v = -1.0;
        p2 = 0;
        while p2 < n {
            if not used[p2] {
                if sv[p2] > best_v {
                    best_v = sv[p2];
                    best = p2;
                }
            }
            p2 += 1;
        }
        used[best] = true;
        perm.push(best);
        taken += 1;
    }
    let s = list();
    let u = list();
    let vt = list();
    i = 0;
    while i < m * n {
        u.push(0.0);
        i += 1;
    }
    i = 0;
    while i < n * n {
        vt.push(0.0);
        i += 1;
    }
    let j = 0;
    while j < n {
        let src = perm[j];
        let sj = sv[src];
        s.push(sj);
        // u column j = b column src / sj
        let i3 = 0;
        while i3 < m {
            if sj > 0.0 {
                u[i3 * n + j] = b[i3 * n + src] / sj;
            }
            i3 += 1;
        }
        // vt row j = v column src
        let k = 0;
        while k < n {
            vt[j * n + k] = v[k * n + src];
            k += 1;
        }
        j += 1;
    }
    return map(
        "u", new NDArray(list(m, n), u, "float"),
        "s", new NDArray(list(n), s, "float"),
        "vt", new NDArray(list(n, n), vt, "float")
    );
}

/// Thin SVD: A = U diag(s) Vt, with U (m x k), s (k), Vt (k x n) and
/// k = min(m, n). Singular values are sorted descending.
public fn svd(a) {
    check_matrix("svd", a);
    let m = a.shape[0];
    let n = a.shape[1];
    if m >= n {
        let r = svd_tall(a);
        return ok(r);
    }
    // wide matrix: SVD of the transpose, then swap the factors
    let at = a.transpose();
    let rt = svd_tall(at);
    let ut = rt["u"];      // n x m
    let s = rt["s"];       // m
    let vtt = rt["vt"];    // m x m
    // A = (ut S vtt)^T = vtt^T S ut^T
    let u = vtt.transpose();   // m x m
    let vt = ut.transpose();   // m x n
    return ok(map("u", u, "s", s, "vt", vt));
}

/// Moore-Penrose pseudo-inverse via SVD (rcond drops tiny singular values).
public fn pinv(a, rcond: float = 1.0e-12) {
    check_matrix("pinv", a);
    let m = a.shape[0];
    let n = a.shape[1];
    let res = svd(a);
    let f = res.unwrap();
    let u = f["u"];      // m x k
    let s = f["s"];      // k
    let vt = f["vt"];    // k x n
    let k = len(s.data);
    let cutoff = 0.0;
    if k > 0 {
        cutoff = rcond * s.data[0];
    }
    let out = list();
    let i = 0;
    while i < n * m {
        out.push(0.0);
        i += 1;
    }
    let r = 0;
    while r < k {
        let sr = s.data[r];
        if sr > cutoff {
            let inv = 1.0 / sr;
            let i2 = 0;
            while i2 < n {
                let v = vt.data[r * n + i2];
                if v != 0.0 {
                    let j2 = 0;
                    while j2 < m {
                        out[i2 * m + j2] += v * inv * u.data[j2 * k + r];
                        j2 += 1;
                    }
                }
                i2 += 1;
            }
        }
        r += 1;
    }
    return new NDArray(list(n, m), out, "float");
}

/// Least squares solution of A x = b via SVD.
/// Returns ok(map("x", solution, "residual", sum of squared residuals,
/// "rank", effective rank, "singular_values", s)).
public fn lstsq(a, b, rcond: float = 1.0e-12) {
    check_matrix("lstsq", a);
    core.check_array_pub("lstsq", b);
    let m = a.shape[0];
    let n = a.shape[1];
    if len(b.shape) != 1 {
        throw "lstsq: right-hand side must be a 1-D vector";
    }
    if b.shape[0] != m {
        throw "lstsq: right-hand side has " + string(b.shape[0]) + " rows, matrix has " + string(m);
    }
    let res = svd(a);
    let f = res.unwrap();
    let u = f["u"];
    let s = f["s"];
    let vt = f["vt"];
    let k = len(s.data);
    let cutoff = 0.0;
    if k > 0 {
        cutoff = rcond * s.data[0];
    }
    // x = V S^+ U^T b
    let x = list();
    let i = 0;
    while i < n {
        x.push(0.0);
        i += 1;
    }
    let rank = 0;
    let r = 0;
    while r < k {
        let sr = s.data[r];
        if sr > cutoff {
            rank += 1;
            let coef = 0.0;
            let i2 = 0;
            while i2 < m {
                coef += u.data[i2 * k + r] * core.to_float_safe(b.data[i2]);
                i2 += 1;
            }
            coef = coef / sr;
            let j = 0;
            while j < n {
                x[j] += vt.data[r * n + j] * coef;
                j += 1;
            }
        }
        r += 1;
    }
    // residual ||A x - b||^2
    let resid = 0.0;
    let i3 = 0;
    while i3 < m {
        let acc = 0.0;
        let j2 = 0;
        while j2 < n {
            acc += core.to_float_safe(mget(a, i3, j2)) * x[j2];
            j2 += 1;
        }
        let d = acc - core.to_float_safe(b.data[i3]);
        resid += d * d;
        i3 += 1;
    }
    return ok(map(
        "x", new NDArray(list(n), x, "float"),
        "residual", resid,
        "rank", rank,
        "singular_values", s
    ));
}

/// Eigenvalues only (symmetric matrices, via the Jacobi solver).
public fn eigvals(a) {
    let res = eig(a);
    if res.is_err() {
        return res;
    }
    return ok(res.unwrap()["values"]);
}

// ---------------------------------------------------------------------------
// structured matrix constructors
// ---------------------------------------------------------------------------

/// Hilbert matrix H[i, j] = 1 / (i + j + 1) — the classic ill-conditioned test.
public fn hilbert(n: int) {
    if n <= 0 {
        throw "hilbert: n must be positive";
    }
    let data = list();
    let i = 0;
    while i < n {
        let j = 0;
        while j < n {
            data.push(1.0 / float(i + j + 1));
            j += 1;
        }
        i += 1;
    }
    return new NDArray(list(n, n), data, "float");
}

/// Vandermonde matrix with columns x^(n-1) ... x^0 (numpy layout).
public fn vander(x, n: int) {
    core.check_array_pub("vander", x);
    if len(x.shape) != 1 {
        throw "vander: requires a 1-D vector";
    }
    let m = len(x.data);
    if n <= 0 {
        throw "vander: n must be positive";
    }
    let data = list();
    let i = 0;
    while i < m {
        let base = core.to_float_safe(x.data[i]);
        let acc = 1.0;
        let row = list();
        let j = 0;
        while j < n {
            row.push(0.0);
            j += 1;
        }
        j = n - 1;
        while j >= 0 {
            row[j] = acc;
            acc *= base;
            j -= 1;
        }
        j = 0;
        while j < n {
            data.push(row[j]);
            j += 1;
        }
        i += 1;
    }
    return new NDArray(list(m, n), data, "float");
}

// ---------------------------------------------------------------------------
// contractions
// ---------------------------------------------------------------------------

fn axis_index(xs: list, v: int) -> int {
    let i = 0;
    while i < len(xs) {
        if xs[i] == v {
            return i;
        }
        i += 1;
    }
    return -1;
}

/// Contract the last `axes` dimensions of a with the first `axes` of b, or
/// accept a pair of axis lists as numpy does: axes=([0,1], [2,0]).
public fn tensordot(a, b, axes = 1) {
    core.check_array_pub("tensordot", a);
    core.check_array_pub("tensordot", b);
    let na = len(a.shape);
    let nb = len(b.shape);
    let ax_a = list();
    let ax_b = list();
    if type_of(axes) == "list" {
        if len(axes) != 2 {
            throw "tensordot: axes must be (axes_a, axes_b)";
        }
        let given_a = axes[0];
        let given_b = axes[1];
        if type_of(given_a) != "list" {
            given_a = list(given_a);
        }
        if type_of(given_b) != "list" {
            given_b = list(given_b);
        }
        if len(given_a) != len(given_b) {
            throw "tensordot: axes_a and axes_b must have the same length";
        }
        let i = 0;
        while i < len(given_a) {
            let x = given_a[i];
            let y = given_b[i];
            if x < 0 {
                x += na;
            }
            if y < 0 {
                y += nb;
            }
            if x < 0 or x >= na or y < 0 or y >= nb {
                throw "tensordot: axis out of range";
            }
            if axis_index(ax_a, x) >= 0 or axis_index(ax_b, y) >= 0 {
                throw "tensordot: repeated axis in axes";
            }
            ax_a.push(x);
            ax_b.push(y);
            i += 1;
        }
    } else {
        if axes <= 0 {
            throw "tensordot: axes must be positive";
        }
        if axes > na {
            throw "tensordot: axes exceeds the rank of a";
        }
        if axes > nb {
            throw "tensordot: axes exceeds the rank of b";
        }
        let i = na - axes;
        while i < na {
            ax_a.push(i);
            i += 1;
        }
        i = 0;
        while i < axes {
            ax_b.push(i);
            i += 1;
        }
    }
    // contracted dimensions and their total size
    let contracted = list();
    let k = 1;
    let i = 0;
    while i < len(ax_a) {
        let da = a.shape[ax_a[i]];
        let db = b.shape[ax_b[i]];
        if da != db {
            throw "tensordot: contracted sizes differ (" + string(da) + " vs " + string(db) + ")";
        }
        contracted.push(da);
        k *= da;
        i += 1;
    }
    // remaining axes keep their original order, as in numpy
    let rem_a = list();
    i = 0;
    while i < na {
        if axis_index(ax_a, i) < 0 {
            rem_a.push(i);
        }
        i += 1;
    }
    let rem_b = list();
    i = 0;
    while i < nb {
        if axis_index(ax_b, i) < 0 {
            rem_b.push(i);
        }
        i += 1;
    }
    let out_shape = list();
    i = 0;
    while i < len(rem_a) {
        out_shape.push(a.shape[rem_a[i]]);
        i += 1;
    }
    i = 0;
    while i < len(rem_b) {
        out_shape.push(b.shape[rem_b[i]]);
        i += 1;
    }
    let sta = core.compute_strides(a.shape);
    let stb = core.compute_strides(b.shape);
    // strides for decoding a flat row / column index over the surviving axes
    let shape_a_rem = list();
    i = 0;
    while i < len(rem_a) {
        shape_a_rem.push(a.shape[rem_a[i]]);
        i += 1;
    }
    let shape_b_rem = list();
    i = 0;
    while i < len(rem_b) {
        shape_b_rem.push(b.shape[rem_b[i]]);
        i += 1;
    }
    let stra = core.compute_strides(shape_a_rem);
    let strb = core.compute_strides(shape_b_rem);
    let rows = 1;
    i = 0;
    while i < len(rem_a) {
        rows *= a.shape[rem_a[i]];
        i += 1;
    }
    let cols = 1;
    i = 0;
    while i < len(rem_b) {
        cols *= b.shape[rem_b[i]];
        i += 1;
    }
    let data = list();
    let z = 0;
    while z < rows * cols {
        data.push(0.0);
        z += 1;
    }
    let r = 0;
    while r < rows {
        let c = 0;
        while c < cols {
            let acc = 0.0;
            let t = 0;
            while t < k {
                let rem = t;
                let off_a = 0;
                let off_b = 0;
                let j = len(contracted) - 1;
                while j >= 0 {
                    let v = rem % contracted[j];
                    rem = rem / contracted[j];
                    off_a += v * sta[ax_a[j]];
                    off_b += v * stb[ax_b[j]];
                    j -= 1;
                }
                j = 0;
                while j < len(rem_a) {
                    let v = (r / stra[j]) % a.shape[rem_a[j]];
                    off_a += v * sta[rem_a[j]];
                    j += 1;
                }
                j = 0;
                while j < len(rem_b) {
                    let v = (c / strb[j]) % b.shape[rem_b[j]];
                    off_b += v * stb[rem_b[j]];
                    j += 1;
                }
                acc += core.to_float_safe(a.data[off_a]) * core.to_float_safe(b.data[off_b]);
                t += 1;
            }
            data[r * cols + c] = acc;
            c += 1;
        }
        r += 1;
    }
    if len(out_shape) == 0 {
        out_shape.push(1);
    }
    return new NDArray(out_shape, data, "float");
}

/// Einstein summation for one or two operands, e.g. "ij,jk->ik",
/// "ij->ji", "ij->i", "i,i->", "ij,ij->ij".
/// Repeated labels inside one operand are not supported (no diagonals).
public fn einsum(spec: string, ops: list) {
    if len(ops) < 1 {
        throw "einsum: need at least one operand";
    }
    if len(ops) > 2 {
        throw "einsum: at most two operands";
    }
    let parts = spec.split("->");
    if len(parts) != 2 {
        throw "einsum: spec must look like 'ij,jk->ik'";
    }
    let lhs = parts[0].split(",");
    let rhs = parts[1].trim();
    if len(lhs) != len(ops) {
        throw "einsum: spec names " + string(len(lhs)) + " operands, got " + string(len(ops));
    }
    // dimension of each label
    let dims = map();
    let k = 0;
    while k < len(lhs) {
        let sub = lhs[k].trim();
        let arr = ops[k];
        core.check_array_pub("einsum", arr);
        if len(sub) != len(arr.shape) {
            throw "einsum: subscript '" + sub + "' has " + string(len(sub)) + " labels for a " + string(len(arr.shape)) + "-D operand";
        }
        let i = 0;
        while i < len(sub) {
            let ch = sub.slice(i, i + 1);
            if dims.has(ch) {
                if dims[ch] != arr.shape[i] {
                    throw "einsum: label '" + ch + "' has conflicting sizes";
                }
            } else {
                dims.set(ch, arr.shape[i]);
            }
            i += 1;
        }
        k += 1;
    }
    let out_labels = list();
    let i2 = 0;
    while i2 < len(rhs) {
        out_labels.push(rhs.slice(i2, i2 + 1));
        i2 += 1;
    }
    // every label not in the output is contracted
    let all_labels = list();
    let ks = dims.keys();
    k = 0;
    while k < len(ks) {
        all_labels.push(string(ks[k]));
        k += 1;
    }
    let out_shape = list();
    k = 0;
    while k < len(out_labels) {
        if not dims.has(out_labels[k]) {
            throw "einsum: output label '" + out_labels[k] + "' never appears on the left";
        }
        out_shape.push(dims[out_labels[k]]);
        k += 1;
    }
    let total_out = 1;
    k = 0;
    while k < len(out_shape) {
        total_out *= out_shape[k];
        k += 1;
    }
    let data = list();
    let z = 0;
    while z < total_out {
        data.push(0.0);
        z += 1;
    }
    // odometer over every label
    let idx = map();
    k = 0;
    while k < len(all_labels) {
        idx.set(all_labels[k], 0);
        k += 1;
    }
    let strides_out = core.compute_strides(out_shape);
    let done = false;
    while not done {
        let acc = 1.0;
        let kk = 0;
        while kk < len(ops) {
            let sub = lhs[kk].trim();
            let arr = ops[kk];
            let st = core.compute_strides(arr.shape);
            let off = 0;
            let i = 0;
            while i < len(sub) {
                off += idx[sub.slice(i, i + 1)] * st[i];
                i += 1;
            }
            acc *= core.to_float_safe(arr.data[off]);
            kk += 1;
        }
        let ooff = 0;
        let i = 0;
        while i < len(out_labels) {
            ooff += idx[out_labels[i]] * strides_out[i];
            i += 1;
        }
        data[ooff] += acc;
        // advance the odometer (last label fastest)
        let d = len(all_labels) - 1;
        while d >= 0 {
            let lab = all_labels[d];
            idx[lab] += 1;
            if idx[lab] < dims[lab] {
                break;
            }
            idx[lab] = 0;
            d -= 1;
        }
        if d < 0 {
            done = true;
        }
    }
    if len(out_shape) == 0 {
        return data[0];
    }
    return new NDArray(out_shape, data, "float");
}
