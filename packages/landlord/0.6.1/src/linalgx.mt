// linalgx.mt — the remaining linear-algebra surface.
//
// linalg.mt owns the decompositions (LU, QR, Cholesky, Jacobi eigen, SVD,
// pseudo-inverse), matmul/dot/outer/kron/tensordot, and a two-operand einsum.
// This module fills the gaps numpy users expect around it:
//
//   inner / vdot          inner product and flattened dot
//   multi_dot             optimal parenthesisation of a matrix chain
//   einsum_multi          einsum over any number of operands
//   einsum_path           contraction order for a chain of operands
//
// `einsum_multi` is a general (if not tuned) engine: it walks the full index
// space once, which is exact for every valid subscript string, including
// repeated labels (diagonals) and labels absent from the output (sums).
// Ellipsis broadcasting is not supported and throws.

import "core" as core;
import "linalg" as la;
import { NDArray } from "core";

// ---------------------------------------------------------------------------
// inner products
// ---------------------------------------------------------------------------

/// Inner product over the last axis of each operand (numpy inner).
public fn inner(a, b) {
    core.check_array_pub("inner", a);
    core.check_array_pub("inner", b);
    if len(a.shape) == 1 and len(b.shape) == 1 {
        if a.size() != b.size() {
            throw "inner: vectors of different length (" + string(a.size()) + " vs " + string(b.size()) + ")";
        }
        return la.dot(a, b);
    }
    if len(a.shape) == 0 or len(b.shape) == 0 {
        return la.outer(a, b);
    }
    let na = a.shape[len(a.shape) - 1];
    let nb = b.shape[len(b.shape) - 1];
    if na != nb {
        throw "inner: last dimensions differ (" + string(na) + " vs " + string(nb) + ")";
    }
    // flatten the leading axes and contract the last one
    let a2 = a.reshape(list(a.size() / na, na));
    let b2 = b.reshape(list(b.size() / nb, nb));
    let rows = a2.shape[0];
    let cols = b2.shape[0];
    let data = list();
    let i = 0;
    while i < rows {
        let j = 0;
        while j < cols {
            let acc = 0.0;
            let k = 0;
            while k < na {
                acc += core.to_float_safe(a2.data[i * na + k]) * core.to_float_safe(b2.data[j * na + k]);
                k += 1;
            }
            data.push(acc);
            j += 1;
        }
        i += 1;
    }
    let out_shape = list();
    i = 0;
    while i < len(a.shape) - 1 {
        out_shape.push(a.shape[i]);
        i += 1;
    }
    i = 0;
    while i < len(b.shape) - 1 {
        out_shape.push(b.shape[i]);
        i += 1;
    }
    return new NDArray(out_shape, data, "float", "float64");
}

/// Dot product of two arrays flattened to 1-D (numpy vdot).
///
/// numpy conjugates the first argument for complex input; landlord's arrays
/// are real, so this is the plain dot product.
public fn vdot(a, b) {
    core.check_array_pub("vdot", a);
    core.check_array_pub("vdot", b);
    let x = a.flatten();
    let y = b.flatten();
    if x.size() != y.size() {
        throw "vdot: arrays of different size (" + string(x.size()) + " vs " + string(y.size()) + ")";
    }
    return la.dot(x, y);
}

// ---------------------------------------------------------------------------
// matrix chains
// ---------------------------------------------------------------------------

/// Multiply a chain of 2-D arrays with an optimal parenthesisation.
///
/// Uses the classic O(n^3) cost table (numpy multi_dot), so
/// `multi_dot([A, B, C])` costs the same as the best association rather than
/// always multiplying left to right.
public fn multi_dot(arrays: list) {
    let n = len(arrays);
    if n == 0 {
        throw "multi_dot: empty array list";
    }
    if n == 1 {
        return arrays[0];
    }
    if n == 2 {
        return la.matmul(arrays[0], arrays[1]);
    }
    let dims = chain_dims(arrays);
    let order = chain_order(dims);
    return chain_apply(arrays, order, 0, n - 1);
}

// Shared dimension table: dims[i] is the row count, dims[n] the final column.
fn chain_dims(arrays: list) -> list {
    let dims = list();
    let i = 0;
    while i < len(arrays) {
        let a = arrays[i];
        if len(a.shape) != 2 {
            throw "multi_dot: every operand must be 2-D";
        }
        if i == 0 {
            dims.push(a.shape[0]);
        } else {
            if dims[i] != a.shape[0] {
                throw "multi_dot: shape mismatch at operand " + string(i);
            }
        }
        dims.push(a.shape[1]);
        i += 1;
    }
    return dims;
}

// Cost table -> optimal split table.
fn chain_order(dims: list) -> list {
    let n = len(dims) - 1;
    let cost = list();
    let split = list();
    let i = 0;
    while i < n * n {
        cost.push(0.0);
        split.push(0);
        i += 1;
    }
    let len = 2;
    while len <= n {
        let a = 0;
        while a < n - len + 1 {
            let b = a + len - 1;
            let best = 1.0e300;
            let best_k = a;
            let k = a;
            while k < b {
                let c = cost[a * n + k] + cost[(k + 1) * n + b] + float(dims[a]) * float(dims[k + 1]) * float(dims[b + 1]);
                if c < best {
                    best = c;
                    best_k = k;
                }
                k += 1;
            }
            cost[a * n + b] = best;
            split[a * n + b] = best_k;
            a += 1;
        }
        len += 1;
    }
    return split;
}

fn chain_apply(arrays: list, split: list, i: int, j: int) {
    let n = len(arrays);
    if i == j {
        return arrays[i];
    }
    let k = split[i * n + j];
    let left = chain_apply(arrays, split, i, k);
    let right = chain_apply(arrays, split, k + 1, j);
    return la.matmul(left, right);
}

/// The contraction order `multi_dot` uses, as a list of index pairs.
public fn einsum_path(arrays: list) -> list {
    let n = len(arrays);
    if n < 2 {
        return list();
    }
    let dims = chain_dims(arrays);
    let split = chain_order(dims);
    let out = list();
    let stack = list(list(0, n - 1));
    while len(stack) > 0 {
        let span = stack[len(stack) - 1];
        stack.pop();
        let i = span[0];
        let j = span[1];
        if i < j {
            let k = split[i * n + j];
            out.push(list(i, k));
            out.push(list(k + 1, j));
            stack.push(list(k + 1, j));
            stack.push(list(i, k));
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// general einsum
// ---------------------------------------------------------------------------

/// Einstein summation over any number of operands (numpy einsum), including
/// "..." broadcast ellipses and implicit output.
///
/// Examples: "ij,jk->ik" (matmul), "ii->i" (diagonal), "ij->ji" (transpose),
/// "ij->" (total sum), "i,j->ij" (outer product), "...ij,jk->i...k".
/// `optimize` is accepted for numpy compatibility; the engine walks the full
/// index space and has no optimizer to apply.
public fn einsum(spec: string, arrays: list, optimize = false) {
    let _ = optimize;
    if len(arrays) == 0 {
        throw "einsum: no operands";
    }
    let arrow = spec.split("->");
    if len(arrow) > 2 {
        throw "einsum: spec must contain at most one '->'";
    }
    let subs = arrow[0].split(",");
    if len(subs) != len(arrays) {
        throw "einsum: " + string(len(subs)) + " subscripts for " + string(len(arrays)) + " operands";
    }
    let has_out = len(arrow) > 1;
    let out_sub = "";
    if has_out {
        out_sub = arrow[1].trim();
    }
    // Split each subscript into explicit labels before / after an ellipsis.
    let parsed = list();
    let max_ell = 0;
    let i = 0;
    while i < len(arrays) {
        let p = parse_sub(subs[i].trim());
        let a = arrays[i];
        core.check_array_pub("einsum", a);
        let explicit = len(p[0]) + len(p[2]);
        let rank = len(a.shape);
        let er = 0;
        if p[1] {
            if explicit > rank {
                throw "einsum: more explicit labels than dimensions in operand " + string(i);
            }
            er = rank - explicit;
        } else {
            if explicit != rank {
                throw "einsum: operand " + string(i) + " is " + string(rank) + "-D but has subscript '" + subs[i] + "'";
            }
        }
        if er > max_ell {
            max_ell = er;
        }
        parsed.push(list(p[0], p[1], p[2], rank));
        i += 1;
    }
    // Ellipsis labels must not clash with explicit labels.
    let prefix = "@";
    i = 0;
    while i < len(parsed) {
        let p = parsed[i];
        let k = 0;
        while k < len(p[0]) {
            if p[0][k] == prefix {
                prefix = prefix + "@";
            }
            k += 1;
        }
        k = 0;
        while k < len(p[2]) {
            if p[2][k] == prefix {
                prefix = prefix + "@";
            }
            k += 1;
        }
        i += 1;
    }
    // Broadcast the ellipsis dimensions (size 1 pads the leading positions).
    let ell_dims = list();
    let e = 0;
    while e < max_ell {
        ell_dims.push(1);
        e += 1;
    }
    i = 0;
    while i < len(arrays) {
        let p = parsed[i];
        if p[1] {
            let er = p[3] - len(p[0]) - len(p[2]);
            e = 0;
            while e < er {
                let pos = max_ell - er + e;
                let d = arrays[i].shape[len(p[0]) + e];
                if ell_dims[pos] == 1 and d != 1 {
                    ell_dims[pos] = d;
                } else if d != 1 and ell_dims[pos] != d {
                    throw "einsum: ellipsis dimensions do not broadcast";
                }
                e += 1;
            }
        }
        i += 1;
    }
    // Expand every operand to a full label / shape list.
    let op_labels = list();
    let op_shapes = list();
    i = 0;
    while i < len(arrays) {
        let p = parsed[i];
        let labs = list();
        let shp = list();
        let k = 0;
        while k < len(p[0]) {
            labs.push(p[0][k]);
            shp.push(arrays[i].shape[k]);
            k += 1;
        }
        let er = p[3] - len(p[0]) - len(p[2]);
        e = 0;
        while e < max_ell {
            labs.push(prefix + string(e));
            if e < max_ell - er {
                shp.push(1);
            } else {
                shp.push(arrays[i].shape[len(p[0]) + e - (max_ell - er)]);
            }
            e += 1;
        }
        k = 0;
        while k < len(p[2]) {
            labs.push(p[2][k]);
            shp.push(arrays[i].shape[len(p[0]) + er + k]);
            k += 1;
        }
        op_labels.push(labs);
        op_shapes.push(shp);
        i += 1;
    }
    // Collect labels in first-appearance order; ellipsis labels may broadcast.
    let labels = list();
    let dims = list();
    i = 0;
    while i < len(op_labels) {
        let labs = op_labels[i];
        let shp = op_shapes[i];
        let k = 0;
        while k < len(labs) {
            let lab = labs[k];
            let d = shp[k];
            let at = index_of(labels, lab);
            if at < 0 {
                labels.push(lab);
                dims.push(d);
            } else if d != dims[at] {
                if lab.starts_with(prefix) and dims[at] == 1 {
                    dims[at] = d;
                } else if not (lab.starts_with(prefix) and d == 1) {
                    throw "einsum: label '" + lab + "' has conflicting sizes";
                }
            }
            k += 1;
        }
        i += 1;
    }
    // Resolve the output labels.
    let out_labels = list();
    if has_out {
        let op = parse_sub(out_sub);
        let k = 0;
        while k < len(op[0]) {
            out_labels.push(op[0][k]);
            k += 1;
        }
        if op[1] {
            e = 0;
            while e < max_ell {
                out_labels.push(prefix + string(e));
                e += 1;
            }
        }
        k = 0;
        while k < len(op[2]) {
            out_labels.push(op[2][k]);
            k += 1;
        }
    } else {
        // implicit: ellipsis dims first, then labels seen once, alphabetically
        let counts = list();
        i = 0;
        while i < len(labels) {
            counts.push(0);
            i += 1;
        }
        i = 0;
        while i < len(op_labels) {
            let labs = op_labels[i];
            let k = 0;
            while k < len(labs) {
                counts[index_of(labels, labs[k])] += 1;
                k += 1;
            }
            i += 1;
        }
        let picked = list();
        i = 0;
        while i < max_ell {
            picked.push(prefix + string(i));
            i += 1;
        }
        i = 0;
        while i < len(labels) {
            if counts[i] == 1 and not labels[i].starts_with(prefix) {
                picked.push(labels[i]);
            }
            i += 1;
        }
        let j = max_ell + 1;
        while j < len(picked) {
            let key = picked[j];
            let k = j - 1;
            while k >= max_ell and picked[k] > key {
                picked[k + 1] = picked[k];
                k -= 1;
            }
            picked[k + 1] = key;
            j += 1;
        }
        i = 0;
        while i < len(picked) {
            out_labels.push(picked[i]);
            i += 1;
        }
    }
    i = 0;
    while i < len(out_labels) {
        if index_of(labels, out_labels[i]) < 0 {
            throw "einsum: output label '" + out_labels[i] + "' does not appear in any operand";
        }
        i += 1;
    }
    let out_shape = list();
    i = 0;
    while i < len(out_labels) {
        out_shape.push(dims[index_of(labels, out_labels[i])]);
        i += 1;
    }
    let out_total = 1;
    i = 0;
    while i < len(out_shape) {
        out_total *= out_shape[i];
        i += 1;
    }
    let out_data = list();
    i = 0;
    while i < out_total {
        out_data.push(0.0);
        i += 1;
    }
    let out_strides = core.compute_strides(out_shape);
    let total = 1;
    i = 0;
    while i < len(dims) {
        total *= dims[i];
        i += 1;
    }
    let vals = list();
    i = 0;
    while i < len(dims) {
        vals.push(0);
        i += 1;
    }
    let flat = 0;
    while flat < total {
        let rem = flat;
        let k = len(dims) - 1;
        while k >= 0 {
            vals[k] = rem % dims[k];
            rem = rem / dims[k];
            k -= 1;
        }
        let prod = 1.0;
        i = 0;
        while i < len(arrays) {
            let labs = op_labels[i];
            let a_strides = core.compute_strides(op_shapes[i]);
            let off = 0;
            let p = 0;
            while p < len(labs) {
                let at = index_of(labels, labs[p]);
                if op_shapes[i][p] == dims[at] {
                    off += vals[at] * a_strides[p];
                }
                // otherwise this is a broadcast dimension: stride 0
                p += 1;
            }
            prod *= core.to_float_safe(arrays[i].data[off]);
            i += 1;
        }
        let o_off = 0;
        i = 0;
        while i < len(out_labels) {
            o_off += vals[index_of(labels, out_labels[i])] * out_strides[i];
            i += 1;
        }
        out_data[o_off] += prod;
        flat += 1;
    }
    if len(out_shape) == 0 {
        return out_data[0];
    }
    return new NDArray(out_shape, out_data, "float", "float64");
}

/// Backwards-compatible spelling of `einsum`.
public fn einsum_multi(spec: string, arrays: list) {
    let r = einsum(spec, arrays, false);
    if type_of(r) == "NDArray" {
        return r;
    }
    return new NDArray(list(), list(r), "float", "float64");
}

/// Split a subscript into (labels before ellipsis, has ellipsis, labels after).
fn parse_sub(sub: string) -> list {
    let before = list();
    let after = list();
    let ell = false;
    let i = 0;
    while i < len(sub) {
        if i + 3 <= len(sub) and sub.slice(i, i + 3) == "..." {
            ell = true;
            i += 3;
            continue;
        }
        let ch = sub.slice(i, i + 1);
        if ch != " " {
            if ell {
                after.push(ch);
            } else {
                before.push(ch);
            }
        }
        i += 1;
    }
    return list(before, ell, after);
}

fn index_of(xs: list, ch) -> int {
    let i = 0;
    while i < len(xs) {
        if xs[i] == ch {
            return i;
        }
        i += 1;
    }
    return -1;
}
