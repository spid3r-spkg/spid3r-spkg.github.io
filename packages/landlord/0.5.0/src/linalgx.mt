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

/// Einstein summation over any number of operands (numpy einsum).
///
/// Examples: "ij,jk->ik" (matmul), "ii->i" (diagonal), "ij->ji" (transpose),
/// "ij->" (total sum), "i,j->ij" (outer product).
/// Ellipsis ("...") is not supported — pass explicit labels instead.
public fn einsum_multi(spec: string, arrays: list) {
    if len(arrays) == 0 {
        throw "einsum: no operands";
    }
    if spec.contains("...") {
        throw "einsum: ellipsis is not supported (write the labels explicitly)";
    }
    let parsed = parse_einsum(spec);
    let subs = parsed[0];
    let out_subs = parsed[1];
    if len(subs) != len(arrays) {
        throw "einsum: " + string(len(subs)) + " subscripts for " + string(len(arrays)) + " operands";
    }
    // letters in order of appearance, with their dimension
    let letters = list();
    let dims = list();
    let i = 0;
    while i < len(arrays) {
        let a = arrays[i];
        let sub = subs[i];
        if len(a.shape) != len(sub) {
            throw "einsum: operand " + string(i) + " is " + string(len(a.shape)) + "-D but has subscript '" + sub + "'";
        }
        let k = 0;
        while k < len(sub) {
            let ch = sub[k];
            let at = index_of(letters, ch);
            if at < 0 {
                letters.push(ch);
                dims.push(a.shape[k]);
            } else {
                if dims[at] != a.shape[k] {
                    throw "einsum: label '" + ch + "' has size " + string(dims[at]) + " and " + string(a.shape[k]);
                }
            }
            k += 1;
        }
        i += 1;
    }
    let out_pos = list();
    i = 0;
    while i < len(out_subs) {
        let at = index_of(letters, out_subs[i]);
        if at < 0 {
            throw "einsum: output label '" + out_subs[i] + "' does not appear in any operand";
        }
        out_pos.push(at);
        i += 1;
    }
    let out_shape = list();
    i = 0;
    while i < len(out_pos) {
        out_shape.push(dims[out_pos[i]]);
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
        // decode the flat position into per-letter values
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
            let a = arrays[i];
            let sub = subs[i];
            let a_strides = core.compute_strides(a.shape);
            let off = 0;
            let p = 0;
            while p < len(sub) {
                off += vals[index_of(letters, sub[p])] * a_strides[p];
                p += 1;
            }
            prod *= core.to_float_safe(a.data[off]);
            i += 1;
        }
        let o_off = 0;
        i = 0;
        while i < len(out_pos) {
            o_off += vals[out_pos[i]] * out_strides[i];
            i += 1;
        }
        out_data[o_off] += prod;
        flat += 1;
    }
    return new NDArray(out_shape, out_data, "float", "float64");
}

fn parse_einsum(spec: string) -> list {
    let arrow = spec.split("->");
    let left = arrow[0];
    let subs = left.split(",");
    let out = "";
    if len(arrow) > 1 {
        out = arrow[1];
    } else {
        // implicit output: labels seen exactly once, alphabetically
        let counts = list();
        let labels = list();
        let i = 0;
        while i < len(subs) {
            let k = 0;
            while k < len(subs[i]) {
                let ch = subs[i][k];
                let at = index_of(labels, ch);
                if at < 0 {
                    labels.push(ch);
                    counts.push(1);
                } else {
                    counts[at] += 1;
                }
                k += 1;
            }
            i += 1;
        }
        let picked = list();
        i = 0;
        while i < len(labels) {
            if counts[i] == 1 {
                picked.push(labels[i]);
            }
            i += 1;
        }
        // alphabetical order
        let j = 1;
        while j < len(picked) {
            let key = picked[j];
            let k = j - 1;
            while k >= 0 and picked[k] > key {
                picked[k + 1] = picked[k];
                k -= 1;
            }
            picked[k + 1] = key;
            j += 1;
        }
        i = 0;
        while i < len(picked) {
            out = out + picked[i];
            i += 1;
        }
    }
    return list(subs, out);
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
