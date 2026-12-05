// poly.mt — polynomial arithmetic in coefficient form.
//
// numerics.mt already evaluates, fits, differentiates, integrates and roots
// polynomials (polyval, polyfit, polyder, polyint, polyroots). What is missing
// is arithmetic: adding, multiplying and dividing coefficient vectors, plus
// the companion matrix that connects a polynomial to its eigenproblem. That is
// this module — numpy's poly1d operator set.
//
// Coefficients are ordered highest degree first, exactly like numpy:
//   polyval(list(1, 0, -1), 2)  // x^2 - 1 at x = 2 -> 3
//
// `deriv` and `integ` are the numpy 2.x spellings of polyder / polyint.

import "core" as core;
import "numerics" as num;
import { NDArray } from "core";

// ---------------------------------------------------------------------------
// coefficient helpers
// ---------------------------------------------------------------------------

/// Drop leading zero coefficients (numpy polytrim).
public fn polytrim(p) {
    let coeffs = as_coeffs(p);
    let start = 0;
    while start < len(coeffs) - 1 and coeffs[start] == 0.0 {
        start += 1;
    }
    let out = list();
    let i = start;
    while i < len(coeffs) {
        out.push(coeffs[i]);
        i += 1;
    }
    return new NDArray(list(len(out)), out, "float", "float64");
}

/// Degree of a polynomial (-1 for the zero polynomial).
public fn polydegree(p) -> int {
    let t = polytrim(p);
    if t.size() == 1 and t.data[0] == 0.0 {
        return -1;
    }
    return t.size() - 1;
}

fn as_coeffs(p) -> list {
    let src = p;
    if core.is_array(src) {
        src = src.flatten().data;
    }
    let out = list();
    let i = 0;
    while i < len(src) {
        out.push(core.to_float_safe(src[i]));
        i += 1;
    }
    if len(out) == 0 {
        throw "polynomial: empty coefficient list";
    }
    return out;
}

// Pad a coefficient list with leading zeros to length n.
fn pad_lead(xs: list, n: int) -> list {
    let out = list();
    let i = len(xs);
    while i < n {
        out.push(0.0);
        i += 1;
    }
    i = 0;
    while i < len(xs) {
        out.push(xs[i]);
        i += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// arithmetic
// ---------------------------------------------------------------------------

/// Sum of two polynomials.
public fn polyadd(a, b) {
    let x = as_coeffs(a);
    let y = as_coeffs(b);
    let n = len(x);
    if len(y) > n {
        n = len(y);
    }
    let xp = pad_lead(x, n);
    let yp = pad_lead(y, n);
    let out = list();
    let i = 0;
    while i < n {
        out.push(xp[i] + yp[i]);
        i += 1;
    }
    return polytrim(new NDArray(list(n), out, "float"));
}

/// Difference of two polynomials.
public fn polysub(a, b) {
    let x = as_coeffs(a);
    let y = as_coeffs(b);
    let n = len(x);
    if len(y) > n {
        n = len(y);
    }
    let xp = pad_lead(x, n);
    let yp = pad_lead(y, n);
    let out = list();
    let i = 0;
    while i < n {
        out.push(xp[i] - yp[i]);
        i += 1;
    }
    return polytrim(new NDArray(list(n), out, "float"));
}

/// Product of two polynomials (convolution of coefficients).
public fn polymul(a, b) {
    let x = as_coeffs(a);
    let y = as_coeffs(b);
    let n = len(x) + len(y) - 1;
    let out = list();
    let i = 0;
    while i < n {
        out.push(0.0);
        i += 1;
    }
    i = 0;
    while i < len(x) {
        let j = 0;
        while j < len(y) {
            out[i + j] += x[i] * y[j];
            j += 1;
        }
        i += 1;
    }
    return new NDArray(list(n), out, "float", "float64");
}

/// Raise a polynomial to a non-negative integer power.
public fn polypow(a, n: int) {
    if n < 0 {
        throw "polypow: exponent must be >= 0";
    }
    let base = as_coeffs(a);
    let acc = list(1.0);
    let k = 0;
    while k < n {
        let prod = polymul(acc, base);
        acc = list();
        let i = 0;
        while i < len(prod.data) {
            acc.push(prod.data[i]);
            i += 1;
        }
        k += 1;
    }
    return new NDArray(list(len(acc)), acc, "float", "float64");
}

/// Polynomial division: a = q*b + r (numpy polydiv).
///
/// Returns map("quotient", q, "remainder", r). Division by the zero
/// polynomial throws.
public fn polydiv(a, b) {
    let num_coeffs = as_coeffs(a);
    let den = as_coeffs(b);
    let dn = len(den);
    while dn > 1 and den[0] == 0.0 {
        // drop leading zeros of the divisor
        let trimmed = list();
        let i = 1;
        while i < len(den) {
            trimmed.push(den[i]);
            i += 1;
        }
        den = trimmed;
        dn = len(den);
    }
    if dn == 1 and den[0] == 0.0 {
        throw "polydiv: division by the zero polynomial";
    }
    let rem = list();
    let i = 0;
    while i < len(num_coeffs) {
        rem.push(num_coeffs[i]);
        i += 1;
    }
    let qlen = len(rem) - dn + 1;
    if qlen < 1 {
        return map(
            "quotient", new NDArray(list(1), list(0.0), "float", "float64"),
            "remainder", polytrim(new NDArray(list(len(rem)), rem, "float"))
        );
    }
    let quot = list();
    i = 0;
    while i < qlen {
        quot.push(0.0);
        i += 1;
    }
    i = 0;
    while i < qlen {
        let factor = rem[i] / den[0];
        quot[i] = factor;
        let j = 0;
        while j < dn {
            rem[i + j] -= factor * den[j];
            j += 1;
        }
        i += 1;
    }
    let tail = list();
    i = qlen;
    while i < len(rem) {
        tail.push(rem[i]);
        i += 1;
    }
    if len(tail) == 0 {
        tail.push(0.0);
    }
    return map(
        "quotient", polytrim(new NDArray(list(len(quot)), quot, "float")),
        "remainder", polytrim(new NDArray(list(len(tail)), tail, "float"))
    );
}

// ---------------------------------------------------------------------------
// calculus aliases and structure
// ---------------------------------------------------------------------------

/// Derivative of a polynomial (numpy polyder / deriv).
public fn deriv(p, m: int = 1) {
    let cur = p;
    let k = 0;
    while k < m {
        cur = num.polyder(cur);
        k += 1;
    }
    return cur;
}

/// Antiderivative with constant `k` (numpy polyint / integ).
public fn integ(p, m: int = 1, k: float = 0.0) {
    let cur = p;
    let j = 0;
    while j < m {
        cur = num.polyint(cur, k);
        j += 1;
    }
    return cur;
}

/// Companion matrix of a polynomial (numpy polycompanion).
///
/// Its eigenvalues are the roots, which is how numpy's roots() works.
public fn polycompanion(p) {
    let coeffs = as_coeffs(polytrim(p).to_list());
    let n = len(coeffs) - 1;
    if n < 1 {
        throw "polycompanion: polynomial must have degree >= 1";
    }
    let lead = coeffs[0];
    if lead == 0.0 {
        throw "polycompanion: leading coefficient must be non-zero";
    }
    let data = list();
    let i = 0;
    while i < n * n {
        data.push(0.0);
        i += 1;
    }
    i = 0;
    while i < n {
        if i < n - 1 {
            data[(i + 1) * n + i] = 1.0;
        }
        // last column, top to bottom: -c_n, -c_(n-1), ..., -c_1
        // the + 0.0 turns -0.0 into 0.0 so printed output stays clean
        data[i * n + (n - 1)] = -coeffs[n - i] / lead + 0.0;
        i += 1;
    }
    return new NDArray(list(n, n), data, "float", "float64");
}

/// Polynomial whose roots are the given values (numpy poly).
public fn polyfromroots(roots) {
    let r = as_coeffs(roots);
    let coeffs = list(1.0);
    let i = 0;
    while i < len(r) {
        let next = list();
        let k = 0;
        while k <= len(coeffs) {
            next.push(0.0);
            k += 1;
        }
        k = 0;
        while k < len(coeffs) {
            next[k] += coeffs[k];
            next[k + 1] -= coeffs[k] * r[i];
            k += 1;
        }
        coeffs = next;
        i += 1;
    }
    return new NDArray(list(len(coeffs)), coeffs, "float", "float64");
}

/// Evaluate a polynomial at one point or over an array (numpy polyval).
public fn poly_eval(p, x) {
    return num.polyval(p, x);
}

/// Roots of a polynomial, real parts only (delegates to numerics).
public fn poly_roots(p) {
    return num.polyroots(p);
}
