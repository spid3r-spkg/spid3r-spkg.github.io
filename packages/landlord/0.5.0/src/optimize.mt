// optimize.mt — numerical optimisation for landlord.
//
// Derivative-free and first-order minimisers that work on plain Spid3r
// closures `fn(x) -> float`, where `x` is a list of coordinates:
//
//   let r = opt.nelder_mead(fn(v) { return (v[0]-3.0)*(v[0]-3.0) + 1.0; },
//                           list(0.0), 1.0e-10, 500).unwrap();
//   r["x"]      // [3.0]
//   r["fx"]     // 1.0
//
// All solvers return ok(map("x", best point, "fx", value, "iterations", n,
// "converged", bool)) so callers can inspect how the run ended. Nothing is
// random: identical inputs give identical iteration counts on every backend.

import "core" as core;
import { NDArray } from "core";
import "mathf" as mf;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn as_point(who: string, x0) -> list {
    if core.is_array(x0) {
        if len(x0.shape) != 1 {
            throw who + ": x0 must be a 1-D vector";
        }
        return core.copy_list(x0.data);
    }
    if type_of(x0) != "list" {
        throw who + ": x0 must be a list or 1-D NDArray";
    }
    let out = list();
    let i = 0;
    while i < len(x0) {
        let v = x0[i];
        if type_of(v) != "float" {
            if type_of(v) != "int" {
                throw who + ": x0 must contain numbers";
            }
        }
        out.push(float(v));
        i += 1;
    }
    return out;
}

fn eval_f(f, x: list) -> float {
    let v = f(core.copy_list(x));
    return core.to_float_safe(v);
}

fn eval_scalar(f, v: float) -> float {
    return core.to_float_safe(f(v));
}

fn norm2(x: list) -> float {
    let acc = 0.0;
    let i = 0;
    while i < len(x) {
        acc += x[i] * x[i];
        i += 1;
    }
    return mf.m_sqrt(acc);
}

/// Central-difference gradient of `f` at `x` (step h).
public fn numerical_gradient(f, x, h: float = 1.0e-5) {
    let p = as_point("numerical_gradient", x);
    let g = list();
    let i = 0;
    while i < len(p) {
        let orig = p[i];
        p[i] = orig + h;
        let fp = eval_f(f, p);
        p[i] = orig - h;
        let fm = eval_f(f, p);
        p[i] = orig;
        g.push((fp - fm) / (2.0 * h));
        i += 1;
    }
    return new NDArray(list(len(g)), g, "float");
}

/// Backtracking Armijo line search along `dir`. Returns the accepted step.
public fn line_search_armijo(f, x, dir, grad, alpha: float = 1.0, c1: float = 1.0e-4) {
    let p = as_point("line_search_armijo", x);
    let d = as_point("line_search_armijo", dir);
    let g = as_point("line_search_armijo", grad);
    if len(p) != len(d) {
        throw "line_search_armijo: x and dir must have equal length";
    }
    if len(p) != len(g) {
        throw "line_search_armijo: x and grad must have equal length";
    }
    let slope = 0.0;
    let i = 0;
    while i < len(p) {
        slope += g[i] * d[i];
        i += 1;
    }
    if slope >= 0.0 {
        return 0.0;
    }
    let f0 = eval_f(f, p);
    let a = alpha;
    let tries = 0;
    while tries < 40 {
        let trial = list();
        i = 0;
        while i < len(p) {
            trial.push(p[i] + a * d[i]);
            i += 1;
        }
        let ft = eval_f(f, trial);
        if ft <= f0 + c1 * a * slope {
            return a;
        }
        a = a * 0.5;
        tries += 1;
    }
    return a;
}

// ---------------------------------------------------------------------------
// scalar minimisation
// ---------------------------------------------------------------------------

/// Golden-section search for a unimodal minimum on [a, b].
public fn golden_section(f, a: float, b: float, tol: float = 1.0e-8, max_iter: int = 200) {
    if b < a {
        throw "golden_section: requires a <= b";
    }
    if tol <= 0.0 {
        throw "golden_section: tol must be positive";
    }
    let gr = 0.6180339887498949;   // 1 / phi
    let c = b - gr * (b - a);
    let d = a + gr * (b - a);
    let fc = eval_scalar(f, c);
    let fd = eval_scalar(f, d);
    let it = 0;
    let converged = false;
    while it < max_iter {
        if mf.m_abs(b - a) <= tol * (1.0 + mf.m_abs(c) + mf.m_abs(d)) {
            converged = true;
            break;
        }
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - gr * (b - a);
            fc = eval_scalar(f, c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + gr * (b - a);
            fd = eval_scalar(f, d);
        }
        it += 1;
    }
    let xm = 0.5 * (a + b);
    let fm = eval_scalar(f, xm);
    return ok(map(
        "x", list(xm),
        "fx", fm,
        "iterations", it,
        "converged", converged
    ));
}

/// Alias of golden_section for scalar problems.
public fn minimize_scalar(f, a: float, b: float, tol: float = 1.0e-8, max_iter: int = 200) {
    return golden_section(f, a, b, tol, max_iter);
}

// ---------------------------------------------------------------------------
// Nelder-Mead simplex (derivative free, multi-dimensional)
// ---------------------------------------------------------------------------

fn simplex_sort(pts: list, vals: list) {
    // insertion sort by value, keeping pts and vals in step
    let i = 1;
    while i < len(vals) {
        let v = vals[i];
        let p = pts[i];
        let j = i - 1;
        while j >= 0 {
            if vals[j] > v {
                vals[j + 1] = vals[j];
                pts[j + 1] = pts[j];
                j -= 1;
            } else {
                break;
            }
        }
        vals[j + 1] = v;
        pts[j + 1] = p;
        i += 1;
    }
}

fn centroid(pts: list, n: int) -> list {
    let c = list();
    let k = 0;
    while k < n {
        c.push(0.0);
        k += 1;
    }
    let i = 0;
    while i < n {
        let p = pts[i];
        let j = 0;
        while j < n {
            c[j] += p[j];
            j += 1;
        }
        i += 1;
    }
    let j2 = 0;
    while j2 < n {
        c[j2] = c[j2] / float(n);
        j2 += 1;
    }
    return c;
}

fn point_step(c: list, p: list, alpha: float) -> list {
    let out = list();
    let i = 0;
    while i < len(c) {
        out.push(c[i] + alpha * (p[i] - c[i]));
        i += 1;
    }
    return out;
}

/// Nelder-Mead simplex minimiser.
public fn nelder_mead(f, x0, tol: float = 1.0e-8, max_iter: int = 1000) {
    let start = as_point("nelder_mead", x0);
    let n = len(start);
    if n == 0 {
        throw "nelder_mead: x0 must have at least one coordinate";
    }
    let pts = list();
    pts.push(core.copy_list(start));
    let step = 0.05;
    let i = 0;
    while i < n {
        let p = core.copy_list(start);
        let delta = step;
        if p[i] == 0.0 {
            delta = 0.00025;
        }
        p[i] = p[i] + delta;
        pts.push(p);
        i += 1;
    }
    let vals = list();
    i = 0;
    while i < len(pts) {
        vals.push(eval_f(f, pts[i]));
        i += 1;
    }
    simplex_sort(pts, vals);
    let it = 0;
    let converged = false;
    while it < max_iter {
        // spread test: both function values and simplex size
        let spread = mf.m_abs(vals[n] - vals[0]);
        let size = 0.0;
        let k = 1;
        while k <= n {
            let d = list();
            let j = 0;
            while j < n {
                d.push(pts[k][j] - pts[0][j]);
                j += 1;
            }
            let s = norm2(d);
            if s > size {
                size = s;
            }
            k += 1;
        }
        if spread <= tol {
            if size <= tol {
                converged = true;
                break;
            }
        }
        let c = centroid(pts, n);
        // reflection
        let xr = point_step(c, pts[n], -1.0);
        let fr = eval_f(f, xr);
        if fr < vals[0] {
            // expansion
            let xe = point_step(c, pts[n], -2.0);
            let fe = eval_f(f, xe);
            if fe < fr {
                pts[n] = xe;
                vals[n] = fe;
            } else {
                pts[n] = xr;
                vals[n] = fr;
            }
        } elif fr < vals[n - 1] {
            pts[n] = xr;
            vals[n] = fr;
        } else {
            // contraction
            let outside = false;
            if fr < vals[n] {
                outside = true;
            }
            let xc = point_step(c, pts[n], 0.5);
            if outside {
                xc = point_step(c, pts[n], -0.5);
            }
            let fc = eval_f(f, xc);
            let accept = false;
            if outside {
                if fc <= fr {
                    accept = true;
                }
            } else {
                if fc < vals[n] {
                    accept = true;
                }
            }
            if accept {
                pts[n] = xc;
                vals[n] = fc;
            } else {
                // shrink towards the best vertex
                let s = 1;
                while s <= n {
                    let j = 0;
                    while j < n {
                        pts[s][j] = pts[0][j] + 0.5 * (pts[s][j] - pts[0][j]);
                        j += 1;
                    }
                    vals[s] = eval_f(f, pts[s]);
                    s += 1;
                }
            }
        }
        simplex_sort(pts, vals);
        it += 1;
    }
    return ok(map(
        "x", core.copy_list(pts[0]),
        "fx", vals[0],
        "iterations", it,
        "converged", converged
    ));
}

// ---------------------------------------------------------------------------
// first-order methods
// ---------------------------------------------------------------------------

/// Gradient descent with optional heavy-ball momentum.
/// `grad` may be null to use central differences on `f`.
public fn gradient_descent(f, grad, x0, lr: float = 0.1, max_iter: int = 500, tol: float = 1.0e-8, momentum: float = 0.0) {
    let x = as_point("gradient_descent", x0);
    let n = len(x);
    if n == 0 {
        throw "gradient_descent: x0 must have at least one coordinate";
    }
    if lr <= 0.0 {
        throw "gradient_descent: lr must be positive";
    }
    let v = list();
    let i = 0;
    while i < n {
        v.push(0.0);
        i += 1;
    }
    let it = 0;
    let converged = false;
    while it < max_iter {
        let g = grad_at(f, grad, x);
        if norm2(g) <= tol {
            converged = true;
            break;
        }
        let k = 0;
        while k < n {
            v[k] = momentum * v[k] - lr * g[k];
            x[k] = x[k] + v[k];
            k += 1;
        }
        it += 1;
    }
    return ok(map(
        "x", x,
        "fx", eval_f(f, x),
        "iterations", it,
        "converged", converged
    ));
}

fn grad_at(f, grad, x: list) -> list {
    if grad == null {
        let g = numerical_gradient(f, x, 1.0e-5);
        return core.copy_list(g.data);
    }
    let raw = grad(core.copy_list(x));
    if core.is_array(raw) {
        return core.copy_list(raw.data);
    }
    if type_of(raw) != "list" {
        throw "gradient_descent: grad must return a list or NDArray";
    }
    let out = list();
    let i = 0;
    while i < len(raw) {
        out.push(core.to_float_safe(raw[i]));
        i += 1;
    }
    return out;
}

/// Adam (adaptive moment estimation).
public fn adam(f, grad, x0, lr: float = 0.05, max_iter: int = 500, tol: float = 1.0e-8) {
    let x = as_point("adam", x0);
    let n = len(x);
    if n == 0 {
        throw "adam: x0 must have at least one coordinate";
    }
    let b1 = 0.9;
    let b2 = 0.999;
    let eps = 1.0e-8;
    let m = list();
    let v = list();
    let i = 0;
    while i < n {
        m.push(0.0);
        v.push(0.0);
        i += 1;
    }
    let it = 0;
    let converged = false;
    while it < max_iter {
        let g = grad_at(f, grad, x);
        if norm2(g) <= tol {
            converged = true;
            break;
        }
        let t = float(it + 1);
        let c1 = 1.0 - mf.m_pow(b1, t);
        let c2 = 1.0 - mf.m_pow(b2, t);
        let k = 0;
        while k < n {
            m[k] = b1 * m[k] + (1.0 - b1) * g[k];
            v[k] = b2 * v[k] + (1.0 - b2) * g[k] * g[k];
            let mhat = m[k] / c1;
            let vhat = v[k] / c2;
            x[k] = x[k] - lr * mhat / (mf.m_sqrt(vhat) + eps);
            k += 1;
        }
        it += 1;
    }
    return ok(map(
        "x", x,
        "fx", eval_f(f, x),
        "iterations", it,
        "converged", converged
    ));
}
