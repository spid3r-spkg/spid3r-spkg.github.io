// rand.mt — seeded pseudo-randomness for landlord.
//
// Engine: Marsaglia's xorshift128 operating on four 32-bit words. Only
// shifts and xors are used (plus masking), so no intermediate ever exceeds
// the 64-bit int range where Spid3r throws on overflow. Output is mixed to
// a 24-bit float mantissa for uniform draws, and Box–Muller supplies the
// normal distribution.
//
// A module-level default generator backs every function; set_seed() makes
// runs reproducible and get_state/set_state can snapshot/restore streams.

import "core" as core;
import { NDArray } from "core";
import "mathf" as mf;

const MASK32: int = 0xFFFFFFFF;

// xorshift128 state (never all-zero)
let s_x: int = 123456789;
let s_y: int = 362436069;
let s_z: int = 521288629;
let s_w: int = 88675123;

// cached second normal draw from Box-Muller pairs
let s_spare: float = nan();

/// Seed the default generator. Equal seeds always produce equal streams.
public fn set_seed(seed: int) {
    // splitmix32-style expansion of the seed into the four state words
    let z = seed & MASK32;
    if z == 0 {
        z = 0x9E3779B9;
    }
    s_x = mix32(z + 0x85EBCA6B);
    s_y = mix32(s_x + 0xC2B2AE35);
    s_z = mix32(s_y + 0x27D4EB2F);
    s_w = mix32(s_z + 0x165667B1);
    if s_x == 0 {
        if s_y == 0 {
            if s_z == 0 {
                if s_w == 0 {
                    s_x = 123456789;
                    s_y = 362436069;
                    s_z = 521288629;
                    s_w = 88675123;
                }
            }
        }
    }
    s_spare = nan();
}

fn mix32(v: int) -> int {
    let z = v & MASK32;
    z = (z ^ (z >> 16)) & MASK32;
    z = (z * 0x21F0AA95) & MASK32;
    z = (z ^ (z >> 15)) & MASK32;
    z = (z * 0x735A2D97) & MASK32;
    z = (z ^ (z >> 15)) & MASK32;
    return z;
}

/// Snapshot the current generator state.
public fn get_state() -> map {
    return map(
        "x", s_x,
        "y", s_y,
        "z", s_z,
        "w", s_w,
        "spare", s_spare
    );
}

/// Restore a state captured by get_state().
public fn set_state(st: map) {
    s_x = st["x"];
    s_y = st["y"];
    s_z = st["z"];
    s_w = st["w"];
    s_spare = st["spare"];
}

// 32-bit xorshift128 step, returns the new w word.
fn next_u32() -> int {
    let t = (s_x ^ ((s_x << 11) & MASK32)) & MASK32;
    s_x = s_y;
    s_y = s_z;
    s_z = s_w;
    s_w = (s_w ^ (s_w >> 19) ^ t) & MASK32;
    return s_w;
}

/// Uniform float in [0, 1).
public fn rand() -> float {
    return float(next_u32() >> 8) / 16777216.0;
}

/// Uniform float in [lo, hi).
public fn uniform(lo: float, hi: float) -> float {
    return lo + (hi - lo) * rand();
}

/// Uniform integer in [lo, hi] inclusive (both ends).
public fn randint(lo: int, hi: int) -> int {
    if hi < lo {
        throw "randint: hi must be >= lo";
    }
    let range = hi - lo + 1;
    // 16-bit multiply-high keeps products inside 64 bits
    let hi16 = next_u32() >> 16;
    return lo + int(float(hi16) * float(range) / 65536.0);
}

/// Standard normal N(0, 1) via Box-Muller.
public fn normal() -> float {
    if not is_nan(s_spare) {
        let v = s_spare;
        s_spare = nan();
        return v;
    }
    let u1 = rand();
    let u2 = rand();
    if u1 < 1.0e-300 {
        u1 = 1.0e-300;
    }
    let r = mf.m_sqrt(-2.0 * mf.m_ln(u1));
    let theta = 6.283185307179586 * u2;
    s_spare = r * mf.m_sin(theta);
    return r * mf.m_cos(theta);
}

/// Normal with mean mu and standard deviation sigma.
public fn normal_dist(mu: float, sigma: float) -> float {
    return mu + sigma * normal();
}

/// Bernoulli trial: true with probability p.
public fn bernoulli(p: float) -> bool {
    if p < 0.0 {
        if p > 1.0 {
            throw "bernoulli: p must be in [0, 1]";
        }
    }
    if p > 1.0 {
        throw "bernoulli: p must be in [0, 1]";
    }
    return rand() < p;
}

/// Binomial count of successes in n trials (exact sum for small n).
public fn binomial(n: int, p: float) -> int {
    let successes = 0;
    let k = 0;
    while k < n {
        if bernoulli(p) {
            successes += 1;
        }
        k += 1;
    }
    return successes;
}

/// Poisson draw with mean lambda (Knuth's method; lambda <= 720).
public fn poisson(lambda: float) -> int {
    if lambda < 0.0 {
        throw "poisson: lambda must be >= 0";
    }
    if lambda > 720.0 {
        throw "poisson: lambda must be <= 720";
    }
    if lambda == 0.0 {
        return 0;
    }
    let l = mf.m_exp(-lambda);
    let k = 0;
    let p = 1.0;
    while true {
        p = p * rand();
        if p <= l {
            break;
        }
        k += 1;
    }
    return k;
}

/// Exponential draw with rate parameter (mean 1/rate).
public fn exponential(rate: float) -> float {
    if rate <= 0.0 {
        throw "exponential: rate must be > 0";
    }
    let u = rand();
    if u < 1.0e-300 {
        u = 1.0e-300;
    }
    return -mf.m_ln(u) / rate;
}

/// Random permutation of 0..n-1 as an int array.
/// Gamma sample (shape k, scale theta) by Marsaglia-Tsang.
public fn gamma(shape: float, scale: float = 1.0) -> float {
    if shape <= 0.0 {
        throw "gamma: shape must be positive";
    }
    if scale <= 0.0 {
        throw "gamma: scale must be positive";
    }
    if shape < 1.0 {
        // boost: Gamma(k) = Gamma(k+1) * U^(1/k)
        let u = rand();
        while u <= 0.0 {
            u = rand();
        }
        return gamma(shape + 1.0, scale) * pow(u, 1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / sqrt(9.0 * d);
    let guard = 0;
    while guard < 1000 {
        let x = normal();
        let v = 1.0 + c * x;
        if v > 0.0 {
            let v3 = v * v * v;
            let u2 = rand();
            if u2 < 1.0 - 0.0331 * x * x * x * x {
                return scale * d * v3;
            }
            if mf.m_ln(u2) < 0.5 * x * x + d * (1.0 - v3 + mf.m_ln(v3)) {
                return scale * d * v3;
            }
        }
        guard += 1;
    }
    return scale * d;
}

/// Beta sample on [0, 1] as the ratio of two gammas.
public fn beta_sample(a: float, b: float) -> float {
    if a <= 0.0 {
        throw "beta_sample: a must be positive";
    }
    if b <= 0.0 {
        throw "beta_sample: b must be positive";
    }
    let x = gamma(a, 1.0);
    let y = gamma(b, 1.0);
    if x + y == 0.0 {
        return 0.5;
    }
    return x / (x + y);
}

/// Chi-square sample with `df` degrees of freedom.
public fn chi2_sample(df: float) -> float {
    if df <= 0.0 {
        throw "chi2_sample: df must be positive";
    }
    return gamma(0.5 * df, 2.0);
}

/// Student-t sample.
public fn t_sample(df: float) -> float {
    if df <= 0.0 {
        throw "t_sample: df must be positive";
    }
    let z = normal();
    let c = chi2_sample(df) / df;
    if c <= 0.0 {
        return z;
    }
    return z / sqrt(c);
}

/// Log-normal sample.
public fn lognormal_sample(mu: float = 0.0, sigma: float = 1.0) -> float {
    if sigma <= 0.0 {
        throw "lognormal_sample: sigma must be positive";
    }
    return exp(mu + sigma * normal());
}

/// Weibull sample with shape k and scale lam.
public fn weibull_sample(k: float, lam: float = 1.0) -> float {
    if k <= 0.0 {
        throw "weibull_sample: k must be positive";
    }
    if lam <= 0.0 {
        throw "weibull_sample: lam must be positive";
    }
    let u = rand();
    while u <= 0.0 {
        u = rand();
    }
    return lam * pow(-mf.m_ln(u), 1.0 / k);
}

public fn permutation(n: int) {
    let data = list();
    let i = 0;
    while i < n {
        data.push(i);
        i += 1;
    }
    shuffle(data);
    return new NDArray(list(n), data, "int");
}

/// In-place Fisher-Yates shuffle of a list.
public fn shuffle(xs: list) {
    let i = len(xs) - 1;
    while i > 0 {
        let j = randint(0, i);
        let t = xs[i];
        xs[i] = xs[j];
        xs[j] = t;
        i -= 1;
    }
}

/// Pick `n` elements from `xs` (list or 1-D array). With replacement when
/// replace is true (default), otherwise a sample without replacement.
public fn choice(xs, n: int, replace: bool = true) {
    let pool = xs;
    let dt = "float";
    if core.is_array(pool) {
        if len(pool.shape) != 1 {
            throw "choice: source must be 1-D";
        }
        dt = pool.dtype;
    } else {
        let tmp = list();
        let i = 0;
        while i < len(pool) {
            tmp.push(pool[i]);
            i += 1;
        }
        pool = tmp;
        dt = "mixed";
    }
    let m = 0;
    if core.is_array(pool) {
        m = pool.shape[0];
    } else {
        m = len(pool);
    }
    if n < 0 {
        throw "choice: n must be >= 0";
    }
    if not replace {
        if n > m {
            throw "choice: cannot sample " + string(n) + " items without replacement from " + string(m);
        }
    }
    let out = list();
    if replace {
        let i = 0;
        while i < n {
            let j = randint(0, m - 1);
            out.push(pick_at(pool, j));
            i += 1;
        }
    } else {
        let indices = permutation(m);
        let i2 = 0;
        while i2 < n {
            out.push(pick_at(pool, indices.data[i2]));
            i2 += 1;
        }
    }
    if dt == "mixed" {
        return out;
    }
    return new NDArray(list(n), out, dt);
}

fn pick_at(pool, i: int) {
    if core.is_array(pool) {
        return pool.data[i];
    }
    return pool[i];
}

// ---------------------------------------------------------------------------
// array builders
// ---------------------------------------------------------------------------

/// Array of uniform [0, 1) values with the given shape.
public fn rand_array(shape: list) {
    let total = 1;
    let i = 0;
    while i < len(shape) {
        total *= shape[i];
        i += 1;
    }
    let data = list();
    i = 0;
    while i < total {
        data.push(rand());
        i += 1;
    }
    return new NDArray(core.copy_list(shape), data, "float");
}

/// Array of uniform [lo, hi) values.
public fn uniform_array(shape: list, lo: float, hi: float) {
    let a = rand_array(shape);
    let data = list();
    let i = 0;
    while i < len(a.data) {
        data.push(lo + (hi - lo) * a.data[i]);
        i += 1;
    }
    return new NDArray(core.copy_list(shape), data, "float");
}

/// Array of integers in [lo, hi] inclusive.
public fn randint_array(shape: list, lo: int, hi: int) {
    let total = 1;
    let i = 0;
    while i < len(shape) {
        total *= shape[i];
        i += 1;
    }
    let data = list();
    i = 0;
    while i < total {
        data.push(randint(lo, hi));
        i += 1;
    }
    return new NDArray(core.copy_list(shape), data, "int");
}

/// Array of standard normals.
public fn normal_array(shape: list) {
    let total = 1;
    let i = 0;
    while i < len(shape) {
        total *= shape[i];
        i += 1;
    }
    let data = list();
    i = 0;
    while i < total {
        data.push(normal());
        i += 1;
    }
    return new NDArray(core.copy_list(shape), data, "float");
}

/// Array of N(mu, sigma^2) values.
public fn normal_dist_array(shape: list, mu: float, sigma: float) {
    let a = normal_array(shape);
    let data = list();
    let i = 0;
    while i < len(a.data) {
        data.push(mu + sigma * a.data[i]);
        i += 1;
    }
    return new NDArray(core.copy_list(shape), data, "float");
}

/// Array of 0/1 Bernoulli draws (int dtype).
public fn bernoulli_array(shape: list, p: float) {
    let total = 1;
    let i = 0;
    while i < len(shape) {
        total *= shape[i];
        i += 1;
    }
    let data = list();
    i = 0;
    while i < total {
        if bernoulli(p) {
            data.push(1);
        } else {
            data.push(0);
        }
        i += 1;
    }
    return new NDArray(core.copy_list(shape), data, "int");
}
