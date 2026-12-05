// random.mt — the Generator API: bit generators, seeding and distributions.
//
// rand.mt exposes a module-level xorshift stream (set_seed, uniform, normal,
// ...), which is convenient but global. NumPy's modern design is an object:
// a BitGenerator owns the state, a Generator owns the distributions. This
// module provides that layer:
//
//   SeedSequence(seed)          deterministic seed derivation
//   MT19937(seed)               the numpy legacy Mersenne Twister (faithful)
//   PCG32(seed)                 64-bit LCG + XSH-RR output (PCG family)
//   Generator(bitgen)           random/integers/normal/choice/...
//   default_rng(seed)           Generator over PCG32
//
// Every method is reproducible: the same seed gives the same stream on the
// tree, VM and native backends.
//
// Note on widths: Spid3r has no 128-bit integer, so numpy's PCG64 (128-bit
// state) cannot be reproduced bit-for-bit. PCG32 is the same family with a
// 64-bit state and 32-bit output, which is what the 64-bit runtime can carry.
// MT19937 is bit-identical to numpy.random.RandomState.

import "core" as core;
import { NDArray } from "core";

const MASK16: int = 65535;

// ---------------------------------------------------------------------------
// 64-bit helpers built from 16-bit limbs
// ---------------------------------------------------------------------------

/// The four 16-bit limbs of a 64-bit int (two's complement safe).
public fn limbs64(x: int) -> list {
    return list(
        bit_and(x, MASK16),
        bit_and(shr(x, 16), MASK16),
        bit_and(shr(x, 32), MASK16),
        bit_and(shr(x, 48), MASK16)
    );
}

/// Rebuild a 64-bit int from four 16-bit limbs.
public fn from_limbs(l: list) -> int {
    let lo = l[0] + shl(l[1], 16);
    let hi = l[2] + shl(l[3], 16);
    let hi_signed = hi;
    if hi >= 2147483648 {
        hi_signed = hi - 4294967296;
    }
    return bit_or(shl(hi_signed, 32), lo);
}

/// (a * b) mod 2**64, correct for negative inputs as well.
public fn mul64(a: int, b: int) -> int {
    let la = limbs64(a);
    let lb = limbs64(b);
    let acc = list(0, 0, 0, 0, 0, 0, 0, 0);
    let i = 0;
    while i < 4 {
        let j = 0;
        while j < 4 {
            acc[i + j] += la[i] * lb[j];
            j += 1;
        }
        i += 1;
    }
    let k = 0;
    while k < 7 {
        let carry = shr(acc[k], 16);
        acc[k] = bit_and(acc[k], MASK16);
        acc[k + 1] += carry;
        k += 1;
    }
    return from_limbs(list(acc[0], acc[1], acc[2], acc[3]));
}

// Bit `k` of a 64-bit int, 0 or 1.
fn bit_at(x: int, k: int) -> int {
    let l = limbs64(x);
    return bit_and(shr(l[k / 16], k % 16), 1);
}

// Bits [from, from+31] of x, as an unsigned 32-bit int.
fn bits32(x: int, from: int) -> int {
    let out = 0;
    let i = 31;
    while i >= 0 {
        out = shl(out, 1);
        out += bit_at(x, from + i);
        i -= 1;
    }
    return out;
}

// Rotate a 32-bit value left by r bits.
fn rotl32(v: int, r: int) -> int {
    if r == 0 {
        return v;
    }
    let mask = 4294967295;
    let left = bit_and(shl(v, r), mask);
    let right = shr(v, 32 - r);
    return bit_and(bit_or(left, right), mask);
}

// ---------------------------------------------------------------------------
// SeedSequence
// ---------------------------------------------------------------------------

/// Deterministic 32-bit seed words from any integer, list or null seed.
///
/// Uses the SplitMix-style avalanche `x ^= x >> 30; x *= 0xBF58476D1CE4E5B9`
/// on 16-bit limbs, so it is stable across backends and never overflows.
public fn SeedSequence(seed = null, words: int = 4) -> list {
    let base = 0;
    if seed == null {
        base = unix_ms();
    } elif type_of(seed) == "int" {
        base = seed;
    } elif type_of(seed) == "list" {
        let i = 0;
        while i < len(seed) {
            base = bit_xor(mul64(base, 1664525), int(seed[i]) + i);
            i += 1;
        }
    } else {
        base = int(seed);
    }
    let out = list();
    let state = base;
    let i = 0;
    while i < words {
        state = bit_xor(state, shr(state, 30));
        state = mul64(state, -4749654273563542087);
        state = bit_xor(state, shr(state, 27));
        state = mul64(state, -2833335604311258139);
        state = bit_xor(state, shr(state, 31));
        out.push(bit_and(state, 4294967295));
        i += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// MT19937 — numpy legacy Mersenne Twister
// ---------------------------------------------------------------------------

/// The 32-bit Mersenne Twister used by numpy.random.RandomState.
public class MT19937 {
    public let mt: list;     // 624 state words
    public let index: int;

    fn new(seed = null) {
        // numpy's RandomState(seed) calls init_genrand(seed), which uses the
        // seed itself as state[0] -- it does NOT hash it. SeedSequence is a
        // different (newer) algorithm, so using it here made the whole stream
        // diverge from numpy for every seed except 0 (where the hash of 0 is 0).
        let s = 0;
        if seed == null {
            s = bit_and(SeedSequence(null, 1)[0], 4294967295);
        } elif type_of(seed) == "int" {
            s = bit_and(seed, 4294967295);
        } else {
            s = bit_and(SeedSequence(seed, 1)[0], 4294967295);
        }
        let state = list();
        state.push(s);
        let i = 1;
        while i < 624 {
            let prev = state[i - 1];
            let mixed = bit_xor(prev, shr(prev, 30));
            state.push(bit_and(mul64(mixed, 1812433253) + i, 4294967295));
            i += 1;
        }
        self.mt = state;
        self.index = 624;
    }

    fn twist(self) {
        let i = 0;
        while i < 624 {
            let y = bit_or(bit_and(self.mt[i], 2147483648), bit_and(self.mt[(i + 1) % 624], 2147483647));
            let next = self.mt[(i + 397) % 624];
            let mixed = bit_xor(next, shr(y, 1));
            if y % 2 != 0 {
                mixed = bit_xor(mixed, 2567483615);
            }
            self.mt[i] = mixed;
            i += 1;
        }
        self.index = 0;
    }

    /// Next 32-bit unsigned value.
    public fn next_u32(self) -> int {
        if self.index >= 624 {
            self.twist();
        }
        let y = self.mt[self.index];
        self.index += 1;
        y = bit_xor(y, shr(y, 11));
        y = bit_xor(y, bit_and(shl(y, 7), 2636928640));
        y = bit_xor(y, bit_and(shl(y, 15), 4022730752));
        y = bit_xor(y, shr(y, 18));
        return bit_and(y, 4294967295);
    }

    /// Next 64-bit value assembled from two 32-bit draws.
    public fn next_u64(self) -> int {
        let hi = self.next_u32();
        let lo = self.next_u32();
        let hi_signed = hi;
        if hi >= 2147483648 {
            hi_signed = hi - 4294967296;
        }
        return bit_or(shl(hi_signed, 32), lo);
    }

    /// Uniform float in [0, 1), built exactly like numpy's random_double:
    /// two 32-bit draws give 53 bits of mantissa. A single draw (u32 / 2**32)
    /// only fills 32 bits, so the low digits disagreed with numpy.
    public fn random(self) -> float {
        let a = shr(self.next_u32(), 5);
        let b = shr(self.next_u32(), 6);
        return (float(a) * 67108864.0 + float(b)) / 9007199254740992.0;
    }
}

// ---------------------------------------------------------------------------
// PCG32 — 64-bit LCG with XSH-RR output
// ---------------------------------------------------------------------------

/// PCG-family generator: 64-bit LCG state, 32-bit permuted output.
public class PCG32 {
    public let state: int;
    public let inc: int;

    fn new(seed = null, stream: int = 54) {
        let words = SeedSequence(seed, 2);
        self.state = 0;
        self.inc = bit_or(shl(stream, 1), 1);
        self.next_u32();
        self.state = from_limbs(list(
            bit_and(words[1], MASK16),
            shr(words[1], 16),
            bit_and(words[0], MASK16),
            shr(words[0], 16)
        ));
        self.next_u32();
    }

    /// Next 32-bit output (XSH-RR on the pre-advance state).
    public fn next_u32(self) -> int {
        let old = self.state;
        self.state = mul64(old, 6364136223846793005) + self.inc;
        let x = bit_xor(old, shr(old, 18));
        let shifted = bits32(x, 27);
        let rot = shr(bit_and(shr(old, 48), MASK16), 11);
        return rotl32(shifted, rot);
    }

    /// Next 64-bit value assembled from two 32-bit draws.
    public fn next_u64(self) -> int {
        let hi = self.next_u32();
        let lo = self.next_u32();
        let hi_signed = hi;
        if hi >= 2147483648 {
            hi_signed = hi - 4294967296;
        }
        return bit_or(shl(hi_signed, 32), lo);
    }

    /// Uniform float in [0, 1).
    public fn random(self) -> float {
        return float(self.next_u32()) / 4294967296.0;
    }
}

// ---------------------------------------------------------------------------
// Generator
// ---------------------------------------------------------------------------

/// Distribution sampler over a bit generator (numpy Generator).
///
/// `size` is an int (1-D result) or a shape list; `size = null` returns a
/// scalar. Every method is deterministic for a fixed seed.
public class Generator {
    public let bitgen;

    fn new(bitgen) {
        self.bitgen = bitgen;
    }

    /// Uniform float(s) in [0, 1).
    public fn random(self, size = null) {
        if size == null {
            return self.bitgen.random();
        }
        let shape = as_shape(size);
        let n = size_of(shape);
        let data = list();
        let i = 0;
        while i < n {
            data.push(self.bitgen.random());
            i += 1;
        }
        return new NDArray(shape, data, "float", "float64");
    }

    /// Uniform float(s) in [low, high).
    public fn uniform(self, low: float = 0.0, high: float = 1.0, size = null) {
        let u = self.random(size);
        if size == null {
            return low + (high - low) * u;
        }
        let data = list();
        let i = 0;
        while i < len(u.data) {
            data.push(low + (high - low) * u.data[i]);
            i += 1;
        }
        return new NDArray(core.copy_list(u.shape), data, "float", "float64");
    }

    /// Uniform integers in [low, high) (numpy integers).
    public fn integers(self, low, high = null, size = null) {
        let lo = low;
        let hi = high;
        if hi == null {
            hi = low;
            lo = 0;
        }
        let span = hi - lo;
        if span <= 0 {
            throw "integers: high must be greater than low";
        }
        if size == null {
            let u = self.bitgen.random();
            return lo + int(floor(u * float(span)));
        }
        let shape = as_shape(size);
        let n = size_of(shape);
        let data = list();
        let i = 0;
        while i < n {
            let u = self.bitgen.random();
            let v = lo + int(floor(u * float(span)));
            if v >= hi {
                v = hi - 1;
            }
            data.push(v);
            i += 1;
        }
        return new NDArray(shape, data, "int", "int64");
    }

    /// Standard normal draw(s) via the Box-Muller transform.
    public fn normal(self, loc: float = 0.0, scale: float = 1.0, size = null) {
        let shape = list();
        if size != null {
            shape = as_shape(size);
        }
        let n = 1;
        if size != null {
            n = size_of(shape);
        }
        let data = list();
        let i = 0;
        while i < n {
            let u1 = self.bitgen.random();
            let u2 = self.bitgen.random();
            let z = sqrt(-2.0 * ln(1.0 - u1)) * cos(2.0 * core.PI * u2);
            data.push(loc + scale * z);
            i += 1;
        }
        if size == null {
            return data[0];
        }
        return new NDArray(shape, data, "float", "float64");
    }

    /// Exponential draw(s) with the given scale (mean).
    public fn exponential(self, scale: float = 1.0, size = null) {
        let shape = list();
        let n = 1;
        if size != null {
            shape = as_shape(size);
            n = size_of(shape);
        }
        let data = list();
        let i = 0;
        while i < n {
            let u = self.bitgen.random();
            data.push(-scale * ln(1.0 - u));
            i += 1;
        }
        if size == null {
            return data[0];
        }
        return new NDArray(shape, data, "float", "float64");
    }

    /// Gamma draw(s) by Marsaglia-Tsang (shape k, scale theta).
    public fn gamma(self, shape_param: float = 1.0, scale: float = 1.0, size = null) {
        let shape = list();
        let n = 1;
        if size != null {
            shape = as_shape(size);
            n = size_of(shape);
        }
        let data = list();
        let i = 0;
        while i < n {
            data.push(self.gamma_one(shape_param, scale));
            i += 1;
        }
        if size == null {
            return data[0];
        }
        return new NDArray(shape, data, "float", "float64");
    }

    fn gamma_one(self, k: float, theta: float) -> float {
        if k < 1.0 {
            // boost: Gamma(k) = Gamma(k+1) * U^(1/k)
            let u = self.bitgen.random();
            let g = self.gamma_one(k + 1.0, theta);
            return g * pow(u, 1.0 / k);
        }
        let d = k - 1.0 / 3.0;
        let c = 1.0 / sqrt(9.0 * d);
        let done = false;
        let out = 0.0;
        while not done {
            let x = self.normal(0.0, 1.0, null);
            let v = pow(1.0 + c * x, 3.0);
            if v > 0.0 {
                let u = self.bitgen.random();
                let xx = x * x;
                if ln(u) < 0.5 * xx + d - d * v + d * ln(v) {
                    out = d * v * theta;
                    done = true;
                }
            }
        }
        return out;
    }

    /// Beta draw(s) as the ratio of two gammas.
    public fn beta(self, a: float, b: float, size = null) {
        let shape = list();
        let n = 1;
        if size != null {
            shape = as_shape(size);
            n = size_of(shape);
        }
        let data = list();
        let i = 0;
        while i < n {
            let x = self.gamma_one(a, 1.0);
            let y = self.gamma_one(b, 1.0);
            data.push(x / (x + y));
            i += 1;
        }
        if size == null {
            return data[0];
        }
        return new NDArray(shape, data, "float", "float64");
    }

    /// Binomial draw(s): exact Bernoulli sum for small n, normal approximation
    /// above n = 200 (documented, not silently mixed).
    public fn binomial(self, n: int, p: float, size = null) {
        let shape = list();
        let draws = 1;
        if size != null {
            shape = as_shape(size);
            draws = size_of(shape);
        }
        let data = list();
        let i = 0;
        while i < draws {
            let v = 0;
            if n <= 200 {
                let k = 0;
                while k < n {
                    if self.bitgen.random() < p {
                        v += 1;
                    }
                    k += 1;
                }
            } else {
                let mu = float(n) * p;
                let sd = sqrt(float(n) * p * (1.0 - p));
                let z = self.normal(0.0, 1.0, null);
                v = int(floor(mu + sd * z + 0.5));
                if v < 0 {
                    v = 0;
                }
                if v > n {
                    v = n;
                }
            }
            data.push(v);
            i += 1;
        }
        if size == null {
            return data[0];
        }
        return new NDArray(shape, data, "int", "int64");
    }

    /// Geometric draw(s): number of trials before the first success.
    public fn geometric(self, p: float, size = null) {
        let shape = list();
        let draws = 1;
        if size != null {
            shape = as_shape(size);
            draws = size_of(shape);
        }
        let data = list();
        let i = 0;
        while i < draws {
            let u = self.bitgen.random();
            data.push(int(floor(ln(1.0 - u) / ln(1.0 - p))) + 1);
            i += 1;
        }
        if size == null {
            return data[0];
        }
        return new NDArray(shape, data, "int", "int64");
    }

    /// Poisson draw(s) by Knuth's product method (fine for lambda < 500).
    public fn poisson(self, lam: float = 1.0, size = null) {
        let shape = list();
        let draws = 1;
        if size != null {
            shape = as_shape(size);
            draws = size_of(shape);
        }
        let data = list();
        let i = 0;
        while i < draws {
            let limit = exp(-lam);
            let prod = self.bitgen.random();
            let k = 0;
            while prod > limit {
                k += 1;
                prod *= self.bitgen.random();
            }
            data.push(k);
            i += 1;
        }
        if size == null {
            return data[0];
        }
        return new NDArray(shape, data, "int", "int64");
    }

    /// Sample from a 1-D array or range (numpy choice).
    ///
    /// replace = false performs a partial Fisher-Yates draw.
    public fn choice(self, a, size = null, replace: bool = true, p = null) {
        let pool = a;
        if not core.is_array(pool) {
            pool = core.array(pool, null);
        }
        let flat = pool.flatten();
        let n = flat.size();
        if size == null {
            return flat.data[self.pick_index(n, p, null)];
        }
        let shape = as_shape(size);
        let draws = size_of(shape);
        if not replace and draws > n {
            throw "choice: cannot take " + string(draws) + " samples without replacement from " + string(n) + " items";
        }
        let used = list();
        let i = 0;
        while i < n {
            used.push(false);
            i += 1;
        }
        let data = list();
        i = 0;
        while i < draws {
            let k = self.pick_index(n, p, used);
            used[k] = true;
            data.push(flat.data[k]);
            i += 1;
        }
        return new NDArray(shape, data, flat.dtype, core.dtype_of(flat));
    }

    fn pick_index(self, n: int, p, used) -> int {
        if p != null {
            let w = p;
            if not core.is_array(w) {
                w = core.array(w, null);
            }
            if w.size() != n {
                throw "choice: p must have one probability per item";
            }
            let total = 0.0;
            let i = 0;
            while i < n {
                let wi = core.to_float_safe(w.data[i]);
                if used == null or not used[i] {
                    total += wi;
                }
                i += 1;
            }
            let target = self.bitgen.random() * total;
            let acc = 0.0;
            i = 0;
            while i < n {
                if used == null or not used[i] {
                    acc += core.to_float_safe(w.data[i]);
                    if target <= acc {
                        return i;
                    }
                }
                i += 1;
            }
            return n - 1;
        }
        let k = int(floor(self.bitgen.random() * float(n)));
        if k >= n {
            return n - 1;
        }
        if used == null {
            return k;
        }
        // skip already-used slots
        let tries = 0;
        while used[k] and tries < n * 4 {
            k = int(floor(self.bitgen.random() * float(n)));
            if k >= n {
                k = n - 1;
            }
            tries += 1;
        }
        if used[k] {
            let j = 0;
            while j < n {
                if not used[j] {
                    return j;
                }
                j += 1;
            }
        }
        return k;
    }

    /// Random permutation of 0..n-1, or a shuffled copy of an array.
    public fn permutation(self, x) {
        let n = x;
        let src = null;
        if core.is_array(x) {
            src = x.flatten();
            n = src.size();
        } elif type_of(x) == "list" {
            src = core.array(x, null).flatten();
            n = src.size();
        }
        let idx = list();
        let i = 0;
        while i < n {
            idx.push(i);
            i += 1;
        }
        let k = n - 1;
        while k > 0 {
            let j = int(floor(self.bitgen.random() * float(k + 1)));
            if j > k {
                j = k;
            }
            let tmp = idx[k];
            idx[k] = idx[j];
            idx[j] = tmp;
            k -= 1;
        }
        if src == null {
            return new NDArray(list(n), idx, "int", "int64");
        }
        let data = list();
        i = 0;
        while i < n {
            data.push(src.data[idx[i]]);
            i += 1;
        }
        return new NDArray(list(n), data, src.dtype, core.dtype_of(src));
    }

    /// Shuffle a 1-D array in place.
    public fn shuffle(self, a) {
        core.check_array_pub("shuffle", a);
        if len(a.shape) != 1 {
            throw "shuffle: only 1-D arrays can be shuffled in place";
        }
        let order = self.permutation(a.size());
        let data = list();
        let i = 0;
        while i < len(a.data) {
            data.push(a.data[order.data[i]]);
            i += 1;
        }
        i = 0;
        while i < len(data) {
            a.data[i] = data[i];
            i += 1;
        }
        return a;
    }

    /// Multivariate normal draws from mean and covariance.
    ///
    /// Returns an (n_samples, n_dim) array. The covariance is factorised with
    /// the Cholesky decomposition, so it must be positive definite.
    public fn multivariate_normal(self, mean, cov, size = null) {
        let mu = mean;
        if not core.is_array(mu) {
            mu = core.array(mean, null);
        }
        let c = cov;
        if not core.is_array(c) {
            c = core.array(cov, null);
        }
        let d = mu.size();
        if len(c.shape) != 2 {
            throw "multivariate_normal: cov must be 2-D";
        }
        if c.shape[0] != d or c.shape[1] != d {
            throw "multivariate_normal: cov must be " + string(d) + "x" + string(d);
        }
        let draws = 1;
        if size != null {
            draws = size;
        }
        let lower = cholesky_lower(c);
        let data = list();
        let s = 0;
        while s < draws {
            let z = list();
            let i = 0;
            while i < d {
                z.push(self.normal(0.0, 1.0, null));
                i += 1;
            }
            let row = list();
            i = 0;
            while i < d {
                let acc = core.to_float_safe(mu.data[i]);
                let j = 0;
                while j <= i {
                    acc += lower.data[i * d + j] * z[j];
                    j += 1;
                }
                row.push(acc);
                i += 1;
            }
            data.push(row);
            s += 1;
        }
        return core.array(data, null);
    }
}

// Lower-triangular Cholesky factor of a symmetric positive-definite matrix.
fn cholesky_lower(c) {
    let n = c.shape[0];
    let data = list();
    let i = 0;
    while i < n * n {
        data.push(0.0);
        i += 1;
    }
    let r = 0;
    while r < n {
        let col = 0;
        while col <= r {
            let acc = core.to_float_safe(c.data[r * n + col]);
            let k = 0;
            while k < col {
                acc -= data[r * n + k] * data[col * n + k];
                k += 1;
            }
            if r == col {
                if acc <= 0.0 {
                    throw "multivariate_normal: covariance is not positive definite";
                }
                data[r * n + col] = sqrt(acc);
            } else {
                data[r * n + col] = acc / data[col * n + col];
            }
            col += 1;
        }
        r += 1;
    }
    return new NDArray(list(n, n), data, "float", "float64");
}

// ---------------------------------------------------------------------------
// constructors
// ---------------------------------------------------------------------------

/// Generator over a fresh PCG32 stream (numpy default_rng).
public fn default_rng(seed = null) {
    return new Generator(new PCG32(seed));
}

/// Generator over a legacy MT19937 stream (numpy RandomState).
public fn legacy_rng(seed = null) {
    return new Generator(new MT19937(seed));
}

fn as_shape(size) -> list {
    if type_of(size) == "list" {
        return core.copy_list(size);
    }
    return list(size);
}

fn size_of(shape: list) -> int {
    let n = 1;
    let i = 0;
    while i < len(shape) {
        n *= shape[i];
        i += 1;
    }
    return n;
}
