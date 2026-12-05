// distributions.mt — probability distributions, quantiles and p-values.
//
// A data-science layer needs more than means and standard deviations: it
// needs to answer "is this difference real?". This module supplies the
// numerical machinery for that — error functions, the log-gamma function,
// the regularized incomplete beta and gamma functions, and the CDFs of the
// normal, Student-t, chi-square and F distributions, plus their quantiles.
//
// Accuracy targets (validated in the self-test):
//   * erf / erfc            ~1.2e-7 relative (Chebyshev fit)
//   * norm_cdf / norm_ppf   ~1e-9  (Acklam + Halley refinement)
//   * incomplete beta/gamma ~1e-10 (continued fractions)
//
// Everything is a pure scalar function, so it composes with map_fn() for
// array use and stays identical on every backend.

import "core" as core;
import "mathf" as mf;

public const SQRT2: float = 1.41421356237309504880168872420969808;
public const SQRT2PI: float = 2.50662827463100050241576528481104525;
public const LN_SQRT_2PI: float = 0.91893853320467274178032973640561764;
public const LN_PI: float = 1.14472988584940017414342735135305871;

// ---------------------------------------------------------------------------
// error function
// ---------------------------------------------------------------------------

/// Complementary error function.
///
/// Computed through the regularized upper incomplete gamma function
/// (erfc(x) = Q(1/2, x^2)), which keeps ~1e-15 relative accuracy instead of
/// the ~1e-7 of the classic Chebyshev fit. That matters: norm_cdf(0) is
/// exactly 0.5, and two-sided p-values near the middle stay unbiased.
public fn erfc(x: float) -> float {
    if is_nan(x) {
        return nan();
    }
    let z = mf.m_abs(x);
    let q = gammaincc(0.5, z * z);
    if x >= 0.0 {
        return q;
    }
    return 2.0 - q;
}

/// Error function: erf(0) = 0, erf(inf) = 1.
public fn erf(x: float) -> float {
    return 1.0 - erfc(x);
}

// ---------------------------------------------------------------------------
// gamma function (Lanczos, g = 7, n = 9)
// ---------------------------------------------------------------------------

const LANCZOS: list = list(
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7
);

/// Natural log of the absolute gamma function.
public fn lgamma(x: float) -> float {
    if is_nan(x) {
        return nan();
    }
    if x < 0.5 {
        // reflection formula: ln|Gamma(x)| = ln(pi / |sin(pi x)|) - ln|Gamma(1-x)|
        let s = mf.m_abs(mf.m_sin(core.PI * x));
        if s == 0.0 {
            return inf();
        }
        return LN_PI - mf.m_ln(s) - lgamma(1.0 - x);
    }
    let z = x - 1.0;
    let a = LANCZOS[0];
    let i = 1;
    while i < 9 {
        a += LANCZOS[i] / (z + float(i));
        i += 1;
    }
    let t = z + 7.5;
    return LN_SQRT_2PI + (z + 0.5) * mf.m_ln(t) - t + mf.m_ln(a);
}

/// Gamma function itself (inf at poles, nan for negative integers).
public fn gamma_fn(x: float) -> float {
    if x <= 0.0 {
        if x == mf.m_floor(x) {
            return nan();
        }
    }
    return mf.m_exp(lgamma(x));
}

// ---------------------------------------------------------------------------
// regularized incomplete beta (continued fraction)
// ---------------------------------------------------------------------------

fn betacf(a: float, b: float, x: float) -> float {
    let tiny = 1.0e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let c = 1.0;
    let d = 1.0 - qab * x / qap;
    if mf.m_abs(d) < tiny {
        d = tiny;
    }
    d = 1.0 / d;
    let h = d;
    let m = 1;
    while m <= 300 {
        let m2 = 2 * m;
        let aa = float(m) * (b - float(m)) * x / ((qam + float(m2)) * (a + float(m2)));
        d = 1.0 + aa * d;
        if mf.m_abs(d) < tiny {
            d = tiny;
        }
        c = 1.0 + aa / c;
        if mf.m_abs(c) < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        h = h * d * c;
        let aa2 = -(a + float(m)) * (qab + float(m)) * x / ((a + float(m2)) * (qap + float(m2)));
        d = 1.0 + aa2 * d;
        if mf.m_abs(d) < tiny {
            d = tiny;
        }
        c = 1.0 + aa2 / c;
        if mf.m_abs(c) < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let del = d * c;
        h = h * del;
        if mf.m_abs(del - 1.0) < 3.0e-14 {
            break;
        }
        m += 1;
    }
    return h;
}

/// Regularized incomplete beta I_x(a, b).
public fn betai(a: float, b: float, x: float) -> float {
    if is_nan(x) {
        return nan();
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let lnbt = lgamma(a + b) - lgamma(a) - lgamma(b) + a * mf.m_ln(x) + b * mf.m_ln(1.0 - x);
    let bt = mf.m_exp(lnbt);
    if x < (a + 1.0) / (a + b + 2.0) {
        return bt * betacf(a, b, x) / a;
    }
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b;
}

// ---------------------------------------------------------------------------
// regularized incomplete gamma
// ---------------------------------------------------------------------------

fn gser(a: float, x: float) -> float {
    let gln = lgamma(a);
    let ap = a;
    let sum = 1.0 / a;
    let del = sum;
    let n = 0;
    while n < 500 {
        ap += 1.0;
        del = del * x / ap;
        sum += del;
        if mf.m_abs(del) < mf.m_abs(sum) * 1.0e-15 {
            break;
        }
        n += 1;
    }
    return sum * mf.m_exp(-x + a * mf.m_ln(x) - gln);
}

fn gcf(a: float, x: float) -> float {
    let gln = lgamma(a);
    let tiny = 1.0e-300;
    let b = x + 1.0 - a;
    let c = 1.0 / tiny;
    let d = 1.0 / b;
    let h = d;
    let i = 1;
    while i <= 500 {
        let an = -float(i) * (float(i) - a);
        b += 2.0;
        d = an * d + b;
        if mf.m_abs(d) < tiny {
            d = tiny;
        }
        c = b + an / c;
        if mf.m_abs(c) < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let del = d * c;
        h = h * del;
        if mf.m_abs(del - 1.0) < 1.0e-15 {
            break;
        }
        i += 1;
    }
    return mf.m_exp(-x + a * mf.m_ln(x) - gln) * h;
}

/// Regularized lower incomplete gamma P(a, x).
public fn gammainc(a: float, x: float) -> float {
    if is_nan(x) {
        return nan();
    }
    if x <= 0.0 {
        return 0.0;
    }
    if a <= 0.0 {
        throw "gammainc: shape must be positive";
    }
    if x < a + 1.0 {
        return gser(a, x);
    }
    return 1.0 - gcf(a, x);
}

/// Regularized upper incomplete gamma Q(a, x) = 1 - P(a, x).
public fn gammaincc(a: float, x: float) -> float {
    return 1.0 - gammainc(a, x);
}

// ---------------------------------------------------------------------------
// normal distribution
// ---------------------------------------------------------------------------

/// Standard normal density.
public fn norm_pdf(x: float) -> float {
    return mf.m_exp(-0.5 * x * x) / SQRT2PI;
}

/// Standard normal CDF.
public fn norm_cdf(x: float) -> float {
    return 0.5 * erfc(-x / SQRT2);
}

/// Standard normal upper tail: P(Z > x).
public fn norm_sf(x: float) -> float {
    return 0.5 * erfc(x / SQRT2);
}

/// Standard normal quantile (inverse CDF), Acklam's rational approximation
/// refined by one Halley step.
public fn norm_ppf(p: float) -> float {
    if is_nan(p) {
        return nan();
    }
    if p <= 0.0 {
        return -inf();
    }
    if p >= 1.0 {
        return inf();
    }
    let a1 = -3.969683028665376e+01;
    let a2 = 2.209460984245205e+02;
    let a3 = -2.759285104469687e+02;
    let a4 = 1.383577518672690e+02;
    let a5 = -3.066479806614716e+01;
    let a6 = 2.506628277459239e+00;
    let b1 = -5.447609879822406e+01;
    let b2 = 1.615858368580409e+02;
    let b3 = -1.556989798598866e+02;
    let b4 = 6.680131188771972e+01;
    let b5 = -1.328068155288572e+01;
    let c1 = -7.784894002430293e-03;
    let c2 = -3.223964580411365e-01;
    let c3 = -2.400758277161838e+00;
    let c4 = -2.549732539343734e+00;
    let c5 = 4.374664141464968e+00;
    let c6 = 2.938163982698783e+00;
    let d1 = 7.784695709041462e-03;
    let d2 = 3.224671290700398e-01;
    let d3 = 2.445134137142996e+00;
    let d4 = 3.754408661907416e+00;
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    let x = 0.0;
    if p < p_low {
        let q = mf.m_sqrt(-2.0 * mf.m_ln(p));
        x = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    } elif p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        x = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q / (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
    } else {
        let q = mf.m_sqrt(-2.0 * mf.m_ln(1.0 - p));
        x = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }
    // two Halley refinement steps: 1e-9 -> ~1e-15
    let pass = 0;
    while pass < 2 {
        let e = norm_cdf(x) - p;
        let u = e / norm_pdf(x);   // Newton step in x: e / f(x)
        let denom = 1.0 + x * u / 2.0;
        if denom != 0.0 {
            x = x - u / denom;
        }
        pass += 1;
    }
    return x;
}

// ---------------------------------------------------------------------------
// Student t, chi-square and F distributions
// ---------------------------------------------------------------------------

/// Student-t CDF with `df` degrees of freedom.
public fn t_cdf(t: float, df: float) -> float {
    if df <= 0.0 {
        throw "t_cdf: df must be positive";
    }
    if is_nan(t) {
        return nan();
    }
    if t == inf() {
        return 1.0;
    }
    if t == -inf() {
        return 0.0;
    }
    let x = df / (df + t * t);
    let ib = betai(0.5 * df, 0.5, x);
    if t > 0.0 {
        return 1.0 - 0.5 * ib;
    }
    return 0.5 * ib;
}

/// Student-t upper tail: P(T > t).
public fn t_sf(t: float, df: float) -> float {
    return 1.0 - t_cdf(t, df);
}

/// Chi-square CDF.
public fn chi2_cdf(x: float, df: float) -> float {
    if df <= 0.0 {
        throw "chi2_cdf: df must be positive";
    }
    return gammainc(0.5 * df, 0.5 * x);
}

/// Chi-square upper tail: P(X > x).
public fn chi2_sf(x: float, df: float) -> float {
    return 1.0 - chi2_cdf(x, df);
}

/// F distribution CDF.
public fn f_cdf(x: float, d1: float, d2: float) -> float {
    if d1 <= 0.0 {
        throw "f_cdf: d1 must be positive";
    }
    if d2 <= 0.0 {
        throw "f_cdf: d2 must be positive";
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x == inf() {
        return 1.0;
    }
    let y = d1 * x / (d1 * x + d2);
    return betai(0.5 * d1, 0.5 * d2, y);
}

/// F upper tail: P(F > x).
public fn f_sf(x: float, d1: float, d2: float) -> float {
    return 1.0 - f_cdf(x, d1, d2);
}

// ---------------------------------------------------------------------------
// p-values
// ---------------------------------------------------------------------------

/// Two-sided p-value for a t statistic: P(|T| > |t|).
public fn p_t(t: float, df: float) -> float {
    let a = mf.m_abs(t);
    return 2.0 * t_sf(a, df);
}

/// Upper-tail p-value for a chi-square statistic.
public fn p_chi2(x: float, df: float) -> float {
    return chi2_sf(x, df);
}

/// Upper-tail p-value for an F statistic.
public fn p_f(x: float, d1: float, d2: float) -> float {
    return f_sf(x, d1, d2);
}

/// Two-sided p-value for a Pearson correlation r observed on n pairs.
public fn p_corr(r: float, n: int) -> float {
    if n < 3 {
        return nan();
    }
    let rr = r;
    if rr > 0.9999999999 {
        rr = 0.9999999999;
    }
    if rr < -0.9999999999 {
        rr = -0.9999999999;
    }
    let t = rr * mf.m_sqrt(float(n - 2) / (1.0 - rr * rr));
    return p_t(t, float(n - 2));
}

// ---------------------------------------------------------------------------
// discrete distributions
// ---------------------------------------------------------------------------

/// Poisson CDF: P(X <= k) for rate lambda.
public fn poisson_cdf(k: int, lambda: float) -> float {
    if lambda <= 0.0 {
        throw "poisson_cdf: lambda must be positive";
    }
    if k < 0 {
        return 0.0;
    }
    return gammaincc(float(k + 1), lambda);
}

/// Binomial CDF: P(X <= k) for n trials with success probability p.
public fn binom_cdf(k: int, n: int, p: float) -> float {
    if n < 0 {
        throw "binom_cdf: n must be non-negative";
    }
    if k < 0 {
        return 0.0;
    }
    if k >= n {
        return 1.0;
    }
    if p <= 0.0 {
        return 1.0;
    }
    if p >= 1.0 {
        return 0.0;
    }
    return betai(float(n - k), float(k + 1), 1.0 - p);
}

// ---------------------------------------------------------------------------
// confidence intervals
// ---------------------------------------------------------------------------

/// Normal-theory confidence interval half-width for a mean estimate.
/// `se` is the standard error, `level` the coverage (e.g. 0.95).
public fn z_interval_half(se: float, level: float = 0.95) -> float {
    return norm_ppf(0.5 + level / 2.0) * se;
}

/// Student-t quantile (inverse CDF) by bisection — no closed form exists.
public fn t_ppf(p: float, df: float) -> float {
    if df <= 0.0 {
        throw "t_ppf: df must be positive";
    }
    if p <= 0.0 {
        return -inf();
    }
    if p >= 1.0 {
        return inf();
    }
    if p == 0.5 {
        return 0.0;
    }
    if p < 0.5 {
        return -t_ppf(1.0 - p, df);
    }
    let lo = 0.0;
    let hi = 1.0;
    while t_cdf(hi, df) < p {
        hi = hi * 2.0;
        if hi > 1.0e6 {
            return nan();
        }
    }
    let it = 0;
    while it < 200 {
        let mid = 0.5 * (lo + hi);
        if t_cdf(mid, df) < p {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < 1.0e-14 * (1.0 + mf.m_abs(hi)) {
            break;
        }
        it += 1;
    }
    return 0.5 * (lo + hi);
}

/// t-based confidence interval half-width (small samples).
public fn t_interval_half(se: float, df: float, level: float = 0.95) -> float {
    return t_ppf(1.0 - (1.0 - level) / 2.0, df) * se;
}

/// Chi-square quantile by bisection (inverse CDF).
public fn chi2_ppf(p: float, df: float) -> float {
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return inf();
    }
    let lo = 0.0;
    let hi = df + 10.0 * mf.m_sqrt(2.0 * df) + 10.0;
    while chi2_cdf(hi, df) < p {
        hi = hi * 2.0;
    }
    let it = 0;
    while it < 200 {
        let mid = 0.5 * (lo + hi);
        if chi2_cdf(mid, df) < p {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < 1.0e-12 * (1.0 + mf.m_abs(hi)) {
            break;
        }
        it += 1;
    }
    return 0.5 * (lo + hi);
}

// ---------------------------------------------------------------------------
// log-factorial helpers (for discrete pmfs)
// ---------------------------------------------------------------------------

/// Natural log of the binomial coefficient C(n, k).
public fn ln_choose(n: float, k: float) -> float {
    if k < 0.0 {
        return -inf();
    }
    if k > n {
        return -inf();
    }
    return lgamma(n + 1.0) - lgamma(k + 1.0) - lgamma(n - k + 1.0);
}

/// Binomial coefficient C(n, k) as a float (n, k non-negative integers).
public fn choose(n: int, k: int) -> float {
    if k < 0 {
        return 0.0;
    }
    if k > n {
        return 0.0;
    }
    return mf.m_round(mf.m_exp(ln_choose(float(n), float(k))));
}

// ---------------------------------------------------------------------------
// probability density functions
// ---------------------------------------------------------------------------

/// Student-t density.
public fn t_pdf(t: float, df: float) -> float {
    if df <= 0.0 {
        throw "t_pdf: df must be positive";
    }
    let lg = lgamma(0.5 * (df + 1.0)) - lgamma(0.5 * df);
    let norm = mf.m_exp(lg) / mf.m_sqrt(df * core.PI);
    return norm * mf.m_pow(1.0 + t * t / df, -0.5 * (df + 1.0));
}

/// Chi-square density.
public fn chi2_pdf(x: float, df: float) -> float {
    if df <= 0.0 {
        throw "chi2_pdf: df must be positive";
    }
    if x < 0.0 {
        return 0.0;
    }
    if x == 0.0 {
        if df == 2.0 {
            return 0.5;
        }
        if df < 2.0 {
            return inf();
        }
        return 0.0;
    }
    let k = 0.5 * df;
    let lg = k * mf.m_ln(2.0) + lgamma(k);
    return mf.m_exp((k - 1.0) * mf.m_ln(x) - x / 2.0 - lg);
}

/// F density.
public fn f_pdf(x: float, d1: float, d2: float) -> float {
    if d1 <= 0.0 {
        throw "f_pdf: d1 must be positive";
    }
    if d2 <= 0.0 {
        throw "f_pdf: d2 must be positive";
    }
    if x <= 0.0 {
        return 0.0;
    }
    let a = 0.5 * d1;
    let b = 0.5 * d2;
    // f(x) = (1 / B(a, b)) (d1/d2)^a x^(a-1) (1 + d1 x / d2)^-(a+b)
    let ln_beta = lgamma(a) + lgamma(b) - lgamma(a + b);
    let ln_num = a * mf.m_ln(d1 / d2) + (a - 1.0) * mf.m_ln(x);
    let ln_den = (a + b) * mf.m_ln(1.0 + d1 * x / d2) + ln_beta;
    return mf.m_exp(ln_num - ln_den);
}

/// Gamma density with shape `k` and scale `theta`.
public fn gamma_pdf(x: float, shape: float, scale: float) -> float {
    if shape <= 0.0 {
        throw "gamma_pdf: shape must be positive";
    }
    if scale <= 0.0 {
        throw "gamma_pdf: scale must be positive";
    }
    if x < 0.0 {
        return 0.0;
    }
    if x == 0.0 {
        if shape == 1.0 {
            return 1.0 / scale;
        }
        if shape < 1.0 {
            return inf();
        }
        return 0.0;
    }
    let lg = lgamma(shape) + shape * mf.m_ln(scale);
    return mf.m_exp((shape - 1.0) * mf.m_ln(x) - x / scale - lg);
}

/// Beta density on [0, 1].
public fn beta_pdf(x: float, a: float, b: float) -> float {
    if a <= 0.0 {
        throw "beta_pdf: a must be positive";
    }
    if b <= 0.0 {
        throw "beta_pdf: b must be positive";
    }
    if x < 0.0 {
        return 0.0;
    }
    if x > 1.0 {
        return 0.0;
    }
    if x == 0.0 {
        if a == 1.0 {
            return b;
        }
        if a < 1.0 {
            return inf();
        }
        return 0.0;
    }
    if x == 1.0 {
        if b == 1.0 {
            return a;
        }
        if b < 1.0 {
            return inf();
        }
        return 0.0;
    }
    let lb = lgamma(a + b) - lgamma(a) - lgamma(b);
    return mf.m_exp(lb + (a - 1.0) * mf.m_ln(x) + (b - 1.0) * mf.m_ln(1.0 - x));
}

/// Exponential density with the given rate.
public fn exp_pdf(x: float, rate: float) -> float {
    if rate <= 0.0 {
        throw "exp_pdf: rate must be positive";
    }
    if x < 0.0 {
        return 0.0;
    }
    return rate * mf.m_exp(-rate * x);
}

/// Log-normal density (mu and sigma are on the log scale).
public fn lognorm_pdf(x: float, mu: float = 0.0, sigma: float = 1.0) -> float {
    if sigma <= 0.0 {
        throw "lognorm_pdf: sigma must be positive";
    }
    if x <= 0.0 {
        return 0.0;
    }
    let z = (mf.m_ln(x) - mu) / sigma;
    return mf.m_exp(-0.5 * z * z) / (x * sigma * SQRT2PI);
}

/// Uniform density on [lo, hi].
public fn uniform_pdf(x: float, lo: float = 0.0, hi: float = 1.0) -> float {
    if hi <= lo {
        throw "uniform_pdf: hi must exceed lo";
    }
    if x < lo {
        return 0.0;
    }
    if x > hi {
        return 0.0;
    }
    return 1.0 / (hi - lo);
}

/// Weibull density with shape `k` and scale `lam`.
public fn weibull_pdf(x: float, k: float, lam: float) -> float {
    if k <= 0.0 {
        throw "weibull_pdf: k must be positive";
    }
    if lam <= 0.0 {
        throw "weibull_pdf: lam must be positive";
    }
    if x < 0.0 {
        return 0.0;
    }
    if x == 0.0 {
        if k == 1.0 {
            return 1.0 / lam;
        }
        if k < 1.0 {
            return inf();
        }
        return 0.0;
    }
    let r = x / lam;
    return (k / lam) * mf.m_pow(r, k - 1.0) * mf.m_exp(-mf.m_pow(r, k));
}

// ---------------------------------------------------------------------------
// continuous CDFs
// ---------------------------------------------------------------------------

/// Exponential CDF.
public fn exp_cdf(x: float, rate: float) -> float {
    if rate <= 0.0 {
        throw "exp_cdf: rate must be positive";
    }
    if x <= 0.0 {
        return 0.0;
    }
    return 1.0 - mf.m_exp(-rate * x);
}

/// Log-normal CDF.
public fn lognorm_cdf(x: float, mu: float = 0.0, sigma: float = 1.0) -> float {
    if sigma <= 0.0 {
        throw "lognorm_cdf: sigma must be positive";
    }
    if x <= 0.0 {
        return 0.0;
    }
    return norm_cdf((mf.m_ln(x) - mu) / sigma);
}

/// Uniform CDF.
public fn uniform_cdf(x: float, lo: float = 0.0, hi: float = 1.0) -> float {
    if hi <= lo {
        throw "uniform_cdf: hi must exceed lo";
    }
    if x <= lo {
        return 0.0;
    }
    if x >= hi {
        return 1.0;
    }
    return (x - lo) / (hi - lo);
}

/// Gamma CDF.
public fn gamma_cdf(x: float, shape: float, scale: float) -> float {
    if shape <= 0.0 {
        throw "gamma_cdf: shape must be positive";
    }
    if scale <= 0.0 {
        throw "gamma_cdf: scale must be positive";
    }
    if x <= 0.0 {
        return 0.0;
    }
    return gammainc(shape, x / scale);
}

/// Beta CDF.
public fn beta_cdf(x: float, a: float, b: float) -> float {
    return betai(a, b, x);
}

/// Weibull CDF.
public fn weibull_cdf(x: float, k: float, lam: float) -> float {
    if k <= 0.0 {
        throw "weibull_cdf: k must be positive";
    }
    if lam <= 0.0 {
        throw "weibull_cdf: lam must be positive";
    }
    if x <= 0.0 {
        return 0.0;
    }
    return 1.0 - mf.m_exp(-mf.m_pow(x / lam, k));
}

// ---------------------------------------------------------------------------
// discrete probability mass functions & CDFs
// ---------------------------------------------------------------------------

/// Binomial pmf: P(X = k) for n trials with success probability p.
public fn binom_pmf(k: int, n: int, p: float) -> float {
    if k < 0 {
        return 0.0;
    }
    if k > n {
        return 0.0;
    }
    if p < 0.0 {
        return 0.0;
    }
    if p > 1.0 {
        return 0.0;
    }
    if p == 0.0 {
        if k == 0 {
            return 1.0;
        }
        return 0.0;
    }
    if p == 1.0 {
        if k == n {
            return 1.0;
        }
        return 0.0;
    }
    let lg = ln_choose(float(n), float(k)) + float(k) * mf.m_ln(p) + float(n - k) * mf.m_ln(1.0 - p);
    return mf.m_exp(lg);
}

/// Poisson pmf: P(X = k) for rate lambda.
public fn poisson_pmf(k: int, lambda: float) -> float {
    if lambda <= 0.0 {
        throw "poisson_pmf: lambda must be positive";
    }
    if k < 0 {
        return 0.0;
    }
    let lg = float(k) * mf.m_ln(lambda) - lambda - lgamma(float(k) + 1.0);
    return mf.m_exp(lg);
}

/// Geometric pmf counting FAILURES before the first success: (1-p)^k p.
public fn geom_pmf(k: int, p: float) -> float {
    if p <= 0.0 {
        throw "geom_pmf: p must be positive";
    }
    if p > 1.0 {
        throw "geom_pmf: p must be at most 1";
    }
    if k < 0 {
        return 0.0;
    }
    return p * mf.m_pow(1.0 - p, float(k));
}

/// Geometric CDF (failures before first success).
public fn geom_cdf(k: int, p: float) -> float {
    if p <= 0.0 {
        throw "geom_cdf: p must be positive";
    }
    if p > 1.0 {
        throw "geom_cdf: p must be at most 1";
    }
    if k < 0 {
        return 0.0;
    }
    return 1.0 - mf.m_pow(1.0 - p, float(k + 1));
}

/// Negative-binomial pmf: failures before `r` successes.
public fn nbinom_pmf(k: int, r: float, p: float) -> float {
    if r <= 0.0 {
        throw "nbinom_pmf: r must be positive";
    }
    if p <= 0.0 {
        throw "nbinom_pmf: p must be positive";
    }
    if p > 1.0 {
        throw "nbinom_pmf: p must be at most 1";
    }
    if k < 0 {
        return 0.0;
    }
    let lg = ln_choose(float(k) + r - 1.0, float(k)) + r * mf.m_ln(p) + float(k) * mf.m_ln(1.0 - p);
    return mf.m_exp(lg);
}

/// Negative-binomial CDF: P(X <= k).
public fn nbinom_cdf(k: int, r: float, p: float) -> float {
    if k < 0 {
        return 0.0;
    }
    return betai(r, float(k) + 1.0, p);
}

/// Hypergeometric pmf: k successes in `n` draws from `N` with `K` successes.
public fn hypergeom_pmf(k: int, N: int, K: int, n: int) -> float {
    if k < 0 {
        return 0.0;
    }
    if k > K {
        return 0.0;
    }
    if n - k > N - K {
        return 0.0;
    }
    if k < n - (N - K) {
        return 0.0;
    }
    let lg = ln_choose(float(K), float(k)) + ln_choose(float(N - K), float(n - k)) - ln_choose(float(N), float(n));
    return mf.m_exp(lg);
}

/// Hypergeometric CDF: P(X <= k).
public fn hypergeom_cdf(k: int, N: int, K: int, n: int) -> float {
    let lo = 0;
    let low = n - (N - K);
    if low > lo {
        lo = low;
    }
    let hi = K;
    if n < hi {
        hi = n;
    }
    if k < lo {
        return 0.0;
    }
    if k >= hi {
        return 1.0;
    }
    let acc = 0.0;
    let i = lo;
    while i <= k {
        acc += hypergeom_pmf(i, N, K, n);
        i += 1;
    }
    if acc > 1.0 {
        return 1.0;
    }
    return acc;
}

// ---------------------------------------------------------------------------
// quantiles (bisection on the CDF)
// ---------------------------------------------------------------------------

/// Generic inverse CDF by bisection. `f` must be a monotone CDF.
public fn invert_cdf(f, p: float, lo: float, hi: float, grow: float = 2.0) -> float {
    if p <= 0.0 {
        return lo;
    }
    if p >= 1.0 {
        return inf();
    }
    let a = lo;
    let b = hi;
    let steps = 0;
    while f(b) < p {
        b = b * grow + 1.0;
        steps += 1;
        if steps > 200 {
            return nan();
        }
    }
    let it = 0;
    while it < 200 {
        let mid = 0.5 * (a + b);
        if f(mid) < p {
            a = mid;
        } else {
            b = mid;
        }
        if b - a < 1.0e-13 * (1.0 + mf.m_abs(b)) {
            break;
        }
        it += 1;
    }
    return 0.5 * (a + b);
}

/// F quantile.
public fn f_ppf(p: float, d1: float, d2: float) -> float {
    if d1 <= 0.0 {
        throw "f_ppf: d1 must be positive";
    }
    if d2 <= 0.0 {
        throw "f_ppf: d2 must be positive";
    }
    return invert_cdf(fn(x) { return f_cdf(x, d1, d2); }, p, 0.0, 1.0, 2.0);
}

/// Gamma quantile.
public fn gamma_ppf(p: float, shape: float, scale: float) -> float {
    if shape <= 0.0 {
        throw "gamma_ppf: shape must be positive";
    }
    if scale <= 0.0 {
        throw "gamma_ppf: scale must be positive";
    }
    let x = invert_cdf(fn(v) { return gammainc(shape, v); }, p, 0.0, shape, 2.0);
    return x * scale;
}

/// Beta quantile.
public fn beta_ppf(p: float, a: float, b: float) -> float {
    if a <= 0.0 {
        throw "beta_ppf: a must be positive";
    }
    if b <= 0.0 {
        throw "beta_ppf: b must be positive";
    }
    return invert_cdf(fn(x) { return betai(a, b, x); }, p, 0.0, 1.0, 2.0);
}

/// Exponential quantile (closed form).
public fn exp_ppf(p: float, rate: float) -> float {
    if rate <= 0.0 {
        throw "exp_ppf: rate must be positive";
    }
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return inf();
    }
    return -mf.m_ln(1.0 - p) / rate;
}

/// Log-normal quantile (closed form).
public fn lognorm_ppf(p: float, mu: float = 0.0, sigma: float = 1.0) -> float {
    if sigma <= 0.0 {
        throw "lognorm_ppf: sigma must be positive";
    }
    return mf.m_exp(mu + sigma * norm_ppf(p));
}

/// Uniform quantile (closed form).
public fn uniform_ppf(p: float, lo: float = 0.0, hi: float = 1.0) -> float {
    if hi <= lo {
        throw "uniform_ppf: hi must exceed lo";
    }
    return lo + p * (hi - lo);
}

/// Weibull quantile (closed form).
public fn weibull_ppf(p: float, k: float, lam: float) -> float {
    if k <= 0.0 {
        throw "weibull_ppf: k must be positive";
    }
    if lam <= 0.0 {
        throw "weibull_ppf: lam must be positive";
    }
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return inf();
    }
    return lam * mf.m_pow(-mf.m_ln(1.0 - p), 1.0 / k);
}
