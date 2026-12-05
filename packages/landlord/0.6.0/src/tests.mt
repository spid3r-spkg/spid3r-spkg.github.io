// tests.mt — hypothesis tests, effect sizes, multiplicity control and
// resampling.
//
// A statistician's checklist, not a sampler:
//
//   parametric      z-test, one/paired/two-sample t (Welch and pooled),
//                   one-way ANOVA, F-test for variances
//   nonparametric   sign, Wilcoxon signed-rank, Mann-Whitney U,
//                   Kruskal-Wallis, Friedman, runs, Kendall tau,
//                   Spearman (with p)
//   categorical     chi-square goodness-of-fit and independence,
//                   Fisher's exact, McNemar, one/two-proportion z
//   assumptions     Levene (mean or median centred), Bartlett,
//                   Jarque-Bera, Anderson-Darling, Kolmogorov-Smirnov
//   diagnostics     Grubbs outlier test, IQR fences, partial correlation
//   reporting       Cohen's d, Hedges' g, eta/omega squared, Cramer's V,
//                   odds ratio, risk ratio, Cliff's delta,
//                   Bonferroni / Holm / Hochberg / BH / BY p-adjustment
//   resampling      bootstrap confidence intervals, permutation tests
//   planning        power and sample size for the z/t test
//
// Exact p-values are computed for the rank tests when the sample is small
// (N <= 20) by enumerating the rank-sum distribution exactly; larger samples
// fall back to the normal approximation with tie and continuity corrections.
// Every function returns ok(map(...)) with the statistic, df and p-value.

import "core" as core;
import { NDArray } from "core";
import "mathf" as mf;
import "stats" as st;
import "distributions" as dz;
import "manip" as mn;
import "rand" as rnd;
import "linalg" as la;

public const EXACT_MAX_N: int = 20;

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------

fn clean_list(who: string, a) -> list {
    core.check_array_pub(who, a);
    let out = list();
    let i = 0;
    while i < len(a.data) {
        let v = core.to_float_safe(a.data[i]);
        if not is_nan(v) {
            out.push(v);
        }
        i += 1;
    }
    return out;
}

fn list_mean(v: list) -> float {
    if len(v) == 0 {
        return nan();
    }
    let acc = 0.0;
    let i = 0;
    while i < len(v) {
        acc += v[i];
        i += 1;
    }
    return acc / float(len(v));
}

fn list_var(v: list, ddof: int) -> float {
    let n = len(v);
    if n - ddof <= 0 {
        return nan();
    }
    let m = list_mean(v);
    let acc = 0.0;
    let i = 0;
    while i < n {
        let d = v[i] - m;
        acc += d * d;
        i += 1;
    }
    return acc / float(n - ddof);
}

fn div(x: float, y: float) -> float {
    if y == 0.0 {
        if x == 0.0 {
            return nan();
        }
        if x > 0.0 {
            return inf();
        }
        return -inf();
    }
    return x / y;
}

fn clamp01(p: float) -> float {
    if is_nan(p) {
        return nan();
    }
    if p < 0.0 {
        return 0.0;
    }
    if p > 1.0 {
        return 1.0;
    }
    return p;
}

// Ranks with ties averaged, plus the tie-group sizes (for corrections).
fn rank_with_ties(v: list) -> list {
    let n = len(v);
    let order = list();
    let i = 0;
    while i < n {
        order.push(i);
        i += 1;
    }
    let sorted = order.sorted_by(fn(a, b) {
        if v[a] < v[b] {
            return -1;
        }
        if v[a] > v[b] {
            return 1;
        }
        if a < b {
            return -1;
        }
        if a > b {
            return 1;
        }
        return 0;
    });
    let ranks = list();
    i = 0;
    while i < n {
        ranks.push(0.0);
        i += 1;
    }
    let ties = list();
    let k = 0;
    while k < n {
        let start = k;
        let val = v[sorted[k]];
        let j = k + 1;
        while j < n {
            if v[sorted[j]] != val {
                break;
            }
            j += 1;
        }
        let size = j - start;
        if size > 1 {
            ties.push(size);
        }
        let avg = float(start + j + 1) / 2.0;
        let r = start;
        while r < j {
            ranks[sorted[r]] = avg;
            r += 1;
        }
        k = j;
    }
    return list(ranks, ties);
}

// Number of k-subsets of {1..N} by their sum (exact rank-sum distribution).
fn subset_sum_counts(N: int, k: int) -> list {
    let maxs = N * (N + 1) / 2;
    let dp = list();
    let a = 0;
    while a <= k {
        let row = list();
        let b = 0;
        while b <= maxs {
            row.push(0.0);
            b += 1;
        }
        dp.push(row);
        a += 1;
    }
    dp[0][0] = 1.0;
    let v = 1;
    while v <= N {
        let j = k;
        while j >= 1 {
            let s = maxs;
            while s >= v {
                dp[j][s] += dp[j - 1][s - v];
                s -= 1;
            }
            j -= 1;
        }
        v += 1;
    }
    return dp[k];
}

fn log_fact(n: int) -> float {
    return dz.lgamma(float(n) + 1.0);
}

// ---------------------------------------------------------------------------
// parametric tests
// ---------------------------------------------------------------------------

/// One-sample z-test (sigma known, or estimated when sigma is null).
public fn z_test_1samp(a, mu: float = 0.0, sigma = null) {
    let v = clean_list("z_test_1samp", a);
    let n = len(v);
    if n < 2 {
        return err("z_test_1samp: need at least two observations");
    }
    let m = list_mean(v);
    let s = sigma;
    if s == null {
        s = mf.m_sqrt(list_var(v, 1));
    }
    if s <= 0.0 {
        return err("z_test_1samp: sigma must be positive");
    }
    let se = s / mf.m_sqrt(float(n));
    let z = div(m - mu, se);
    return ok(map(
        "z", z,
        "p", clamp01(2.0 * dz.norm_sf(mf.m_abs(z))),
        "mean", m,
        "se", se,
        "n", n,
        "diff", m - mu
    ));
}

/// Two-sample t-test with pooled variance (Student). Use stats.t_test_ind
/// for the Welch variant that does not assume equal variances.
public fn t_test_ind_pooled(a, b) {
    let x = clean_list("t_test_ind_pooled", a);
    let y = clean_list("t_test_ind_pooled", b);
    let n1 = len(x);
    let n2 = len(y);
    if n1 < 2 {
        return err("t_test_ind_pooled: first sample needs two observations");
    }
    if n2 < 2 {
        return err("t_test_ind_pooled: second sample needs two observations");
    }
    let m1 = list_mean(x);
    let m2 = list_mean(y);
    let v1 = list_var(x, 1);
    let v2 = list_var(y, 1);
    let sp2 = ((float(n1 - 1) * v1) + (float(n2 - 1) * v2)) / float(n1 + n2 - 2);
    let se = mf.m_sqrt(sp2 * (1.0 / float(n1) + 1.0 / float(n2)));
    let t = div(m1 - m2, se);
    let df = float(n1 + n2 - 2);
    return ok(map(
        "t", t,
        "df", df,
        "p", clamp01(dz.p_t(t, df)),
        "mean1", m1,
        "mean2", m2,
        "diff", m1 - m2,
        "se", se,
        "pooled_var", sp2,
        "n1", n1,
        "n2", n2
    ));
}

/// Paired t-test: tests whether the mean of (a - b) is zero.
public fn t_test_paired(a, b) {
    let x = clean_list("t_test_paired", a);
    let y = clean_list("t_test_paired", b);
    if len(x) != len(y) {
        return err("t_test_paired: samples must have equal length");
    }
    let n = len(x);
    if n < 2 {
        return err("t_test_paired: need at least two pairs");
    }
    let d = list();
    let i = 0;
    while i < n {
        d.push(x[i] - y[i]);
        i += 1;
    }
    let md = list_mean(d);
    let sd = mf.m_sqrt(list_var(d, 1));
    let se = div(sd, mf.m_sqrt(float(n)));
    let t = div(md, se);
    let df = float(n - 1);
    return ok(map(
        "t", t,
        "df", df,
        "p", clamp01(dz.p_t(t, df)),
        "mean_diff", md,
        "se", se,
        "n", n
    ));
}

// Collect (values, sizes) from a list of arrays.
fn groups_of(who: string, groups) -> list {
    if type_of(groups) != "list" {
        throw who + ": groups must be a list of arrays";
    }
    if len(groups) < 2 {
        throw who + ": need at least two groups";
    }
    let vals = list();
    let sizes = list();
    let g = 0;
    while g < len(groups) {
        let v = clean_list(who, groups[g]);
        if len(v) < 2 {
            throw who + ": every group needs at least two observations";
        }
        vals.push(v);
        sizes.push(len(v));
        g += 1;
    }
    return list(vals, sizes);
}

/// One-way ANOVA. Returns ok(map("f","df1","df2","p","ss_between",
/// "ss_within","ss_total","eta_sq","omega_sq","grand_mean")).
public fn anova_oneway(groups) {
    let gs = groups_of("anova_oneway", groups);
    let vals = gs[0];
    let k = len(vals);
    let N = 0;
    let grand = 0.0;
    let g = 0;
    while g < k {
        let v = vals[g];
        let i = 0;
        while i < len(v) {
            grand += v[i];
            i += 1;
        }
        g += 1;
    }
    N = 0;
    g = 0;
    while g < k {
        N += len(vals[g]);
        g += 1;
    }
    grand = grand / float(N);
    let ssb = 0.0;
    let ssw = 0.0;
    g = 0;
    while g < k {
        let v = vals[g];
        let m = list_mean(v);
        let d = m - grand;
        ssb += float(len(v)) * d * d;
        let i = 0;
        while i < len(v) {
            let e = v[i] - m;
            ssw += e * e;
            i += 1;
        }
        g += 1;
    }
    let sst = ssb + ssw;
    let df1 = float(k - 1);
    let df2 = float(N - k);
    if df2 <= 0.0 {
        return err("anova_oneway: not enough observations");
    }
    let msb = ssb / df1;
    let msw = ssw / df2;
    let f = div(msb, msw);
    let eta2 = nan();
    if sst > 0.0 {
        eta2 = ssb / sst;
    }
    let omega2 = nan();
    if sst > 0.0 {
        omega2 = (ssb - df1 * msw) / (sst + msw);
    }
    return ok(map(
        "f", f,
        "df1", k - 1,
        "df2", N - k,
        "p", clamp01(dz.p_f(f, df1, df2)),
        "ss_between", ssb,
        "ss_within", ssw,
        "ss_total", sst,
        "ms_between", msb,
        "ms_within", msw,
        "eta_sq", eta2,
        "omega_sq", omega2,
        "grand_mean", grand,
        "n", N,
        "k", k
    ));
}

/// Levene's test for equal variances. center = "median" gives the
/// Brown-Forsythe variant (more robust to skew).
public fn levene_test(groups, center: string = "median") {
    let gs = groups_of("levene_test", groups);
    let vals = gs[0];
    let k = len(vals);
    let z = list();
    let N = 0;
    let g = 0;
    while g < k {
        let v = vals[g];
        let c = 0.0;
        if center == "median" {
            c = st.median(new NDArray(list(len(v)), core.copy_list(v), "float"));
        } else {
            c = list_mean(v);
        }
        let zz = list();
        let i = 0;
        while i < len(v) {
            zz.push(mf.m_abs(v[i] - c));
            i += 1;
        }
        z.push(zz);
        N += len(v);
        g += 1;
    }
    // one-way ANOVA on the absolute deviations
    let grand = 0.0;
    g = 0;
    while g < k {
        let zz = z[g];
        let i = 0;
        while i < len(zz) {
            grand += zz[i];
            i += 1;
        }
        g += 1;
    }
    grand = grand / float(N);
    let ssb = 0.0;
    let ssw = 0.0;
    g = 0;
    while g < k {
        let zz = z[g];
        let m = list_mean(zz);
        let d = m - grand;
        ssb += float(len(zz)) * d * d;
        let i = 0;
        while i < len(zz) {
            let e = zz[i] - m;
            ssw += e * e;
            i += 1;
        }
        g += 1;
    }
    let df1 = float(k - 1);
    let df2 = float(N - k);
    let f = div(ssb / df1, ssw / df2);
    return ok(map(
        "f", f,
        "df1", k - 1,
        "df2", N - k,
        "p", clamp01(dz.p_f(f, df1, df2)),
        "center", center,
        "n", N,
        "k", k
    ));
}

/// Bartlett's test for equal variances (sensitive to non-normality).
public fn bartlett_test(groups) {
    let gs = groups_of("bartlett_test", groups);
    let vals = gs[0];
    let k = len(vals);
    let N = 0;
    let weighted_var = 0.0;   // sum (n_i - 1) s_i^2
    let weighted_ln = 0.0;    // sum (n_i - 1) ln(s_i^2)
    let inv_sum = 0.0;
    let g = 0;
    while g < k {
        let v = vals[g];
        let n = len(v);
        N += n;
        let s2 = list_var(v, 1);
        if s2 <= 0.0 {
            return err("bartlett_test: a group has zero variance");
        }
        weighted_var += float(n - 1) * s2;
        weighted_ln += float(n - 1) * mf.m_ln(s2);
        inv_sum += 1.0 / float(n - 1);
        g += 1;
    }
    let df = float(N - k);
    let pooled_var = weighted_var / df;
    let chi2 = df * mf.m_ln(pooled_var) - weighted_ln;
    let corr = 1.0 + (inv_sum - 1.0 / df) / (3.0 * float(k - 1));
    chi2 = chi2 / corr;
    return ok(map(
        "chi2", chi2,
        "df", k - 1,
        "p", clamp01(dz.chi2_sf(chi2, float(k - 1))),
        "pooled_var", pooled_var,
        "n", N,
        "k", k
    ));
}

/// F-test for the ratio of two variances (two-sided).
public fn f_test_var(a, b) {
    let x = clean_list("f_test_var", a);
    let y = clean_list("f_test_var", b);
    let n1 = len(x);
    let n2 = len(y);
    if n1 < 2 {
        return err("f_test_var: first sample needs two observations");
    }
    if n2 < 2 {
        return err("f_test_var: second sample needs two observations");
    }
    let v1 = list_var(x, 1);
    let v2 = list_var(y, 1);
    let f = div(v1, v2);
    let d1 = float(n1 - 1);
    let d2 = float(n2 - 1);
    let cdf = dz.f_cdf(f, d1, d2);
    let p = 2.0 * cdf;
    if p > 1.0 {
        p = 2.0 * (1.0 - cdf);
    }
    return ok(map(
        "f", f,
        "df1", n1 - 1,
        "df2", n2 - 1,
        "p", clamp01(p),
        "var1", v1,
        "var2", v2
    ));
}

// ---------------------------------------------------------------------------
// categorical tests
// ---------------------------------------------------------------------------

/// Chi-square goodness-of-fit. `expected` null means a uniform distribution.
public fn chi2_gof(observed, expected = null) {
    core.check_array_pub("chi2_gof", observed);
    if len(observed.shape) != 1 {
        throw "chi2_gof: observed must be 1-D";
    }
    let k = observed.shape[0];
    if k < 2 {
        return err("chi2_gof: need at least two categories");
    }
    let obs = list();
    let total = 0.0;
    let i = 0;
    while i < k {
        let v = core.to_float_safe(observed.data[i]);
        obs.push(v);
        total += v;
        i += 1;
    }
    if total <= 0.0 {
        return err("chi2_gof: no observations");
    }
    let exp = list();
    if expected == null {
        i = 0;
        while i < k {
            exp.push(total / float(k));
            i += 1;
        }
    } else {
        core.check_array_pub("chi2_gof", expected);
        if expected.size() != k {
            return err("chi2_gof: expected must have the same length as observed");
        }
        let sum_e = 0.0;
        i = 0;
        while i < k {
            let e = core.to_float_safe(expected.data[i]);
            if e <= 0.0 {
                return err("chi2_gof: expected counts must be positive");
            }
            exp.push(e);
            sum_e += e;
            i += 1;
        }
        if mf.m_abs(sum_e - total) > 1.0e-6 * (1.0 + total) {
            return err("chi2_gof: expected counts must sum to the observed total");
        }
    }
    let chi2 = 0.0;
    let contrib = list();
    i = 0;
    while i < k {
        let d = obs[i] - exp[i];
        let c = d * d / exp[i];
        chi2 += c;
        contrib.push(c);
        i += 1;
    }
    let df = float(k - 1);
    return ok(map(
        "chi2", chi2,
        "df", k - 1,
        "p", clamp01(dz.chi2_sf(chi2, df)),
        "contributions", new NDArray(list(k), contrib, "float"),
        "expected", new NDArray(list(k), exp, "float"),
        "n", total
    ));
}

/// Fisher's exact test for a 2x2 table [[a, b], [c, d]].
/// Returns the two-sided p-value plus both one-sided alternatives.
public fn fisher_exact(a: int, b: int, c: int, d: int) {
    if a < 0 {
        return err("fisher_exact: counts must be non-negative");
    }
    if b < 0 {
        return err("fisher_exact: counts must be non-negative");
    }
    if c < 0 {
        return err("fisher_exact: counts must be non-negative");
    }
    if d < 0 {
        return err("fisher_exact: counts must be non-negative");
    }
    let N = a + b + c + d;
    let row1 = a + b;
    let col1 = a + c;
    if N == 0 {
        return err("fisher_exact: empty table");
    }
    let lo = 0;
    if col1 - (N - row1) > lo {
        lo = col1 - (N - row1);
    }
    let hi = row1;
    if col1 < hi {
        hi = col1;
    }
    let p_obs = dz.hypergeom_pmf(a, N, row1, col1);
    let p_two = 0.0;
    let p_left = 0.0;
    let p_right = 0.0;
    let x = lo;
    while x <= hi {
        let px = dz.hypergeom_pmf(x, N, row1, col1);
        if px <= p_obs * (1.0 + 1.0e-7) {
            p_two += px;
        }
        if x <= a {
            p_left += px;
        }
        if x >= a {
            p_right += px;
        }
        x += 1;
    }
    let orr = div(float(a) * float(d), float(b) * float(c));
    return ok(map(
        "odds_ratio", orr,
        "p", clamp01(p_two),
        "p_left", clamp01(p_left),
        "p_right", clamp01(p_right),
        "n", N
    ));
}

/// McNemar's test for paired proportions from the discordant cells b and c.
public fn mcnemar_test(b: int, c: int, exact: bool = false) {
    if b < 0 {
        return err("mcnemar_test: counts must be non-negative");
    }
    if c < 0 {
        return err("mcnemar_test: counts must be non-negative");
    }
    let n = b + c;
    if n == 0 {
        return err("mcnemar_test: no discordant pairs");
    }
    if exact {
        let k = b;
        if c < k {
            k = c;
        }
        let p = 2.0 * dz.binom_cdf(k, n, 0.5);
        return ok(map(
            "statistic", float(k),
            "p", clamp01(p),
            "method", "exact",
            "n", n
        ));
    }
    let diff = b - c;
    let ad = diff;
    if ad < 0.0 {
        ad = -ad;
    }
    let stat = (ad - 1.0) * (ad - 1.0) / float(n);
    return ok(map(
        "chi2", stat,
        "df", 1,
        "p", clamp01(dz.chi2_sf(stat, 1.0)),
        "method", "chi2",
        "n", n
    ));
}

/// One-sample proportion z-test.
public fn prop_test_1samp(k: int, n: int, p0: float = 0.5) {
    if n <= 0 {
        return err("prop_test_1samp: n must be positive");
    }
    if k < 0 {
        return err("prop_test_1samp: k must be non-negative");
    }
    if k > n {
        return err("prop_test_1samp: k cannot exceed n");
    }
    if p0 <= 0.0 {
        return err("prop_test_1samp: p0 must be in (0, 1)");
    }
    if p0 >= 1.0 {
        return err("prop_test_1samp: p0 must be in (0, 1)");
    }
    let ph = float(k) / float(n);
    let se = mf.m_sqrt(p0 * (1.0 - p0) / float(n));
    let z = div(ph - p0, se);
    return ok(map(
        "z", z,
        "p", clamp01(2.0 * dz.norm_sf(mf.m_abs(z))),
        "phat", ph,
        "se", se,
        "n", n
    ));
}

/// Two-sample proportion z-test (pooled).
public fn prop_test_2samp(k1: int, n1: int, k2: int, n2: int) {
    if n1 <= 0 {
        return err("prop_test_2samp: n1 must be positive");
    }
    if n2 <= 0 {
        return err("prop_test_2samp: n2 must be positive");
    }
    let p1 = float(k1) / float(n1);
    let p2 = float(k2) / float(n2);
    let pooled = float(k1 + k2) / float(n1 + n2);
    let se = mf.m_sqrt(pooled * (1.0 - pooled) * (1.0 / float(n1) + 1.0 / float(n2)));
    let z = div(p1 - p2, se);
    return ok(map(
        "z", z,
        "p", clamp01(2.0 * dz.norm_sf(mf.m_abs(z))),
        "p1", p1,
        "p2", p2,
        "pooled", pooled,
        "se", se
    ));
}

// ---------------------------------------------------------------------------
// nonparametric tests
// ---------------------------------------------------------------------------

/// Sign test on the differences (or on a - mu when b is null).
public fn sign_test(a, b = null, mu: float = 0.0) {
    let x = clean_list("sign_test", a);
    let d = list();
    if b == null {
        let i = 0;
        while i < len(x) {
            let v = x[i] - mu;
            if v != 0.0 {
                d.push(v);
            }
            i += 1;
        }
    } else {
        let y = clean_list("sign_test", b);
        if len(x) != len(y) {
            return err("sign_test: samples must have equal length");
        }
        let i = 0;
        while i < len(x) {
            let v = x[i] - y[i];
            if v != 0.0 {
                d.push(v);
            }
            i += 1;
        }
    }
    let n = len(d);
    if n == 0 {
        return err("sign_test: all differences are zero");
    }
    let pos = 0;
    let i = 0;
    while i < len(d) {
        if d[i] > 0.0 {
            pos += 1;
        }
        i += 1;
    }
    let k = pos;
    if n - pos < k {
        k = n - pos;
    }
    let p = 2.0 * dz.binom_cdf(k, n, 0.5);
    return ok(map(
        "positives", pos,
        "negatives", n - pos,
        "n", n,
        "p", clamp01(p)
    ));
}

/// Wilcoxon signed-rank test. Paired when `b` is given, one-sample otherwise.
/// Exact p for n <= 20 with no ties, otherwise the normal approximation.
public fn wilcoxon_signed_rank(a, b = null, mu: float = 0.0) {
    let x = clean_list("wilcoxon_signed_rank", a);
    let d = list();
    if b == null {
        let i = 0;
        while i < len(x) {
            let v = x[i] - mu;
            if v != 0.0 {
                d.push(v);
            }
            i += 1;
        }
    } else {
        let y = clean_list("wilcoxon_signed_rank", b);
        if len(x) != len(y) {
            return err("wilcoxon_signed_rank: samples must have equal length");
        }
        let i = 0;
        while i < len(x) {
            let v = x[i] - y[i];
            if v != 0.0 {
                d.push(v);
            }
            i += 1;
        }
    }
    let n = len(d);
    if n < 1 {
        return err("wilcoxon_signed_rank: all differences are zero");
    }
    let absd = list();
    let i = 0;
    while i < len(d) {
        absd.push(mf.m_abs(d[i]));
        i += 1;
    }
    let rk = rank_with_ties(absd);
    let ranks = rk[0];
    let ties = rk[1];
    let wplus = 0.0;
    let wminus = 0.0;
    i = 0;
    while i < n {
        if d[i] > 0.0 {
            wplus += ranks[i];
        } else {
            wminus += ranks[i];
        }
        i += 1;
    }
    let w = wplus;
    if wminus < w {
        w = wminus;
    }
    let exact = false;
    if n <= EXACT_MAX_N {
        if len(ties) == 0 {
            exact = true;
        }
    }
    if exact {
        // distribution of the sum of an arbitrary subset of ranks 1..n
        let total = 1;
        let t = 0;
        while t < n {
            total *= 2;
            t += 1;
        }
        let maxw = n * (n + 1) / 2;
        let counts = list();
        let s = 0;
        while s <= maxw {
            counts.push(0.0);
            s += 1;
        }
        let k = 0;
        while k <= n {
            let row = subset_sum_counts(n, k);
            let idx = 0;
            while idx < len(row) {
                counts[idx] += row[idx];
                idx += 1;
            }
            k += 1;
        }
        let cum = 0.0;
        let idx2 = 0;
        let wl = int(w);
        while idx2 <= wl {
            cum += counts[idx2];
            idx2 += 1;
        }
        let p = 2.0 * cum / float(total);
        return ok(map(
            "w", w,
            "w_plus", wplus,
            "w_minus", wminus,
            "p", clamp01(p),
            "method", "exact",
            "n", n
        ));
    }
    let mean_w = float(n) * float(n + 1) / 4.0;
    let tie_sum = 0.0;
    i = 0;
    while i < len(ties) {
        let t2 = float(ties[i]);
        tie_sum += t2 * t2 * t2 - t2;
        i += 1;
    }
    let var_w = float(n) * float(n + 1) * float(2 * n + 1) / 24.0 - tie_sum / 48.0;
    if var_w <= 0.0 {
        return err("wilcoxon_signed_rank: degenerate distribution");
    }
    let z = (w - mean_w + 0.5) / mf.m_sqrt(var_w);
    return ok(map(
        "w", w,
        "w_plus", wplus,
        "w_minus", wminus,
        "z", z,
        "p", clamp01(2.0 * dz.norm_cdf(z)),
        "method", "normal",
        "n", n
    ));
}

/// Mann-Whitney U test (Wilcoxon rank-sum). Exact for small untied samples.
public fn mann_whitney_u(a, b) {
    let x = clean_list("mann_whitney_u", a);
    let y = clean_list("mann_whitney_u", b);
    let n1 = len(x);
    let n2 = len(y);
    if n1 < 1 {
        return err("mann_whitney_u: first sample is empty");
    }
    if n2 < 1 {
        return err("mann_whitney_u: second sample is empty");
    }
    let pooled = list();
    let i = 0;
    while i < n1 {
        pooled.push(x[i]);
        i += 1;
    }
    i = 0;
    while i < n2 {
        pooled.push(y[i]);
        i += 1;
    }
    let rk = rank_with_ties(pooled);
    let ranks = rk[0];
    let ties = rk[1];
    let r1 = 0.0;
    i = 0;
    while i < n1 {
        r1 += ranks[i];
        i += 1;
    }
    let u1 = r1 - float(n1) * float(n1 + 1) / 2.0;
    let u2 = float(n1) * float(n2) - u1;
    let u = u1;
    if u2 < u {
        u = u2;
    }
    let N = n1 + n2;
    let exact = false;
    if N <= EXACT_MAX_N {
        if len(ties) == 0 {
            exact = true;
        }
    }
    if exact {
        let counts = subset_sum_counts(N, n1);
        let total = 0.0;
        let idx = 0;
        while idx < len(counts) {
            total += counts[idx];
            idx += 1;
        }
        let cutoff = int(u1 + float(n1) * float(n1 + 1) / 2.0);
        let cum = 0.0;
        idx = 0;
        while idx <= cutoff {
            cum += counts[idx];
            idx += 1;
        }
        let p_left = cum / total;
        let p_right = 1.0 - (cum - counts[cutoff]) / total;
        let p = 2.0 * p_left;
        if p_right < p_left {
            p = 2.0 * p_right;
        }
        return ok(map(
            "u", u,
            "u1", u1,
            "u2", u2,
            "p", clamp01(p),
            "method", "exact",
            "n1", n1,
            "n2", n2
        ));
    }
    let mean_u = float(n1) * float(n2) / 2.0;
    let tie_sum = 0.0;
    i = 0;
    while i < len(ties) {
        let t = float(ties[i]);
        tie_sum += t * t * t - t;
        i += 1;
    }
    let nf = float(N);
    let var_u = float(n1) * float(n2) / 12.0 * (nf + 1.0 - tie_sum / (nf * (nf - 1.0)));
    if var_u <= 0.0 {
        return err("mann_whitney_u: degenerate distribution");
    }
    let z = (u - mean_u + 0.5) / mf.m_sqrt(var_u);
    return ok(map(
        "u", u,
        "u1", u1,
        "u2", u2,
        "z", z,
        "p", clamp01(2.0 * dz.norm_cdf(z)),
        "method", "normal",
        "n1", n1,
        "n2", n2
    ));
}

/// Kruskal-Wallis one-way analysis of variance on ranks.
public fn kruskal_wallis(groups) {
    let gs = groups_of("kruskal_wallis", groups);
    let vals = gs[0];
    let k = len(vals);
    let pooled = list();
    let g = 0;
    while g < k {
        let v = vals[g];
        let i = 0;
        while i < len(v) {
            pooled.push(v[i]);
            i += 1;
        }
        g += 1;
    }
    let N = len(pooled);
    let rk = rank_with_ties(pooled);
    let ranks = rk[0];
    let ties = rk[1];
    let h = 0.0;
    let pos = 0;
    g = 0;
    while g < k {
        let n = len(vals[g]);
        let rsum = 0.0;
        let i = 0;
        while i < n {
            rsum += ranks[pos + i];
            i += 1;
        }
        h += rsum * rsum / float(n);
        pos += n;
        g += 1;
    }
    h = 12.0 / (float(N) * float(N + 1)) * h - 3.0 * float(N + 1);
    let tie_sum = 0.0;
    let i = 0;
    while i < len(ties) {
        let t = float(ties[i]);
        tie_sum += t * t * t - t;
        i += 1;
    }
    if tie_sum > 0.0 {
        h = h / (1.0 - tie_sum / (float(N * N * N) - float(N)));
    }
    let df = float(k - 1);
    return ok(map(
        "h", h,
        "df", k - 1,
        "p", clamp01(dz.chi2_sf(h, df)),
        "n", N,
        "k", k
    ));
}

/// Friedman test for a two-way layout (rows = blocks, columns = treatments).
public fn friedman_test(matrix) {
    core.check_array_pub("friedman_test", matrix);
    if len(matrix.shape) != 2 {
        throw "friedman_test: matrix must be 2-D (blocks x treatments)";
    }
    let n = matrix.shape[0];
    let k = matrix.shape[1];
    if n < 2 {
        return err("friedman_test: need at least two blocks");
    }
    if k < 3 {
        return err("friedman_test: need at least three treatments");
    }
    let rank_sums = list();
    let c = 0;
    while c < k {
        rank_sums.push(0.0);
        c += 1;
    }
    let tie_sum = 0.0;
    let r = 0;
    while r < n {
        let row = list();
        c = 0;
        while c < k {
            row.push(core.to_float_safe(matrix.data[r * k + c]));
            c += 1;
        }
        let rk = rank_with_ties(row);
        let ranks = rk[0];
        let ties = rk[1];
        c = 0;
        while c < k {
            rank_sums[c] += ranks[c];
            c += 1;
        }
        let t = 0;
        while t < len(ties) {
            let sz = float(ties[t]);
            tie_sum += sz * sz * sz - sz;
            t += 1;
        }
        r += 1;
    }
    let q = 0.0;
    c = 0;
    while c < k {
        q += rank_sums[c] * rank_sums[c];
        c += 1;
    }
    q = 12.0 / (float(n) * float(k) * float(k + 1)) * q - 3.0 * float(n) * float(k + 1);
    if tie_sum > 0.0 {
        let denom = 1.0 - tie_sum / (float(n) * float(k) * (float(k * k) - 1.0));
        if denom > 0.0 {
            q = q / denom;
        }
    }
    let df = float(k - 1);
    return ok(map(
        "q", q,
        "df", k - 1,
        "p", clamp01(dz.chi2_sf(q, df)),
        "n", n,
        "k", k
    ));
}

/// Runs test for randomness around the median (or the mean).
public fn runs_test(a, center: string = "median") {
    let v = clean_list("runs_test", a);
    let n = len(v);
    if n < 3 {
        return err("runs_test: need at least three observations");
    }
    let c = 0.0;
    if center == "mean" {
        c = list_mean(v);
    } else {
        c = st.median(new NDArray(list(n), core.copy_list(v), "float"));
    }
    let signs = list();
    let i = 0;
    while i < n {
        if v[i] != c {
            if v[i] > c {
                signs.push(1);
            } else {
                signs.push(-1);
            }
        }
        i += 1;
    }
    let m = len(signs);
    if m < 3 {
        return err("runs_test: too many values equal the centre");
    }
    let n1 = 0;
    i = 0;
    while i < m {
        if signs[i] > 0 {
            n1 += 1;
        }
        i += 1;
    }
    let n2 = m - n1;
    if n1 == 0 {
        return err("runs_test: all values on one side of the centre");
    }
    if n2 == 0 {
        return err("runs_test: all values on one side of the centre");
    }
    let runs = 1;
    i = 1;
    while i < m {
        if signs[i] != signs[i - 1] {
            runs += 1;
        }
        i += 1;
    }
    let mu = 2.0 * float(n1) * float(n2) / float(m) + 1.0;
    let var_num = 2.0 * float(n1) * float(n2) * (2.0 * float(n1) * float(n2) - float(m));
    let var_den = float(m) * float(m) * (float(m) - 1.0);
    let var_r = var_num / var_den;
    if var_r <= 0.0 {
        return err("runs_test: degenerate variance");
    }
    let adj = 0.5;
    if float(runs) > mu {
        adj = -0.5;
    }
    let z = (float(runs) - mu + adj) / mf.m_sqrt(var_r);
    return ok(map(
        "runs", runs,
        "expected_runs", mu,
        "z", z,
        "p", clamp01(2.0 * dz.norm_sf(mf.m_abs(z))),
        "n1", n1,
        "n2", n2
    ));
}

/// Kendall's tau-b with the normal-approximation p-value.
public fn kendall_tau(a, b) {
    let x = clean_list("kendall_tau", a);
    let y = clean_list("kendall_tau", b);
    if len(x) != len(y) {
        return err("kendall_tau: samples must have equal length");
    }
    let n = len(x);
    if n < 3 {
        return err("kendall_tau: need at least three pairs");
    }
    let concordant = 0.0;
    let discordant = 0.0;
    let ties_x = 0.0;
    let ties_y = 0.0;
    let i = 0;
    while i < n {
        let j = i + 1;
        while j < n {
            let dx = x[i] - x[j];
            let dy = y[i] - y[j];
            if dx == 0.0 {
                if dy == 0.0 {
                    ties_x += 1.0;
                    ties_y += 1.0;
                } else {
                    ties_x += 1.0;
                }
            } elif dy == 0.0 {
                ties_y += 1.0;
            } else {
                if dx * dy > 0.0 {
                    concordant += 1.0;
                } else {
                    discordant += 1.0;
                }
            }
            j += 1;
        }
        i += 1;
    }
    let n0 = float(n) * float(n - 1) / 2.0;
    let denom = mf.m_sqrt((n0 - ties_x) * (n0 - ties_y));
    let tau = div(concordant - discordant, denom);
    // exact null distribution of S = C - D when there are no ties and n is
    // small: S is a linear function of the inversion count (Mahonian numbers)
    if n <= 12 {
        if ties_x == 0.0 {
            if ties_y == 0.0 {
                let n0i = n * (n - 1) / 2;
                let s_int = int(mf.m_round(concordant - discordant));
                let sabs = s_int;
                if sabs < 0 {
                    sabs = -sabs;
                }
                // permutations of n with at most (n0 - |S|)/2 inversions
                let max_inv = n0i;
                let dp = list();
                let a = 0;
                while a <= n {
                    let row = list();
                    let b = 0;
                    while b <= max_inv {
                        row.push(0.0);
                        b += 1;
                    }
                    dp.push(row);
                    a += 1;
                }
                dp[0][0] = 1.0;
                a = 1;
                while a <= n {
                    let kk = 0;
                    while kk <= max_inv {
                        let acc = 0.0;
                        let jj = 0;
                        while jj < a {
                            if kk - jj >= 0 {
                                acc += dp[a - 1][kk - jj];
                            }
                            jj += 1;
                        }
                        dp[a][kk] = acc;
                        kk += 1;
                    }
                    a += 1;
                }
                let limit = (n0i - sabs) / 2;
                let cum = 0.0;
                let idx = 0;
                while idx <= limit {
                    cum += dp[n][idx];
                    idx += 1;
                }
                let totalp = 1.0;
                let t = 2;
                while t <= n {
                    totalp = totalp * float(t);
                    t += 1;
                }
                let p_exact = 2.0 * cum / totalp;
                return ok(map(
                    "tau", tau,
                    "p", clamp01(p_exact),
                    "concordant", concordant,
                    "discordant", discordant,
                    "n", n,
                    "method", "exact"
                ));
            }
        }
    }
    // variance approximation for tau-b (no-tie form, adequate for moderate n)
    let var_tau = 2.0 * (2.0 * float(n) + 5.0) / (9.0 * float(n) * float(n - 1));
    let z = div(tau, mf.m_sqrt(var_tau));
    return ok(map(
        "tau", tau,
        "z", z,
        "p", clamp01(2.0 * dz.norm_sf(mf.m_abs(z))),
        "concordant", concordant,
        "discordant", discordant,
        "n", n,
        "method", "normal"
    ));
}

/// Spearman rank correlation with a t-based p-value.
public fn spearman_test(a, b) {
    let x = clean_list("spearman_test", a);
    let y = clean_list("spearman_test", b);
    if len(x) != len(y) {
        return err("spearman_test: samples must have equal length");
    }
    let n = len(x);
    if n < 3 {
        return err("spearman_test: need at least three pairs");
    }
    let rx = rank_with_ties(x)[0];
    let ry = rank_with_ties(y)[0];
    let ax = new NDArray(list(n), rx, "float");
    let ay = new NDArray(list(n), ry, "float");
    let rho = st.corrcoef(ax, ay).at(list(0, 1));
    let rr = rho;
    if rr > 0.9999999999 {
        rr = 0.9999999999;
    }
    if rr < -0.9999999999 {
        rr = -0.9999999999;
    }
    let df = float(n - 2);
    let t = div(rr * mf.m_sqrt(df), mf.m_sqrt(1.0 - rr * rr));
    return ok(map(
        "rho", rho,
        "t", t,
        "df", n - 2,
        "p", clamp01(dz.p_t(t, df)),
        "n", n
    ));
}

/// Partial correlation of a and b controlling for every array in `controls`.
public fn partial_corr(a, b, controls) {
    let x = clean_list("partial_corr", a);
    let y = clean_list("partial_corr", b);
    let n = len(x);
    if len(y) != n {
        return err("partial_corr: samples must have equal length");
    }
    if type_of(controls) != "list" {
        return err("partial_corr: controls must be a list of arrays");
    }
    let k = len(controls);
    if n < k + 3 {
        return err("partial_corr: not enough observations for the number of controls");
    }
    // build the correlation matrix of [a, b, controls...]
    let cols = list();
    cols.push(x);
    cols.push(y);
    let c = 0;
    while c < k {
        let cv = clean_list("partial_corr", controls[c]);
        if len(cv) != n {
            return err("partial_corr: control arrays must have equal length");
        }
        cols.push(cv);
        c += 1;
    }
    let m = k + 2;
    let data = list();
    let i = 0;
    while i < m * m {
        data.push(0.0);
        i += 1;
    }
    i = 0;
    while i < m {
        let j = 0;
        while j < m {
            if i == j {
                data[i * m + j] = 1.0;
            } else {
                let ai = new NDArray(list(n), core.copy_list(cols[i]), "float");
                let aj = new NDArray(list(n), core.copy_list(cols[j]), "float");
                data[i * m + j] = st.corrcoef(ai, aj).at(list(0, 1));
            }
            j += 1;
        }
        i += 1;
    }
    let corr = new NDArray(list(m, m), data, "float");
    let inv = null;
    try {
        inv = la.inv(corr);
    } catch (_e) {
        return err("partial_corr: correlation matrix is singular");
    }
    let r = -inv.data[0 * m + 1] / mf.m_sqrt(inv.data[0] * inv.data[1 * m + 1]);
    let rr = r;
    if rr > 0.9999999999 {
        rr = 0.9999999999;
    }
    if rr < -0.9999999999 {
        rr = -0.9999999999;
    }
    let df = float(n - k - 2);
    let t = div(rr * mf.m_sqrt(df), mf.m_sqrt(1.0 - rr * rr));
    return ok(map(
        "r", r,
        "t", t,
        "df", n - k - 2,
        "p", clamp01(dz.p_t(t, df)),
        "n", n,
        "controls", k
    ));
}

// ---------------------------------------------------------------------------
// goodness-of-fit / distribution-shape tests
// ---------------------------------------------------------------------------

/// Kolmogorov-Smirnov one-sample test against a supplied CDF closure.
public fn ks_test_1samp(a, cdf_fn) {
    let v = clean_list("ks_test_1samp", a);
    let n = len(v);
    if n < 3 {
        return err("ks_test_1samp: need at least three observations");
    }
    let sorted = mn.sort(new NDArray(list(n), core.copy_list(v), "float"), false);
    let d = 0.0;
    let i = 0;
    while i < n {
        let x = sorted.data[i];
        let f = cdf_fn(x);
        let lo = float(i) / float(n);
        let hi = float(i + 1) / float(n);
        let a1 = mf.m_abs(f - lo);
        let a2 = mf.m_abs(hi - f);
        if a1 > d {
            d = a1;
        }
        if a2 > d {
            d = a2;
        }
        i += 1;
    }
    let ne = mf.m_sqrt(float(n));
    let lam = (ne + 0.12 + 0.11 / ne) * d;
    return ok(map(
        "d", d,
        "p", clamp01(kolmogorov_sf(lam)),
        "n", n,
        "method", "asymptotic"
    ));
}

/// Kolmogorov-Smirnov two-sample test.
public fn ks_test_2samp(a, b) {
    let x = clean_list("ks_test_2samp", a);
    let y = clean_list("ks_test_2samp", b);
    let n1 = len(x);
    let n2 = len(y);
    if n1 < 3 {
        return err("ks_test_2samp: first sample needs three observations");
    }
    if n2 < 3 {
        return err("ks_test_2samp: second sample needs three observations");
    }
    let sx = mn.sort(new NDArray(list(n1), core.copy_list(x), "float"), false);
    let sy = mn.sort(new NDArray(list(n2), core.copy_list(y), "float"), false);
    let i = 0;
    let j = 0;
    let d = 0.0;
    while i < n1 or j < n2 {
        // next distinct value across both samples
        let v = 0.0;
        if i < n1 {
            v = sx.data[i];
            if j < n2 {
                if sy.data[j] < v {
                    v = sy.data[j];
                }
            }
        } else {
            v = sy.data[j];
        }
        while i < n1 {
            if sx.data[i] <= v {
                i += 1;
            } else {
                break;
            }
        }
        while j < n2 {
            if sy.data[j] <= v {
                j += 1;
            } else {
                break;
            }
        }
        let diff = mf.m_abs(float(i) / float(n1) - float(j) / float(n2));
        if diff > d {
            d = diff;
        }
    }
    if n1 * n2 <= 10000 {
        return ok(map(
            "d", d,
            "p", ks2_exact_p(n1, n2, d),
            "n1", n1,
            "n2", n2,
            "method", "exact"
        ));
    }
    let ne = mf.m_sqrt(float(n1) * float(n2) / float(n1 + n2));
    let lam = (ne + 0.12 + 0.11 / ne) * d;
    return ok(map(
        "d", d,
        "p", clamp01(kolmogorov_sf(lam)),
        "n1", n1,
        "n2", n2,
        "method", "asymptotic"
    ));
}

// Exact two-sample KS p-value: count lattice paths that stay strictly
// inside the observed band, then p = 1 - allowed/total.
fn ks2_exact_p(n1: int, n2: int, d: float) -> float {
    let band = d * float(n1) * float(n2);
    let rows = n1 + 1;
    let cols = n2 + 1;
    let prev = list();
    let j = 0;
    while j < cols {
        prev.push(0.0);
        j += 1;
    }
    let i = 0;
    while i < rows {
        let cur = list();
        j = 0;
        while j < cols {
            let inside = 0.0;
            let dev = float(i * n2) - float(j * n1);
            if dev < 0.0 {
                dev = -dev;
            }
            if dev < band - 1.0e-9 {
                inside = 1.0;
            }
            let v = 0.0;
            if inside > 0.0 {
                if i == 0 {
                    if j == 0 {
                        v = 1.0;
                    } else {
                        v = cur[j - 1];
                    }
                } elif j == 0 {
                    v = prev[0];
                } else {
                    v = prev[j] + cur[j - 1];
                }
            }
            cur.push(v);
            j += 1;
        }
        prev = cur;
        i += 1;
    }
    let allowed = prev[n2];
    let total = dz.choose(n1 + n2, n1);
    if total <= 0.0 {
        return nan();
    }
    return clamp01(1.0 - allowed / total);
}

fn kolmogorov_sf(lam: float) -> float {
    if lam <= 0.0 {
        return 1.0;
    }
    let acc = 0.0;
    let k = 1;
    while k <= 200 {
        let sign = 1.0;
        if k % 2 == 0 {
            sign = -1.0;
        }
        let term = mf.m_exp(-2.0 * float(k * k) * lam * lam);
        acc += sign * term;
        if term < 1.0e-18 {
            break;
        }
        k += 1;
    }
    return 2.0 * acc;
}

/// Jarque-Bera normality test (chi-square with 2 df).
public fn jarque_bera(a) {
    let v = clean_list("jarque_bera", a);
    let n = len(v);
    if n < 8 {
        return err("jarque_bera: needs at least eight observations");
    }
    let arr = new NDArray(list(n), core.copy_list(v), "float");
    let s = st.skewness(arr);
    let k = st.kurtosis(arr) + 3.0;
    let jb = float(n) / 6.0 * (s * s + (k - 3.0) * (k - 3.0) / 4.0);
    return ok(map(
        "jb", jb,
        "df", 2,
        "p", clamp01(dz.chi2_sf(jb, 2.0)),
        "skewness", s,
        "kurtosis", k,
        "n", n
    ));
}

/// Anderson-Darling normality test (parameters estimated from the data).
/// The p-value uses the D'Agostino-Stephens approximation and is accurate to
/// roughly two decimals — enough to classify, not to publish.
public fn anderson_darling(a) {
    let v = clean_list("anderson_darling", a);
    let n = len(v);
    if n < 8 {
        return err("anderson_darling: needs at least eight observations");
    }
    let arr = new NDArray(list(n), core.copy_list(v), "float");
    let m = st.mean(arr, null);
    let s = st.std(arr, 1);
    if s <= 0.0 {
        return err("anderson_darling: zero variance");
    }
    let sorted = mn.sort(arr, false);
    let acc = 0.0;
    let i = 0;
    while i < n {
        let lo = dz.norm_cdf((sorted.data[i] - m) / s);
        let hi = dz.norm_cdf((sorted.data[n - 1 - i] - m) / s);
        if lo <= 0.0 {
            lo = 1.0e-12;
        }
        if lo >= 1.0 {
            lo = 1.0 - 1.0e-12;
        }
        if hi <= 0.0 {
            hi = 1.0e-12;
        }
        if hi >= 1.0 {
            hi = 1.0 - 1.0e-12;
        }
        acc += (2.0 * float(i + 1) - 1.0) * (mf.m_ln(lo) + mf.m_ln(1.0 - hi));
        i += 1;
    }
    let a2 = -float(n) - acc / float(n);
    let nf = float(n);
    let star = a2 * (1.0 + 0.75 / nf + 2.25 / (nf * nf));
    let p = 0.0;
    if star < 0.2 {
        p = 1.0 - mf.m_exp(-13.436 + 101.14 * star - 223.73 * star * star);
    } elif star < 0.34 {
        p = 1.0 - mf.m_exp(-8.318 + 42.796 * star - 59.938 * star * star);
    } elif star < 0.6 {
        p = mf.m_exp(0.9177 - 4.279 * star - 1.38 * star * star);
    } elif star < 10.0 {
        p = mf.m_exp(1.2937 - 5.709 * star + 0.0186 * star * star);
    } else {
        p = 0.0;
    }
    return ok(map(
        "a2", a2,
        "a2_star", star,
        "p", clamp01(p),
        "n", n
    ));
}

// ---------------------------------------------------------------------------
// outliers
// ---------------------------------------------------------------------------

/// Grubbs' test for a single outlier (two-sided).
public fn grubbs_test(a, alpha: float = 0.05) {
    let v = clean_list("grubbs_test", a);
    let n = len(v);
    if n < 3 {
        return err("grubbs_test: need at least three observations");
    }
    let arr = new NDArray(list(n), core.copy_list(v), "float");
    let m = st.mean(arr, null);
    let s = st.std(arr, 1);
    if s <= 0.0 {
        return err("grubbs_test: zero variance");
    }
    let worst = -1;
    let worst_g = -1.0;
    let i = 0;
    while i < n {
        let g = mf.m_abs(v[i] - m) / s;
        if g > worst_g {
            worst_g = g;
            worst = i;
        }
        i += 1;
    }
    let nf = float(n);
    let tcrit = dz.t_ppf(1.0 - alpha / (2.0 * nf), nf - 2.0);
    let crit = (nf - 1.0) / mf.m_sqrt(nf) * mf.m_sqrt(tcrit * tcrit / (nf - 2.0 + tcrit * tcrit));
    // approximate p from the equivalent t statistic
    let g2 = worst_g * worst_g;
    let denom = (nf - 1.0) * (nf - 1.0) - nf * g2;
    let p = 1.0;
    if denom > 0.0 {
        let tstat = mf.m_sqrt(nf * (nf - 2.0) * g2 / denom);
        p = nf * 2.0 * dz.t_sf(tstat, nf - 2.0);
    }
    return ok(map(
        "g", worst_g,
        "critical", crit,
        "is_outlier", worst_g > crit,
        "index", worst,
        "value", v[worst],
        "p", clamp01(p),
        "n", n
    ));
}

/// IQR fence outlier mask (True where the value falls outside the fences).
public fn outlier_mask_iqr(a, k: float = 1.5) {
    core.check_array_pub("outlier_mask_iqr", a);
    let q1 = st.percentile(a, 25.0);
    let q3 = st.percentile(a, 75.0);
    let spread = q3 - q1;
    let lo = q1 - k * spread;
    let hi = q3 + k * spread;
    let data = list();
    let i = 0;
    while i < len(a.data) {
        let v = core.to_float_safe(a.data[i]);
        if is_nan(v) {
            data.push(false);
        } elif v < lo {
            data.push(true);
        } elif v > hi {
            data.push(true);
        } else {
            data.push(false);
        }
        i += 1;
    }
    return new NDArray(core.copy_list(a.shape), data, "bool");
}

// ---------------------------------------------------------------------------
// effect sizes
// ---------------------------------------------------------------------------

/// Cohen's d (pooled standard deviation).
public fn cohens_d(a, b) {
    let x = clean_list("cohens_d", a);
    let y = clean_list("cohens_d", b);
    let n1 = len(x);
    let n2 = len(y);
    if n1 < 2 {
        throw "cohens_d: first sample needs two observations";
    }
    if n2 < 2 {
        throw "cohens_d: second sample needs two observations";
    }
    let sp = mf.m_sqrt((float(n1 - 1) * list_var(x, 1) + float(n2 - 1) * list_var(y, 1)) / float(n1 + n2 - 2));
    return div(list_mean(x) - list_mean(y), sp);
}

/// Hedges' g (Cohen's d with the small-sample correction).
public fn hedges_g(a, b) {
    let x = clean_list("hedges_g", a);
    let y = clean_list("hedges_g", b);
    let n = float(len(x) + len(y));
    let d = cohens_d(a, b);
    return d * (1.0 - 3.0 / (4.0 * n - 9.0));
}

/// Eta squared from an F statistic and its degrees of freedom.
public fn eta_squared_f(f: float, df1: float, df2: float) -> float {
    return div(df1 * f, df1 * f + df2);
}

/// Cramer's V from a chi-square statistic and a contingency table shape.
public fn cramers_v(chi2: float, n: float, rows: int, cols: int) -> float {
    let k = rows - 1;
    if cols - 1 < k {
        k = cols - 1;
    }
    if k <= 0 {
        return nan();
    }
    return mf.m_sqrt(div(chi2, n * float(k)));
}

/// Odds ratio with a Woolf log-scale confidence interval.
public fn odds_ratio(a: int, b: int, c: int, d: int, level: float = 0.95) {
    let orr = div(float(a) * float(d), float(b) * float(c));
    let se = mf.m_sqrt(div(1.0, float(a)) + div(1.0, float(b)) + div(1.0, float(c)) + div(1.0, float(d)));
    let z = dz.norm_ppf(0.5 + level / 2.0);
    let lo = mf.m_exp(mf.m_ln(orr) - z * se);
    let hi = mf.m_exp(mf.m_ln(orr) + z * se);
    return map("odds_ratio", orr, "se_log", se, "lo", lo, "hi", hi, "level", level);
}

/// Risk ratio (relative risk) with a log-scale confidence interval.
public fn risk_ratio(a: int, n1: int, c: int, n2: int, level: float = 0.95) {
    let p1 = div(float(a), float(n1));
    let p2 = div(float(c), float(n2));
    let rr = div(p1, p2);
    let se = mf.m_sqrt(div(1.0, float(a)) - div(1.0, float(n1)) + div(1.0, float(c)) - div(1.0, float(n2)));
    let z = dz.norm_ppf(0.5 + level / 2.0);
    let lo = mf.m_exp(mf.m_ln(rr) - z * se);
    let hi = mf.m_exp(mf.m_ln(rr) + z * se);
    return map("risk_ratio", rr, "p1", p1, "p2", p2, "lo", lo, "hi", hi, "level", level);
}

/// Cliff's delta (nonparametric effect size for two samples).
public fn cliffs_delta(a, b) {
    let x = clean_list("cliffs_delta", a);
    let y = clean_list("cliffs_delta", b);
    let n1 = len(x);
    let n2 = len(y);
    if n1 == 0 {
        throw "cliffs_delta: first sample is empty";
    }
    if n2 == 0 {
        throw "cliffs_delta: second sample is empty";
    }
    let gt = 0.0;
    let lt = 0.0;
    let i = 0;
    while i < n1 {
        let j = 0;
        while j < n2 {
            if x[i] > y[j] {
                gt += 1.0;
            } elif x[i] < y[j] {
                lt += 1.0;
            }
            j += 1;
        }
        i += 1;
    }
    return (gt - lt) / (float(n1) * float(n2));
}

// ---------------------------------------------------------------------------
// multiple comparisons
// ---------------------------------------------------------------------------

/// Adjust a list of p-values for multiplicity.
///
/// method: "bonferroni" | "holm" | "hochberg" | "fdr_bh" | "fdr_by".
/// Returns ok(map("p_adjusted", NDArray, "rejected", bool NDArray,
/// "method", name)) using alpha for the rejection mask.
public fn p_adjust(pvals, method: string = "holm", alpha: float = 0.05) {
    core.check_array_pub("p_adjust", pvals);
    if len(pvals.shape) != 1 {
        throw "p_adjust: p-values must be 1-D";
    }
    let m = pvals.shape[0];
    if m == 0 {
        return err("p_adjust: empty input");
    }
    let p = list();
    let i = 0;
    while i < m {
        let v = core.to_float_safe(pvals.data[i]);
        if is_nan(v) {
            return err("p_adjust: p-values must not be NaN");
        }
        p.push(v);
        i += 1;
    }
    let order = list();
    i = 0;
    while i < m {
        order.push(i);
        i += 1;
    }
    let sorted = order.sorted_by(fn(a, b) {
        if p[a] < p[b] {
            return -1;
        }
        if p[a] > p[b] {
            return 1;
        }
        if a < b {
            return -1;
        }
        if a > b {
            return 1;
        }
        return 0;
    });
    let out = list();
    i = 0;
    while i < m {
        out.push(1.0);
        i += 1;
    }
    let mf_ = float(m);
    if method == "bonferroni" {
        i = 0;
        while i < m {
            out[sorted[i]] = p[sorted[i]] * mf_;
            i += 1;
        }
    } elif method == "holm" {
        let running = 0.0;
        i = 0;
        while i < m {
            let adj = p[sorted[i]] * (mf_ - float(i));
            if adj < running {
                adj = running;
            }
            running = adj;
            out[sorted[i]] = adj;
            i += 1;
        }
    } elif method == "hochberg" {
        let running = 1.0;
        i = m - 1;
        while i >= 0 {
            let adj = p[sorted[i]] * (mf_ - float(i));
            if adj > running {
                adj = running;
            }
            running = adj;
            out[sorted[i]] = adj;
            i -= 1;
        }
    } elif method == "fdr_bh" {
        let running = 1.0;
        i = m - 1;
        while i >= 0 {
            let adj = p[sorted[i]] * mf_ / (float(i) + 1.0);
            if adj > running {
                adj = running;
            }
            running = adj;
            out[sorted[i]] = adj;
            i -= 1;
        }
    } elif method == "fdr_by" {
        let harmonic = 0.0;
        let k = 1;
        while k <= m {
            harmonic += 1.0 / float(k);
            k += 1;
        }
        let running2 = 1.0;
        i = m - 1;
        while i >= 0 {
            let adj = p[sorted[i]] * mf_ * harmonic / (float(i) + 1.0);
            if adj > running2 {
                adj = running2;
            }
            running2 = adj;
            out[sorted[i]] = adj;
            i -= 1;
        }
    } else {
        return err("p_adjust: unknown method '" + method + "'");
    }
    let rejected = list();
    i = 0;
    while i < m {
        let v = out[i];
        if v > 1.0 {
            v = 1.0;
        }
        out[i] = v;
        if v <= alpha {
            rejected.push(true);
        } else {
            rejected.push(false);
        }
        i += 1;
    }
    return ok(map(
        "p_adjusted", new NDArray(list(m), out, "float"),
        "rejected", new NDArray(list(m), rejected, "bool"),
        "method", method,
        "alpha", alpha
    ));
}

// ---------------------------------------------------------------------------
// resampling
// ---------------------------------------------------------------------------

/// Percentile bootstrap confidence interval for a statistic.
/// `stat_fn` receives a list of resampled values and returns a scalar.
public fn bootstrap_ci(a, stat_fn, n_boot: int = 2000, level: float = 0.95, seed: int = 0) {
    let v = clean_list("bootstrap_ci", a);
    let n = len(v);
    if n < 2 {
        return err("bootstrap_ci: need at least two observations");
    }
    if n_boot < 100 {
        return err("bootstrap_ci: n_boot should be at least 100");
    }
    let saved = rnd.get_state();
    rnd.set_seed(seed);
    let stats = list();
    let b = 0;
    while b < n_boot {
        let sample = list();
        let i = 0;
        while i < n {
            sample.push(v[rnd.randint(0, n - 1)]);
            i += 1;
        }
        let s = stat_fn(sample);
        stats.push(core.to_float_safe(s));
        b += 1;
    }
    rnd.set_state(saved);
    let arr = new NDArray(list(len(stats)), stats, "float");
    let lo_q = 100.0 * (1.0 - level) / 2.0;
    let hi_q = 100.0 - lo_q;
    return ok(map(
        "lo", st.percentile(arr, lo_q),
        "hi", st.percentile(arr, hi_q),
        "estimate", stat_fn(v),
        "level", level,
        "n_boot", n_boot
    ));
}

/// Two-sample permutation test. Default statistic: difference of means.
public fn permutation_test(a, b, n_perm: int = 2000, seed: int = 0) {
    let x = clean_list("permutation_test", a);
    let y = clean_list("permutation_test", b);
    let n1 = len(x);
    let n2 = len(y);
    if n1 < 1 {
        return err("permutation_test: first sample is empty");
    }
    if n2 < 1 {
        return err("permutation_test: second sample is empty");
    }
    if n_perm < 100 {
        return err("permutation_test: n_perm should be at least 100");
    }
    let pooled = list();
    let i = 0;
    while i < n1 {
        pooled.push(x[i]);
        i += 1;
    }
    i = 0;
    while i < n2 {
        pooled.push(y[i]);
        i += 1;
    }
    let observed = mf.m_abs(list_mean(x) - list_mean(y));
    let saved = rnd.get_state();
    rnd.set_seed(seed);
    let hits = 0;
    let p = 0;
    while p < n_perm {
        let perm = rnd.permutation(n1 + n2);
        let s1 = 0.0;
        let s2 = 0.0;
        let k = 0;
        while k < n1 + n2 {
            let idx = perm.data[k];
            if k < n1 {
                s1 += pooled[idx];
            } else {
                s2 += pooled[idx];
            }
            k += 1;
        }
        let diff = mf.m_abs(s1 / float(n1) - s2 / float(n2));
        if diff >= observed - 1.0e-12 {
            hits += 1;
        }
        p += 1;
    }
    rnd.set_state(saved);
    return ok(map(
        "observed_diff", list_mean(x) - list_mean(y),
        "p", clamp01(float(hits + 1) / float(n_perm + 1)),
        "n_perm", n_perm,
        "n1", n1,
        "n2", n2
    ));
}

// ---------------------------------------------------------------------------
// power & sample size
// ---------------------------------------------------------------------------

/// Power of a two-sided z-test for a given standardised effect size.
public fn power_z_test(effect: float, n: int, alpha: float = 0.05) -> float {
    if n <= 0 {
        throw "power_z_test: n must be positive";
    }
    let zc = dz.norm_ppf(1.0 - alpha / 2.0);
    let shift = mf.m_abs(effect) * mf.m_sqrt(float(n));
    return dz.norm_cdf(shift - zc) + dz.norm_cdf(-shift - zc);
}

/// Sample size per group for a two-sided two-sample z-test.
public fn sample_size_z(effect: float, power: float = 0.8, alpha: float = 0.05) -> int {
    if effect == 0.0 {
        throw "sample_size_z: effect must be non-zero";
    }
    if power <= 0.0 {
        throw "sample_size_z: power must be in (0, 1)";
    }
    if power >= 1.0 {
        throw "sample_size_z: power must be in (0, 1)";
    }
    let za = dz.norm_ppf(1.0 - alpha / 2.0);
    let zb = dz.norm_ppf(power);
    let n = 2.0 * mf.m_pow((za + zb) / effect, 2.0);
    return int(mf.m_ceil(n));
}

// ---------------------------------------------------------------------------
// post-hoc comparisons & two-way layouts
// ---------------------------------------------------------------------------

/// Pairwise pooled t-tests between every pair of groups, with a multiplicity
/// correction. Returns ok(map("p_raw","p_adjusted","t","pairs","method")).
/// The p-value matrices are k x k with NaN off the lower triangle.
public fn pairwise_t_test(groups, adjust: string = "holm") {
    let gs = groups_of("pairwise_t_test", groups);
    let vals = gs[0];
    let k = len(vals);
    let raw = list();
    let tvals = list();
    let pairs = list();
    let i = 0;
    while i < k * k {
        raw.push(nan());
        tvals.push(nan());
        i += 1;
    }
    let flat = list();
    let a = 0;
    while a < k {
        let b = a + 1;
        while b < k {
            let res = t_test_ind_pooled(
                new NDArray(list(len(vals[a])), core.copy_list(vals[a]), "float"),
                new NDArray(list(len(vals[b])), core.copy_list(vals[b]), "float")
            );
            if res.is_err() {
                return res;
            }
            let r = res.unwrap();
            raw[b * k + a] = r["p"];
            tvals[b * k + a] = r["t"];
            flat.push(r["p"]);
            pairs.push(string(a) + "-" + string(b));
            b += 1;
        }
        a += 1;
    }
    let adj_res = p_adjust(new NDArray(list(len(flat)), flat, "float"), adjust, 0.05);
    if adj_res.is_err() {
        return adj_res;
    }
    let adj = adj_res.unwrap()["p_adjusted"];
    let out = list();
    i = 0;
    while i < k * k {
        out.push(nan());
        i += 1;
    }
    let idx = 0;
    a = 0;
    while a < k {
        let b = a + 1;
        while b < k {
            out[b * k + a] = adj.data[idx];
            idx += 1;
            b += 1;
        }
        a += 1;
    }
    return ok(map(
        "p_raw", new NDArray(list(k, k), raw, "float"),
        "p_adjusted", new NDArray(list(k, k), out, "float"),
        "t", new NDArray(list(k, k), tvals, "float"),
        "pairs", pairs,
        "method", adjust,
        "k", k
    ));
}

/// Two-way ANOVA without replication (one observation per cell).
/// `table` is rows x columns of cell values; the residual term absorbs the
/// interaction. Returns ok(map("f_a","f_b","p_a","p_b","df_a","df_b","df_e",
/// "ss_a","ss_b","ss_e","ss_total")).
public fn anova_twoway(table) {
    core.check_array_pub("anova_twoway", table);
    if len(table.shape) != 2 {
        throw "anova_twoway: table must be 2-D (rows x columns)";
    }
    let r = table.shape[0];
    let c = table.shape[1];
    if r < 2 {
        return err("anova_twoway: need at least two rows");
    }
    if c < 2 {
        return err("anova_twoway: need at least two columns");
    }
    let n = r * c;
    let total = 0.0;
    let i = 0;
    while i < n {
        total += core.to_float_safe(table.data[i]);
        i += 1;
    }
    let grand = total / float(n);
    let row_means = list();
    let col_means = list();
    let a = 0;
    while a < r {
        let s = 0.0;
        let b = 0;
        while b < c {
            s += core.to_float_safe(table.data[a * c + b]);
            b += 1;
        }
        row_means.push(s / float(c));
        a += 1;
    }
    let b2 = 0;
    while b2 < c {
        let s = 0.0;
        a = 0;
        while a < r {
            s += core.to_float_safe(table.data[a * c + b2]);
            a += 1;
        }
        col_means.push(s / float(r));
        b2 += 1;
    }
    let ss_a = 0.0;
    a = 0;
    while a < r {
        let d = row_means[a] - grand;
        ss_a += float(c) * d * d;
        a += 1;
    }
    let ss_b = 0.0;
    b2 = 0;
    while b2 < c {
        let d = col_means[b2] - grand;
        ss_b += float(r) * d * d;
        b2 += 1;
    }
    let ss_total = 0.0;
    i = 0;
    while i < n {
        let d = core.to_float_safe(table.data[i]) - grand;
        ss_total += d * d;
        i += 1;
    }
    let ss_e = ss_total - ss_a - ss_b;
    let df_a = float(r - 1);
    let df_b = float(c - 1);
    let df_e = float((r - 1) * (c - 1));
    if df_e <= 0.0 {
        return err("anova_twoway: no residual degrees of freedom");
    }
    if ss_e <= 0.0 {
        return err("anova_twoway: zero residual variation (perfectly additive table)");
    }
    let ms_e = ss_e / df_e;
    let f_a = (ss_a / df_a) / ms_e;
    let f_b = (ss_b / df_b) / ms_e;
    return ok(map(
        "f_a", f_a,
        "f_b", f_b,
        "p_a", clamp01(dz.p_f(f_a, df_a, df_e)),
        "p_b", clamp01(dz.p_f(f_b, df_b, df_e)),
        "df_a", r - 1,
        "df_b", c - 1,
        "df_e", (r - 1) * (c - 1),
        "ss_a", ss_a,
        "ss_b", ss_b,
        "ss_e", ss_e,
        "ss_total", ss_total,
        "grand_mean", grand
    ));
}
