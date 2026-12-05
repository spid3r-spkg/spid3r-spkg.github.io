// timeseries.mt — dependence in ordered data.
//
// The statistics of a sequence are not the statistics of a sample: adjacent
// values are related, and that relationship is what these functions measure.
//
//   acf / pacf          how much each lag remembers
//   ljung_box / box_pierce   is any of that memory real?
//   seasonal_index      multiplicative seasonal factors
//   deseasonalize       divide them out
//   diff_n              integrate/difference of order d
//   cross_correlation   lead-lag structure between two series
//   rolling_mean/std    local level and local volatility
//
// All routines use the standard (biased, 1/n denominator) autocovariance, so
// acf(0) is exactly 1.0 and Ljung-Box matches the usual reference output.

import "core" as core;
import { NDArray } from "core";
import "mathf" as mf;
import "stats" as st;
import "distributions" as dz;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn series_values(who: string, a) -> list {
    core.check_array_pub(who, a);
    if len(a.shape) != 1 {
        throw who + ": requires a 1-D series";
    }
    let out = list();
    let i = 0;
    while i < len(a.data) {
        out.push(core.to_float_safe(a.data[i]));
        i += 1;
    }
    return out;
}

fn default_lags(n: int) -> int {
    let l = int(mf.m_floor(10.0 * mf.m_log10(float(n))));
    if l < 1 {
        l = 1;
    }
    if l > n - 1 {
        l = n - 1;
    }
    return l;
}

// ---------------------------------------------------------------------------
// autocorrelation
// ---------------------------------------------------------------------------

/// Autocorrelation function for lags 0..nlags (nlags defaults to
/// min(n - 1, floor(10 log10 n))).
public fn acf(a, nlags = null) {
    let x = series_values("acf", a);
    let n = len(x);
    if n < 3 {
        return err("acf: need at least three observations");
    }
    let h = nlags;
    if h == null {
        h = default_lags(n);
    }
    if h < 0 {
        return err("acf: nlags must be non-negative");
    }
    if h > n - 1 {
        return err("acf: nlags (" + string(h) + ") exceeds n - 1 (" + string(n - 1) + ")");
    }
    let m = 0.0;
    let i = 0;
    while i < n {
        m += x[i];
        i += 1;
    }
    m = m / float(n);
    let denom = 0.0;
    i = 0;
    while i < n {
        let d = x[i] - m;
        denom += d * d;
        i += 1;
    }
    if denom == 0.0 {
        return err("acf: the series is constant");
    }
    let out = list();
    let k = 0;
    while k <= h {
        let num = 0.0;
        i = 0;
        while i < n - k {
            num += (x[i] - m) * (x[i + k] - m);
            i += 1;
        }
        out.push(num / denom);
        k += 1;
    }
    return ok(map(
        "acf", new NDArray(list(len(out)), out, "float"),
        "nlags", h,
        "n", n
    ));
}

/// Partial autocorrelation via the Durbin-Levinson recursion.
public fn pacf(a, nlags = null) {
    let r = acf(a, nlags);
    if r.is_err() {
        return r;
    }
    let info = r.unwrap();
    let rr = info["acf"];
    let h = info["nlags"];
    let n = info["n"];
    let out = list();
    out.push(1.0);
    if h >= 1 {
        out.push(rr.data[1]);
    }
    // phi[k][j] for the recursion
    let prev = list();
    prev.push(rr.data[1]);
    let k = 2;
    while k <= h {
        let num = rr.data[k];
        let j = 1;
        while j < k {
            num -= prev[j - 1] * rr.data[k - j];
            j += 1;
        }
        let den = 1.0;
        j = 1;
        while j < k {
            den -= prev[j - 1] * rr.data[j];
            j += 1;
        }
        let phi = 0.0;
        if den != 0.0 {
            phi = num / den;
        }
        out.push(phi);
        // update the coefficient vector for the next order
        let next = list();
        j = 1;
        while j < k {
            next.push(prev[j - 1] - phi * prev[k - j - 1]);
            j += 1;
        }
        next.push(phi);
        prev = next;
        k += 1;
    }
    return ok(map(
        "pacf", new NDArray(list(len(out)), out, "float"),
        "nlags", h,
        "n", n
    ));
}

/// Ljung-Box portmanteau test for autocorrelation up to `lags`.
/// dof subtracts fitted parameters (use p + q for an ARMA(p, q) model).
public fn ljung_box(a, lags: int = 10, dof: int = 0) {
    let x = series_values("ljung_box", a);
    let n = len(x);
    if n < 5 {
        return err("ljung_box: need at least five observations");
    }
    if lags < 1 {
        return err("ljung_box: lags must be positive");
    }
    if lags >= n {
        return err("ljung_box: lags must be less than n");
    }
    let r = acf(new NDArray(list(n), core.copy_list(x), "float"), lags);
    if r.is_err() {
        return r;
    }
    let rr = r.unwrap()["acf"];
    let q = 0.0;
    let k = 1;
    while k <= lags {
        let rk = rr.data[k];
        q += rk * rk / float(n - k);
        k += 1;
    }
    q = float(n) * float(n + 2) * q;
    let df = lags - dof;
    if df <= 0 {
        return err("ljung_box: dof leaves no degrees of freedom");
    }
    return ok(map(
        "q", q,
        "df", df,
        "p", dz.chi2_sf(q, float(df)),
        "lags", lags,
        "n", n
    ));
}

/// Box-Pierce portmanteau test (the original, less powerful version).
public fn box_pierce(a, lags: int = 10) {
    let x = series_values("box_pierce", a);
    let n = len(x);
    if n < 5 {
        return err("box_pierce: need at least five observations");
    }
    if lags < 1 {
        return err("box_pierce: lags must be positive");
    }
    if lags >= n {
        return err("box_pierce: lags must be less than n");
    }
    let r = acf(new NDArray(list(n), core.copy_list(x), "float"), lags);
    if r.is_err() {
        return r;
    }
    let rr = r.unwrap()["acf"];
    let q = 0.0;
    let k = 1;
    while k <= lags {
        q += rr.data[k] * rr.data[k];
        k += 1;
    }
    q = float(n) * q;
    return ok(map(
        "q", q,
        "df", lags,
        "p", dz.chi2_sf(q, float(lags)),
        "lags", lags,
        "n", n
    ));
}

// ---------------------------------------------------------------------------
// seasonality
// ---------------------------------------------------------------------------

/// Multiplicative seasonal indices: the mean of each position in the cycle
/// divided by the overall mean (values average to 1.0 across the cycle).
public fn seasonal_index(a, period: int) {
    let x = series_values("seasonal_index", a);
    let n = len(x);
    if period <= 1 {
        return err("seasonal_index: period must exceed 1");
    }
    if n < period * 2 {
        return err("seasonal_index: need at least two full cycles");
    }
    let sums = list();
    let counts = list();
    let p = 0;
    while p < period {
        sums.push(0.0);
        counts.push(0);
        p += 1;
    }
    let i = 0;
    let total = 0.0;
    while i < n {
        let slot = i % period;
        sums[slot] += x[i];
        counts[slot] += 1;
        total += x[i];
        i += 1;
    }
    let overall = total / float(n);
    if overall == 0.0 {
        return err("seasonal_index: the series mean is zero");
    }
    let idx = list();
    p = 0;
    while p < period {
        if counts[p] == 0 {
            idx.push(nan());
        } else {
            idx.push((sums[p] / float(counts[p])) / overall);
        }
        p += 1;
    }
    return ok(map(
        "index", new NDArray(list(period), idx, "float"),
        "period", period,
        "overall_mean", overall
    ));
}

/// Remove a multiplicative seasonal pattern (divide by the seasonal index).
public fn deseasonalize(a, period: int) {
    let x = series_values("deseasonalize", a);
    let res = seasonal_index(a, period);
    if res.is_err() {
        return res;
    }
    let idx = res.unwrap()["index"];
    let out = list();
    let i = 0;
    while i < len(x) {
        let s = idx.data[i % period];
        if is_nan(s) {
            out.push(nan());
        } elif s == 0.0 {
            out.push(nan());
        } else {
            out.push(x[i] / s);
        }
        i += 1;
    }
    return ok(new NDArray(list(len(out)), out, "float"));
}

// ---------------------------------------------------------------------------
// differencing
// ---------------------------------------------------------------------------

/// Difference a series `d` times with the given lag (d = 1, lag = 1 gives
/// the usual first difference).
public fn diff_n(a, d: int = 1, lag: int = 1) {
    let x = series_values("diff_n", a);
    if d < 0 {
        return err("diff_n: d must be non-negative");
    }
    if lag < 1 {
        return err("diff_n: lag must be positive");
    }
    let cur = x;
    let step = 0;
    while step < d {
        if len(cur) <= lag {
            return err("diff_n: series is too short for this differencing");
        }
        let next = list();
        let i = lag;
        while i < len(cur) {
            next.push(cur[i] - cur[i - lag]);
            i += 1;
        }
        cur = next;
        step += 1;
    }
    return ok(new NDArray(list(len(cur)), cur, "float"));
}

/// Undo `d` differences of the given lag.
///
/// `seeds` holds the first `d * lag` values of the ORIGINAL series, in order.
/// For d = 2, lag = 1 and a series starting 1, 3, 6, ... pass list(1, 3).
public fn integrate_n(a, d: int = 1, lag: int = 1, seeds = null) {
    let x = series_values("integrate_n", a);
    if d < 0 {
        return err("integrate_n: d must be non-negative");
    }
    if lag < 1 {
        return err("integrate_n: lag must be positive");
    }
    if d == 0 {
        return ok(new NDArray(list(len(x)), core.copy_list(x), "float"));
    }
    if seeds == null {
        return err("integrate_n: seeds (the first " + string(d * lag) + " original values) are required");
    }
    core.check_array_pub("integrate_n", seeds);
    if seeds.size() != d * lag {
        return err("integrate_n: expected " + string(d * lag) + " seed values, got " + string(seeds.size()));
    }
    // Difference the seed block down to each order, keeping the leading values.
    let block = core.copy_list(seeds.data);
    let starts = list();
    let k = 0;
    while k < d {
        let head = list();
        let i = 0;
        while i < lag {
            head.push(block[i]);
            i += 1;
        }
        starts.push(head);
        let next = list();
        i = 0;
        while i + lag < len(block) {
            next.push(block[i + lag] - block[i]);
            i += 1;
        }
        block = next;
        k += 1;
    }
    // Integrate upwards: s[k-1] = s[k] accumulated with lag, seeded by starts.
    let cur = x;
    k = d - 1;
    while k >= 0 {
        let head = starts[k];
        let out = list();
        let i = 0;
        while i < len(head) {
            out.push(head[i]);
            i += 1;
        }
        i = 0;
        while i < len(cur) {
            out.push(out[len(out) - lag] + cur[i]);
            i += 1;
        }
        cur = out;
        k -= 1;
    }
    return ok(new NDArray(list(len(cur)), cur, "float"));
}

// ---------------------------------------------------------------------------
// lead / lag structure
// ---------------------------------------------------------------------------

/// Cross-correlation of a and b at lags -max_lag .. +max_lag.
/// Positive lag means b leads a.
public fn cross_correlation(a, b, max_lag: int = 10) {
    let x = series_values("cross_correlation", a);
    let y = series_values("cross_correlation", b);
    let n = len(x);
    if len(y) != n {
        return err("cross_correlation: series must have equal length");
    }
    if n < 3 {
        return err("cross_correlation: need at least three observations");
    }
    if max_lag < 0 {
        return err("cross_correlation: max_lag must be non-negative");
    }
    if max_lag >= n {
        return err("cross_correlation: max_lag must be less than n");
    }
    let mx = 0.0;
    let my = 0.0;
    let i = 0;
    while i < n {
        mx += x[i];
        my += y[i];
        i += 1;
    }
    mx = mx / float(n);
    my = my / float(n);
    let sx = 0.0;
    let sy = 0.0;
    i = 0;
    while i < n {
        let dx = x[i] - mx;
        let dy = y[i] - my;
        sx += dx * dx;
        sy += dy * dy;
        i += 1;
    }
    if sx == 0.0 {
        return err("cross_correlation: first series is constant");
    }
    if sy == 0.0 {
        return err("cross_correlation: second series is constant");
    }
    let denom = mf.m_sqrt(sx * sy);
    let lags = list();
    let vals = list();
    let lag = -max_lag;
    while lag <= max_lag {
        let num = 0.0;
        i = 0;
        while i < n {
            let j = i + lag;
            if j >= 0 {
                if j < n {
                    num += (x[i] - mx) * (y[j] - my);
                }
            }
            i += 1;
        }
        lags.push(lag);
        vals.push(num / denom);
        lag += 1;
    }
    return ok(map(
        "lags", new NDArray(list(len(lags)), lags, "int"),
        "ccf", new NDArray(list(len(vals)), vals, "float"),
        "band", 1.96 / mf.m_sqrt(float(n)),
        "n", n
    ));
}

// ---------------------------------------------------------------------------
// local level / volatility
// ---------------------------------------------------------------------------

/// Rolling mean with a trailing window (nulls until the window is full).
public fn rolling_mean(a, window: int) {
    let x = series_values("rolling_mean", a);
    if window <= 0 {
        return err("rolling_mean: window must be positive");
    }
    let out = list();
    let i = 0;
    while i < len(x) {
        if i < window - 1 {
            out.push(nan());
        } else {
            let acc = 0.0;
            let j = i - window + 1;
            while j <= i {
                acc += x[j];
                j += 1;
            }
            out.push(acc / float(window));
        }
        i += 1;
    }
    return ok(new NDArray(list(len(out)), out, "float"));
}

/// Rolling sample standard deviation (ddof = 1).
public fn rolling_std(a, window: int) {
    let x = series_values("rolling_std", a);
    if window <= 1 {
        return err("rolling_std: window must exceed 1");
    }
    let out = list();
    let i = 0;
    while i < len(x) {
        if i < window - 1 {
            out.push(nan());
        } else {
            let acc = 0.0;
            let j = i - window + 1;
            while j <= i {
                acc += x[j];
                j += 1;
            }
            let m = acc / float(window);
            let sq = 0.0;
            j = i - window + 1;
            while j <= i {
                let d = x[j] - m;
                sq += d * d;
                j += 1;
            }
            out.push(mf.m_sqrt(sq / float(window - 1)));
        }
        i += 1;
    }
    return ok(new NDArray(list(len(out)), out, "float"));
}

/// Rolling z-score of the latest value against its trailing window.
public fn rolling_zscore(a, window: int) {
    let m = rolling_mean(a, window);
    if m.is_err() {
        return m;
    }
    let s = rolling_std(a, window);
    if s.is_err() {
        return s;
    }
    let x = series_values("rolling_zscore", a);
    let mm = m.unwrap();
    let ss = s.unwrap();
    let out = list();
    let i = 0;
    while i < len(x) {
        let sd = ss.data[i];
        if is_nan(sd) {
            out.push(nan());
        } elif sd == 0.0 {
            out.push(0.0);
        } else {
            out.push((x[i] - mm.data[i]) / sd);
        }
        i += 1;
    }
    return ok(new NDArray(list(len(out)), out, "float"));
}
