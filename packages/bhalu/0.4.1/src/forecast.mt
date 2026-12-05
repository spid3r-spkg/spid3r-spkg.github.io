// forecast.mt — time-series forecasting: exponential smoothing and ARIMA.
//
//   ExponentialSmoothing  — simple / Holt / Holt-Winters (additive)
//   ARIMA                 — ARIMA(p, d, q) by Hannan-Rissanen
//   select_order          — small grid search over (p, d, q) by AIC
//
// Honest approximations, documented here and in limitations.md:
// - smoothing parameters are fitted by a COORDINATE GRID SEARCH (each in
//   0.05..0.95, step 0.05, others held), not continuous optimisation;
// - ARIMA is estimated by conditional least squares / Hannan-Rissanen, not
//   the exact (nonlinear) MLE statsmodels uses — MA terms are therefore an
//   approximation;
// - seasonality is additive only;
// - both classes are forecasters: they expose `forecast(h)` rather than
//   `predict(X)`, which is why they extend BaseEstimator directly and are
//   scored by comparing forecasts, not by R²/accuracy helpers.
//
// Residual diagnostics are delegated to landlord: `ll.ljung_box(model.resid_)`
// tests whether the residuals still carry structure.

import "landlord/lib" as ll;
import { NDArray } from "landlord/core";
import "utils" as u;
import "core" as core;
import { BaseEstimator } from "core";

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------

/// Difference the series `d` times (successive subtraction).
fn fc_diff(y: list, d: int) -> list {
    let z = y;
    let t = 0;
    while t < d {
        let out = list();
        let i = 1;
        while i < len(z) {
            out.push(z[i] - z[i - 1]);
            i += 1;
        }
        z = out;
        t += 1;
    }
    return z;
}

/// OLS with intercept on a list of equal-length lag columns.
/// Returns the coefficient list [intercept, b1, ..., bk].
fn fc_ols(cols: list, target: list) -> list {
    let rows_n = len(target);
    let k = len(cols);
    let design = list();
    let i = 0;
    while i < rows_n {
        let row = list();
        row.push(1.0);
        let c = 0;
        while c < k {
            row.push(cols[c][i]);
            c += 1;
        }
        design.push(row);
        i += 1;
    }
    let D = u.from_rows(design, k + 1);
    let res = ll.lstsq(D, u.from_list(target), 1.0e-10);
    if res.is_err() {
        throw "forecast: singular design (series too short or degenerate lags)";
    }
    let sol = res.unwrap();
    let out = list();
    i = 0;
    while i < len(sol["x"].data) {
        out.push(sol["x"].data[i]);
        i += 1;
    }
    return out;
}

/// Sum of squared residuals.
fn fc_sse(resid: list) -> float {
    let s = 0.0;
    let i = 0;
    while i < len(resid) {
        s += resid[i] * resid[i];
        i += 1;
    }
    return s;
}

// ---------------------------------------------------------------------------
// ExponentialSmoothing — simple / Holt / Holt-Winters (additive)
// ---------------------------------------------------------------------------

/// Additive exponential smoothing: `trend = "none"` gives simple smoothing,
/// `trend = "add"` gives Holt, and `seasonal = "add"` with `seasonal_periods`
/// gives Holt-Winters. `alpha` / `beta` / `gamma` are fitted by coordinate
/// grid search (each on 0.05..0.95, step 0.05, others held; two sweeps) — a
/// documented approximation to continuous optimisation.
///
/// Fitted state: `alpha_` / `beta_` / `gamma_` (0.0 when unused), `level_`
/// (final level), `trend_` (final slope), `seasonal_` (seasonal factors
/// rotated so index j belongs to forecast step j), `fitted_` (in-sample
/// one-step-ahead values) and `resid_`. `forecast(h)` continues the recursion
/// from the terminal state.
public class ExponentialSmoothing extends BaseEstimator {
    public let alpha_: float;
    public let beta_: float;
    public let gamma_: float;
    public let level_: float;
    public let trend_: float;
    public let seasonal_: list;
    public let fitted_: list;
    public let resid_: list;

    fn new(trend: string = "none", seasonal: string = "none",
           seasonal_periods = null) {
        self._init("ExponentialSmoothing");
        self._params = map(
            "trend", trend,
            "seasonal", seasonal,
            "seasonal_periods", seasonal_periods
        );
        self.alpha_ = 0.0;
        self.beta_ = 0.0;
        self.gamma_ = 0.0;
        self.level_ = 0.0;
        self.trend_ = 0.0;
        self.seasonal_ = list();
        self.fitted_ = list();
        self.resid_ = list();
    }

    /// One smoothing pass over `y`. Returns the fitted values, residuals,
    /// SSE and the terminal state.
    fn run_pass(self, y: list, alpha: float, beta: float, gamma: float) -> map {
        let use_trend = self._params["trend"] == "add";
        let use_seasonal = self._params["seasonal"] == "add";
        let m = 0;
        if use_seasonal {
            m = int(self._params["seasonal_periods"]);
        }
        let n = len(y);
        let level = y[0];
        let trend = 0.0;
        let seas = list();
        if use_seasonal {
            let i = 0;
            while i < m {
                seas.push(y[i] - level);
                i += 1;
            }
            if n >= 2 * m {
                let s0 = 0.0;
                let s1 = 0.0;
                i = 0;
                while i < m {
                    s0 += y[i];
                    s1 += y[m + i];
                    i += 1;
                }
                trend = u.safe_div(s1 - s0, float(m));
            }
        } else if use_trend {
            if n >= 2 {
                trend = y[1] - y[0];
            }
        }
        let fitted = list();
        fitted.push(y[0]);
        let i = 1;
        while i < n {
            // one-step-ahead prediction from the current state
            let pred = level;
            if use_trend {
                pred = level + trend;
            }
            if use_seasonal {
                pred = pred + seas[i % m];
            }
            fitted.push(pred);
            // state update from the new observation
            if use_seasonal {
                let new_level = alpha * (y[i] - seas[i % m]) + (1.0 - alpha) * pred;
                let new_trend = beta * (new_level - level) + (1.0 - beta) * trend;
                let new_seas = gamma * (y[i] - new_level) + (1.0 - gamma) * seas[i % m];
                level = new_level;
                trend = new_trend;
                seas[i % m] = new_seas;
            } else {
                let base = level;
                if use_trend {
                    base = level + trend;
                }
                let new_level = alpha * y[i] + (1.0 - alpha) * base;
                if use_trend {
                    trend = beta * (new_level - level) + (1.0 - beta) * trend;
                }
                level = new_level;
            }
            i += 1;
        }
        let resid = list();
        i = 1;
        while i < n {
            resid.push(y[i] - fitted[i]);
            i += 1;
        }
        // rotate the seasonal factors so index j belongs to forecast step j
        let seas_now = list();
        if use_seasonal {
            let j = 0;
            while j < m {
                seas_now.push(seas[(n + j) % m]);
                j += 1;
            }
        }
        return map("fitted", fitted, "resid", resid, "sse", fc_sse(resid),
                   "level", level, "trend", trend, "seasonal", seas_now);
    }

    public fn fit(self, y, X = null) {
        let ya = core.to_1d(y, "ExponentialSmoothing.fit");
        let yv = list();
        let i = 0;
        while i < len(ya.data) {
            yv.push(ya.data[i]);
            i += 1;
        }
        let use_trend = self._params["trend"] == "add";
        let use_seasonal = self._params["seasonal"] == "add";
        let m = 0;
        if use_seasonal {
            m = int(self._params["seasonal_periods"]);
            if m < 2 {
                throw "ExponentialSmoothing.fit: seasonal_periods must be >= 2";
            }
            if len(yv) < 2 * m {
                throw "ExponentialSmoothing.fit: need at least 2 seasonal cycles (" + string(2 * m) + " points)";
            }
        }
        if not use_trend and use_seasonal {
            throw "ExponentialSmoothing.fit: seasonal requires trend = 'add'";
        }
        // coordinate grid search: alpha, then beta, then gamma; two sweeps
        let alpha = 0.3;
        let beta = 0.1;
        let gamma = 0.1;
        let grid = list();
        let g = 1;
        while g <= 19 {
            grid.push(0.05 * float(g));
            g += 1;
        }
        let sweep = 0;
        while sweep < 2 {
            let best = 1.0e18;
            let gi = 0;
            while gi < len(grid) {
                let trial = self.run_pass(yv, grid[gi], beta, gamma);
                if trial["sse"] < best {
                    best = trial["sse"];
                    alpha = grid[gi];
                }
                gi += 1;
            }
            if use_trend {
                best = 1.0e18;
                gi = 0;
                while gi < len(grid) {
                    let trial = self.run_pass(yv, alpha, grid[gi], gamma);
                    if trial["sse"] < best {
                        best = trial["sse"];
                        beta = grid[gi];
                    }
                    gi += 1;
                }
            }
            if use_seasonal {
                best = 1.0e18;
                gi = 0;
                while gi < len(grid) {
                    let trial = self.run_pass(yv, alpha, beta, grid[gi]);
                    if trial["sse"] < best {
                        best = trial["sse"];
                        gamma = grid[gi];
                    }
                    gi += 1;
                }
            }
            sweep += 1;
        }
        let final = self.run_pass(yv, alpha, beta, gamma);
        self.alpha_ = alpha;
        // unused components stay at 0.0 (the documented contract), whatever
        // the initial coordinate-search value was
        self.beta_ = beta;
        self.gamma_ = gamma;
        if not use_trend {
            self.beta_ = 0.0;
        }
        if not use_seasonal {
            self.gamma_ = 0.0;
        }
        self.level_ = final["level"];
        self.trend_ = final["trend"];
        self.seasonal_ = final["seasonal"];
        self.fitted_ = final["fitted"];
        self.resid_ = final["resid"];
        self.n_features_in_ = 1;
        self._fitted = true;
        return self;
    }

    /// Forecast `h` steps ahead from the terminal state.
    public fn forecast(self, h: int) {
        if not self._fitted {
            throw "ExponentialSmoothing.forecast: model is not fitted";
        }
        if h < 1 {
            throw "ExponentialSmoothing.forecast: h must be >= 1";
        }
        let out = list();
        let j = 1;
        while j <= h {
            let v = self.level_;
            if self._params["trend"] == "add" {
                v = self.level_ + float(j) * self.trend_;
            }
            if self._params["seasonal"] == "add" {
                v = v + self.seasonal_[j % len(self.seasonal_)];
            }
            out.push(v);
            j += 1;
        }
        return u.from_list(out);
    }

    public fn get_state(self) -> map {
        return map("alpha_", self.alpha_,
                   "beta_", self.beta_,
                   "gamma_", self.gamma_,
                   "level_", self.level_,
                   "trend_", self.trend_,
                   "seasonal_", self.seasonal_,
                   "fitted_", self.fitted_,
                   "resid_", self.resid_,
                   "_fitted", self._fitted);
    }

    public fn set_state(self, m: map) {
        if m.has("alpha_") {
            self.alpha_ = m["alpha_"];
        }
        if m.has("beta_") {
            self.beta_ = m["beta_"];
        }
        if m.has("gamma_") {
            self.gamma_ = m["gamma_"];
        }
        if m.has("level_") {
            self.level_ = m["level_"];
        }
        if m.has("trend_") {
            self.trend_ = m["trend_"];
        }
        if m.has("seasonal_") {
            self.seasonal_ = m["seasonal_"];
        }
        if m.has("fitted_") {
            self.fitted_ = m["fitted_"];
        }
        if m.has("resid_") {
            self.resid_ = m["resid_"];
        }
        if m.has("_fitted") {
            self._fitted = m["_fitted"];
        }
        return self;
    }

    public fn clone(self) {
        return self._inherit_params(new ExponentialSmoothing());
    }
}

// ---------------------------------------------------------------------------
// ARIMA(p, d, q) — Hannan-Rissanen conditional least squares
// ---------------------------------------------------------------------------

/// ARIMA(p, d, q) estimated in two stages (Hannan-Rissanen):
/// 1. difference the series `d` times, fit a long AR as a residual generator;
/// 2. regress the differenced series on its first `p` lags AND the first `q`
///    lagged bootstrapped residuals plus a constant.
///
/// Conditional least squares — a documented approximation to the exact
/// (nonlinear, likelihood-based) MLE. With `q = 0` it is exact conditional
/// least squares for the AR part. `forecast(h)` recurses on the differenced
/// scale with zero future residuals and integrates back level by level.
public class ARIMA extends BaseEstimator {
    public let ar_: list;
    public let ma_: list;
    public let sigma2_: float;
    public let aic_: float;
    public let resid_: list;
    public let intercept_: float;
    /// Full original series and full differenced series (forecast state).
    public let y_series_: list;
    public let z_series_: list;
    /// Final-model residuals on the differenced scale (forecast state).
    public let e_series_: list;

    fn new(p: int = 1, d: int = 1, q: int = 0) {
        self._init("ARIMA");
        self._params = map("p", p, "d", d, "q", q);
        self.ar_ = list();
        self.ma_ = list();
        self.sigma2_ = 0.0;
        self.aic_ = 0.0;
        self.resid_ = list();
        self.intercept_ = 0.0;
        self.y_series_ = list();
        self.z_series_ = list();
        self.e_series_ = list();
    }

    public fn fit(self, y, X = null) {
        let ya = core.to_1d(y, "ARIMA.fit");
        let yv = list();
        let i = 0;
        while i < len(ya.data) {
            yv.push(ya.data[i]);
            i += 1;
        }
        let p = int(self._params["p"]);
        let q = int(self._params["q"]);
        let d = int(self._params["d"]);
        if p < 0 or q < 0 or d < 0 {
            throw "ARIMA.fit: p, d, q must be non-negative";
        }
        if p + q == 0 {
            throw "ARIMA.fit: at least one of p, q must be positive";
        }
        let z = fc_diff(yv, d);
        let n = len(z);
        if n < p + q + 10 {
            throw "ARIMA.fit: series too short for ARIMA(" + string(p) + "," + string(d) + "," + string(q) + ") (got " + string(n) + " differenced points)";
        }
        // stage 1: long AR bootstraps the residuals
        let k = p + q + 4;
        if k < 8 {
            k = 8;
        }
        if k > n - 6 {
            k = n - 6;
        }
        let lags = list();
        let lag = 1;
        while lag <= k {
            let col = list();
            let i = k;
            while i < n {
                col.push(z[i - lag]);
                i += 1;
            }
            lags.push(col);
            lag += 1;
        }
        let targets = list();
        let w = k;
        while w < n {
            targets.push(z[w]);
            w += 1;
        }
        let ar_long = fc_ols(lags, targets);
        let resid_long = list();
        i = 0;
        while i < len(targets) {
            let pred = ar_long[0];
            let c = 0;
            while c < k {
                pred += ar_long[c + 1] * lags[c][i];
                c += 1;
            }
            resid_long.push(targets[i] - pred);
            i += 1;
        }
        // stage 2: joint regression on z-lags and residual-lags.
        // resid_long[r] is the error of predicting z[k + r]; rows r = 0..
        let cols = list();
        lag = 1;
        while lag <= p {
            let col = list();
            let r = 0;
            while r < len(resid_long) {
                col.push(z[k + r - lag]);
                r += 1;
            }
            cols.push(col);
            lag += 1;
        }
        lag = 1;
        while lag <= q {
            let col = list();
            let r = 0;
            while r < len(resid_long) {
                if r - lag >= 0 {
                    col.push(resid_long[r - lag]);
                } else {
                    col.push(0.0);
                }
                r += 1;
            }
            cols.push(col);
            lag += 1;
        }
        let coefs = fc_ols(cols, targets);
        let resid = list();
        let r = 0;
        while r < len(targets) {
            let pred = coefs[0];
            let c = 0;
            while c < p + q {
                pred += coefs[c + 1] * cols[c][r];
                c += 1;
            }
            resid.push(targets[r] - pred);
            r += 1;
        }
        let s2 = u.safe_div(fc_sse(resid), float(len(resid)));
        if s2 <= 0.0 {
            s2 = 1.0e-12;
        }
        let aic = float(len(resid)) * ln(s2) + 2.0 * float(p + q + 1);
        self.ar_ = list();
        let c = 0;
        while c < p {
            self.ar_.push(coefs[c + 1]);
            c += 1;
        }
        self.ma_ = list();
        c = 0;
        while c < q {
            self.ma_.push(coefs[p + 1 + c]);
            c += 1;
        }
        self.intercept_ = coefs[0];
        self.sigma2_ = s2;
        self.aic_ = aic;
        self.resid_ = resid;
        self.y_series_ = yv;
        self.z_series_ = z;
        self.e_series_ = resid;
        self.n_features_in_ = 1;
        self._fitted = true;
        return self;
    }

    /// Forecast `h` steps ahead on the ORIGINAL scale.
    ///
    /// Future differenced values are produced recursively (zero future
    /// residuals), then integrated back level by level: the anchor for level
    /// j-1 is the last observed value of that level, recomputed from the
    /// stored original series.
    public fn forecast(self, h: int) {
        if not self._fitted {
            throw "ARIMA.forecast: model is not fitted";
        }
        if h < 1 {
            throw "ARIMA.forecast: h must be >= 1";
        }
        let p = int(self._params["p"]);
        let q = int(self._params["q"]);
        let d = int(self._params["d"]);
        // recurse on the differenced scale
        let z = list();
        let i = 0;
        while i < len(self.z_series_) {
            z.push(self.z_series_[i]);
            i += 1;
        }
        let e = list();
        i = 0;
        while i < len(self.e_series_) {
            e.push(self.e_series_[i]);
            i += 1;
        }
        let n0 = len(z);
        let j = 0;
        while j < h {
            let pred = self.intercept_;
            let lag = 1;
            while lag <= p {
                pred += self.ar_[lag - 1] * z[n0 + j - lag];
                lag += 1;
            }
            lag = 1;
            while lag <= q {
                let idx = len(e) - lag;
                if idx >= 0 {
                    pred += self.ma_[lag - 1] * e[idx];
                }
                lag += 1;
            }
            z.push(pred);
            e.push(0.0);
            j += 1;
        }
        // integrate back: level j-1 anchors on the last observed value of
        // diff^(j-1)(y), which we recompute from the stored original series
        let cur = z;
        let cur_obs = n0; // observed values at the current level
        let level = d;
        while level >= 1 {
            let lower_obs = fc_diff(self.y_series_, level - 1);
            let merged = list();
            i = 0;
            while i < len(lower_obs) {
                merged.push(lower_obs[i]);
                i += 1;
            }
            let anchor = lower_obs[len(lower_obs) - 1];
            // future values: anchor + running sum of the higher-level future
            let run = 0.0;
            let f = 0;
            while f < h {
                run += cur[cur_obs + f];
                merged.push(anchor + run);
                f += 1;
            }
            cur = merged;
            cur_obs = len(lower_obs);
            level -= 1;
        }
        let out = list();
        i = cur_obs;
        while i < len(cur) {
            out.push(cur[i]);
            i += 1;
        }
        return u.from_list(out);
    }

    /// Plain-data snapshot: fitted parameters plus the series state
    /// `forecast` continues from.
    public fn get_state(self) -> map {
        return map("ar_", self.ar_,
                   "ma_", self.ma_,
                   "sigma2_", self.sigma2_,
                   "aic_", self.aic_,
                   "resid_", self.resid_,
                   "intercept_", self.intercept_,
                   "y_series_", self.y_series_,
                   "z_series_", self.z_series_,
                   "e_series_", self.e_series_,
                   "_fitted", self._fitted);
    }

    public fn set_state(self, m: map) {
        if m.has("ar_") {
            self.ar_ = m["ar_"];
        }
        if m.has("ma_") {
            self.ma_ = m["ma_"];
        }
        if m.has("sigma2_") {
            self.sigma2_ = m["sigma2_"];
        }
        if m.has("aic_") {
            self.aic_ = m["aic_"];
        }
        if m.has("resid_") {
            self.resid_ = m["resid_"];
        }
        if m.has("intercept_") {
            self.intercept_ = m["intercept_"];
        }
        if m.has("y_series_") {
            self.y_series_ = m["y_series_"];
        }
        if m.has("z_series_") {
            self.z_series_ = m["z_series_"];
        }
        if m.has("e_series_") {
            self.e_series_ = m["e_series_"];
        }
        if m.has("_fitted") {
            self._fitted = m["_fitted"];
        }
        return self;
    }

    public fn clone(self) {
        return self._inherit_params(new ARIMA());
    }
}

// ---------------------------------------------------------------------------
// order selection
// ---------------------------------------------------------------------------

/// Small grid search over (p, d, q) by AIC. Returns
/// `map("p", .., "d", .., "q", .., "aic", ..)`. Combinations that fail to fit
/// (singular designs on degenerate series) are skipped.
public fn select_order(y, max_p: int = 3, max_d: int = 1, max_q: int = 3) -> map {
    let ya = core.to_1d(y, "select_order");
    let best = map("p", -1, "d", -1, "q", -1, "aic", 1.0e18);
    let d = 0;
    while d <= max_d {
        let p = 0;
        while p <= max_p {
            let q = 0;
            while q <= max_q {
                if p + q == 0 {
                    q += 1;
                    continue;
                }
                let cand = ARIMA(p, d, q);
                let ok = true;
                try {
                    cand.fit(ya);
                } catch (e) {
                    ok = false;
                }
                if ok and cand.aic_ < best["aic"] {
                    best = map("p", p, "d", d, "q", q, "aic", cand.aic_);
                }
                q += 1;
            }
            p += 1;
        }
        d += 1;
    }
    if best["p"] < 0 {
        throw "select_order: no (p, d, q) combination could be fit";
    }
    return best;
}
