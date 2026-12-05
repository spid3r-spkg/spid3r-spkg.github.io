// regression.mt — 21 regression estimators.
//
// All of them follow the estimator protocol from core.mt:
//
//   let m = new Ridge(1.0);
//   m.fit(X, y);
//   let yhat = m.predict(X);
//
// Linear models expose `coef_` (list) and `intercept_` (float). Tree ensembles
// expose `feature_importances_` (list, sums to 1).

import "landlord/lib" as ll;
import { NDArray } from "landlord/core";
import "utils" as u;
import { RandomState } from "utils";
import "core" as core;
import "tree" as tr;
import { Sequential, Dense, ReLU, Tanh, Sigmoid, Adam, loss_mse } from "landlord/nn";
import { BaseRegressor } from "core";

// ---------------------------------------------------------------------------
// shared linear-algebra helpers
// ---------------------------------------------------------------------------

/// Solve the (possibly weighted) least-squares problem  min ||A b - y||_w.
/// Returns the coefficient list for the columns of A (intercept included when
/// the caller put a column of ones in A).
public fn lstsq_coef(A, y: list, w: list) -> list {
    let n = A.shape[0];
    let d = A.shape[1];
    if w == null {
        let b = u.from_list(y);
        let res = ll.lstsq(A, b, 1.0e-12);
        if res.is_err() {
            throw "lstsq_coef: " + res.unwrap_err();
        }
        let sol = res.unwrap();
        let out = list();
        let i = 0;
        while i < d {
            out.push(sol["x"].data[i]);
            i += 1;
        }
        return out;
    }
    // weighted: scale each row by sqrt(w)
    let flat = list();
    let r = 0;
    while r < n {
        let s = sqrt(w[r]);
        let c = 0;
        while c < d {
            flat.push(A.data[r * d + c] * s);
            c += 1;
        }
        r += 1;
    }
    let Aw = new NDArray(list(n, d), flat, "float");
    let yw = list();
    r = 0;
    while r < n {
        yw.push(y[r] * sqrt(w[r]));
        r += 1;
    }
    return lstsq_coef(Aw, yw, null);
}

/// Build a design matrix, optionally prepending a column of ones.
public fn design_matrix(X, add_intercept: bool) {
    let n = X.shape[0];
    let d = X.shape[1];
    if not add_intercept {
        return X;
    }
    let out = list();
    let r = 0;
    while r < n {
        out.push(1.0);
        let c = 0;
        while c < d {
            out.push(X.data[r * d + c]);
            c += 1;
        }
        r += 1;
    }
    return new NDArray(list(n, d + 1), out, "float");
}

/// Predict with a coefficient list and an optional intercept column.
public fn linear_predict(X, coef: list, intercept: float, has_intercept_col: bool) {
    let n = X.shape[0];
    let d = X.shape[1];
    let out = list();
    let r = 0;
    while r < n {
        let base = r * d;
        let s = 0.0;
        let c = 0;
        if has_intercept_col {
            // X carries the intercept column itself, so column 0 is the constant
            // term and only the remaining d-1 columns are multiplied by coef[1..].
            s = coef[0];
            while c < d - 1 {
                s += coef[c + 1] * X.data[base + c + 1];
                c += 1;
            }
        } else {
            s = intercept;
            while c < d {
                s += coef[c] * X.data[base + c];
                c += 1;
            }
        }
        out.push(s);
        r += 1;
    }
    return u.from_list(out);
}

/// Row-major (n, d) float list -> NDArray helper.
fn matrix_from(flat: list, n: int, d: int) {
    return new NDArray(list(n, d), flat, "float");
}

// ===========================================================================
// 1. ordinary least squares
// ===========================================================================

/// Ordinary least squares (simple and multiple linear regression).
public class LinearRegression extends BaseRegressor {
    public let fit_intercept_: bool;

    fn new(fit_intercept: bool = true) {
        self._init_reg("LinearRegression");
        self._params = map("fit_intercept", fit_intercept);
        self.fit_intercept_ = fit_intercept;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("LinearRegression.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let w = core.weights_or_ones("LinearRegression.fit", sample_weight, n);
        let A = design_matrix(Xa, self._params["fit_intercept"]);
        let coefs = lstsq_coef(A, list_of(ya), w);
        self._set_coef(coefs, self._params["fit_intercept"]);
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn _set_coef(self, coefs: list, has_intercept: bool) {
        if has_intercept {
            self.intercept_ = coefs[0];
            let out = list();
            let i = 1;
            while i < len(coefs) {
                out.push(coefs[i]);
                i += 1;
            }
            self.coef_ = out;
        } else {
            self.intercept_ = 0.0;
            self.coef_ = coefs;
        }
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("LinearRegression.predict", X);
        core.check_n_features("LinearRegression.predict", self, Xa);
        return linear_predict(Xa, self.coef_, self.intercept_, false);
    }

    public fn clone(self) {
        return self._inherit_params(new LinearRegression());
    }
}

/// A 1-D NDArray as a plain float list.
public fn list_of(a) -> list {
    let out = list();
    let i = 0;
    while i < len(a.data) {
        out.push(ll.to_float_safe(a.data[i]));
        i += 1;
    }
    return out;
}

// ===========================================================================
// 2. polynomial regression
// ===========================================================================

/// Polynomial regression: expands features to `degree` then fits OLS.
public class PolynomialRegression extends BaseRegressor {
    public let powers_: list;
    public let n_output_features_: int;

    fn new(degree: int = 2, fit_intercept: bool = true, interaction_only: bool = false) {
        self._init_reg("PolynomialRegression");
        self._params = map("degree", degree, "fit_intercept", fit_intercept, "interaction_only", interaction_only);
        self.powers_ = list();
        self.n_output_features_ = 0;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("PolynomialRegression.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let degree = int(self._params["degree"]);
        let interaction_only = self._params["interaction_only"];
        let current = list();
        let i = 0;
        while i < d {
            current.push(0);
            i += 1;
        }
        let raw = list();
        gen_powers(0, degree, d, interaction_only, current, raw);
        // drop the all-zero (bias) term: the intercept column covers it
        let powers = list();
        let t = 0;
        while t < len(raw) {
            let v = raw[t];
            let s = 0;
            let c = 0;
            while c < d {
                s += v[c];
                c += 1;
            }
            if s > 0 {
                powers.push(u.copy_list_plain(v));
            }
            t += 1;
        }
        self.powers_ = powers;
        self.n_output_features_ = len(powers);
        let Z = self._expand(Xa);
        let A = design_matrix(Z, self._params["fit_intercept"]);
        let w = core.weights_or_ones("PolynomialRegression.fit", sample_weight, n);
        let coefs = lstsq_coef(A, list_of(ya), w);
        if self._params["fit_intercept"] {
            self.intercept_ = coefs[0];
            let out = list();
            let k = 1;
            while k < len(coefs) {
                out.push(coefs[k]);
                k += 1;
            }
            self.coef_ = out;
        } else {
            self.intercept_ = 0.0;
            self.coef_ = coefs;
        }
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn _expand(self, Xa) {
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = len(self.powers_);
        let out = list();
        let r = 0;
        while r < n {
            let base = r * d;
            let t = 0;
            while t < k {
                let pw = self.powers_[t];
                let v = 1.0;
                let c = 0;
                while c < d {
                    let e = pw[c];
                    if e > 0 {
                        v *= u.pow_scalar(Xa.data[base + c], float(e));
                    }
                    c += 1;
                }
                out.push(v);
                t += 1;
            }
            r += 1;
        }
        return matrix_from(out, n, k);
    }

    public fn predict(self, X) {
        let Xa = core.check_X("PolynomialRegression.predict", X);
        core.check_n_features("PolynomialRegression.predict", self, Xa);
        return linear_predict(self._expand(Xa), self.coef_, self.intercept_, false);
    }

    public fn clone(self) {
        return self._inherit_params(new PolynomialRegression());
    }
}

/// Recursive exponent-vector generator (sum <= remaining).
fn gen_powers(idx: int, remaining: int, d: int, interaction_only: bool, current: list, out: list) {
    if idx >= d {
        out.push(u.copy_list_plain(current));
        return;
    }
    let max_e = remaining;
    if interaction_only and max_e > 1 {
        max_e = 1;
    }
    let e = 0;
    while e <= max_e {
        current[idx] = e;
        gen_powers(idx + 1, remaining - e, d, interaction_only, current, out);
        e += 1;
    }
    current[idx] = 0;
}

// ===========================================================================
// 3. penalised linear models
// ===========================================================================

/// Ridge regression (L2 penalty), solved in closed form.
public class Ridge extends BaseRegressor {
    fn new(alpha: float = 1.0, fit_intercept: bool = true) {
        self._init_reg("Ridge");
        self._params = map("alpha", alpha, "fit_intercept", fit_intercept);
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("Ridge.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let alpha = float(self._params["alpha"]);
        if alpha < 0.0 {
            throw "Ridge.fit: alpha must be non-negative";
        }
        let w = core.weights_or_ones("Ridge.fit", sample_weight, n);
        let add_i = self._params["fit_intercept"];
        // centre when fitting an intercept so the penalty is not applied to it
        let mu = list();
        let ym = 0.0;
        let c0 = 0;
        while c0 < d {
            mu.push(0.0);
            c0 += 1;
        }
        let sw = 0.0;
        let r = 0;
        while r < n {
            sw += w[r];
            ym += w[r] * ya.data[r];
            let c = 0;
            while c < d {
                mu[c] += w[r] * Xa.data[r * d + c];
                c += 1;
            }
            r += 1;
        }
        ym = u.safe_div(ym, sw);
        let c1 = 0;
        while c1 < d {
            mu[c1] = u.safe_div(mu[c1], sw);
            c1 += 1;
        }
        let A = list();
        let k = 0;
        while k < d * d {
            A.push(0.0);
            k += 1;
        }
        let b = list();
        let c2 = 0;
        while c2 < d {
            b.push(0.0);
            c2 += 1;
        }
        r = 0;
        while r < n {
            let base = r * d;
            let dy = ya.data[r] - ym;
            if add_i {
                let i2 = 0;
                while i2 < d {
                    let xi = Xa.data[base + i2] - mu[i2];
                    b[i2] += w[r] * xi * dy;
                    let j = 0;
                    while j < d {
                        A[i2 * d + j] += w[r] * xi * (Xa.data[base + j] - mu[j]);
                        j += 1;
                    }
                    i2 += 1;
                }
            } else {
                let i3 = 0;
                while i3 < d {
                    let xi = Xa.data[base + i3];
                    b[i3] += w[r] * xi * ya.data[r];
                    let j2 = 0;
                    while j2 < d {
                        A[i3 * d + j2] += w[r] * xi * Xa.data[base + j2];
                        j2 += 1;
                    }
                    i3 += 1;
                }
            }
            r += 1;
        }
        let t = 0;
        while t < d {
            A[t * d + t] += alpha;
            t += 1;
        }
        let coefs = null;
        try {
            coefs = list_of(ll.solve(matrix_from(A, d, d), u.from_list(b)));
        } catch (_e) {
            let t2 = 0;
            while t2 < d {
                A[t2 * d + t2] += 1.0e-8;
                t2 += 1;
            }
            coefs = list_of(ll.solve(matrix_from(A, d, d), u.from_list(b)));
        }
        self.coef_ = coefs;
        if add_i {
            let ic = ym;
            let c3 = 0;
            while c3 < d {
                ic -= coefs[c3] * mu[c3];
                c3 += 1;
            }
            self.intercept_ = ic;
        } else {
            self.intercept_ = 0.0;
        }
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("Ridge.predict", X);
        core.check_n_features("Ridge.predict", self, Xa);
        return linear_predict(Xa, self.coef_, self.intercept_, false);
    }

    public fn clone(self) {
        return self._inherit_params(new Ridge());
    }
}

/// Coordinate-descent fit shared by Lasso and ElasticNet.
///
/// Solves  min 1/(2n) ||y - Xb||^2 + alpha*(l1_ratio*|b|_1 + (1-l1_ratio)/2*||b||^2)
/// on centred data, then restores the intercept.
public fn coord_descent_fit(X, y: list, w: list, alpha: float, l1_ratio: float, max_iter: int, tol: float, fit_intercept: bool) -> map {
    let n = X.shape[0];
    let d = X.shape[1];
    let sw = 0.0;
    let i = 0;
    while i < n {
        sw += w[i];
        i += 1;
    }
    let ym = 0.0;
    let mu = list();
    let c = 0;
    while c < d {
        mu.push(0.0);
        c += 1;
    }
    if fit_intercept {
        i = 0;
        while i < n {
            ym += w[i] * y[i];
            let j = 0;
            while j < d {
                mu[j] += w[i] * X.data[i * d + j];
                j += 1;
            }
            i += 1;
        }
        ym = u.safe_div(ym, sw);
        c = 0;
        while c < d {
            mu[c] = u.safe_div(mu[c], sw);
            c += 1;
        }
    }
    // column norms and centred columns
    let cols = list();
    let norms = list();
    c = 0;
    while c < d {
        let col = list();
        let sq = 0.0;
        i = 0;
        while i < n {
            let v = X.data[i * d + c];
            if fit_intercept {
                v -= mu[c];
            }
            col.push(v);
            sq += w[i] * v * v;
            i += 1;
        }
        cols.push(col);
        norms.push(sq / sw);
        c += 1;
    }
    let yc = list();
    i = 0;
    while i < n {
        let v = y[i];
        if fit_intercept {
            v -= ym;
        }
        yc.push(v);
        i += 1;
    }
    let beta = list();
    c = 0;
    while c < d {
        beta.push(0.0);
        c += 1;
    }
    // residual r = yc - X beta
    let resid = u.copy_list_plain(yc);
    let l1 = alpha * l1_ratio;
    let l2 = alpha * (1.0 - l1_ratio);
    let it = 0;
    let converged = false;
    let max_delta = 0.0;
    while it < max_iter and not converged {
        max_delta = 0.0;
        c = 0;
        while c < d {
            let col = cols[c];
            let norm = norms[c];
            if norm <= 0.0 {
                c += 1;
                continue;
            }
            // partial residual correlation
            let rho = 0.0;
            i = 0;
            while i < n {
                rho += w[i] * col[i] * (resid[i] + col[i] * beta[c]);
                i += 1;
            }
            rho = rho / sw;
            let newb = soft_threshold(rho, l1) / (norm + l2);
            let delta = newb - beta[c];
            if abs(delta) > max_delta {
                max_delta = abs(delta);
            }
            if delta != 0.0 {
                beta[c] = newb;
                i = 0;
                while i < n {
                    resid[i] -= col[i] * delta;
                    i += 1;
                }
            }
            c += 1;
        }
        it += 1;
        if max_delta < tol {
            converged = true;
        }
    }
    let icpt = 0.0;
    if fit_intercept {
        icpt = ym;
        c = 0;
        while c < d {
            icpt -= beta[c] * mu[c];
            c += 1;
        }
    }
    return map("coef", beta, "intercept", icpt, "n_iter", it, "converged", converged);
}

fn soft_threshold(v: float, t: float) -> float {
    if v > t {
        return v - t;
    }
    if v < -t {
        return v + t;
    }
    return 0.0;
}

/// L1-penalised regression fitted by coordinate descent.
public class Lasso extends BaseRegressor {
    fn new(alpha: float = 1.0, fit_intercept: bool = true, max_iter: int = 1000, tol: float = 1.0e-4) {
        self._init_reg("Lasso");
        self._params = map("alpha", alpha, "fit_intercept", fit_intercept, "max_iter", max_iter, "tol", tol);
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("Lasso.fit", X, y);
        let Xa = d0["X"];
        let n = Xa.shape[0];
        let w = core.weights_or_ones("Lasso.fit", sample_weight, n);
        let res = coord_descent_fit(
            Xa, list_of(d0["y"]), w,
            float(self._params["alpha"]), 1.0,
            int(self._params["max_iter"]), float(self._params["tol"]),
            self._params["fit_intercept"]
        );
        self.coef_ = res["coef"];
        self.intercept_ = res["intercept"];
        self.n_iter_ = res["n_iter"];
        self.converged_ = res["converged"];
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("Lasso.predict", X);
        core.check_n_features("Lasso.predict", self, Xa);
        return linear_predict(Xa, self.coef_, self.intercept_, false);
    }

    public fn clone(self) {
        return self._inherit_params(new Lasso());
    }
}

/// Combined L1/L2 penalty.
public class ElasticNet extends BaseRegressor {
    fn new(alpha: float = 1.0, l1_ratio: float = 0.5, fit_intercept: bool = true, max_iter: int = 1000, tol: float = 1.0e-4) {
        self._init_reg("ElasticNet");
        self._params = map(
            "alpha", alpha, "l1_ratio", l1_ratio, "fit_intercept", fit_intercept,
            "max_iter", max_iter, "tol", tol
        );
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("ElasticNet.fit", X, y);
        let Xa = d0["X"];
        let n = Xa.shape[0];
        let w = core.weights_or_ones("ElasticNet.fit", sample_weight, n);
        let res = coord_descent_fit(
            Xa, list_of(d0["y"]), w,
            float(self._params["alpha"]), float(self._params["l1_ratio"]),
            int(self._params["max_iter"]), float(self._params["tol"]),
            self._params["fit_intercept"]
        );
        self.coef_ = res["coef"];
        self.intercept_ = res["intercept"];
        self.n_iter_ = res["n_iter"];
        self.converged_ = res["converged"];
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("ElasticNet.predict", X);
        core.check_n_features("ElasticNet.predict", self, Xa);
        return linear_predict(Xa, self.coef_, self.intercept_, false);
    }

    public fn clone(self) {
        return self._inherit_params(new ElasticNet());
    }
}

// ===========================================================================
// 4. Bayesian ridge
// ===========================================================================

/// Bayesian ridge regression with MacKay's evidence approximation.
public class BayesianRidge extends BaseRegressor {
    public let alpha_: float;
    public let lambda_: float;
    public let sigma_: float;

    fn new(alpha_1: float = 1.0e-6, alpha_2: float = 1.0e-6, lambda_1: float = 1.0e-6, lambda_2: float = 1.0e-6, max_iter: int = 300, tol: float = 1.0e-3, fit_intercept: bool = true) {
        self._init_reg("BayesianRidge");
        self._params = map(
            "alpha_1", alpha_1, "alpha_2", alpha_2,
            "lambda_1", lambda_1, "lambda_2", lambda_2,
            "max_iter", max_iter, "tol", tol, "fit_intercept", fit_intercept
        );
        self.alpha_ = 1.0;
        self.lambda_ = 1.0;
        self.sigma_ = 1.0;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("BayesianRidge.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let add_i = self._params["fit_intercept"];
        let mu = u.col_means(Xa);
        let ym = ll.mean(ya, null);
        // centre
        let flat = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < d {
                let v = Xa.data[r * d + c];
                if add_i {
                    v -= mu[c];
                }
                flat.push(v);
                c += 1;
            }
            r += 1;
        }
        let Xc = matrix_from(flat, n, d);
        let yc = list();
        r = 0;
        while r < n {
        let v = ya.data[r];
            if add_i {
                v -= ym;
            }
            yc.push(v);
            r += 1;
        }
        let alpha = 1.0 / float(self._params["alpha_1"]);
        let lambda = 1.0 / float(self._params["lambda_1"]);
        let it = 0;
        let converged = false;
        let beta = list();
        let c0 = 0;
        while c0 < d {
            beta.push(0.0);
            c0 += 1;
        }
        let gamma = 0.0;
        while it < int(self._params["max_iter"]) and not converged {
            // posterior covariance = (alpha * X'X + lambda * I)^-1
            let A = list();
            let k = 0;
            while k < d * d {
                A.push(0.0);
                k += 1;
            }
            let b = list();
            let c1 = 0;
            while c1 < d {
                b.push(0.0);
                c1 += 1;
            }
            r = 0;
            while r < n {
                let base = r * d;
                let i2 = 0;
                while i2 < d {
                    let xi = Xc.data[base + i2];
                    b[i2] += xi * yc[r];
                    let j = 0;
                    while j < d {
                        A[i2 * d + j] += xi * Xc.data[base + j];
                        j += 1;
                    }
                    i2 += 1;
                }
                r += 1;
            }
            let i3 = 0;
            while i3 < d {
                A[i3 * d + i3] = alpha * A[i3 * d + i3] + lambda;
                b[i3] = alpha * b[i3];
                i3 += 1;
            }
            let Aarr = matrix_from(A, d, d);
            let newbeta = list_of(ll.solve(Aarr, u.from_list(b)));
            // covariance diagonal via the inverse
            let cov = null;
            try {
                cov = ll.inv(Aarr);
            } catch (_e) {
                cov = null;
            }
            gamma = 0.0;
            if cov != null {
                let i4 = 0;
                while i4 < d {
                    gamma += alpha * cov.data[i4 * d + i4] * 1.0;
                    i4 += 1;
                }
                // note: gamma = sum(1 - lambda * diag(Sigma)) evaluated below
            }
            // recompute gamma properly: gamma = sum_i (1 - lambda * Sigma_ii)
            gamma = 0.0;
            if cov != null {
                let i5 = 0;
                while i5 < d {
                    gamma += 1.0 - lambda * cov.data[i5 * d + i5];
                    i5 += 1;
                }
            }
            // residuals
            let rss = 0.0;
            r = 0;
            while r < n {
                let base = r * d;
                let s = 0.0;
                let c2 = 0;
                while c2 < d {
                    s += Xc.data[base + c2] * newbeta[c2];
                    c2 += 1;
                }
                let dv = yc[r] - s;
                rss += dv * dv;
                r += 1;
            }
            let denom = float(n) - gamma;
            if denom < 1.0 {
                denom = 1.0;
            }
            let new_alpha = 1.0e12;
            if rss > 1.0e-300 {
                new_alpha = denom / rss;
            }
            let bnorm = 0.0;
            let i6 = 0;
            while i6 < d {
                bnorm += newbeta[i6] * newbeta[i6];
                i6 += 1;
            }
            if bnorm < 1.0e-300 {
                bnorm = 1.0e-300;
            }
            let new_lambda = (gamma + 2.0 * float(self._params["lambda_1"])) / (bnorm + 2.0 * float(self._params["lambda_2"]));
            let change = abs(new_alpha - alpha) / (abs(alpha) + 1.0e-12) + abs(new_lambda - lambda) / (abs(lambda) + 1.0e-12);
            alpha = new_alpha;
            lambda = new_lambda;
            beta = newbeta;
            it += 1;
            if change < float(self._params["tol"]) {
                converged = true;
            }
        }
        self.coef_ = beta;
        self.alpha_ = alpha;
        self.lambda_ = lambda;
        self.sigma_ = u.safe_div(1.0, alpha);
        if add_i {
            let ic = ym;
            let c3 = 0;
            while c3 < d {
                ic -= beta[c3] * mu[c3];
                c3 += 1;
            }
            self.intercept_ = ic;
        } else {
            self.intercept_ = 0.0;
        }
        self.n_iter_ = it;
        self.converged_ = converged;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("BayesianRidge.predict", X);
        core.check_n_features("BayesianRidge.predict", self, Xa);
        return linear_predict(Xa, self.coef_, self.intercept_, false);
    }

    /// Predictive standard deviation (diagonal approximation).
    public fn predict_std(self, X) {
        let Xa = core.check_X("BayesianRidge.predict_std", X);
        let out = list();
        let i = 0;
        let sd = sqrt(abs(self.sigma_));
        while i < Xa.shape[0] {
            out.push(sd);
            i += 1;
        }
        return u.from_list(out);
    }

    public fn clone(self) {
        return self._inherit_params(new BayesianRidge());
    }
}

// ===========================================================================
// 5. SGD
// ===========================================================================

/// Linear regression trained by stochastic gradient descent.
public class SGDRegressor extends BaseRegressor {
    fn new(loss: string = "squared_error", penalty: string = "l2", alpha: float = 1.0e-4, learning_rate: string = "invscaling", eta0: float = 0.01, power_t: float = 0.25, max_iter: int = 1000, tol: float = 1.0e-3, shuffle: bool = true, random_state = null, fit_intercept: bool = true) {
        self._init_reg("SGDRegressor");
        self._params = map(
            "loss", loss, "penalty", penalty, "alpha", alpha,
            "learning_rate", learning_rate, "eta0", eta0, "power_t", power_t,
            "max_iter", max_iter, "tol", tol, "shuffle", shuffle,
            "random_state", random_state, "fit_intercept", fit_intercept
        );
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("SGDRegressor.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let w = core.weights_or_ones("SGDRegressor.fit", sample_weight, n);
        let rng = new RandomState(self._params["random_state"]);
        let beta = list();
        let c = 0;
        while c < d {
            beta.push(0.0);
            c += 1;
        }
        let icpt = 0.0;
        let penalty = self._params["penalty"];
        let alpha = float(self._params["alpha"]);
        let loss = self._params["loss"];
        let eta0 = float(self._params["eta0"]);
        let power_t = float(self._params["power_t"]);
        let lr_kind = self._params["learning_rate"];
        let t = 0;
        let it = 0;
        let converged = false;
        let prev_cost = inf();
        let max_iter = int(self._params["max_iter"]);
        let tol = float(self._params["tol"]);
        let order = list();
        let i0 = 0;
        while i0 < n {
            order.push(i0);
            i0 += 1;
        }
        while it < max_iter and not converged {
            if self._params["shuffle"] {
                order = rng.permutation(n);
            }
            let cost = 0.0;
            let s = 0;
            while s < n {
                let i = order[s];
                let base = i * d;
                let pred = icpt;
                let c2 = 0;
                while c2 < d {
                    pred += beta[c2] * Xa.data[base + c2];
                    c2 += 1;
                }
                let err = pred - ya.data[i];
                cost += w[i] * err * err;
                t += 1;
                let lr = 0.0;
                if lr_kind == "constant" {
                    lr = eta0;
                } else if lr_kind == "invscaling" {
                    lr = eta0 / u.pow_scalar(float(t), power_t);
                } else {
                    lr = eta0 / (1.0 + alpha * eta0 * float(t));
                }
                let grad_scale = w[i] * 2.0 * err;
                if loss == "huber" and abs(err) > 1.0 {
                    if err > 0.0 {
                        grad_scale = w[i] * 2.0;
                    } else {
                        grad_scale = 0.0 - w[i] * 2.0;
                    }
                }
                c2 = 0;
                while c2 < d {
                    let g = grad_scale * Xa.data[base + c2];
                    if penalty == "l2" {
                        beta[c2] -= lr * (g + alpha * beta[c2]);
                    } else if penalty == "l1" {
                        beta[c2] -= lr * (g + alpha * sign_of(beta[c2]));
                    } else if penalty == "elasticnet" {
                        beta[c2] -= lr * (g + alpha * (0.5 * sign_of(beta[c2]) + 0.5 * beta[c2]));
                    } else {
                        beta[c2] -= lr * g;
                    }
                    c2 += 1;
                }
                icpt -= lr * grad_scale;
                s += 1;
            }
            it += 1;
            cost = cost / float(n);
            if abs(prev_cost - cost) < tol {
                converged = true;
            }
            prev_cost = cost;
        }
        self.coef_ = beta;
        self.intercept_ = icpt;
        self.n_iter_ = it;
        self.converged_ = converged;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("SGDRegressor.predict", X);
        core.check_n_features("SGDRegressor.predict", self, Xa);
        return linear_predict(Xa, self.coef_, self.intercept_, false);
    }

    public fn clone(self) {
        return self._inherit_params(new SGDRegressor());
    }
}

fn sign_of(v: float) -> float {
    if v > 0.0 {
        return 1.0;
    }
    if v < 0.0 {
        return -1.0;
    }
    return 0.0;
}

// ===========================================================================
// 6. robust linear models
// ===========================================================================

/// Huber loss regression fitted by iteratively reweighted least squares.
public class HuberRegressor extends BaseRegressor {
    public let scale_: float;
    public let n_outliers_: int;

    fn new(epsilon: float = 1.35, alpha: float = 1.0e-4, max_iter: int = 100, tol: float = 1.0e-5, fit_intercept: bool = true) {
        self._init_reg("HuberRegressor");
        self._params = map("epsilon", epsilon, "alpha", alpha, "max_iter", max_iter, "tol", tol, "fit_intercept", fit_intercept);
        self.scale_ = 1.0;
        self.n_outliers_ = 0;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("HuberRegressor.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let base_w = core.weights_or_ones("HuberRegressor.fit", sample_weight, n);
        let A = design_matrix(Xa, self._params["fit_intercept"]);
        let yv = list_of(ya);
        // start from the OLS solution
        let coefs = lstsq_coef(A, yv, null);
        let eps = float(self._params["epsilon"]);
        let alpha = float(self._params["alpha"]);
        let it = 0;
        let converged = false;
        while it < int(self._params["max_iter"]) and not converged {
            // residuals and MAD-based scale
            let resid = list();
            let r = 0;
            while r < n {
                let base = r * (d + 1);
                let s = 0.0;
                let c = 0;
                while c < d + 1 {
                    s += coefs[c] * A.data[base + c];
                    c += 1;
                }
                resid.push(yv[r] - s);
                r += 1;
            }
            let absres = list();
            r = 0;
            while r < n {
                absres.push(abs(resid[r]));
                r += 1;
            }
            let scale = 1.4826 * metrics_median(absres);
            if scale <= 0.0 {
                scale = 1.0;
            }
            self.scale_ = scale;
            let wts = list();
            r = 0;
            let nout = 0;
            while r < n {
                let z = abs(resid[r]) / scale;
                let ww = 1.0;
                if z > eps {
                    ww = eps / z;
                    nout += 1;
                }
                wts.push(base_w[r] * ww);
                r += 1;
            }
            self.n_outliers_ = nout;
            // ridge-regularised weighted least squares
            let newc = ridge_ols(A, yv, wts, alpha);
            let change = u.delta_norm(newc, coefs);
            coefs = newc;
            it += 1;
            if change < float(self._params["tol"]) {
                converged = true;
            }
        }
        if self._params["fit_intercept"] {
            self.intercept_ = coefs[0];
            let out = list();
            let i = 1;
            while i < len(coefs) {
                out.push(coefs[i]);
                i += 1;
            }
            self.coef_ = out;
        } else {
            self.intercept_ = 0.0;
            self.coef_ = coefs;
        }
        self.n_iter_ = it;
        self.converged_ = converged;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("HuberRegressor.predict", X);
        core.check_n_features("HuberRegressor.predict", self, Xa);
        return linear_predict(Xa, self.coef_, self.intercept_, false);
    }

    public fn clone(self) {
        return self._inherit_params(new HuberRegressor());
    }
}

fn metrics_median(xs: list) -> float {
    if len(xs) == 0 {
        return 0.0;
    }
    let s = u.sort_floats(xs);
    let n = len(s);
    if n % 2 == 1 {
        return s[n / 2];
    }
    return 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

/// Weighted least squares with a ridge term on the coefficients.
fn ridge_ols(A, y: list, w: list, alpha: float) -> list {
    let n = A.shape[0];
    let d = A.shape[1];
    let sw = 0.0;
    let i = 0;
    while i < n {
        sw += w[i];
        i += 1;
    }
    let M = list();
    let k = 0;
    while k < d * d {
        M.push(0.0);
        k += 1;
    }
    let b = list();
    let c0 = 0;
    while c0 < d {
        b.push(0.0);
        c0 += 1;
    }
    let r = 0;
    while r < n {
        let base = r * d;
        let wr = w[r];
        if wr != 0.0 {
            let i2 = 0;
            while i2 < d {
                let xi = A.data[base + i2];
                b[i2] += wr * xi * y[r];
                let j = 0;
                while j < d {
                    M[i2 * d + j] += wr * xi * A.data[base + j];
                    j += 1;
                }
                i2 += 1;
            }
        }
        r += 1;
    }
    let t = 1;
    while t < d {
        M[t * d + t] += alpha * sw;
        t += 1;
    }
    M[0] = M[0] + 1.0e-10;
    try {
        return list_of(ll.solve(matrix_from(M, d, d), u.from_list(b)));
    } catch (_e) {
        let t2 = 0;
        while t2 < d {
            M[t2 * d + t2] += 1.0e-6;
            t2 += 1;
        }
        return list_of(ll.solve(matrix_from(M, d, d), u.from_list(b)));
    }
    return list();
}

/// RANSAC: repeatedly fit on a random minimal subset and keep the model with
/// the most inliers.
public class RANSACRegressor extends BaseRegressor {
    public let inlier_mask_: list;
    public let n_inliers_: int;

    fn new(residual_threshold = null, max_trials: int = 100, min_samples = null, random_state = null, fit_intercept: bool = true) {
        self._init_reg("RANSACRegressor");
        self._params = map(
            "residual_threshold", residual_threshold, "max_trials", max_trials,
            "min_samples", min_samples, "random_state", random_state,
            "fit_intercept", fit_intercept
        );
        self.inlier_mask_ = list();
        self.n_inliers_ = 0;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("RANSACRegressor.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let add_i = self._params["fit_intercept"];
        let min_samples = self._params["min_samples"];
        if min_samples == null {
            min_samples = d + 1;
        }
        let ms = int(min_samples);
        if ms < d + 1 {
            ms = d + 1;
        }
        if ms > n {
            throw "RANSACRegressor.fit: need at least " + string(ms) + " samples";
        }
        let rng = new RandomState(self._params["random_state"]);
        let yv = list_of(ya);
        // adaptive threshold: MAD of the OLS residuals
        let A = design_matrix(Xa, add_i);
        let ols = lstsq_coef(A, yv, null);
        let ols_resid = list();
        let r0 = 0;
        while r0 < n {
            let base = r0 * (d + 1);
            let s = 0.0;
            let c0 = 0;
            while c0 < d + 1 {
                s += ols[c0] * A.data[base + c0];
                c0 += 1;
            }
            ols_resid.push(abs(yv[r0] - s));
            r0 += 1;
        }
        let thr = self._params["residual_threshold"];
        if thr == null {
            thr = 1.4826 * metrics_median(ols_resid) * 3.0;
            if thr <= 0.0 {
                thr = 1.0;
            }
        }
        let threshold = float(thr);
        let best_coef = ols;
        let best_count = -1;
        let best_mask = list();
        let trials = int(self._params["max_trials"]);
        let t = 0;
        while t < trials {
            let idx = rng.sample_indices(n, ms);
            let sub = u.take_rows(Xa, idx);
            let suby = list();
            let i = 0;
            while i < len(idx) {
                suby.push(yv[idx[i]]);
                i += 1;
            }
            let Asub = design_matrix(sub, add_i);
            let coefs = null;
            try {
                coefs = lstsq_coef(Asub, suby, null);
            } catch (_e) {
                coefs = null;
            }
            if coefs != null {
                let mask = list();
                let count = 0;
                let r = 0;
                while r < n {
                    let base = r * (d + 1);
                    let s = 0.0;
                    let c = 0;
                    while c < d + 1 {
                        s += coefs[c] * A.data[base + c];
                        c += 1;
                    }
                    if abs(yv[r] - s) <= threshold {
                        mask.push(1.0);
                        count += 1;
                    } else {
                        mask.push(0.0);
                    }
                    r += 1;
                }
                if count > best_count {
                    best_count = count;
                    best_coef = coefs;
                    best_mask = mask;
                }
            }
            t += 1;
        }
        // final refit on the inliers
        if best_count > d {
            let inl = list();
            let i2 = 0;
            while i2 < n {
                if best_mask[i2] > 0.5 {
                    inl.push(i2);
                }
                i2 += 1;
            }
            let sub2 = u.take_rows(Xa, inl);
            let suby2 = list();
            let i3 = 0;
            while i3 < len(inl) {
                suby2.push(yv[inl[i3]]);
                i3 += 1;
            }
            best_coef = lstsq_coef(design_matrix(sub2, add_i), suby2, null);
        }
        if add_i {
            self.intercept_ = best_coef[0];
            let out = list();
            let k = 1;
            while k < len(best_coef) {
                out.push(best_coef[k]);
                k += 1;
            }
            self.coef_ = out;
        } else {
            self.intercept_ = 0.0;
            self.coef_ = best_coef;
        }
        self.inlier_mask_ = best_mask;
        self.n_inliers_ = best_count;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("RANSACRegressor.predict", X);
        core.check_n_features("RANSACRegressor.predict", self, Xa);
        return linear_predict(Xa, self.coef_, self.intercept_, false);
    }

    public fn clone(self) {
        return self._inherit_params(new RANSACRegressor());
    }
}

/// Theil-Sen estimator: the repeated-median slope per feature, which tolerates
/// up to ~29% gross outliers.
public class TheilSenRegressor extends BaseRegressor {
    fn new(max_subpopulation: int = 2000, random_state = null, fit_intercept: bool = true) {
        self._init_reg("TheilSenRegressor");
        self._params = map("max_subpopulation", max_subpopulation, "random_state", random_state, "fit_intercept", fit_intercept);
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("TheilSenRegressor.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let yv = list_of(ya);
        let rng = new RandomState(self._params["random_state"]);
        let cap = int(self._params["max_subpopulation"]);
        let rows = list();
        if n <= cap {
            let i = 0;
            while i < n {
                rows.push(i);
                i += 1;
            }
        } else {
            rows = rng.sample_indices(n, cap);
        }
        let m = len(rows);
        let slopes = list();
        let c = 0;
        while c < d {
            // repeated median: for each i, median over j of (y_j - y_i)/(x_j - x_i)
            let inner = list();
            let a = 0;
            while a < m {
                let slopes_i = list();
                let b = 0;
                while b < m {
                    if a != b {
                        let dx = Xa.data[rows[b] * d + c] - Xa.data[rows[a] * d + c];
                        if dx != 0.0 {
                            slopes_i.push((yv[rows[b]] - yv[rows[a]]) / dx);
                        }
                    }
                    b += 1;
                }
                if len(slopes_i) > 0 {
                    inner.push(metrics_median(slopes_i));
                }
                a += 1;
            }
            if len(inner) == 0 {
                slopes.push(0.0);
            } else {
                slopes.push(metrics_median(inner));
            }
            c += 1;
        }
        self.coef_ = slopes;
        let icpt = 0.0;
        if self._params["fit_intercept"] {
            let intercepts = list();
            let i2 = 0;
            while i2 < n {
                let s = yv[i2];
                let c2 = 0;
                while c2 < d {
                    s -= slopes[c2] * Xa.data[i2 * d + c2];
                    c2 += 1;
                }
                intercepts.push(s);
                i2 += 1;
            }
            icpt = metrics_median(intercepts);
        }
        self.intercept_ = icpt;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("TheilSenRegressor.predict", X);
        core.check_n_features("TheilSenRegressor.predict", self, Xa);
        return linear_predict(Xa, self.coef_, self.intercept_, false);
    }

    public fn clone(self) {
        return self._inherit_params(new TheilSenRegressor());
    }
}

/// Quantile regression fitted by iteratively reweighted least squares on the
/// pinball loss.
public class QuantileRegressor extends BaseRegressor {
    fn new(quantile: float = 0.5, alpha: float = 0.0, max_iter: int = 200, tol: float = 1.0e-6, fit_intercept: bool = true) {
        self._init_reg("QuantileRegressor");
        self._params = map("quantile", quantile, "alpha", alpha, "max_iter", max_iter, "tol", tol, "fit_intercept", fit_intercept);
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("QuantileRegressor.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let q = float(self._params["quantile"]);
        if q <= 0.0 or q >= 1.0 {
            throw "QuantileRegressor.fit: quantile must be strictly between 0 and 1";
        }
        let base_w = core.weights_or_ones("QuantileRegressor.fit", sample_weight, n);
        let A = design_matrix(Xa, self._params["fit_intercept"]);
        let yv = list_of(ya);
        let coefs = lstsq_coef(A, yv, null);
        let it = 0;
        let converged = false;
        let eps = 1.0e-6;
        while it < int(self._params["max_iter"]) and not converged {
            let wts = list();
            let r = 0;
            while r < n {
                let base = r * (d + 1);
                let s = 0.0;
                let c = 0;
                while c < d + 1 {
                    s += coefs[c] * A.data[base + c];
                    c += 1;
                }
                let resid = yv[r] - s;
                let ww = 0.0;
                if resid > 0.0 {
                    ww = q;
                } else if resid < 0.0 {
                    ww = 1.0 - q;
                } else {
                    ww = 1.0;
                }
                if ww < eps {
                    ww = eps;
                }
                wts.push(base_w[r] * ww / abs(resid + eps * sign_of(resid) + eps));
                r += 1;
            }
            let newc = ridge_ols(A, yv, wts, float(self._params["alpha"]));
            let change = u.delta_norm(newc, coefs);
            coefs = newc;
            it += 1;
            if change < float(self._params["tol"]) {
                converged = true;
            }
        }
        if self._params["fit_intercept"] {
            self.intercept_ = coefs[0];
            let out = list();
            let i = 1;
            while i < len(coefs) {
                out.push(coefs[i]);
                i += 1;
            }
            self.coef_ = out;
        } else {
            self.intercept_ = 0.0;
            self.coef_ = coefs;
        }
        self.n_iter_ = it;
        self.converged_ = converged;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("QuantileRegressor.predict", X);
        core.check_n_features("QuantileRegressor.predict", self, Xa);
        return linear_predict(Xa, self.coef_, self.intercept_, false);
    }

    public fn clone(self) {
        return self._inherit_params(new QuantileRegressor());
    }
}

// ===========================================================================
// 7. trees
// ===========================================================================

/// Shared parameter pack for the CART builder.
fn tree_params(max_depth, min_samples_split, min_samples_leaf, max_features, criterion, splitter) -> map {
    let depth = 1000000;
    if max_depth != null {
        depth = int(max_depth);
    }
    return map(
        "max_depth", depth,
        "min_samples_split", min_samples_split,
        "min_samples_leaf", min_samples_leaf,
        "max_features", max_features,
        "criterion", criterion,
        "splitter", splitter,
        "max_thresholds", 64
    );
}

/// Resolve `max_features` into a concrete count for a given number of features.
fn resolve_max_features(spec, d: int) {
    if spec == null {
        return null;
    }
    if type_of(spec) == "string" {
        if spec == "sqrt" {
            let k = int(sqrt(float(d)));
            if k < 1 {
                k = 1;
            }
            return k;
        }
        if spec == "log2" {
            let k2 = int(ln(float(d)) / ln(2.0));
            if k2 < 1 {
                k2 = 1;
            }
            return k2;
        }
        if spec == "all" {
            return null;
        }
        throw "max_features: unknown value '" + spec + "'";
    }
    let v = float(spec);
    if v <= 0.0 {
        return null;
    }
    if v <= 1.0 {
        let k3 = int(v * float(d));
        if k3 < 1 {
            k3 = 1;
        }
        return k3;
    }
    return int(v);
}

/// CART regression tree.
public class DecisionTreeRegressor extends BaseRegressor {
    public let tree_: map;
    public let feature_importances_: list;
    public let depth_: int;
    public let n_leaves_: int;

    fn new(max_depth = null, min_samples_split: int = 2, min_samples_leaf: int = 1, max_features = null, criterion: string = "squared_error", splitter: string = "best", random_state = null, monotonic_cst = null) {
        self._init_reg("DecisionTreeRegressor");
        self._params = map(
            "max_depth", max_depth, "min_samples_split", min_samples_split,
            "min_samples_leaf", min_samples_leaf, "max_features", max_features,
            "criterion", criterion, "splitter", splitter, "random_state", random_state,
            "monotonic_cst", monotonic_cst
        );
        self.tree_ = map();
        self.feature_importances_ = list();
        self.depth_ = 0;
        self.n_leaves_ = 0;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("DecisionTreeRegressor.fit", X, y);
        let Xa = d0["X"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let w = core.weights_or_ones("DecisionTreeRegressor.fit", sample_weight, n);
        let rng = new RandomState(self._params["random_state"]);
        let p = tree_params(
            self._params["max_depth"], self._params["min_samples_split"],
            self._params["min_samples_leaf"], self._params["max_features"],
            self._params["criterion"], self._params["splitter"]
        );
        // per-feature monotone constraints: +1 increasing, -1 decreasing, 0 free
        let mc = self._params["monotonic_cst"];
        if mc != null {
            if type_of(mc) != "list" {
                throw "DecisionTreeRegressor.fit: monotonic_cst must be a list of d integers";
            }
            if len(mc) != d {
                throw "DecisionTreeRegressor.fit: monotonic_cst has " + string(len(mc)) +
                      " entries but X has " + string(d) + " features";
            }
            let cj = 0;
            while cj < len(mc) {
                let vj = int(mc[cj]);
                if vj != -1 and vj != 0 and vj != 1 {
                    throw "DecisionTreeRegressor.fit: monotonic_cst entries must be -1, 0 or 1";
                }
                cj += 1;
            }
            p["monotonic_cst"] = mc;
        }
        let fk = resolve_max_features(self._params["max_features"], d);
        let rows = list();
        let i = 0;
        while i < n {
            rows.push(i);
            i += 1;
        }
        let yv = list_of(d0["y"]);
        let arena = tr.build_regression_tree(Xa, yv, w, rows, p, rng, fk);
        self.tree_ = arena;
        self.feature_importances_ = tr.tree_importances_weighted(arena, Xa, yv, w, 0, false, self._params["criterion"]);
        self.depth_ = tr.tree_depth(arena);
        self.n_leaves_ = tr.tree_n_leaves(arena);
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("DecisionTreeRegressor.predict", X);
        core.check_n_features("DecisionTreeRegressor.predict", self, Xa);
        let d = Xa.shape[1];
        let val = self.tree_["val"];
        let out = list();
        let r = 0;
        while r < Xa.shape[0] {
            let row = u.row_list(Xa, r, d);
            let leaf = tr.tree_apply_row(self.tree_, row);
            out.push(val[leaf]);
            r += 1;
        }
        return u.from_list(out);
    }

    public fn apply(self, X) {
        let Xa = core.check_X("DecisionTreeRegressor.apply", X);
        let d = Xa.shape[1];
        let out = list();
        let r = 0;
        while r < Xa.shape[0] {
            out.push(float(tr.tree_apply_row(self.tree_, u.row_list(Xa, r, d))));
            r += 1;
        }
        return u.from_list(out);
    }

    public fn get_depth(self) -> int {
        return self.depth_;
    }

    public fn clone(self) {
        return self._inherit_params(new DecisionTreeRegressor());
    }
}

/// Random forest for regression: bagged CART trees with per-node feature
/// subsampling.
public class RandomForestRegressor extends BaseRegressor {
    public let estimators_: list;
    public let feature_importances_: list;

    fn new(n_estimators: int = 100, max_depth = null, min_samples_split: int = 2, min_samples_leaf: int = 1, max_features = "sqrt", bootstrap: bool = true, criterion: string = "squared_error", oob_score: bool = false, random_state = null, warm_start: bool = false) {
        self._init_reg("RandomForestRegressor");
        self._params = map(
            "n_estimators", n_estimators, "max_depth", max_depth,
            "min_samples_split", min_samples_split, "min_samples_leaf", min_samples_leaf,
            "max_features", max_features, "bootstrap", bootstrap,
            "criterion", criterion, "oob_score", oob_score, "random_state", random_state,
            "warm_start", warm_start
        );
        self.estimators_ = list();
        self.feature_importances_ = list();
        self.importance_sums_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("RandomForestRegressor.fit", X, y);
        let Xa = d0["X"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let warm = core.should_warm_start(self, d);
        let start = 0;
        if warm {
            start = len(self.estimators_);
        }
        let w = core.weights_or_ones("RandomForestRegressor.fit", sample_weight, n);
        let rng = new RandomState(core.warm_seed(self._params["random_state"], start));
        let p = tree_params(
            self._params["max_depth"], self._params["min_samples_split"],
            self._params["min_samples_leaf"], self._params["max_features"],
            self._params["criterion"], "best"
        );
        let fk = resolve_max_features(self._params["max_features"], d);
        let yv = list_of(d0["y"]);
        let arenas = list();
        let importances = list();
        let i = 0;
        while i < d {
            importances.push(0.0);
            i += 1;
        }
        if warm {
            arenas = self.estimators_;
            let q0 = 0;
            while q0 < len(self.importance_sums_) {
                importances[q0] = self.importance_sums_[q0];
                q0 += 1;
            }
        }
        let t = start;
        let ntrees = int(self._params["n_estimators"]);
        while t < ntrees {
            let rows = list();
            let ww = list();
            if self._params["bootstrap"] {
                let idx = u.bootstrap_indices(n, rng);
                let k = 0;
                while k < n {
                    rows.push(idx[k]);
                    ww.push(w[idx[k]]);
                    k += 1;
                }
            } else {
                let k2 = 0;
                while k2 < n {
                    rows.push(k2);
                    ww.push(w[k2]);
                    k2 += 1;
                }
            }
            let arena = tr.build_regression_tree(Xa, yv, ww, rows, p, rng, fk);
            arenas.push(arena);
            let imp = tr.tree_importances_weighted(arena, Xa, yv, ww, 0, false, self._params["criterion"]);
            let c = 0;
            while c < d {
                importances[c] += imp[c];
                c += 1;
            }
            t += 1;
        }
        let raw = list();
        let q1 = 0;
        while q1 < len(importances) {
            raw.push(importances[q1]);
            q1 += 1;
        }
        self.importance_sums_ = raw;
        let total = 0.0;
        let c2 = 0;
        while c2 < d {
            total += importances[c2];
            c2 += 1;
        }
        if total > 0.0 {
            c2 = 0;
            while c2 < d {
                importances[c2] = importances[c2] / total;
                c2 += 1;
            }
        }
        self.estimators_ = arenas;
        self.feature_importances_ = importances;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("RandomForestRegressor.predict", X);
        core.check_n_features("RandomForestRegressor.predict", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = len(self.estimators_);
        let acc = list();
        let i = 0;
        while i < n {
            acc.push(0.0);
            i += 1;
        }
        let t = 0;
        while t < k {
            let arena = self.estimators_[t];
            let val = arena["val"];
            let r = 0;
            while r < n {
                acc[r] += val[tr.tree_apply_row(arena, u.row_list(Xa, r, d))];
                r += 1;
            }
            t += 1;
        }
        if k > 0 {
            let i2 = 0;
            while i2 < n {
                acc[i2] = acc[i2] / float(k);
                i2 += 1;
            }
        }
        return u.from_list(acc);
    }

    /// Per-tree predictions as an (n_samples, n_estimators) matrix.
    public fn predict_all_trees(self, X) {
        let Xa = core.check_X("RandomForestRegressor.predict_all_trees", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = len(self.estimators_);
        let out = list();
        let r = 0;
        while r < n {
            let row = u.row_list(Xa, r, d);
            let t = 0;
            while t < k {
                let arena = self.estimators_[t];
                out.push(arena["val"][tr.tree_apply_row(arena, row)]);
                t += 1;
            }
            r += 1;
        }
        return matrix_from(out, n, k);
    }

    public fn clone(self) {
        return self._inherit_params(new RandomForestRegressor());
    }
}

/// Extremely randomised trees: random feature *and* random threshold at every
/// node.
public class ExtraTreesRegressor extends BaseRegressor {
    public let estimators_: list;
    public let feature_importances_: list;

    fn new(n_estimators: int = 100, max_depth = null, min_samples_split: int = 2, min_samples_leaf: int = 1, max_features = "sqrt", bootstrap: bool = false, random_state = null, warm_start: bool = false) {
        self._init_reg("ExtraTreesRegressor");
        self._params = map(
            "n_estimators", n_estimators, "max_depth", max_depth,
            "min_samples_split", min_samples_split, "min_samples_leaf", min_samples_leaf,
            "max_features", max_features, "bootstrap", bootstrap, "random_state", random_state,
            "warm_start", warm_start
        );
        self.estimators_ = list();
        self.feature_importances_ = list();
        self.importance_sums_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("ExtraTreesRegressor.fit", X, y);
        let Xa = d0["X"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let warm = core.should_warm_start(self, d);
        let start = 0;
        if warm {
            start = len(self.estimators_);
        }
        let w = core.weights_or_ones("ExtraTreesRegressor.fit", sample_weight, n);
        let rng = new RandomState(core.warm_seed(self._params["random_state"], start));
        let p = tree_params(
            self._params["max_depth"], self._params["min_samples_split"],
            self._params["min_samples_leaf"], self._params["max_features"],
            "squared_error", "random"
        );
        let fk = resolve_max_features(self._params["max_features"], d);
        let yv = list_of(d0["y"]);
        let arenas = list();
        let importances = list();
        let i = 0;
        while i < d {
            importances.push(0.0);
            i += 1;
        }
        if warm {
            arenas = self.estimators_;
            let q0 = 0;
            while q0 < len(self.importance_sums_) {
                importances[q0] = self.importance_sums_[q0];
                q0 += 1;
            }
        }
        let t = start;
        while t < int(self._params["n_estimators"]) {
            let rows = list();
            let ww = list();
            if self._params["bootstrap"] {
                let idx = u.bootstrap_indices(n, rng);
                let k = 0;
                while k < n {
                    rows.push(idx[k]);
                    ww.push(w[idx[k]]);
                    k += 1;
                }
            } else {
                let k2 = 0;
                while k2 < n {
                    rows.push(k2);
                    ww.push(w[k2]);
                    k2 += 1;
                }
            }
            let arena = tr.build_regression_tree(Xa, yv, ww, rows, p, rng, fk);
            arenas.push(arena);
            let imp = tr.tree_importances_weighted(arena, Xa, yv, ww, 0, false, "squared_error");
            let c = 0;
            while c < d {
                importances[c] += imp[c];
                c += 1;
            }
            t += 1;
        }
        let raw = list();
        let q1 = 0;
        while q1 < len(importances) {
            raw.push(importances[q1]);
            q1 += 1;
        }
        self.importance_sums_ = raw;
        let total = 0.0;
        let c2 = 0;
        while c2 < d {
            total += importances[c2];
            c2 += 1;
        }
        if total > 0.0 {
            c2 = 0;
            while c2 < d {
                importances[c2] = importances[c2] / total;
                c2 += 1;
            }
        }
        self.estimators_ = arenas;
        self.feature_importances_ = importances;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("ExtraTreesRegressor.predict", X);
        core.check_n_features("ExtraTreesRegressor.predict", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = len(self.estimators_);
        let acc = list();
        let i = 0;
        while i < n {
            acc.push(0.0);
            i += 1;
        }
        let t = 0;
        while t < k {
            let arena = self.estimators_[t];
            let val = arena["val"];
            let r = 0;
            while r < n {
                acc[r] += val[tr.tree_apply_row(arena, u.row_list(Xa, r, d))];
                r += 1;
            }
            t += 1;
        }
        if k > 0 {
            let i2 = 0;
            while i2 < n {
                acc[i2] = acc[i2] / float(k);
                i2 += 1;
            }
        }
        return u.from_list(acc);
    }

    public fn clone(self) {
        return self._inherit_params(new ExtraTreesRegressor());
    }
}

// ===========================================================================
// 8. boosting
// ===========================================================================

/// Gradient boosting for regression (Friedman's gradient boosting machine).
public class GradientBoostingRegressor extends BaseRegressor {
    public let estimators_: list;
    public let feature_importances_: list;
    public let init_: float;
    public let train_loss_: list;

    fn new(n_estimators: int = 100, learning_rate: float = 0.1, max_depth: int = 3, min_samples_split: int = 2, min_samples_leaf: int = 1, subsample: float = 1.0, max_features = null, loss: string = "squared_error", random_state = null, warm_start: bool = false) {
        self._init_reg("GradientBoostingRegressor");
        self._params = map(
            "n_estimators", n_estimators, "learning_rate", learning_rate,
            "max_depth", max_depth, "min_samples_split", min_samples_split,
            "min_samples_leaf", min_samples_leaf, "subsample", subsample,
            "max_features", max_features, "loss", loss, "random_state", random_state,
            "warm_start", warm_start
        );
        self.estimators_ = list();
        self.feature_importances_ = list();
        self.init_ = 0.0;
        self.train_loss_ = list();
        self.importance_sums_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("GradientBoostingRegressor.fit", X, y);
        let Xa = d0["X"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let warm = core.should_warm_start(self, d);
        let start = 0;
        if warm {
            start = len(self.estimators_);
        }
        let w = core.weights_or_ones("GradientBoostingRegressor.fit", sample_weight, n);
        let yv = list_of(d0["y"]);
        let rng = new RandomState(core.warm_seed(self._params["random_state"], start));
        let loss = self._params["loss"];
        let lr = float(self._params["learning_rate"]);
        let sub = float(self._params["subsample"]);
        let p = tree_params(
            self._params["max_depth"], self._params["min_samples_split"],
            self._params["min_samples_leaf"], self._params["max_features"],
            "squared_error", "best"
        );
        let fk = resolve_max_features(self._params["max_features"], d);
        // initial prediction: the minimiser of the loss
        let init = ll.mean(u.from_list(yv), null);
        if loss == "absolute_error" or loss == "huber" {
            init = metrics_median(yv);
        }
        if warm {
            init = self.init_;
        }
        self.init_ = init;
        let pred = list();
        let i = 0;
        while i < n {
            pred.push(init);
            i += 1;
        }
        if warm {
            let rr = 0;
            while rr < len(self.estimators_) {
                let old = self.estimators_[rr];
                let q = 0;
                while q < n {
                    pred[q] += lr * old["val"][tr.tree_apply_row(old, u.row_list(Xa, q, d))];
                    q += 1;
                }
                rr += 1;
            }
        }
        let arenas = list();
        let importances = list();
        let c0 = 0;
        while c0 < d {
            importances.push(0.0);
            c0 += 1;
        }
        let losses = list();
        if warm {
            arenas = self.estimators_;
            let q0 = 0;
            while q0 < len(self.importance_sums_) {
                importances[q0] = self.importance_sums_[q0];
                q0 += 1;
            }
            let l0 = 0;
            while l0 < len(self.train_loss_) {
                losses.push(self.train_loss_[l0]);
                l0 += 1;
            }
        }
        let all_rows = list();
        i = 0;
        while i < n {
            all_rows.push(i);
            i += 1;
        }
        let t = start;
        let ntrees = int(self._params["n_estimators"]);
        while t < ntrees {
            // negative gradient (pseudo-residuals)
            let neg_grad = list();
            i = 0;
            while i < n {
                let resid = yv[i] - pred[i];
                let g = resid;
                if loss == "absolute_error" {
                    g = sign_of(resid);
                } else if loss == "huber" {
                    let delta = 0.9;
                    if abs(resid) <= delta {
                        g = resid;
                    } else {
                        g = delta * sign_of(resid);
                    }
                }
                neg_grad.push(g);
                i += 1;
            }
            let rows = all_rows;
            let ww = w;
            if sub < 1.0 {
                let k = int(float(n) * sub);
                if k < 1 {
                    k = 1;
                }
                rows = rng.sample_indices(n, k);
                ww = list();
                let q = 0;
                while q < len(rows) {
                    ww.push(w[rows[q]]);
                    q += 1;
                }
            }
            let arena = tr.build_regression_tree(Xa, neg_grad, ww, rows, p, rng, fk);
            // leaf-wise line search (Newton step) for squared error
            let val = arena["val"];
            let feat = arena["feat"];
            let upd = list();
            let node = 0;
            while node < len(feat) {
                upd.push(val[node]);
                node += 1;
            }
            // recompute each leaf value as the weighted mean residual in it
            let sums = list();
            let counts = list();
            node = 0;
            while node < len(feat) {
                sums.push(0.0);
                counts.push(0.0);
                node += 1;
            }
            i = 0;
            while i < n {
                let leaf = tr.tree_apply_row(arena, u.row_list(Xa, i, d));
                sums[leaf] += w[i] * (yv[i] - pred[i]);
                counts[leaf] += w[i];
                i += 1;
            }
            node = 0;
            while node < len(feat) {
                if feat[node] < 0 {
                    if counts[node] > 0.0 {
                        upd[node] = sums[node] / counts[node];
                    } else {
                        upd[node] = 0.0;
                    }
                }
                node += 1;
            }
            arena["val"] = upd;
            // update predictions
            i = 0;
            while i < n {
                let leaf = tr.tree_apply_row(arena, u.row_list(Xa, i, d));
                pred[i] += lr * upd[leaf];
                i += 1;
            }
            arenas.push(arena);
            let imp = tr.tree_importances_weighted(arena, Xa, yv, w, 0, false, "squared_error");
            let c1 = 0;
            while c1 < d {
                importances[c1] += imp[c1];
                c1 += 1;
            }
            losses.push(loss_value(yv, pred, w, loss));
            t += 1;
        }
        let raw = list();
        let q1 = 0;
        while q1 < len(importances) {
            raw.push(importances[q1]);
            q1 += 1;
        }
        self.importance_sums_ = raw;
        let total = 0.0;
        let c2 = 0;
        while c2 < d {
            total += importances[c2];
            c2 += 1;
        }
        if total > 0.0 {
            c2 = 0;
            while c2 < d {
                importances[c2] = importances[c2] / total;
                c2 += 1;
            }
        }
        self.estimators_ = arenas;
        self.feature_importances_ = importances;
        self.train_loss_ = losses;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("GradientBoostingRegressor.predict", X);
        core.check_n_features("GradientBoostingRegressor.predict", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let lr = float(self._params["learning_rate"]);
        let out = list();
        let i = 0;
        while i < n {
            out.push(self.init_);
            i += 1;
        }
        let t = 0;
        while t < len(self.estimators_) {
            let arena = self.estimators_[t];
            let val = arena["val"];
            let r = 0;
            while r < n {
                out[r] += lr * val[tr.tree_apply_row(arena, u.row_list(Xa, r, d))];
                r += 1;
            }
            t += 1;
        }
        return u.from_list(out);
    }

    public fn clone(self) {
        return self._inherit_params(new GradientBoostingRegressor());
    }
}

fn loss_value(y: list, pred: list, w: list, loss: string) -> float {
    let s = 0.0;
    let sw = 0.0;
    let i = 0;
    while i < len(y) {
        let r = y[i] - pred[i];
        let v = 0.0;
        if loss == "absolute_error" {
            v = abs(r);
        } else if loss == "huber" {
            let d = 0.9;
            if abs(r) <= d {
                v = 0.5 * r * r;
            } else {
                v = d * (abs(r) - 0.5 * d);
            }
        } else {
            v = 0.5 * r * r;
        }
        s += w[i] * v;
        sw += w[i];
        i += 1;
    }
    return u.safe_div(s, sw);
}

/// AdaBoost.R2: re-weight samples by their relative error each round.
public class AdaBoostRegressor extends BaseRegressor {
    public let estimators_: list;
    public let estimator_weights_: list;
    public let feature_importances_: list;

    fn new(n_estimators: int = 50, learning_rate: float = 1.0, max_depth: int = 3, loss: string = "linear", random_state = null) {
        self._init_reg("AdaBoostRegressor");
        self._params = map(
            "n_estimators", n_estimators, "learning_rate", learning_rate,
            "max_depth", max_depth, "loss", loss, "random_state", random_state
        );
        self.estimators_ = list();
        self.estimator_weights_ = list();
        self.feature_importances_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("AdaBoostRegressor.fit", X, y);
        let Xa = d0["X"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let w0 = core.weights_or_ones("AdaBoostRegressor.fit", sample_weight, n);
        let yv = list_of(d0["y"]);
        let rng = new RandomState(self._params["random_state"]);
        let p = tree_params(self._params["max_depth"], 2, 1, null, "squared_error", "best");
        let w = list();
        let i = 0;
        while i < n {
            w.push(w0[i] / float(n));
            i += 1;
        }
        let rows = list();
        i = 0;
        while i < n {
            rows.push(i);
            i += 1;
        }
        let arenas = list();
        let weights = list();
        let importances = list();
        let c0 = 0;
        while c0 < d {
            importances.push(0.0);
            c0 += 1;
        }
        let ymax = yv[0];
        let ymin = yv[0];
        i = 1;
        while i < n {
            if yv[i] > ymax {
                ymax = yv[i];
            }
            if yv[i] < ymin {
                ymin = yv[i];
            }
            i += 1;
        }
        let span = ymax - ymin;
        if span <= 0.0 {
            span = 1.0;
        }
        let lr = float(self._params["learning_rate"]);
        let t = 0;
        while t < int(self._params["n_estimators"]) {
            let arena = tr.build_regression_tree(Xa, yv, w, rows, p, rng, null);
            let val = arena["val"];
            // weighted error of this tree
            let err = 0.0;
            let preds = list();
            i = 0;
            while i < n {
                let leaf = tr.tree_apply_row(arena, u.row_list(Xa, i, d));
                let ph = val[leaf];
                preds.push(ph);
                let rel = abs(yv[i] - ph) / span;
                let e = 0.0;
                if self._params["loss"] == "square" {
                    e = rel * rel;
                } else if self._params["loss"] == "exponential" {
                    e = 1.0 - exp(0.0 - rel);
                } else {
                    e = rel;
                }
                if e > 1.0 {
                    e = 1.0;
                }
                err += w[i] * e;
                i += 1;
            }
            if err >= 1.0 {
                err = 1.0 - 1.0e-10;
            }
            if err <= 1.0e-10 {
                err = 1.0e-10;
            }
            let beta = err / (1.0 - err);
            let alpha = lr * ln(1.0 / beta);
            arenas.push(arena);
            weights.push(alpha);
            let imp = tr.tree_importances_weighted(arena, Xa, yv, w, 0, false, "squared_error");
            let c1 = 0;
            while c1 < d {
                importances[c1] += imp[c1] * alpha;
                c1 += 1;
            }
            // update the sample distribution
            let neww = list();
            let total = 0.0;
            i = 0;
            while i < n {
                let rel = abs(yv[i] - preds[i]) / span;
                let e = rel;
                if self._params["loss"] == "square" {
                    e = rel * rel;
                } else if self._params["loss"] == "exponential" {
                    e = 1.0 - exp(0.0 - rel);
                }
                if e > 1.0 {
                    e = 1.0;
                }
                let nv = w[i] * u.pow_scalar(beta, 1.0 - e);
                neww.push(nv);
                total += nv;
                i += 1;
            }
            if total > 0.0 {
                i = 0;
                while i < n {
                    w[i] = neww[i] / total;
                    i += 1;
                }
            }
            t += 1;
        }
        let total_imp = 0.0;
        let c2 = 0;
        while c2 < d {
            total_imp += importances[c2];
            c2 += 1;
        }
        if total_imp > 0.0 {
            c2 = 0;
            while c2 < d {
                importances[c2] = importances[c2] / total_imp;
                c2 += 1;
            }
        }
        self.estimators_ = arenas;
        self.estimator_weights_ = weights;
        self.feature_importances_ = importances;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("AdaBoostRegressor.predict", X);
        core.check_n_features("AdaBoostRegressor.predict", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let acc = list();
        let i = 0;
        while i < n {
            acc.push(0.0);
            i += 1;
        }
        let wsum = 0.0;
        let t = 0;
        while t < len(self.estimators_) {
            let arena = self.estimators_[t];
            let val = arena["val"];
            let a = self.estimator_weights_[t];
            let r = 0;
            while r < n {
                acc[r] += a * val[tr.tree_apply_row(arena, u.row_list(Xa, r, d))];
                r += 1;
            }
            wsum += a;
            t += 1;
        }
        if wsum > 0.0 {
            let i2 = 0;
            while i2 < n {
                acc[i2] = acc[i2] / wsum;
                i2 += 1;
            }
        }
        return u.from_list(acc);
    }

    public fn clone(self) {
        return self._inherit_params(new AdaBoostRegressor());
    }
}

/// Histogram gradient boosting: features are quantile-binned before fitting so
/// that splits only ever fall on bin boundaries. This is the same algorithm as
/// `GradientBoostingRegressor` with `max_bins` candidate cut points, which is
/// what makes the histogram variant fast in practice.
public class HistGradientBoostingRegressor extends BaseRegressor {
    public let estimators_: list;
    public let bin_edges_: list;
    public let init_: float;
    public let feature_importances_: list;

    fn new(max_iter: int = 100, learning_rate: float = 0.1, max_depth = null, max_leaf_nodes: int = 31, min_samples_leaf: int = 20, l2_regularization: float = 0.0, max_bins: int = 255, early_stopping: bool = false, validation_fraction: float = 0.1, n_iter_no_change: int = 10, random_state = null) {
        self._init_reg("HistGradientBoostingRegressor");
        self._params = map(
            "max_iter", max_iter, "learning_rate", learning_rate,
            "max_depth", max_depth, "max_leaf_nodes", max_leaf_nodes,
            "min_samples_leaf", min_samples_leaf,
            "l2_regularization", l2_regularization, "max_bins", max_bins,
            "early_stopping", early_stopping, "validation_fraction", validation_fraction,
            "n_iter_no_change", n_iter_no_change, "random_state", random_state
        );
        self.estimators_ = list();
        self.bin_edges_ = list();
        self.init_ = 0.0;
        self.feature_importances_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("HistGradientBoostingRegressor.fit", X, y);
        let Xa = d0["X"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let w = core.weights_or_ones("HistGradientBoostingRegressor.fit", sample_weight, n);
        let yv = list_of(d0["y"]);
        let rng = new RandomState(self._params["random_state"]);
        // bin the features
        let nbins = int(self._params["max_bins"]);
        let edges_all = list();
        let flat = list();
        let i0 = 0;
        while i0 < n * d {
            flat.push(0.0);
            i0 += 1;
        }
        let c = 0;
        while c < d {
            let col = list();
            let r = 0;
            while r < n {
                col.push(Xa.data[r * d + c]);
                r += 1;
            }
            let sorted = u.sort_floats(col);
            let uniq = u.unique_floats(sorted);
            let edges = list();
            if len(uniq) <= nbins {
                let k = 0;
                while k < len(uniq) {
                    edges.push(uniq[k]);
                    k += 1;
                }
            } else {
                let k2 = 0;
                while k2 < nbins {
                    edges.push(percentile_of(sorted, 100.0 * float(k2) / float(nbins - 1)));
                    k2 += 1;
                }
            }
            edges_all.push(edges);
            r = 0;
            while r < n {
                flat[r * d + c] = float(bin_index(edges, col[r]));
                r += 1;
            }
            c += 1;
        }
        let Xb = matrix_from(flat, n, d);
        self.bin_edges_ = edges_all;
        let max_depth = self._params["max_depth"];
        if max_depth == null {
            max_depth = 8;
        }
        let p = tree_params(max_depth, 2, self._params["min_samples_leaf"], null, "squared_error", "best");
        p["max_thresholds"] = 2;
        let init = ll.mean(u.from_list(yv), null);
        self.init_ = init;
        let pred = list();
        let i = 0;
        while i < n {
            pred.push(init);
            i += 1;
        }
        let rows = list();
        i = 0;
        while i < n {
            rows.push(i);
            i += 1;
        }
        let arenas = list();
        let importances = list();
        let c0 = 0;
        while c0 < d {
            importances.push(0.0);
            c0 += 1;
        }
        let lr = float(self._params["learning_rate"]);
        let l2 = float(self._params["l2_regularization"]);
        let max_iter = int(self._params["max_iter"]);
        // optional early stopping on a held-out slice
        let use_val = self._params["early_stopping"];
        let val_rows = list();
        let train_rows = rows;
        if use_val and n > 20 {
            let nval = int(float(n) * float(self._params["validation_fraction"]));
            if nval < 1 {
                nval = 1;
            }
            let perm = rng.permutation(n);
            val_rows = list();
            train_rows = list();
            let q = 0;
            while q < n {
                if q < nval {
                    val_rows.push(perm[q]);
                } else {
                    train_rows.push(perm[q]);
                }
                q += 1;
            }
        }
        let best_val = inf();
        let since_best = 0;
        let t = 0;
        while t < max_iter {
            let neg_grad = list();
            i = 0;
            while i < n {
                neg_grad.push(yv[i] - pred[i]);
                i += 1;
            }
            let ww = list();
            let q2 = 0;
            while q2 < len(train_rows) {
                ww.push(w[train_rows[q2]]);
                q2 += 1;
            }
            let arena = tr.build_regression_tree(Xb, neg_grad, ww, train_rows, p, rng, null);
            let val = arena["val"];
            let feat = arena["feat"];
            let sums = list();
            let counts = list();
            let node = 0;
            while node < len(feat) {
                sums.push(0.0);
                counts.push(0.0);
                node += 1;
            }
            i = 0;
            while i < n {
                let leaf = tr.tree_apply_row(arena, u.row_list(Xb, i, d));
                sums[leaf] += w[i] * (yv[i] - pred[i]);
                counts[leaf] += w[i];
                i += 1;
            }
            node = 0;
            while node < len(feat) {
                if feat[node] < 0 {
                    let denom = counts[node] + l2;
                    if denom > 0.0 {
                        val[node] = sums[node] / denom;
                    } else {
                        val[node] = 0.0;
                    }
                }
                node += 1;
            }
            i = 0;
            while i < n {
                let leaf = tr.tree_apply_row(arena, u.row_list(Xb, i, d));
                pred[i] += lr * val[leaf];
                i += 1;
            }
            arenas.push(arena);
            let imp = tr.tree_importances_weighted(arena, Xb, yv, w, 0, false, "squared_error");
            let c1 = 0;
            while c1 < d {
                importances[c1] += imp[c1];
                c1 += 1;
            }
            t += 1;
            if use_val and len(val_rows) > 0 {
                let s = 0.0;
                let q3 = 0;
                while q3 < len(val_rows) {
                    s += u.pow_scalar(yv[val_rows[q3]] - pred[val_rows[q3]], 2.0);
                    q3 += 1;
                }
                s = s / float(len(val_rows));
                if s < best_val - 1.0e-9 {
                    best_val = s;
                    since_best = 0;
                } else {
                    since_best += 1;
                    if since_best >= int(self._params["n_iter_no_change"]) {
                        t = max_iter;
                    }
                }
            }
        }
        let total = 0.0;
        let c2 = 0;
        while c2 < d {
            total += importances[c2];
            c2 += 1;
        }
        if total > 0.0 {
            c2 = 0;
            while c2 < d {
                importances[c2] = importances[c2] / total;
                c2 += 1;
            }
        }
        self.estimators_ = arenas;
        self.feature_importances_ = importances;
        self.n_iter_ = t;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("HistGradientBoostingRegressor.predict", X);
        core.check_n_features("HistGradientBoostingRegressor.predict", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let lr = float(self._params["learning_rate"]);
        let out = list();
        let i = 0;
        while i < n {
            out.push(self.init_);
            i += 1;
        }
        // bin on the fly using the stored edges
        let binned = list();
        let r = 0;
        while r < n {
            let c = 0;
            while c < d {
                binned.push(float(bin_index(self.bin_edges_[c], Xa.data[r * d + c])));
                c += 1;
            }
            r += 1;
        }
        let Xb = matrix_from(binned, n, d);
        let t = 0;
        while t < len(self.estimators_) {
            let arena = self.estimators_[t];
            let val = arena["val"];
            let q = 0;
            while q < n {
                out[q] += lr * val[tr.tree_apply_row(arena, u.row_list(Xb, q, d))];
                q += 1;
            }
            t += 1;
        }
        return u.from_list(out);
    }

    public fn clone(self) {
        return self._inherit_params(new HistGradientBoostingRegressor());
    }
}

fn percentile_of(sorted: list, q: float) -> float {
    let n = len(sorted);
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = (q / 100.0) * float(n - 1);
    let lo = int(pos);
    if lo >= n - 1 {
        return sorted[n - 1];
    }
    let frac = pos - float(lo);
    return sorted[lo] + frac * (sorted[lo + 1] - sorted[lo]);
}

/// Index of the bin containing `v` (edges are ascending).
fn bin_index(edges: list, v: float) -> int {
    let lo = 0;
    let hi = len(edges) - 1;
    if v <= edges[0] {
        return 0;
    }
    if v >= edges[hi] {
        return hi;
    }
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if edges[mid] <= v {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// ===========================================================================
// 9. nearest neighbours
// ===========================================================================

/// k-nearest-neighbour regression.
public class KNeighborsRegressor extends BaseRegressor {
    public let X_train_: NDArray;
    public let y_train_: list;

    fn new(n_neighbors: int = 5, weights: string = "uniform", metric: string = "euclidean", p: float = 2.0) {
        self._init_reg("KNeighborsRegressor");
        self._params = map("n_neighbors", n_neighbors, "weights", weights, "metric", metric, "p", p);
        self.X_train_ = null;
        self.y_train_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("KNeighborsRegressor.fit", X, y);
        let Xa = d0["X"];
        self.X_train_ = u.clone_array(Xa);
        self.y_train_ = list_of(d0["y"]);
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("KNeighborsRegressor.predict", X);
        core.check_n_features("KNeighborsRegressor.predict", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = int(self._params["n_neighbors"]);
        let weighted = self._params["weights"] == "distance";
        let metric = self._params["metric"];
        let pval = float(self._params["p"]);
        let out = list();
        let i = 0;
        while i < n {
            let row = u.row_list(Xa, i, d);
            let dist = list();
            let idx = list();
            let j = 0;
            while j < len(self.y_train_) {
                let other = u.row_list(self.X_train_, j, d);
                dist.push(distance_dispatch(row, other, metric, pval));
                idx.push(j);
                j += 1;
            }
            let order = u.argsort_floats(dist, false);
            let acc = 0.0;
            let wsum = 0.0;
            let t = 0;
            while t < k and t < len(order) {
                let jj = idx[order[t]];
                let w = 1.0;
                if weighted {
                    let dv = dist[order[t]];
                    if dv > 0.0 {
                        w = 1.0 / dv;
                    } else {
                        w = 1.0e12;
                    }
                }
                acc += w * self.y_train_[jj];
                wsum += w;
                t += 1;
            }
            if wsum > 0.0 {
                out.push(acc / wsum);
            } else {
                out.push(0.0);
            }
            i += 1;
        }
        return u.from_list(out);
    }

    public fn kneighbors(self, X, n_neighbors = null) {
        let Xa = core.check_X("KNeighborsRegressor.kneighbors", X);
        let k = int(self._params["n_neighbors"]);
        if n_neighbors != null {
            k = int(n_neighbors);
        }
        let d = Xa.shape[1];
        let dists = list();
        let inds = list();
        let i = 0;
        while i < Xa.shape[0] {
            let row = u.row_list(Xa, i, d);
            let dist = list();
            let j = 0;
            while j < len(self.y_train_) {
                dist.push(u.euclidean(row, u.row_list(self.X_train_, j, d)));
                j += 1;
            }
            let order = u.argsort_floats(dist, false);
            let t = 0;
            while t < k and t < len(order) {
                dists.push(dist[order[t]]);
                inds.push(float(order[t]));
                t += 1;
            }
            i += 1;
        }
        return map("distances", u.from_list(dists), "indices", u.from_list(inds));
    }

    public fn clone(self) {
        return self._inherit_params(new KNeighborsRegressor());
    }
}

fn distance_dispatch(a: list, b: list, metric: string, p: float) -> float {
    if metric == "euclidean" {
        return u.euclidean(a, b);
    }
    if metric == "manhattan" {
        return u.manhattan(a, b);
    }
    if metric == "chebyshev" {
        return u.chebyshev(a, b);
    }
    if metric == "cosine" {
        return u.cosine_distance(a, b);
    }
    if metric == "minkowski" {
        return u.minkowski(a, b, p);
    }
    return u.distance(a, b, metric);
}

// ===========================================================================
// 10. support vector regression
// ===========================================================================

/// epsilon-insensitive support vector regression, solved with SMO.
public class SVR extends BaseRegressor {
    public let dual_coef_: list;
    public let support_vectors_: NDArray;
    public let support_indices_: list;
    public let n_support_: int;
    public let b_: float;
    public let _gamma: float;

    fn new(kernel: string = "rbf", C: float = 1.0, epsilon: float = 0.1, gamma = "scale", degree: int = 3, coef0: float = 0.0, tol: float = 1.0e-3, max_iter: int = -1) {
        self._init_reg("SVR");
        self._params = map(
            "kernel", kernel, "C", C, "epsilon", epsilon, "gamma", gamma,
            "degree", degree, "coef0", coef0, "tol", tol, "max_iter", max_iter
        );
        self.dual_coef_ = list();
        self.support_vectors_ = null;
        self.support_indices_ = list();
        self.n_support_ = 0;
        self.b_ = 0.0;
        self._gamma = 1.0;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("SVR.fit", X, y);
        let Xa = d0["X"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let yv = list_of(d0["y"]);
        let C = float(self._params["C"]);
        let eps = float(self._params["epsilon"]);
        let gamma = self._params["gamma"];
        let g = 0.0;
        if gamma == "scale" {
            g = u.compute_gamma_scale(Xa);
        } else if gamma == "auto" {
            g = 1.0 / float(d);
        } else {
            g = float(gamma);
        }
        let kind = self._params["kernel"];
        let K = u.kernel_matrix(Xa, null, kind, g, float(self._params["coef0"]), int(self._params["degree"]));
        // Coordinate ascent on the epsilon-SVR dual. With s = alpha - alpha*,
        // the dual is  max -0.5 s'Ks + y's - eps*||s||_1  s.t. |s_i| <= C,
        // whose per-coordinate maximiser is a clipped soft-threshold step.
        let sv = list();
        let i = 0;
        while i < n {
            sv.push(0.0);
            i += 1;
        }
        let max_iter = int(self._params["max_iter"]);
        if max_iter < 0 {
            max_iter = 200;
        }
        let tol = float(self._params["tol"]);
        let it = 0;
        let converged = false;
        let Kd = list();
        i = 0;
        while i < n {
            let kv = K.data[i * n + i];
            if kv <= 1.0e-12 {
                kv = 1.0e-12;
            }
            Kd.push(kv);
            i += 1;
        }
        while it < max_iter and not converged {
            let max_delta = 0.0;
            let a = 0;
            while a < n {
                // r = y - K s ; partial residual excludes the a-th term
                let acc = 0.0;
                let b0 = a * n;
                let c = 0;
                while c < n {
                    let sc = sv[c];
                    if sc != 0.0 {
                        acc += K.data[b0 + c] * sc;
                    }
                    c += 1;
                }
                let partial = yv[a] - (acc - Kd[a] * sv[a]);
                let raw = partial;
                let thresh = 0.0;
                if raw > eps {
                    thresh = raw - eps;
                } else if raw < -eps {
                    thresh = raw + eps;
                }
                let newv = thresh / Kd[a];
                if newv > C {
                    newv = C;
                }
                if newv < -C {
                    newv = -C;
                }
                let delta = newv - sv[a];
                if abs(delta) > max_delta {
                    max_delta = abs(delta);
                }
                sv[a] = newv;
                a += 1;
            }
            it += 1;
            if max_delta < tol {
                converged = true;
            }
        }
        // bias from the KKT conditions of the free support vectors
        let bsum = 0.0;
        let bcount = 0;
        i = 0;
        while i < n {
            let si = sv[i];
            if abs(si) > 1.0e-10 and abs(si) < C - 1.0e-10 {
                let acc = 0.0;
                let c = 0;
                while c < n {
                    acc += K.data[i * n + c] * sv[c];
                    c += 1;
                }
                let sgn = 0.0;
                if si > 0.0 {
                    sgn = 1.0;
                } else {
                    sgn = -1.0;
                }
                bsum += yv[i] - acc + eps * sgn;
                bcount += 1;
            }
            i += 1;
        }
        let b = 0.0;
        if bcount > 0 {
            b = bsum / float(bcount);
        } else {
            // no free vector: use the mean residual over all support vectors
            let tot = 0.0;
            let cnt = 0;
            i = 0;
            while i < n {
                if abs(sv[i]) > 1.0e-10 {
                    let acc = 0.0;
                    let c = 0;
                    while c < n {
                        acc += K.data[i * n + c] * sv[c];
                        c += 1;
                    }
                    let sgn = 0.0;
                    if sv[i] > 0.0 {
                        sgn = 1.0;
                    } else {
                        sgn = -1.0;
                    }
                    tot += yv[i] - acc + eps * sgn;
                    cnt += 1;
                }
                i += 1;
            }
            if cnt > 0 {
                b = tot / float(cnt);
            }
        }
        // store support vectors
        let svidx = list();
        let coefs = list();
        i = 0;
        while i < n {
            if abs(sv[i]) > 1.0e-8 {
                svidx.push(i);
                coefs.push(sv[i]);
            }
            i += 1;
        }
        self.support_indices_ = svidx;
        self.support_vectors_ = u.take_rows(Xa, svidx);
        self.dual_coef_ = coefs;
        self.n_support_ = len(svidx);
        self.b_ = b;
        self._gamma = g;
        self._fitted = true;
        self.n_iter_ = it;
        self.converged_ = converged;
        self.n_features_in_ = d;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("SVR.predict", X);
        core.check_n_features("SVR.predict", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let kind = self._params["kernel"];
        let g = self._gamma;
        let out = list();
        let r = 0;
        while r < n {
            let row = u.row_list(Xa, r, d);
            let s = self.b_;
            let t = 0;
            while t < len(self.support_indices_) {
                let svrow = u.row_list(self.support_vectors_, t, d);
                s += self.dual_coef_[t] * u.kernel(row, svrow, kind, g, float(self._params["coef0"]), int(self._params["degree"]));
                t += 1;
            }
            out.push(s);
            r += 1;
        }
        return u.from_list(out);
    }

    public fn clone(self) {
        return self._inherit_params(new SVR());
    }
}

fn svr_decision(K, alpha: list, alpha_s: list, b: float, i: int, n: int) -> float {
    let s = b;
    let t = 0;
    while t < n {
        let coef = alpha[t] - alpha_s[t];
        if coef != 0.0 {
            s += coef * K.data[i * n + t];
        }
        t += 1;
    }
    return s;
}

/// Choose the partner index for the current SMO step (largest KKT violation
/// of the opposite sign). Returns -1 when none is available.
fn svr_pick_second(K, alpha: list, alpha_s: list, yv: list, i: int, n: int, b: float, eps: float, C: float, dir: int) -> int {
    let best = -1;
    let best_v = 0.0;
    let t = 0;
    while t < n {
        if t != i {
            let f = svr_decision(K, alpha, alpha_s, b, t, n);
            let r = yv[t] - f;
            let v = 0.0;
            if dir > 0 {
                v = -eps - r;
                if alpha_s[t] >= C {
                    v = 0.0;
                }
            } else {
                v = r - eps;
                if alpha[t] >= C {
                    v = 0.0;
                }
            }
            if v > best_v {
                best_v = v;
                best = t;
            }
        }
        t += 1;
    }
    return best;
}

// ===========================================================================
// 11. Gaussian process regression
// ===========================================================================

/// Gaussian process regression with an RBF / Matern-free stationary kernel.
/// The posterior mean is exact (Cholesky solve); `predict_std` returns the
/// posterior standard deviation.
public class GaussianProcessRegressor extends BaseRegressor {
    public let X_train_: NDArray;
    public let alpha_: NDArray;
    public let y_mean_: float;
    public let length_scale_: float;
    public let kernel_: string;
    public let noise_: float;

    fn new(kernel: string = "rbf", length_scale: float = 1.0, alpha: float = 1.0e-10, normalize_y: bool = false, optimizer: bool = true) {
        self._init_reg("GaussianProcessRegressor");
        self._params = map(
            "kernel", kernel, "length_scale", length_scale, "alpha", alpha,
            "normalize_y", normalize_y, "optimizer", optimizer
        );
        self.X_train_ = null;
        self.alpha_ = null;
        self.y_mean_ = 0.0;
        self.length_scale_ = 1.0;
        self.kernel_ = "rbf";
        self.noise_ = 1.0e-10;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("GaussianProcessRegressor.fit", X, y);
        let Xa = d0["X"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let yv = list_of(d0["y"]);
        let ls = float(self._params["length_scale"]);
        let kind = self._params["kernel"];
        let noise = float(self._params["alpha"]);
        self.kernel_ = kind;
        self.noise_ = noise;
        self.length_scale_ = ls;
        let ym = 0.0;
        if self._params["normalize_y"] {
            ym = ll.mean(u.from_list(yv), null);
        }
        self.y_mean_ = ym;
        let yc = list();
        let i = 0;
        while i < n {
            yc.push(yv[i] - ym);
            i += 1;
        }
        // optional hyper-parameter tuning of length_scale by maximising the
        // log marginal likelihood on a coarse grid
        if self._params["optimizer"] and n > 4 {
            let best_ls = ls;
            let best_ll = 0.0 - inf();
            let candidates = list(0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0);
            let ci = 0;
            while ci < len(candidates) {
                let l = candidates[ci] * ls;
                let ll = gp_log_marginal(Xa, yc, kind, l, noise);
                if ll > best_ll {
                    best_ll = ll;
                    best_ls = l;
                }
                ci += 1;
            }
            self.length_scale_ = best_ls;
        }
        let K = gp_kernel_matrix(Xa, Xa, kind, self.length_scale_);
        let i2 = 0;
        while i2 < n {
            K.data[i2 * n + i2] += noise;
            i2 += 1;
        }
        let Lm = null;
        try {
            Lm = ll.cholesky(K);
        } catch (_e) {
            let j = 0;
            while j < n {
                K.data[j * n + j] += 1.0e-6;
                j += 1;
            }
            Lm = ll.cholesky(K);
        }
        let alpha = ll.solve_triangular(Lm, u.from_list(yc), true);
        let Lt = Lm.transpose();
        let alpha2 = ll.solve_triangular(Lt, alpha, false);
        self.X_train_ = u.clone_array(Xa);
        self.alpha_ = alpha2;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("GaussianProcessRegressor.predict", X);
        core.check_n_features("GaussianProcessRegressor.predict", self, Xa);
        let n = Xa.shape[0];
        let m = self.X_train_.shape[0];
        let Ks = gp_kernel_matrix(Xa, self.X_train_, self.kernel_, self.length_scale_);
        let out = list();
        let i = 0;
        while i < n {
            let s = self.y_mean_;
            let j = 0;
            while j < m {
                s += Ks.data[i * m + j] * self.alpha_.data[j];
                j += 1;
            }
            out.push(s);
            i += 1;
        }
        return u.from_list(out);
    }

    /// Posterior standard deviation per sample.
    public fn predict_std(self, X) {
        let Xa = core.check_X("GaussianProcessRegressor.predict_std", X);
        let n = Xa.shape[0];
        let m = self.X_train_.shape[0];
        let K = gp_kernel_matrix(self.X_train_, self.X_train_, self.kernel_, self.length_scale_);
        let i0 = 0;
        while i0 < m {
            K.data[i0 * m + i0] += self.noise_;
            i0 += 1;
        }
        let L = ll.cholesky(K);
        let Ks = gp_kernel_matrix(Xa, self.X_train_, self.kernel_, self.length_scale_);
        let out = list();
        let i = 0;
        while i < n {
            // v = L^-1 k*
            let krow = list();
            let j = 0;
            while j < m {
                krow.push(Ks.data[i * m + j]);
                j += 1;
            }
            let v = ll.solve_triangular(L, u.from_list(krow), true);
            let vv = 0.0;
            j = 0;
            while j < m {
                vv += v.data[j] * v.data[j];
                j += 1;
            }
            let kv = Ks.data[i * m + i];
            let var = kv - vv;
            if var < 0.0 {
                var = 0.0;
            }
            out.push(sqrt(var));
            i += 1;
        }
        return u.from_list(out);
    }

    public fn clone(self) {
        return self._inherit_params(new GaussianProcessRegressor());
    }
}

/// Stationary kernel between two matrices, scaled by length_scale.
fn gp_kernel_matrix(A, B, kind: string, ls: float) {
    let _ = kind;
    let n = A.shape[0];
    let da = A.shape[1];
    let m = B.shape[0];
    let out = list();
    let i = 0;
    while i < n {
        let arow = u.row_list(A, i, da);
        let j = 0;
        while j < m {
            let brow = u.row_list(B, j, da);
            let sq = 0.0;
            let c = 0;
            while c < da {
                let dv = (arow[c] - brow[c]) / ls;
                sq += dv * dv;
                c += 1;
            }
            out.push(exp(0.0 - 0.5 * sq));
            j += 1;
        }
        i += 1;
    }
    return matrix_from(out, n, m);
}

/// Log marginal likelihood of the GP (used to pick the length scale).
fn gp_log_marginal(X, yc: list, kind: string, ls: float, noise: float) -> float {
    let n = X.shape[0];
    let K = gp_kernel_matrix(X, X, kind, ls);
    let i = 0;
    while i < n {
        K.data[i * n + i] += noise;
        i += 1;
    }
    let Lm = null;
    try {
        Lm = ll.cholesky(K);
    } catch (_e) {
        return 0.0 - inf();
    }
    let alpha = ll.solve_triangular(Lm, u.from_list(yc), true);
    let Lt = Lm.transpose();
    let alpha2 = ll.solve_triangular(Lt, alpha, false);
    let quad = 0.0;
    i = 0;
    while i < n {
        quad += yc[i] * alpha2.data[i];
        i += 1;
    }
    let logdet = 0.0;
    i = 0;
    while i < n {
        logdet += ln(Lm.data[i * n + i]);
        i += 1;
    }
    return -0.5 * quad - logdet - 0.5 * float(n) * ln(6.283185307179586);
}

// ---------------------------------------------------------------------------
// phase-1 additions: RidgeCV and MultiOutputRegressor
// ---------------------------------------------------------------------------

/// Ridge with built-in alpha selection by k-fold cross-validation.
///
/// `alphas` (default: 10 log-spaced values from 1e-3 to 1e3) are each scored by
/// `cv`-fold cross-validated mean squared error; the alpha with the best mean
/// refits the full sample. The chosen alpha lands in `alpha_`, the per-alpha
/// mean NEGATIVE MSE in `cv_scores_` (higher is better, matching this
/// package's scorer convention).
///
/// Difference from sklearn, documented in algorithms.md: sklearn's default is
/// the efficient leave-one-out route; this class uses plain k-fold CV, which
/// costs `cv` ridge fits per candidate but shares the exact same machinery as
/// `Ridge`, so the fitted coefficients are identical for the chosen alpha.
public class RidgeCV extends BaseRegressor {
    /// The alpha chosen by cross-validation.
    public let alpha_: float;
    /// Mean negated MSE per candidate alpha, in `alphas` order.
    public let cv_scores_: list;

    fn new(alphas = null, fit_intercept: bool = true, cv: int = 5,
           random_state = null) {
        self._init_reg("RidgeCV");
        self._params = map(
            "alphas", alphas,
            "fit_intercept", fit_intercept,
            "cv", cv,
            "random_state", random_state
        );
        self.alpha_ = 0.0;
        self.cv_scores_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("RidgeCV.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let alphas = self._params["alphas"];
        if alphas == null {
            alphas = list();
            let i = 0;
            while i < 10 {
                alphas.push(u.pow_scalar(10.0, -3.0 + float(i) * 6.0 / 9.0));
                i += 1;
            }
        }
        let cv = int(self._params["cv"]);
        if cv < 2 {
            throw "RidgeCV.fit: cv must be >= 2";
        }
        if len(alphas) == 0 {
            throw "RidgeCV.fit: alphas must be a non-empty list";
        }
        let folds = u.kfold_indices(n, cv, true,
                                    u.random_state(self._params["random_state"]));
        let scores = list();
        let best_a = alphas[0];
        let best_s = -1.0e18;
        let a = 0;
        while a < len(alphas) {
            let alpha = float(alphas[a]);
            if alpha <= 0.0 {
                throw "RidgeCV.fit: alphas must be positive, got " + string(alpha);
            }
            let total = 0.0;
            let cnt = 0;
            let f = 0;
            while f < len(folds) {
                let te = folds[f];
                let tr = list();
                let g = 0;
                while g < len(folds) {
                    if g != f {
                        let q = 0;
                        while q < len(folds[g]) {
                            tr.push(folds[g][q]);
                            q += 1;
                        }
                    }
                    g += 1;
                }
                let cand = Ridge(alpha, self._params["fit_intercept"]);
                let wtr = null;
                if sample_weight != null {
                    // sample_weight is a plain list
                    wtr = list();
                    let q = 0;
                    while q < len(tr) {
                        wtr.push(sample_weight[tr[q]]);
                        q += 1;
                    }
                }
                cand.fit(u.take_rows(Xa, tr), u.from_list(labels_at(ya, tr)),
                         wtr);
                let p = cand.predict(u.take_rows(Xa, te));
                let q = 0;
                while q < len(te) {
                    let dv = p.data[q] - ya.data[te[q]];
                    total += dv * dv;
                    q += 1;
                }
                cnt += len(te);
                f += 1;
            }
            let s = -u.safe_div(total, float(cnt));
            scores.push(s);
            if s > best_s {
                best_s = s;
                best_a = alpha;
            }
            a += 1;
        }
        let final = Ridge(best_a, self._params["fit_intercept"]);
        final.fit(Xa, ya, sample_weight);
        self.coef_ = final.coef_;
        self.intercept_ = final.intercept_;
        self.alpha_ = best_a;
        self.cv_scores_ = scores;
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("RidgeCV.predict", X);
        core.check_n_features("RidgeCV.predict", self, Xa);
        return linear_predict(Xa, self.coef_, self.intercept_, false);
    }

    public fn clone(self) {
        return self._inherit_params(new RidgeCV());
    }
}

/// Values of a 1-D NDArray at the given row indices (local helper).
fn labels_at(a, idx: list) -> list {
    let out = list();
    let i = 0;
    while i < len(idx) {
        out.push(a.data[idx[i]]);
        i += 1;
    }
    return out;
}

/// Runs one regressor per target column of a (n, k) response matrix.
///
/// The mirror of `MultiOutputClassifier`: `y` may be a 2-D NDArray (rows are
/// samples, columns are outputs) or a 1-D NDArray / list (treated as a single
/// output). Fitted clones land in `estimators_`; the output count in
/// `n_outputs_`.
public class MultiOutputRegressor extends BaseRegressor {
    /// One fitted clone of the base estimator per output column.
    public let estimators_: list;
    /// Number of output columns seen during fit.
    public let n_outputs_: int;

    fn new(estimator = null) {
        self._init_reg("MultiOutputRegressor");
        self._params = map("estimator", estimator);
        self.estimators_ = list();
        self.n_outputs_ = 0;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let Xa = core.check_X("MultiOutputRegressor.fit", X);
        if y == null {
            throw "MultiOutputRegressor.fit: y is required";
        }
        let Y = core.to_2d(y, "MultiOutputRegressor.fit");
        if Y.shape[0] != Xa.shape[0] {
            throw "MultiOutputRegressor.fit: X and y have different sample counts";
        }
        let base = self._params["estimator"];
        if base == null {
            throw "MultiOutputRegressor.fit: estimator is required (e.g. Ridge(1.0))";
        }
        let n_out = Y.shape[1];
        let n = Y.shape[0];
        let models = list();
        let c = 0;
        while c < n_out {
            let col = list();
            let i = 0;
            while i < n {
                col.push(Y.data[i * n_out + c]);
                i += 1;
            }
            let m = base.clone();
            m.fit(Xa, u.from_list(col), sample_weight);
            models.push(m);
            c += 1;
        }
        self.estimators_ = models;
        self.n_outputs_ = n_out;
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    /// (n, k) predictions — column c comes from `estimators_[c]`.
    public fn predict(self, X) {
        let Xa = core.check_X("MultiOutputRegressor.predict", X);
        core.check_n_features("MultiOutputRegressor.predict", self, Xa);
        let n = Xa.shape[0];
        let k = len(self.estimators_);
        let res = list();
        let c = 0;
        while c < k {
            let p = self.estimators_[c].predict(Xa);
            let i = 0;
            while i < n {
                res.push(p.data[i]);
                i += 1;
            }
            c += 1;
        }
        // column-major pushes above -> transpose into row-major (n, k)
        let out = list();
        let r = 0;
        while r < n {
            let c2 = 0;
            while c2 < k {
                out.push(res[c2 * n + r]);
                c2 += 1;
            }
            r += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    /// Mean R^2 across output columns.
    public fn score(self, X, y) -> float {
        let Y = core.to_2d(y, "MultiOutputRegressor.score");
        let P = self.predict(X);
        let n = Y.shape[0];
        let k = Y.shape[1];
        let acc = 0.0;
        let c = 0;
        while c < k {
            // per-column R^2
            let sse = 0.0;
            let mean = 0.0;
            let i = 0;
            while i < n {
                let dv = P.data[i * k + c] - Y.data[i * k + c];
                sse += dv * dv;
                mean += Y.data[i * k + c];
                i += 1;
            }
            mean = u.safe_div(mean, float(n));
            let sst = 0.0;
            i = 0;
            while i < n {
                let dv = Y.data[i * k + c] - mean;
                sst += dv * dv;
                i += 1;
            }
            acc += 1.0 - u.safe_div(sse, sst);
            c += 1;
        }
        return acc / float(k);
    }

    public fn clone(self) {
        return self._inherit_params(new MultiOutputRegressor());
    }
}

// ---------------------------------------------------------------------------
// phase-2 additions: CV-tuned lasso/elastic-net and isotonic regression
// ---------------------------------------------------------------------------

/// Default alpha path for the CV-tuned linear models: ten values log-spaced
/// from `alpha_max * 1e-3` to `alpha_max`, where
/// `alpha_max = max_j |x_jᵀy| / n` is the smallest alpha that zeroes every
/// coefficient (the standard lasso path start).
fn cv_alpha_path(X, y: list, count: int) -> list {
    let n = X.shape[0];
    let d = X.shape[1];
    let best = 0.0;
    let j = 0;
    while j < d {
        let s = 0.0;
        let i = 0;
        while i < n {
            s += X.data[i * d + j] * y[i];
            i += 1;
        }
        let a = abs(s) / float(n);
        if a > best {
            best = a;
        }
        j += 1;
    }
    if best <= 0.0 {
        best = 1.0;
    }
    let lo = best * 1.0e-3;
    if lo < 1.0e-8 {
        lo = 1.0e-8;
    }
    let out = list();
    let i = 0;
    while i < count {
        // log-spaced lo .. best
        let t = float(i) / float(count - 1);
        out.push(lo * pow_scalar_local(best / lo, t));
        i += 1;
    }
    return out;
}

/// Local exponentiation (utils' version is u.pow_scalar; kept here so the
/// helper reads standalone).
fn pow_scalar_local(base: float, e: float) -> float {
    return u.pow_scalar(base, e);
}

/// K-fold mean squared error of one coordinate-descent fit. Returns the mean
/// MSE over held-out rows.
fn cv_mse_l1(X, y: list, w: list, alpha: float, l1_ratio: float,
             max_iter: int, tol: float, fit_intercept: bool,
             folds: list) -> float {
    let total = 0.0;
    let cnt = 0;
    let f = 0;
    while f < len(folds) {
        let te = folds[f];
        let tr = list();
        let g = 0;
        while g < len(folds) {
            if g != f {
                let q = 0;
                while q < len(folds[g]) {
                    tr.push(folds[g][q]);
                    q += 1;
                }
            }
            g += 1;
        }
        let Xtr = u.take_rows(X, tr);
        let ytr = list();
        let wtr = list();
        let q2 = 0;
        while q2 < len(tr) {
            ytr.push(y[tr[q2]]);
            wtr.push(w[tr[q2]]);
            q2 += 1;
        }
        let res = coord_descent_fit(Xtr, ytr, wtr, alpha, l1_ratio,
                                    max_iter, tol, fit_intercept);
        let coef = res["coef"];
        let ic = res["intercept"];
        let d = X.shape[1];
        let q3 = 0;
        while q3 < len(te) {
            let r = te[q3];
            let pred = ic;
            let c = 0;
            while c < d {
                pred += coef[c] * X.data[r * d + c];
                c += 1;
            }
            let dv = pred - y[r];
            total += dv * dv;
            q3 += 1;
        }
        cnt += len(te);
        f += 1;
    }
    return u.safe_div(total, float(cnt));
}

/// Lasso with alpha selected by k-fold cross-validation.
///
/// Each candidate alpha runs `cv` coordinate-descent fits (one per fold); the
/// winner refits the full sample. `alpha_` holds the choice, `cv_scores_` the
/// per-alpha mean NEGATIVE MSE (higher is better). Default path: ten values
/// log-spaced from `alpha_max * 1e-3` to `alpha_max`.
///
/// Difference from sklearn, documented in algorithms.md: the path is
/// re-solved from scratch at each alpha (no warm starts), and there is a
/// single penalty family — sklearn additionally cross-validates `l1_ratio`
/// in `ElasticNetCV`.
public class LassoCV extends BaseRegressor {
    /// The alpha chosen by cross-validation.
    public let alpha_: float;
    /// Mean negated MSE per candidate alpha, in path order.
    public let cv_scores_: list;

    fn new(alphas = null, fit_intercept: bool = true, max_iter: int = 1000,
           tol: float = 1.0e-4, cv: int = 5, random_state = null) {
        self._init_reg("LassoCV");
        self._params = map(
            "alphas", alphas,
            "fit_intercept", fit_intercept,
            "max_iter", max_iter,
            "tol", tol,
            "cv", cv,
            "random_state", random_state
        );
        self.alpha_ = 0.0;
        self.cv_scores_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("LassoCV.fit", X, y);
        let Xa = d0["X"];
        let n = Xa.shape[0];
        let yv = list_of(d0["y"]);
        let w = core.weights_or_ones("LassoCV.fit", sample_weight, n);
        let cv = int(self._params["cv"]);
        if cv < 2 {
            throw "LassoCV.fit: cv must be >= 2";
        }
        let alphas = self._params["alphas"];
        if alphas == null {
            alphas = cv_alpha_path(Xa, yv, 10);
        }
        let folds = u.kfold_indices(n, cv, true,
                                    u.random_state(self._params["random_state"]));
        let scores = list();
        let best_a = float(alphas[0]);
        let best_s = -1.0e18;
        let a = 0;
        while a < len(alphas) {
            let alpha = float(alphas[a]);
            if alpha <= 0.0 {
                throw "LassoCV.fit: alphas must be positive, got " + string(alpha);
            }
            let mse = cv_mse_l1(Xa, yv, w, alpha, 1.0,
                                int(self._params["max_iter"]), float(self._params["tol"]),
                                self._params["fit_intercept"], folds);
            let s = -mse;
            scores.push(s);
            if s > best_s {
                best_s = s;
                best_a = alpha;
            }
            a += 1;
        }
        let res = coord_descent_fit(Xa, yv, w, best_a, 1.0,
                                    int(self._params["max_iter"]), float(self._params["tol"]),
                                    self._params["fit_intercept"]);
        self.coef_ = res["coef"];
        self.intercept_ = res["intercept"];
        self.n_iter_ = res["n_iter"];
        self.converged_ = res["converged"];
        self.alpha_ = best_a;
        self.cv_scores_ = scores;
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("LassoCV.predict", X);
        core.check_n_features("LassoCV.predict", self, Xa);
        return linear_predict(Xa, self.coef_, self.intercept_, false);
    }

    public fn clone(self) {
        return self._inherit_params(new LassoCV());
    }
}

/// Elastic net with alpha selected by k-fold cross-validation at a fixed
/// `l1_ratio` (sklearn's `ElasticNetCV` searches ratios too — the difference
/// is documented in algorithms.md).
public class ElasticNetCV extends BaseRegressor {
    /// The alpha chosen by cross-validation.
    public let alpha_: float;
    /// Mean negated MSE per candidate alpha, in path order.
    public let cv_scores_: list;

    fn new(alphas = null, l1_ratio: float = 0.5, fit_intercept: bool = true,
           max_iter: int = 1000, tol: float = 1.0e-4, cv: int = 5,
           random_state = null) {
        self._init_reg("ElasticNetCV");
        self._params = map(
            "alphas", alphas,
            "l1_ratio", l1_ratio,
            "fit_intercept", fit_intercept,
            "max_iter", max_iter,
            "tol", tol,
            "cv", cv,
            "random_state", random_state
        );
        self.alpha_ = 0.0;
        self.cv_scores_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("ElasticNetCV.fit", X, y);
        let Xa = d0["X"];
        let n = Xa.shape[0];
        let yv = list_of(d0["y"]);
        let w = core.weights_or_ones("ElasticNetCV.fit", sample_weight, n);
        let cv = int(self._params["cv"]);
        if cv < 2 {
            throw "ElasticNetCV.fit: cv must be >= 2";
        }
        let ratio = float(self._params["l1_ratio"]);
        if ratio < 0.0 or ratio > 1.0 {
            throw "ElasticNetCV.fit: l1_ratio must be in [0, 1]";
        }
        let alphas = self._params["alphas"];
        if alphas == null {
            alphas = cv_alpha_path(Xa, yv, 10);
        }
        let folds = u.kfold_indices(n, cv, true,
                                    u.random_state(self._params["random_state"]));
        let scores = list();
        let best_a = float(alphas[0]);
        let best_s = -1.0e18;
        let a = 0;
        while a < len(alphas) {
            let alpha = float(alphas[a]);
            if alpha <= 0.0 {
                throw "ElasticNetCV.fit: alphas must be positive, got " + string(alpha);
            }
            let mse = cv_mse_l1(Xa, yv, w, alpha, ratio,
                                int(self._params["max_iter"]), float(self._params["tol"]),
                                self._params["fit_intercept"], folds);
            let s = -mse;
            scores.push(s);
            if s > best_s {
                best_s = s;
                best_a = alpha;
            }
            a += 1;
        }
        let res = coord_descent_fit(Xa, yv, w, best_a, ratio,
                                    int(self._params["max_iter"]), float(self._params["tol"]),
                                    self._params["fit_intercept"]);
        self.coef_ = res["coef"];
        self.intercept_ = res["intercept"];
        self.n_iter_ = res["n_iter"];
        self.converged_ = res["converged"];
        self.alpha_ = best_a;
        self.cv_scores_ = scores;
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("ElasticNetCV.predict", X);
        core.check_n_features("ElasticNetCV.predict", self, Xa);
        return linear_predict(Xa, self.coef_, self.intercept_, false);
    }

    public fn clone(self) {
        return self._inherit_params(new ElasticNetCV());
    }
}

/// Isotonic (monotone) regression by pool-adjacent-violators.
///
/// Fits a non-decreasing (or non-increasing) step function to `(X, y)` by
/// merging adjacent blocks whose means violate the constraint, then
/// interpolating linearly between block means at predict time. **Exact** for
/// the L2 isotonic problem — PAVA computes the unique minimiser, no
/// approximation. Weights are supported (`sample_weight`).
///
/// `out_of_bounds` controls behaviour outside the fitted X range: `"clip"`
/// (default, sklearn's default) repeats the end values; `"nan"` returns NaN.
/// `y_min` / `y_max` clamp the fitted values, which is what calibration wants
/// (probabilities in [0, 1]).
public class IsotonicRegression extends BaseRegressor {
    /// Block thresholds (means of the X values inside each block), increasing.
    public let X_thresholds_: list;
    /// Fitted block values (monotone by construction).
    public let y_thresholds_: list;

    fn new(increasing: bool = true, out_of_bounds: string = "clip",
           y_min = null, y_max = null) {
        self._init_reg("IsotonicRegression");
        self._params = map(
            "increasing", increasing,
            "out_of_bounds", out_of_bounds,
            "y_min", y_min,
            "y_max", y_max
        );
        self.X_thresholds_ = list();
        self.y_thresholds_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("IsotonicRegression.fit", X, y);
        let Xa = d0["X"];
        let n = Xa.shape[0];
        if Xa.shape[1] != 1 {
            throw "IsotonicRegression.fit: X must be 1-D (a single feature)";
        }
        let ya = d0["y"];
        let w = core.weights_or_ones("IsotonicRegression.fit", sample_weight, n);
        // sort by x
        let xs = list();
        let i = 0;
        while i < n {
            xs.push(Xa.data[i]);
            i += 1;
        }
        let order = u.argsort_floats(xs, false);
        // blocks: weight, weighted y mean, weighted x mean
        let bw = list();
        let by = list();
        let bx = list();
        let sign = 1.0;
        if not self._params["increasing"] {
            sign = -1.0;
        }
        i = 0;
        while i < len(order) {
            let r = order[i];
            let wi = w[r];
            if wi <= 0.0 {
                i += 1;
                continue;
            }
            let yi = sign * ya.data[r];
            let xi = Xa.data[r];
            // append a block
            bw.push(wi);
            by.push(yi);
            bx.push(xi);
            // merge while the last two violate monotonicity
            while len(by) >= 2 {
                let k = len(by) - 1;
                if by[k] >= by[k - 1] {
                    break;
                }
                let wsum = bw[k] + bw[k - 1];
                let ymean = (bw[k] * by[k] + bw[k - 1] * by[k - 1]) / wsum;
                let xmean = (bw[k] * bx[k] + bw[k - 1] * bx[k - 1]) / wsum;
                bw[k - 1] = wsum;
                by[k - 1] = ymean;
                bx[k - 1] = xmean;
                bw.pop();
                by.pop();
                bx.pop();
            }
            i += 1;
        }
        // collapse duplicate thresholds (keep the last value at a repeated x)
        let tx = list();
        let ty = list();
        i = 0;
        while i < len(bx) {
            let v = sign * by[i];
            if len(tx) > 0 and abs(tx[len(tx) - 1] - bx[i]) < 1.0e-12 {
                ty[len(ty) - 1] = v;
            } else {
                tx.push(bx[i]);
                ty.push(v);
            }
            i += 1;
        }
        // clamp
        let ymin = self._params["y_min"];
        let ymax = self._params["y_max"];
        i = 0;
        while i < len(ty) {
            if ymin != null and ty[i] < ymin {
                ty[i] = ymin;
            }
            if ymax != null and ty[i] > ymax {
                ty[i] = ymax;
            }
            i += 1;
        }
        self.X_thresholds_ = tx;
        self.y_thresholds_ = ty;
        self.n_features_in_ = 1;
        self._fitted = true;
        return self;
    }

    /// Linear interpolation between block means, clipped outside the range.
    public fn predict(self, X) {
        let Xa = core.check_X("IsotonicRegression.predict", X);
        core.check_n_features("IsotonicRegression.predict", self, Xa);
        let tx = self.X_thresholds_;
        let ty = self.y_thresholds_;
        let k = len(tx);
        if k == 0 {
            throw "IsotonicRegression.predict: model is not fitted";
        }
        let n = Xa.shape[0];
        let out = list();
        let nan_mode = self._params["out_of_bounds"] == "nan";
        let i = 0;
        while i < n {
            let v = Xa.data[i];
            if v <= tx[0] {
                if nan_mode and v < tx[0] {
                    out.push(nan());
                } else {
                    out.push(ty[0]);
                }
            } else {
                if v >= tx[k - 1] {
                    if nan_mode and v > tx[k - 1] {
                        out.push(nan());
                    } else {
                        out.push(ty[k - 1]);
                    }
                } else {
                    // binary search for the bracketing interval
                    let lo = 0;
                    let hi = k - 1;
                    while hi - lo > 1 {
                        let mid = (lo + hi) / 2;
                        if tx[mid] <= v {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    let span = tx[hi] - tx[lo];
                    if span <= 0.0 {
                        out.push(ty[lo]);
                    } else {
                        let t = (v - tx[lo]) / span;
                        out.push(ty[lo] + t * (ty[hi] - ty[lo]));
                    }
                }
            }
            i += 1;
        }
        return u.from_list(out);
    }

    public fn clone(self) {
        return self._inherit_params(new IsotonicRegression());
    }
}

// ---------------------------------------------------------------------------
// phase-2 additions: GLMs on the log link (Poisson / Gamma / Tweedie)
// ---------------------------------------------------------------------------

/// Tweedie deviance for power p, vectorised over the data.
fn tweedie_deviance(y: list, mu: list, p: float) -> float {
    let s = 0.0;
    let i = 0;
    while i < len(y) {
        let yi = y[i];
        let mi = mu[i];
        if mi <= 0.0 {
            throw "glm: predicted mean must be strictly positive";
        }
        if p == 1.0 {
            // Poisson
            let term = 0.0;
            if yi > 0.0 {
                term = yi * ln(yi / mi);
            }
            s += 2.0 * (term - (yi - mi));
        } else {
            if p == 2.0 {
                // Gamma
                if yi <= 0.0 {
                    throw "glm: Gamma responses must be strictly positive";
                }
                s += 2.0 * (-ln(yi / mi) + (yi - mi) / mi);
            } else {
                if yi < 0.0 {
                    throw "glm: responses must be non-negative";
                }
                // general 1 < p < 2 (or p outside [1,2] — the formula holds)
                let t1 = 0.0;
                if yi > 0.0 {
                    t1 = pow_scalar_local(yi, 2.0 - p) / ((1.0 - p) * (2.0 - p));
                }
                let t2 = 0.0;
                if yi > 0.0 {
                    t2 = yi * pow_scalar_local(mi, 1.0 - p) / (1.0 - p);
                }
                let t3 = pow_scalar_local(mi, 2.0 - p) / (2.0 - p);
                s += 2.0 * (t1 - t2 + t3);
            }
        }
        i += 1;
    }
    return s;
}

/// IRLS for a GLM with log link and Tweedie variance power `p`:
///   Poisson = 1, Gamma = 2, 1 < p < 2 = compound Poisson-Gamma.
///
/// Each iteration solves a weighted ridge normal equation on the working
/// response `z = η + (y − μ)/μ^(p−1)` with weights `w·μ^(2−p)`; the L2
/// penalty `alpha` applies to the slopes only, never the intercept.
/// Convergence is measured on the deviance (relative change <= tol).
///
/// Returns map("coef", "intercept", "n_iter", "converged", "deviance").
public fn glm_irls_fit(X, y: list, w: list, alpha: float, power: float,
                       max_iter: int, tol: float, fit_intercept: bool) -> map {
    let n = X.shape[0];
    let d = X.shape[1];
    if alpha < 0.0 {
        throw "glm: alpha must be non-negative";
    }
    // design: ones column first when fitting an intercept
    let dp = d;
    if fit_intercept {
        dp = d + 1;
    }
    // start from a constant prediction: log of the weighted mean
    let sw = 0.0;
    let sy = 0.0;
    let i = 0;
    while i < n {
        sw += w[i];
        sy += w[i] * y[i];
        i += 1;
    }
    let ybar = u.safe_div(sy, sw);
    if ybar <= 0.0 {
        ybar = 1.0e-6;
    }
    let b = list();
    i = 0;
    while i < dp {
        b.push(0.0);
        i += 1;
    }
    if fit_intercept {
        b[0] = ln(ybar);
    }
    let prev_dev = -1.0;
    let dev = 0.0;
    let converged = false;
    let iter = 0;
    while iter < max_iter {
        // eta, mu
        let eta = list();
        let mu = list();
        i = 0;
        while i < n {
            let e = 0.0;
            if fit_intercept {
                e = b[0];
            }
            let c = 0;
            while c < d {
                e += b[c + dp - d] * X.data[i * d + c];
                c += 1;
            }
            // clamp the linear predictor: exp overflows past ~709
            if e > 30.0 {
                e = 30.0;
            }
            if e < -30.0 {
                e = -30.0;
            }
            eta.push(e);
            mu.push(exp(e));
            i += 1;
        }
        dev = tweedie_deviance(y, mu, power);
        if prev_dev >= 0.0 {
            let denom = prev_dev;
            if denom < 1.0e-12 {
                denom = 1.0e-12;
            }
            if abs(prev_dev - dev) / denom <= tol {
                converged = true;
                break;
            }
        }
        prev_dev = dev;
        // working response and weights
        let z = list();
        let W = list();
        i = 0;
        while i < n {
            let m = mu[i];
            let v = pow_scalar_local(m, 2.0 - power);
            let zz = eta[i] + (y[i] - m) / pow_scalar_local(m, power - 1.0);
            z.push(zz);
            W.push(w[i] * v);
            i += 1;
        }
        // weighted normal equations  (Xwᵀ W Xw + alpha I) b = Xwᵀ W z
        let A = list();
        let rhs = list();
        i = 0;
        while i < dp * dp {
            A.push(0.0);
            i += 1;
        }
        i = 0;
        while i < dp {
            rhs.push(0.0);
            i += 1;
        }
        let r = 0;
        while r < n {
            let wr = W[r];
            if wr > 0.0 {
                let zr = z[r];
                let c = 0;
                while c < dp {
                    let xc = 0.0;
                    if fit_intercept {
                        if c == 0 {
                            xc = 1.0;
                        } else {
                            xc = X.data[r * d + c - 1];
                        }
                    } else {
                        xc = X.data[r * d + c];
                    }
                    rhs[c] += wr * xc * zr;
                    let c2 = 0;
                    while c2 < dp {
                        let xc2 = 0.0;
                        if fit_intercept {
                            if c2 == 0 {
                                xc2 = 1.0;
                            } else {
                                xc2 = X.data[r * d + c2 - 1];
                            }
                        } else {
                            xc2 = X.data[r * d + c2];
                        }
                        A[c * dp + c2] += wr * xc * xc2;
                        c2 += 1;
                    }
                    c += 1;
                }
            }
            r += 1;
        }
        // ridge on slopes only
        let t = 0;
        while t < dp {
            if fit_intercept and t == 0 {
                A[t * dp + t] += 1.0e-9;
            } else {
                A[t * dp + t] += alpha;
            }
            t += 1;
        }
        let sol = null;
        try {
            sol = ll.solve(matrix_from(A, dp, dp), u.from_list(rhs));
        } catch (_e) {
            // numerically singular: nudge the diagonal and retry once
            let t2 = 0;
            while t2 < dp {
                A[t2 * dp + t2] += 1.0e-6;
                t2 += 1;
            }
            sol = ll.solve(matrix_from(A, dp, dp), u.from_list(rhs));
        }
        // step-halving line search on the deviance: IRLS for the log link
        // overshoots when a step sends mu far from y, so accept a step only
        // when it does not increase the deviance.
        let old_b = list();
        i = 0;
        while i < dp {
            old_b.push(b[i]);
            i += 1;
        }
        let step = 1.0;
        let accepted = false;
        let halvings = 0;
        while halvings < 25 and not accepted {
            let cand = list();
            i = 0;
            while i < dp {
                cand.push(old_b[i] + step * (sol.data[i] - old_b[i]));
                i += 1;
            }
            // deviance at the candidate
            let cmu = list();
            i = 0;
            while i < n {
                let e = 0.0;
                if fit_intercept {
                    e = cand[0];
                }
                let c = 0;
                while c < d {
                    e += cand[c + dp - d] * X.data[i * d + c];
                    c += 1;
                }
                if e > 30.0 {
                    e = 30.0;
                }
                if e < -30.0 {
                    e = -30.0;
                }
                cmu.push(exp(e));
                i += 1;
            }
            let cdev = tweedie_deviance(y, cmu, power);
            if cdev <= dev or step < 1.0e-6 {
                i = 0;
                while i < dp {
                    b[i] = cand[i];
                    i += 1;
                }
                accepted = true;
            } else {
                step = step * 0.5;
                halvings += 1;
            }
        }
        if not accepted {
            // no improving step exists: we are at the optimum within precision
            converged = true;
            break;
        }
        iter += 1;
    }
    // final deviance at the returned coefficients
    let eta2 = list();
    let mu2 = list();
    i = 0;
    while i < n {
        let e = 0.0;
        if fit_intercept {
            e = b[0];
        }
        let c = 0;
        while c < d {
            e += b[c + dp - d] * X.data[i * d + c];
            c += 1;
        }
        if e > 30.0 {
            e = 30.0;
        }
        if e < -30.0 {
            e = -30.0;
        }
        eta2.push(e);
        mu2.push(exp(e));
        i += 1;
    }
    dev = tweedie_deviance(y, mu2, power);
    let coefs = list();
    let ic = 0.0;
    i = 0;
    while i < d {
        if fit_intercept {
            coefs.push(b[i + 1]);
        } else {
            coefs.push(b[i]);
        }
        i += 1;
    }
    if fit_intercept {
        ic = b[0];
    }
    return map(
        "coef", coefs,
        "intercept", ic,
        "n_iter", iter + 1,
        "converged", converged,
        "deviance", dev,
        "null_deviance", null_deviance(y, w, power)
    );
}

/// Deviance of the intercept-only model (the null model) for D² scoring.
fn null_deviance(y: list, w: list, power: float) -> float {
    let sw = 0.0;
    let sy = 0.0;
    let i = 0;
    while i < len(y) {
        sw += w[i];
        sy += w[i] * y[i];
        i += 1;
    }
    let mean = u.safe_div(sy, sw);
    if mean <= 0.0 {
        mean = 1.0e-6;
    }
    let mu = list();
    i = 0;
    while i < len(y) {
        mu.push(mean);
        i += 1;
    }
    return tweedie_deviance(y, mu, power);
}

/// Shared body for the three GLM classes: fit + deviance-R² score + predict.
fn glm_predict_row(X, coef: list, intercept: float, r: int, d: int) -> float {
    let e = intercept;
    let c = 0;
    while c < d {
        e += coef[c] * X.data[r * d + c];
        c += 1;
    }
    if e > 30.0 {
        e = 30.0;
    }
    if e < -30.0 {
        e = -30.0;
    }
    return exp(e);
}

/// Poisson regression on the log link, fitted by IRLS (full MLE for this
/// family — the deviance is the Poisson deviance, no approximation).
///
/// `score` returns **D²** (1 − deviance(model)/deviance(null)), matching
/// sklearn's `PoissonRegressor.score`; other regressors in this package score
/// by R². Responses must be non-negative.
public class PoissonRegressor extends BaseRegressor {
    fn new(alpha: float = 1.0, max_iter: int = 100, tol: float = 1.0e-4,
           fit_intercept: bool = true) {
        self._init_reg("PoissonRegressor");
        self._params = map("alpha", alpha, "max_iter", max_iter,
                           "tol", tol, "fit_intercept", fit_intercept);
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("PoissonRegressor.fit", X, y);
        let Xa = d0["X"];
        let n = Xa.shape[0];
        let ya = d0["y"];
        let i = 0;
        while i < n {
            if ya.data[i] < 0.0 {
                throw "PoissonRegressor.fit: responses must be non-negative";
            }
            i += 1;
        }
        let w = core.weights_or_ones("PoissonRegressor.fit", sample_weight, n);
        let res = glm_irls_fit(Xa, list_of(ya), w,
                               float(self._params["alpha"]), 1.0,
                               int(self._params["max_iter"]), float(self._params["tol"]),
                               self._params["fit_intercept"]);
        self.coef_ = res["coef"];
        self.intercept_ = res["intercept"];
        self.n_iter_ = res["n_iter"];
        self.converged_ = res["converged"];
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("PoissonRegressor.predict", X);
        core.check_n_features("PoissonRegressor.predict", self, Xa);
        let d = Xa.shape[1];
        let out = list();
        let i = 0;
        while i < Xa.shape[0] {
            out.push(glm_predict_row(Xa, self.coef_, self.intercept_, i, d));
            i += 1;
        }
        return u.from_list(out);
    }

    public fn score(self, X, y) -> float {
        return glm_score(self, X, y, 1.0);
    }

    public fn clone(self) {
        return self._inherit_params(new PoissonRegressor());
    }
}

/// Gamma regression on the log link (IRLS, full MLE). Responses strictly
/// positive. `score` returns D².
public class GammaRegressor extends BaseRegressor {
    fn new(alpha: float = 1.0, max_iter: int = 100, tol: float = 1.0e-4,
           fit_intercept: bool = true) {
        self._init_reg("GammaRegressor");
        self._params = map("alpha", alpha, "max_iter", max_iter,
                           "tol", tol, "fit_intercept", fit_intercept);
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("GammaRegressor.fit", X, y);
        let Xa = d0["X"];
        let n = Xa.shape[0];
        let ya = d0["y"];
        let i = 0;
        while i < n {
            if ya.data[i] <= 0.0 {
                throw "GammaRegressor.fit: responses must be strictly positive";
            }
            i += 1;
        }
        let w = core.weights_or_ones("GammaRegressor.fit", sample_weight, n);
        let res = glm_irls_fit(Xa, list_of(ya), w,
                               float(self._params["alpha"]), 2.0,
                               int(self._params["max_iter"]), float(self._params["tol"]),
                               self._params["fit_intercept"]);
        self.coef_ = res["coef"];
        self.intercept_ = res["intercept"];
        self.n_iter_ = res["n_iter"];
        self.converged_ = res["converged"];
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("GammaRegressor.predict", X);
        core.check_n_features("GammaRegressor.predict", self, Xa);
        let d = Xa.shape[1];
        let out = list();
        let i = 0;
        while i < Xa.shape[0] {
            out.push(glm_predict_row(Xa, self.coef_, self.intercept_, i, d));
            i += 1;
        }
        return u.from_list(out);
    }

    public fn score(self, X, y) -> float {
        return glm_score(self, X, y, 2.0);
    }

    public fn clone(self) {
        return self._inherit_params(new GammaRegressor());
    }
}

/// Tweedie regression for 1 < power < 2 (compound Poisson-Gamma): a point
/// mass at zero plus a positive continuous part — the honest model for
/// insurance-style totals. IRLS with the Tweedie deviance; the unit-deviance
/// weights are exact for this variance function, so this is full MLE too.
public class TweedieRegressor extends BaseRegressor {
    fn new(power: float = 1.5, alpha: float = 1.0, max_iter: int = 100,
           tol: float = 1.0e-4, fit_intercept: bool = true) {
        self._init_reg("TweedieRegressor");
        self._params = map("power", power, "alpha", alpha, "max_iter", max_iter,
                           "tol", tol, "fit_intercept", fit_intercept);
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("TweedieRegressor.fit", X, y);
        let Xa = d0["X"];
        let n = Xa.shape[0];
        let ya = d0["y"];
        let power = float(self._params["power"]);
        if power <= 0.0 or power >= 2.0 {
            throw "TweedieRegressor.fit: power must be in (0, 2)";
        }
        let i = 0;
        while i < n {
            if ya.data[i] < 0.0 {
                throw "TweedieRegressor.fit: responses must be non-negative";
            }
            i += 1;
        }
        let w = core.weights_or_ones("TweedieRegressor.fit", sample_weight, n);
        let res = glm_irls_fit(Xa, list_of(ya), w,
                               float(self._params["alpha"]), power,
                               int(self._params["max_iter"]), float(self._params["tol"]),
                               self._params["fit_intercept"]);
        self.coef_ = res["coef"];
        self.intercept_ = res["intercept"];
        self.n_iter_ = res["n_iter"];
        self.converged_ = res["converged"];
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("TweedieRegressor.predict", X);
        core.check_n_features("TweedieRegressor.predict", self, Xa);
        let d = Xa.shape[1];
        let out = list();
        let i = 0;
        while i < Xa.shape[0] {
            out.push(glm_predict_row(Xa, self.coef_, self.intercept_, i, d));
            i += 1;
        }
        return u.from_list(out);
    }

    public fn score(self, X, y) -> float {
        return glm_score(self, X, y, float(self._params["power"]));
    }

    public fn clone(self) {
        return self._inherit_params(new TweedieRegressor());
    }
}

/// D² = 1 − deviance(model)/deviance(null) for a fitted GLM.
fn glm_score(est, X, y, power: float) -> float {
    let Xa = core.check_X("glm.score", X);
    let ya = core.to_1d(y, "glm.score");
    let n = Xa.shape[0];
    let pred = est.predict(Xa);
    let mu = list();
    let yv = list();
    let w = list();
    let i = 0;
    while i < n {
        mu.push(pred.data[i]);
        yv.push(ya.data[i]);
        w.push(1.0);
        i += 1;
    }
    let dev = tweedie_deviance(yv, mu, power);
    let nul = null_deviance(yv, w, power);
    if nul <= 0.0 {
        return 0.0;
    }
    return 1.0 - dev / nul;
}

// ---------------------------------------------------------------------------
// phase-4 addition: stepwise regression
// ---------------------------------------------------------------------------

/// Forward-selection (with optional backward elimination) linear regression.
///
/// Candidate model = OLS on the currently selected columns; the criterion is
/// AIC `n·ln(SSE/n) + 2(k+1)` or BIC `n·ln(SSE/n) + ln(n)·(k+1)` (k = number
/// of selected features, +1 for the intercept). Forward adds the column with
/// the lowest criterion while it improves; backward then drops any selected
/// column whose removal lowers the criterion, repeated until stable.
///
/// Honest note, documented in algorithms.md: the criterion is computed on the
/// training sample (no held-out split), and greedy search is not guaranteed to
/// find the globally best subset.
public class StepwiseRegressor extends BaseRegressor {
    /// Column indices of the selected features, in selection order.
    public let selected_features_: list;
    /// Criterion value of the final model.
    public let aic_: float;
    public let bic_: float;

    fn new(forward: bool = true, backward: bool = false, criterion: string = "aic",
           max_features = null) {
        self._init_reg("StepwiseRegressor");
        self._params = map(
            "forward", forward,
            "backward", backward,
            "criterion", criterion,
            "max_features", max_features
        );
        self.selected_features_ = list();
        self.aic_ = 0.0;
        self.bic_ = 0.0;
    }

    /// OLS on `cols` -> map("sse", "k", "coef", "intercept"). Throws when the
    /// design is singular (a dropped column was collinear with another).
    fn ols_on(self, Xa, ya: list, cols: list) -> map {
        let n = Xa.shape[0];
        let sub = u.take_cols(Xa, cols);
        let A = design_matrix(sub, true);
        let coefs = lstsq_coef(A, ya, null);
        let sse = 0.0;
        let i = 0;
        while i < n {
            let pred = coefs[0];
            let c = 0;
            while c < len(cols) {
                pred += coefs[c + 1] * sub.data[i * len(cols) + c];
                c += 1;
            }
            let dv = pred - ya[i];
            sse += dv * dv;
            i += 1;
        }
        return map("sse", sse, "k", len(cols), "coef", coefs);
    }

    fn criterion_of(self, sse: float, k: int, n: int) -> float {
        let crit = self._params["criterion"];
        let penalty = 0.0;
        if crit == "aic" {
            penalty = 2.0 * float(k + 1);
        } else if crit == "bic" {
            penalty = ln(float(n)) * float(k + 1);
        } else {
            throw "StepwiseRegressor.fit: criterion must be 'aic' or 'bic'";
        }
        let s = u.safe_div(sse, float(n));
        if s <= 0.0 {
            s = 1.0e-12;
        }
        return float(n) * ln(s) + penalty;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("StepwiseRegressor.fit", X, y);
        let Xa = d0["X"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let ya = list_of(d0["y"]);
        let crit = self._params["criterion"];
        if crit != "aic" and crit != "bic" {
            throw "StepwiseRegressor.fit: criterion must be 'aic' or 'bic'";
        }
        let cap = d;
        if self._params["max_features"] != null {
            cap = int(self._params["max_features"]);
            if cap < 1 {
                cap = 1;
            }
            if cap > d {
                cap = d;
            }
        }
        let selected = list();
        let in_model = map();
        if self._params["forward"] {
            let best_c = 1.0e18;
            let improved = true;
            while improved and len(selected) < cap {
                improved = false;
                best_c = 1.0e18;
                let best_col = -1;
                let c = 0;
                while c < d {
                    if not in_model.has(string(c)) {
                        let trial = list();
                        let g = 0;
                        while g < len(selected) {
                            trial.push(selected[g]);
                            g += 1;
                        }
                        trial.push(c);
                        let m = self.ols_on(Xa, ya, trial);
                        let val = self.criterion_of(m["sse"], m["k"], n);
                        if val < best_c {
                            best_c = val;
                            best_col = c;
                        }
                    }
                    c += 1;
                }
                if best_col >= 0 {
                    // accept only if it improves over the current model
                    let cur_c = 1.0e18;
                    if len(selected) > 0 {
                        let m0 = self.ols_on(Xa, ya, selected);
                        cur_c = self.criterion_of(m0["sse"], m0["k"], n);
                    }
                    if best_c < cur_c {
                        selected.push(best_col);
                        in_model[string(best_col)] = true;
                        improved = true;
                    }
                }
            }
            if len(selected) == 0 {
                // nothing improved over an empty model: fall back to the
                // single best column so the estimator is still usable
                let c = 0;
                let bc = 0;
                let bv = 1.0e18;
                while c < d {
                    let m = self.ols_on(Xa, ya, list(c));
                    let val = self.criterion_of(m["sse"], m["k"], n);
                    if val < bv {
                        bv = val;
                        bc = c;
                    }
                    c += 1;
                }
                selected.push(bc);
                in_model[string(bc)] = true;
            }
        } else {
            // no forward pass: start from the full model
            let c = 0;
            while c < d {
                selected.push(c);
                in_model[string(c)] = true;
                c += 1;
            }
        }
        if self._params["backward"] {
            let dropped = true;
            while dropped {
                dropped = false;
                if len(selected) <= 1 {
                    break;
                }
                let m0 = self.ols_on(Xa, ya, selected);
                let cur = self.criterion_of(m0["sse"], m0["k"], n);
                let best_drop = -1;
                let best_val = cur;
                let g = 0;
                while g < len(selected) {
                    let trial = list();
                    let q = 0;
                    while q < len(selected) {
                        if q != g {
                            trial.push(selected[q]);
                        }
                        q += 1;
                    }
                    let m1 = self.ols_on(Xa, ya, trial);
                    let val = self.criterion_of(m1["sse"], m1["k"], n);
                    if val < best_val {
                        best_val = val;
                        best_drop = g;
                    }
                    g += 1;
                }
                if best_drop >= 0 {
                    in_model.erase(string(selected[best_drop]));
                    selected.pop_at(best_drop);
                    dropped = true;
                }
            }
        }
        let final = self.ols_on(Xa, ya, selected);
        let coefs = final["coef"];
        let slope = list();
        let c2 = 1;
        while c2 < len(coefs) {
            slope.push(coefs[c2]);
            c2 += 1;
        }
        self.coef_ = slope;
        self.intercept_ = coefs[0];
        self.selected_features_ = selected;
        self.aic_ = self.criterion_of(final["sse"], final["k"], n);
        self.bic_ = self.criterion_of(final["sse"], final["k"], n);
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("StepwiseRegressor.predict", X);
        core.check_n_features("StepwiseRegressor.predict", self, Xa);
        let sub = u.take_cols(Xa, self.selected_features_);
        return linear_predict(sub, self.coef_, self.intercept_, false);
    }

    public fn clone(self) {
        return self._inherit_params(new StepwiseRegressor());
    }
}

// ---------------------------------------------------------------------------
// phase-4 addition: MLP regressor (sklearn-style wrapper over landlord nn)
// ---------------------------------------------------------------------------
//
// The layer-building/training helpers mirror the private ones in
// classification.mt. They are duplicated rather than shared because
// classification.mt already imports regression.mt — a reverse import would be
// circular.

/// A flat list as (n, 1) rows (local helper).
fn rows_of_col(xs: list) -> list {
    let rows = list();
    let i = 0;
    while i < len(xs) {
        rows.push(list(xs[i]));
        i += 1;
    }
    return rows;
}

/// Build the layer stack: hidden Dense + activations, then a raw 1-unit
/// output head (the MSE loss is applied on the logits directly).
fn mlp_build_layers(d: int, hidden: list, activation: string, out_dim: int, rng) -> map {
    let layers = list();
    let denses = list();
    let prev = d;
    let h = 0;
    while h < len(hidden) {
        let units = int(hidden[h]);
        if units < 1 {
            throw "MLP: hidden layer sizes must be >= 1";
        }
        let dense = Dense(prev, units, rng.randint(2147483647), "he");
        denses.push(dense);
        layers.push(dense);
        if activation == "relu" {
            layers.push(ReLU());
        } else if activation == "tanh" {
            layers.push(Tanh());
        } else if activation == "sigmoid" {
            layers.push(Sigmoid());
        } else {
            throw "MLP: activation must be 'relu', 'tanh' or 'sigmoid'";
        }
        prev = units;
        h += 1;
    }
    let out = Dense(prev, out_dim, rng.randint(2147483647), "he");
    denses.push(out);
    layers.push(out);
    return map("net", Sequential(layers), "denses", denses);
}

/// Collect [W0, b0, W1, b1, ...] from the Dense layers.
fn mlp_weights_of(denses: list) -> list {
    let out = list();
    let i = 0;
    while i < len(denses) {
        out.push(denses[i].W);
        out.push(denses[i].b);
        i += 1;
    }
    return out;
}

/// Rebuild the Dense layers from a saved weights list.
fn mlp_restore_net(d: int, hidden: list, activation: string, out_dim: int, weights: list) -> map {
    let fresh = mlp_build_layers(d, hidden, activation, out_dim, u.random_state(0));
    let denses = fresh["denses"];
    if len(weights) != 2 * len(denses) {
        throw "MLP set_state: weights list does not match the architecture";
    }
    let i = 0;
    while i < len(denses) {
        denses[i].W = weights[2 * i];
        denses[i].b = weights[2 * i + 1];
        i += 1;
    }
    return fresh;
}

/// One training step: forward, loss, backward, Adam step. Returns the loss.
fn mlp_train_batch(net, opt, Xb, targets, loss_fn) -> float {
    let pred = net.forward(Xb);
    let out = loss_fn(targets, pred);
    net.backward(out["grad"]);
    opt.step(net.params());
    return out["loss"];
}

/// Multilayer perceptron regressor trained with mini-batch Adam on the MSE
/// loss (linear output head). Mirrors `MLPClassifier` — the training loop
/// lives here because landlord's `nn` provides only forward/backward.
/// `sample_weight` is accepted and ignored (documented).
public class MLPRegressor extends BaseRegressor {
    public let n_iter_: int;
    public let train_loss_: float;
    public let history_: list;
    public let weights_: list;
    /// Live layer stack (rebuilt on load; never serialised directly).
    public let net_: any;

    fn new(hidden_layer_sizes = list(64), activation: string = "relu",
           solver: string = "adam", learning_rate_init: float = 0.001,
           max_iter: int = 200, batch_size: int = 32, tol: float = 1.0e-4,
           patience: int = 10, random_state = null) {
        self._init_reg("MLPRegressor");
        self._params = map(
            "hidden_layer_sizes", hidden_layer_sizes,
            "activation", activation,
            "solver", solver,
            "learning_rate_init", learning_rate_init,
            "max_iter", max_iter,
            "batch_size", batch_size,
            "tol", tol,
            "patience", patience,
            "random_state", random_state
        );
        self.n_iter_ = 0;
        self.train_loss_ = 0.0;
        self.history_ = list();
        self.weights_ = list();
        self.net_ = null;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("MLPRegressor.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let rng = u.random_state(self._params["random_state"]);
        let built = mlp_build_layers(d, self._params["hidden_layer_sizes"],
                                     self._params["activation"], 1, rng);
        let net = built["net"];
        let opt = Adam(net.params(), float(self._params["learning_rate_init"]));
        // targets as an (n, 1) array to match the (n, 1) logits
        let ycol = list();
        let i = 0;
        while i < n {
            ycol.push(ya.data[i]);
            i += 1;
        }
        let _targets = u.from_rows(rows_of_col(ycol), 1);
        let bs = int(self._params["batch_size"]);
        if bs < 1 {
            bs = n;
        }
        if bs > n {
            bs = n;
        }
        let max_iter = int(self._params["max_iter"]);
        let tol = float(self._params["tol"]);
        let patience = int(self._params["patience"]);
        let history = list();
        let prev_loss = 1.0e18;
        let stagnant = 0;
        let ep = 0;
        let final_loss = 0.0;
        while ep < max_iter {
            let order = rng.permutation(n);
            let loss_sum = 0.0;
            let seen = 0;
            let start = 0;
            while start < n {
                let bsz = bs;
                if start + bsz > n {
                    bsz = n - start;
                }
                let bidx = list();
                let q = 0;
                while q < bsz {
                    bidx.push(order[start + q]);
                    q += 1;
                }
                let Xb = u.take_rows(Xa, bidx);
                let tb_list = list();
                let w = 0;
                while w < bsz {
                    tb_list.push(ya.data[bidx[w]]);
                    w += 1;
                }
                let tb = u.from_rows(rows_of_col(tb_list), 1);
                loss_sum += mlp_train_batch(net, opt, Xb, tb, loss_mse) * float(bsz);
                seen += bsz;
                start += bsz;
            }
            let loss = u.safe_div(loss_sum, float(seen));
            history.push(loss);
            final_loss = loss;
            ep += 1;
            if abs(prev_loss - loss) < tol {
                stagnant += 1;
                if stagnant >= patience {
                    break;
                }
            } else {
                stagnant = 0;
            }
            prev_loss = loss;
        }
        self.net_ = net;
        self.weights_ = mlp_weights_of(built["denses"]);
        self.n_iter_ = ep;
        self.train_loss_ = final_loss;
        self.history_ = history;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("MLPRegressor.predict", X);
        core.check_n_features("MLPRegressor.predict", self, Xa);
        let logits = self.net_.forward(Xa);
        let out = list();
        let i = 0;
        while i < len(logits.data) {
            out.push(logits.data[i]);
            i += 1;
        }
        return u.from_list(out);
    }

    public fn get_state(self) -> map {
        return map("weights_", self.weights_,
                   "n_features_in_", self.n_features_in_,
                   "n_iter_", self.n_iter_,
                   "train_loss_", self.train_loss_,
                   "_fitted", self._fitted);
    }

    public fn set_state(self, m: map) {
        if m.has("weights_") {
            self.weights_ = m["weights_"];
        }
        if m.has("n_iter_") {
            self.n_iter_ = m["n_iter_"];
        }
        if m.has("train_loss_") {
            self.train_loss_ = m["train_loss_"];
        }
        if m.has("n_features_in_") {
            self.n_features_in_ = m["n_features_in_"];
        }
        if m.has("_fitted") {
            self._fitted = m["_fitted"];
        }
        if self._fitted and m.has("weights_") {
            let fresh = mlp_restore_net(self.n_features_in_,
                                        self._params["hidden_layer_sizes"],
                                        self._params["activation"], 1,
                                        self.weights_);
            self.net_ = fresh["net"];
        }
        return self;
    }

    public fn clone(self) {
        return self._inherit_params(new MLPRegressor());
    }
}
