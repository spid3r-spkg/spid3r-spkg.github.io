// core.mt — the estimator architecture shared by every algorithm in `ml`.
//
// The design mirrors scikit-learn's object protocol so that anything written
// against one estimator works with all of them:
//
//   let sc  = new StandardScaler();
//   let Xs  = sc.fit_transform(X, null);
//   let m   = new Ridge(1.0);
//   m.fit(Xs, y);
//   let yh  = m.predict(Xs);
//   println(string(m.score(Xs, y)));
//
// Conventions
//   * `X` is a 2-D array (n_samples x n_features). Plain nested lists are
//     accepted and converted automatically.
//   * `y` is a 1-D array. Regression targets are floats; classification
//     labels are numeric codes (use preprocessing.LabelEncoder for strings).
//   * Hyper-parameters live in `_params` so that `get_params` / `set_params` /
//     `clone` are uniform and reflection-free.
//   * Learned attributes use the sklearn trailing-underscore convention
//     (`coef_`, `classes_`, `n_features_in_`, ...) and are null until `fit`.
//   * Invalid input raises a descriptive error; it never silently produces
//     nonsense.
//
// Error handling: Spid3r's `throw` is used for programmer/data errors
// (the analogue of Python's ValueError). Algorithms that legitimately need to
// signal "did not converge" expose `n_iter_` / `converged_` instead.

import "landlord/lib" as ll;
import { NDArray } from "landlord/core";
import "utils" as u;

// ---------------------------------------------------------------------------
// input validation
// ---------------------------------------------------------------------------

/// Numeric feature matrix out of a landlord `DataFrame`, columns in
/// `col_names` order.
///
/// Non-numeric columns are rejected with a message naming the column, because
/// silently coercing strings to numbers is exactly the kind of bug the caller
/// must not be able to miss. Encode categoricals first.
public fn frame_to_2d(df, who: string) {
    let names = df.col_names;
    let n = df.row_count();
    let d = len(names);
    if n == 0 or d == 0 {
        throw who + ": DataFrame is empty";
    }
    let rows = df.row_values();
    let i = 0;
    while i < n {
        let c = 0;
        while c < d {
            let t = type_of(rows[i][c]);
            if t != "int" and t != "float" {
                throw who + ": column '" + names[c] + "' is not numeric (got " + t +
                    "); features are float-only, so map this column to float codes " +
                    "before fitting (see 'Categorical text' in README.md)";
            }
            c += 1;
        }
        i += 1;
    }
    return ll.array(rows, null);
}

/// The column names `X` carries, or null when it carries none.
///
/// A landlord `DataFrame` names its columns; every other accepted input is
/// anonymous, so callers use this to decide whether selectors may be strings.
public fn feature_names_from(X) {
    if type_of(X) == "DataFrame" {
        return X.col_names;
    }
    return null;
}

/// Record the column names a fit saw on the estimator itself.
///
/// Called at the top of every `fit`, so any estimator fitted from a landlord
/// `DataFrame` carries its `col_names` into `feature_names_in_` (and estimators
/// fitted from an anonymous array keep `null`). Keeping the write in one place
/// means the importance helpers can recover names without being told them.
public fn note_feature_names(est, X) {
    est.feature_names_in_ = feature_names_from(X);
    return est;
}

/// Seed for a warm_start continuation. Offsetting the seed keeps fresh
/// estimators from duplicating the ones already kept from an earlier fit.
public fn warm_seed(seed, offset: int) {
    if offset <= 0 {
        return seed;
    }
    if seed == null {
        return offset;
    }
    return int(seed) + offset;
}

/// True when `fit` should extend a previous fit instead of rebuilding it.
public fn should_warm_start(est, d: int) -> bool {
    if not est._params.has("warm_start") {
        return false;
    }
    if not est._params["warm_start"] {
        return false;
    }
    if not est._fitted {
        return false;
    }
    if est.n_features_in_ != d {
        return false;
    }
    return len(est.estimators_) > 0;
}

/// Convert anything array-like into a 2-D float NDArray.
///
/// Accepts an NDArray (1-D is promoted to a single column), a nested list, or
/// a landlord `DataFrame` (columns become features in `col_names` order).
public fn to_2d(X, who: string) {
    let a = X;
    if type_of(a) == "DataFrame" {
        a = frame_to_2d(a, who);
    }
    if not ll.is_array(a) {
        if type_of(a) != "list" {
            throw who + ": expected a 2-D array or a list of rows, got " + type_of(a);
        }
        if len(a) == 0 {
            return new NDArray(list(0, 0), list(), "float");
        }
        if type_of(a[0]) == "list" {
            a = ll.array(a, null);
        } else {
            // a flat list of scalars -> one column
            let rows = list();
            let i = 0;
            while i < len(a) {
                rows.push(list(a[i]));
                i += 1;
            }
            a = ll.array(rows, null);
        }
    }
    if len(a.shape) == 1 {
        a = a.reshape(list(a.shape[0], 1));
    }
    if len(a.shape) != 2 {
        throw who + ": X must be 2-D (samples x features), got shape " + ll.shape_str(a.shape);
    }
    return u.as_float(a);
}

/// Convert anything array-like into a 1-D float NDArray.
public fn to_1d(y, who: string) {
    let a = y;
    if not ll.is_array(a) {
        if type_of(a) != "list" {
            throw who + ": expected a 1-D array or list, got " + type_of(a);
        }
        a = ll.array(a, null);
    }
    if len(a.shape) == 2 {
        if a.shape[1] != 1 {
            throw who + ": y must be 1-D, got shape " + ll.shape_str(a.shape);
        }
        a = a.reshape(list(a.shape[0]));
    }
    if len(a.shape) != 1 {
        throw who + ": y must be 1-D, got shape " + ll.shape_str(a.shape);
    }
    return u.as_float(a);
}

/// True when `x` is a plain list whose first element is itself a list.
public fn is_row_list(x) -> bool {
    if type_of(x) != "list" {
        return false;
    }
    if len(x) == 0 {
        return false;
    }
    return type_of(x[0]) == "list";
}

/// Convert a probability input into an NDArray while preserving whether it is
/// 1-D (binary scores) or 2-D (per-class scores).
public fn to_proba(x, who: string) {
    if ll.is_array(x) {
        return u.as_float(x);
    }
    if is_row_list(x) {
        return to_2d(x, who);
    }
    return to_1d(x, who);
}

/// Validate X for a transformer / predictor: 2-D, non-empty, finite.
public fn check_X(who: string, X) {
    let a = to_2d(X, who);
    if a.shape[0] == 0 {
        throw who + ": X has zero samples";
    }
    if a.shape[1] == 0 {
        throw who + ": X has zero features";
    }
    check_finite(who, a, "X");
    return a;
}

/// Feature names for a matrix: the given list (validated) or the default
/// `f0 … f(d-1)`. Names are positional metadata — arrays stay numeric — so
/// only transformers that route or label columns consume them.
public fn resolve_feature_names(who: string, feature_names, d: int) -> list {
    if feature_names == null {
        let out = list();
        let i = 0;
        while i < d {
            out.push("f" + string(i));
            i += 1;
        }
        return out;
    }
    if type_of(feature_names) != "list" {
        throw who + ": feature_names must be a list of strings";
    }
    if len(feature_names) != d {
        throw who + ": feature_names has " + string(len(feature_names)) +
              " entries but X has " + string(d) + " columns";
    }
    let out = list();
    let i = 0;
    while i < len(feature_names) {
        out.push(string(feature_names[i]));
        i += 1;
    }
    return out;
}

/// Column index of `name` inside `names`; throws with the known names listed.
public fn column_index_of(who: string, names: list, name: string) -> int {
    let i = 0;
    while i < len(names) {
        if names[i] == name {
            return i;
        }
        i += 1;
    }
    throw who + ": no feature named '" + name + "' (known: " + string(names) + ")";
    return -1;
}

/// Resolve one selector (int, name, or a list mixing both) to column indices.
public fn resolve_selector(who: string, sel, names: list, d: int) -> list {
    if sel == null {
        let all = list();
        let k = 0;
        while k < d {
            all.push(k);
            k += 1;
        }
        return all;
    }
    if type_of(sel) == "list" {
        let out = list();
        let i = 0;
        while i < len(sel) {
            let v = sel[i];
            if type_of(v) == "string" {
                out.push(column_index_of(who, names, v));
            } else {
                out.push(int(v));
            }
            i += 1;
        }
        return out;
    }
    if type_of(sel) == "string" {
        return list(column_index_of(who, names, sel));
    }
    return list(int(sel));
}

/// Validate an (X, y) pair: matching lengths, finite values.
public fn check_Xy(who: string, X, y) {
    let a = check_X(who, X);
    let b = to_1d(y, who);
    if b.shape[0] != a.shape[0] {
        throw who + ": X has " + string(a.shape[0]) + " samples but y has " + string(b.shape[0]);
    }
    check_finite(who, b, "y");
    return map("X", a, "y", b);
}

/// Throw when an array contains NaN or +-inf, naming how many were found.
public fn check_finite(who: string, a, label: string) {
    let bad = 0;
    let first = -1;
    let i = 0;
    while i < len(a.data) {
        if not u.is_finite(a.data[i]) {
            bad += 1;
            if first < 0 {
                first = i;
            }
        }
        i += 1;
    }
    if bad > 0 {
        throw who + ": " + label + " contains " + string(bad) + " non-finite value(s) (first at flat index " +
            string(first) + "); impute or drop them first";
    }
}

/// Count NaN entries (used by the imputers, which *must* accept them).
public fn count_nan(a) -> int {
    let c = 0;
    let i = 0;
    while i < len(a.data) {
        let v = a.data[i];
        if v != v {
            c += 1;
        }
        i += 1;
    }
    return c;
}

/// Validate sample weights: 1-D, positive, matching n_samples.
public fn check_weights(who: string, w, n: int) -> list {
    if w == null {
        return null;
    }
    let arr = to_1d(w, who);
    if arr.shape[0] != n {
        throw who + ": sample_weight has " + string(arr.shape[0]) + " entries, expected " + string(n);
    }
    let out = list();
    let i = 0;
    while i < n {
        let v = arr.data[i];
        if not u.is_finite(v) or v < 0.0 {
            throw who + ": sample_weight must be finite and non-negative (index " + string(i) + ")";
        }
        out.push(v);
        i += 1;
    }
    return out;
}

/// Default per-sample weights (all ones).
public fn unit_weights(n: int) -> list {
    let out = list();
    let i = 0;
    while i < n {
        out.push(1.0);
        i += 1;
    }
    return out;
}

/// Resolve `sample_weight` into a plain list of length n.
public fn weights_or_ones(who: string, w, n: int) -> list {
    let checked = check_weights(who, w, n);
    if checked == null {
        return unit_weights(n);
    }
    return checked;
}

/// Check that a fitted estimator saw the same number of features.
public fn check_n_features(who: string, est, X) {
    if not est.is_fitted() {
        throw who + ": estimator is not fitted yet — call fit() first";
    }
    let expected = est.n_features_in_;
    if expected > 0 and X.shape[1] != expected {
        throw who + ": X has " + string(X.shape[1]) + " features, but the model was fitted with " +
            string(expected);
    }
}

// ---------------------------------------------------------------------------
// BaseEstimator
// ---------------------------------------------------------------------------

public class BaseEstimator {
    /// Hyper-parameters (the single source of truth for get/set_params).
    public let _params: map;
    /// True once fit() has completed successfully.
    public let _fitted: bool;
    /// Number of features seen during fit.
    public let n_features_in_: int;
    /// Free-form metadata (timings, iteration counts, notes).
    public let _meta: map;
    /// Class tag used in error messages and serialization.
    public let _kind: string;
    /// Estimator family: "regressor", "classifier", "clusterer", "transformer",
    /// "outlier_detector", or "estimator". `_kind` holds the *class name*
    /// ("Ridge"), which is what persistence needs; the family is what default
    /// scoring and family-level dispatch need. Keeping them apart avoids
    /// comparing a class name against a family string.
    public let _family: string;
    /// Iterations actually run by the last fit (0 when not applicable).
    public let n_iter_: int;
    /// Whether the last fit met its convergence criterion.
    public let converged_: bool;

    // --- standard fitted attributes -------------------------------------------
    // Declared here (as `any`) so that the generic `get_state` / `set_state`
    // pair below can read and write them for *every* estimator.  Concrete
    // classes still declare their own typed copies; Spid3r resolves a field by
    // name per instance, so the two declarations share one slot.
    public let X_fit_: any;
    public let X_train_: any;
    public let affinity_matrix_: any;
    public let aic_: any;
    public let alpha_: any;
    public let ar_: any;
    public let b_: any;
    public let base_: any;
    public let best_estimator_: any;
    public let best_index_: any;
    public let best_params_: any;
    public let best_score_: any;
    public let beta_: any;
    public let bic_: any;
    public let bin_edges_: any;
    public let blend_features_: any;
    public let calibrators_: any;
    public let categories_: any;
    public let category_count_: any;
    public let center_: any;
    public let class_log_prior_: any;
    public let class_prior_: any;
    public let classes_: any;
    public let cluster_centers_: any;
    public let cluster_centers_indices_: any;
    public let cluster_sizes_: any;
    public let code_maps_: any;
    public let coef_: any;
    public let components_: any;
    public let core_distances_: any;
    public let core_sample_indices_: any;
    public let covariance_: any;
    public let covariances_: any;
    public let cv_results_: any;
    public let cv_scores_: any;
    public let data_max_: any;
    public let data_min_: any;
    public let decision_scores_: any;
    public let depth_: any;
    public let distances_: any;
    public let dual_coef_: any;
    public let edges_: any;
    public let eigenvalues_: any;
    public let eigenvectors_: any;
    public let embedding_: any;
    public let encodings_: any;
    public let estimator_: any;
    public let estimator_names_: any;
    public let estimator_weights_: any;
    public let estimators_: any;
    public let estimators_features_: any;
    public let explained_variance_: any;
    public let explained_variance_ratio_: any;
    public let f_star_: any;
    public let feature_importances_: any;
    /// Column names seen during fit, or null when fit from an anonymous array.
    public let feature_names_in_: any;
    public let feature_log_prob_: any;
    public let features_: any;
    public let fitted_: any;
    public let final_estimator_: any;
    public let fit_intercept_: any;
    public let frequencies_: any;
    public let gamma_: any;
    public let global_mean_: any;
    public let grid_sizes_: any;
    public let histograms_: any;
    public let history_: any;
    public let hits_: any;
    public let importances_: any;
    /// Raw (unnormalised) impurity sums, kept so warm_start can extend them.
    public let importance_sums_: any;
    public let infrequent_categories_: any;
    public let inertia_: any;
    public let init_: any;
    public let init_scores_: any;
    public let inlier_mask_: any;
    public let intercept_: any;
    public let kernel_: any;
    public let labels_: any;
    public let lambda_: any;
    public let lambdas_: any;
    public let length_scale_: any;
    public let level_: any;
    public let linkage_: any;
    public let location_: any;
    public let log_det_: any;
    public let loglike_: any;
    public let lower_: any;
    public let lower_bound_: any;
    public let ma_: any;
    public let max_samples_: any;
    public let mean_: any;
    public let means_: any;
    public let medoid_indices_: any;
    public let membership_: any;
    public let min_: any;
    public let misses_: any;
    public let missing_mask_: any;
    public let mixing_: any;
    public let n_bits_: any;
    public let n_candidates_: any;
    public let n_classes_: any;
    public let n_clusters_: any;
    public let n_clusters_cf_: any;
    public let n_components_: any;
    public let n_estimators_: any;
    public let n_features_: any;
    public let n_inliers_: any;
    public let n_leaves_: any;
    public let n_noise_: any;
    public let n_outliers_: any;
    public let n_output_features_: any;
    public let n_outputs_: any;
    public let n_samples_seen_: any;
    public let n_support_: any;
    public let n_transform_steps_: any;
    public let negative_outlier_factor_: any;
    public let noise_: any;
    public let noise_variance_: any;
    public let objective_: any;
    public let offset_: any;
    public let ordering_: any;
    public let output_columns_: any;
    public let output_widths_: any;
    public let pairs_: any;
    public let powers_: any;
    public let precision_: any;
    public let precisions_: any;
    public let priors_: any;
    public let probabilities_: any;
    public let quantiles_: any;
    public let ranking_: any;
    public let reachability_: any;
    public let reconstruction_err_: any;
    public let references_: any;
    public let refit_time_: any;
    public let remainder_columns_: any;
    public let resid_: any;
    public let rotations_: any;
    public let scale_: any;
    public let scalings_: any;
    public let scores_: any;
    public let seasonal_: any;
    public let selected_features_: any;
    public let sigma_: any;
    public let sigma2_: any;
    public let singular_values_: any;
    public let skews_: any;
    public let sorted_columns_: any;
    public let sparsity_: any;
    public let stack_features_: any;
    public let statistics_: any;
    public let subcluster_centers_: any;
    public let subcluster_sizes_: any;
    public let support_: any;
    public let support_indices_: any;
    public let support_vectors_: any;
    public let svc_: any;
    public let tables_: any;
    public let theta_: any;
    public let threshold_: any;
    public let train_loss_: any;
    public let tree_: any;
    public let trend_: any;
    public let upper_: any;
    public let var_: any;
    public let variances_: any;
    public let weights_: any;
    public let whitening_: any;
    public let widths_: any;
    public let y_mean_: any;
    public let y_train_: any;

    /// Plain-data snapshot of the fitted attributes (nulls are omitted).
    ///
    /// This is the payload `persistence` writes to disk: it contains only
    /// numbers, strings, lists, maps and arrays — never code.
    public fn get_state(self) -> map {
        let out = map();
        out["n_features_in_"] = self.n_features_in_;
        out["n_iter_"] = self.n_iter_;
        out["converged_"] = self.converged_;
        out["_fitted"] = self._fitted;
        if self.X_fit_ != null {
            out["X_fit_"] = self.X_fit_;
        }
        if self.X_train_ != null {
            out["X_train_"] = self.X_train_;
        }
        if self.affinity_matrix_ != null {
            out["affinity_matrix_"] = self.affinity_matrix_;
        }
        if self.aic_ != null {
            out["aic_"] = self.aic_;
        }
        if self.alpha_ != null {
            out["alpha_"] = self.alpha_;
        }
        if self.ar_ != null {
            out["ar_"] = self.ar_;
        }
        if self.b_ != null {
            out["b_"] = self.b_;
        }
        if self.base_ != null {
            out["base_"] = self.base_;
        }
        if self.best_estimator_ != null {
            out["best_estimator_"] = self.best_estimator_;
        }
        if self.best_index_ != null {
            out["best_index_"] = self.best_index_;
        }
        if self.best_params_ != null {
            out["best_params_"] = self.best_params_;
        }
        if self.best_score_ != null {
            out["best_score_"] = self.best_score_;
        }
        if self.bic_ != null {
            out["bic_"] = self.bic_;
        }
        if self.beta_ != null {
            out["beta_"] = self.beta_;
        }
        if self.bin_edges_ != null {
            out["bin_edges_"] = self.bin_edges_;
        }
        if self.blend_features_ != null {
            out["blend_features_"] = self.blend_features_;
        }
        if self.calibrators_ != null {
            out["calibrators_"] = self.calibrators_;
        }
        if self.categories_ != null {
            out["categories_"] = self.categories_;
        }
        if self.category_count_ != null {
            out["category_count_"] = self.category_count_;
        }
        if self.center_ != null {
            out["center_"] = self.center_;
        }
        if self.class_log_prior_ != null {
            out["class_log_prior_"] = self.class_log_prior_;
        }
        if self.class_prior_ != null {
            out["class_prior_"] = self.class_prior_;
        }
        if self.classes_ != null {
            out["classes_"] = self.classes_;
        }
        if self.cluster_centers_ != null {
            out["cluster_centers_"] = self.cluster_centers_;
        }
        if self.cluster_centers_indices_ != null {
            out["cluster_centers_indices_"] = self.cluster_centers_indices_;
        }
        if self.cluster_sizes_ != null {
            out["cluster_sizes_"] = self.cluster_sizes_;
        }
        if self.code_maps_ != null {
            out["code_maps_"] = self.code_maps_;
        }
        if self.coef_ != null {
            out["coef_"] = self.coef_;
        }
        if self.components_ != null {
            out["components_"] = self.components_;
        }
        if self.core_distances_ != null {
            out["core_distances_"] = self.core_distances_;
        }
        if self.core_sample_indices_ != null {
            out["core_sample_indices_"] = self.core_sample_indices_;
        }
        if self.covariance_ != null {
            out["covariance_"] = self.covariance_;
        }
        if self.covariances_ != null {
            out["covariances_"] = self.covariances_;
        }
        if self.cv_results_ != null {
            out["cv_results_"] = self.cv_results_;
        }
        if self.cv_scores_ != null {
            out["cv_scores_"] = self.cv_scores_;
        }
        if self.data_max_ != null {
            out["data_max_"] = self.data_max_;
        }
        if self.data_min_ != null {
            out["data_min_"] = self.data_min_;
        }
        if self.decision_scores_ != null {
            out["decision_scores_"] = self.decision_scores_;
        }
        if self.depth_ != null {
            out["depth_"] = self.depth_;
        }
        if self.distances_ != null {
            out["distances_"] = self.distances_;
        }
        if self.dual_coef_ != null {
            out["dual_coef_"] = self.dual_coef_;
        }
        if self.edges_ != null {
            out["edges_"] = self.edges_;
        }
        if self.eigenvalues_ != null {
            out["eigenvalues_"] = self.eigenvalues_;
        }
        if self.eigenvectors_ != null {
            out["eigenvectors_"] = self.eigenvectors_;
        }
        if self.embedding_ != null {
            out["embedding_"] = self.embedding_;
        }
        if self.encodings_ != null {
            out["encodings_"] = self.encodings_;
        }
        if self.estimator_ != null {
            out["estimator_"] = self.estimator_;
        }
        if self.estimator_names_ != null {
            out["estimator_names_"] = self.estimator_names_;
        }
        if self.estimator_weights_ != null {
            out["estimator_weights_"] = self.estimator_weights_;
        }
        if self.estimators_ != null {
            out["estimators_"] = self.estimators_;
        }
        if self.estimators_features_ != null {
            out["estimators_features_"] = self.estimators_features_;
        }
        if self.explained_variance_ != null {
            out["explained_variance_"] = self.explained_variance_;
        }
        if self.explained_variance_ratio_ != null {
            out["explained_variance_ratio_"] = self.explained_variance_ratio_;
        }
        if self.f_star_ != null {
            out["f_star_"] = self.f_star_;
        }
        if self.feature_importances_ != null {
            out["feature_importances_"] = self.feature_importances_;
        }
        if self.feature_names_in_ != null {
            out["feature_names_in_"] = self.feature_names_in_;
        }
        if self.feature_log_prob_ != null {
            out["feature_log_prob_"] = self.feature_log_prob_;
        }
        if self.features_ != null {
            out["features_"] = self.features_;
        }
        if self.final_estimator_ != null {
            out["final_estimator_"] = self.final_estimator_;
        }
        if self.fitted_ != null {
            out["fitted_"] = self.fitted_;
        }
        if self.fit_intercept_ != null {
            out["fit_intercept_"] = self.fit_intercept_;
        }
        if self.frequencies_ != null {
            out["frequencies_"] = self.frequencies_;
        }
        if self.gamma_ != null {
            out["gamma_"] = self.gamma_;
        }
        if self.global_mean_ != null {
            out["global_mean_"] = self.global_mean_;
        }
        if self.grid_sizes_ != null {
            out["grid_sizes_"] = self.grid_sizes_;
        }
        if self.histograms_ != null {
            out["histograms_"] = self.histograms_;
        }
        if self.history_ != null {
            out["history_"] = self.history_;
        }
        if self.hits_ != null {
            out["hits_"] = self.hits_;
        }
        if self.importances_ != null {
            out["importances_"] = self.importances_;
        }
        if self.infrequent_categories_ != null {
            out["infrequent_categories_"] = self.infrequent_categories_;
        }
        if self.importance_sums_ != null {
            out["importance_sums_"] = self.importance_sums_;
        }
        if self.inertia_ != null {
            out["inertia_"] = self.inertia_;
        }
        if self.init_ != null {
            out["init_"] = self.init_;
        }
        if self.init_scores_ != null {
            out["init_scores_"] = self.init_scores_;
        }
        if self.inlier_mask_ != null {
            out["inlier_mask_"] = self.inlier_mask_;
        }
        if self.intercept_ != null {
            out["intercept_"] = self.intercept_;
        }
        if self.kernel_ != null {
            out["kernel_"] = self.kernel_;
        }
        if self.labels_ != null {
            out["labels_"] = self.labels_;
        }
        if self.lambda_ != null {
            out["lambda_"] = self.lambda_;
        }
        if self.lambdas_ != null {
            out["lambdas_"] = self.lambdas_;
        }
        if self.length_scale_ != null {
            out["length_scale_"] = self.length_scale_;
        }
        if self.linkage_ != null {
            out["linkage_"] = self.linkage_;
        }
        if self.level_ != null {
            out["level_"] = self.level_;
        }
        if self.location_ != null {
            out["location_"] = self.location_;
        }
        if self.log_det_ != null {
            out["log_det_"] = self.log_det_;
        }
        if self.loglike_ != null {
            out["loglike_"] = self.loglike_;
        }
        if self.lower_ != null {
            out["lower_"] = self.lower_;
        }
        if self.lower_bound_ != null {
            out["lower_bound_"] = self.lower_bound_;
        }
        if self.max_samples_ != null {
            out["max_samples_"] = self.max_samples_;
        }
        if self.ma_ != null {
            out["ma_"] = self.ma_;
        }
        if self.mean_ != null {
            out["mean_"] = self.mean_;
        }
        if self.means_ != null {
            out["means_"] = self.means_;
        }
        if self.medoid_indices_ != null {
            out["medoid_indices_"] = self.medoid_indices_;
        }
        if self.membership_ != null {
            out["membership_"] = self.membership_;
        }
        if self.min_ != null {
            out["min_"] = self.min_;
        }
        if self.misses_ != null {
            out["misses_"] = self.misses_;
        }
        if self.missing_mask_ != null {
            out["missing_mask_"] = self.missing_mask_;
        }
        if self.mixing_ != null {
            out["mixing_"] = self.mixing_;
        }
        if self.n_bits_ != null {
            out["n_bits_"] = self.n_bits_;
        }
        if self.n_candidates_ != null {
            out["n_candidates_"] = self.n_candidates_;
        }
        if self.n_classes_ != null {
            out["n_classes_"] = self.n_classes_;
        }
        if self.n_clusters_ != null {
            out["n_clusters_"] = self.n_clusters_;
        }
        if self.n_clusters_cf_ != null {
            out["n_clusters_cf_"] = self.n_clusters_cf_;
        }
        if self.n_components_ != null {
            out["n_components_"] = self.n_components_;
        }
        if self.n_estimators_ != null {
            out["n_estimators_"] = self.n_estimators_;
        }
        if self.n_features_ != null {
            out["n_features_"] = self.n_features_;
        }
        if self.n_inliers_ != null {
            out["n_inliers_"] = self.n_inliers_;
        }
        if self.n_leaves_ != null {
            out["n_leaves_"] = self.n_leaves_;
        }
        if self.n_noise_ != null {
            out["n_noise_"] = self.n_noise_;
        }
        if self.n_outliers_ != null {
            out["n_outliers_"] = self.n_outliers_;
        }
        if self.n_output_features_ != null {
            out["n_output_features_"] = self.n_output_features_;
        }
        if self.n_outputs_ != null {
            out["n_outputs_"] = self.n_outputs_;
        }
        if self.n_samples_seen_ != null {
            out["n_samples_seen_"] = self.n_samples_seen_;
        }
        if self.n_support_ != null {
            out["n_support_"] = self.n_support_;
        }
        if self.n_transform_steps_ != null {
            out["n_transform_steps_"] = self.n_transform_steps_;
        }
        if self.negative_outlier_factor_ != null {
            out["negative_outlier_factor_"] = self.negative_outlier_factor_;
        }
        if self.noise_ != null {
            out["noise_"] = self.noise_;
        }
        if self.noise_variance_ != null {
            out["noise_variance_"] = self.noise_variance_;
        }
        if self.objective_ != null {
            out["objective_"] = self.objective_;
        }
        if self.offset_ != null {
            out["offset_"] = self.offset_;
        }
        if self.ordering_ != null {
            out["ordering_"] = self.ordering_;
        }
        if self.output_columns_ != null {
            out["output_columns_"] = self.output_columns_;
        }
        if self.output_widths_ != null {
            out["output_widths_"] = self.output_widths_;
        }
        if self.pairs_ != null {
            out["pairs_"] = self.pairs_;
        }
        if self.powers_ != null {
            out["powers_"] = self.powers_;
        }
        if self.precision_ != null {
            out["precision_"] = self.precision_;
        }
        if self.precisions_ != null {
            out["precisions_"] = self.precisions_;
        }
        if self.priors_ != null {
            out["priors_"] = self.priors_;
        }
        if self.probabilities_ != null {
            out["probabilities_"] = self.probabilities_;
        }
        if self.quantiles_ != null {
            out["quantiles_"] = self.quantiles_;
        }
        if self.ranking_ != null {
            out["ranking_"] = self.ranking_;
        }
        if self.reachability_ != null {
            out["reachability_"] = self.reachability_;
        }
        if self.reconstruction_err_ != null {
            out["reconstruction_err_"] = self.reconstruction_err_;
        }
        if self.references_ != null {
            out["references_"] = self.references_;
        }
        if self.refit_time_ != null {
            out["refit_time_"] = self.refit_time_;
        }
        if self.remainder_columns_ != null {
            out["remainder_columns_"] = self.remainder_columns_;
        }
        if self.resid_ != null {
            out["resid_"] = self.resid_;
        }
        if self.rotations_ != null {
            out["rotations_"] = self.rotations_;
        }
        if self.scale_ != null {
            out["scale_"] = self.scale_;
        }
        if self.scalings_ != null {
            out["scalings_"] = self.scalings_;
        }
        if self.scores_ != null {
            out["scores_"] = self.scores_;
        }
        if self.selected_features_ != null {
            out["selected_features_"] = self.selected_features_;
        }
        if self.seasonal_ != null {
            out["seasonal_"] = self.seasonal_;
        }
        if self.sigma_ != null {
            out["sigma_"] = self.sigma_;
        }
        if self.singular_values_ != null {
            out["singular_values_"] = self.singular_values_;
        }
        if self.skews_ != null {
            out["skews_"] = self.skews_;
        }
        if self.sigma2_ != null {
            out["sigma2_"] = self.sigma2_;
        }
        if self.sorted_columns_ != null {
            out["sorted_columns_"] = self.sorted_columns_;
        }
        if self.sparsity_ != null {
            out["sparsity_"] = self.sparsity_;
        }
        if self.stack_features_ != null {
            out["stack_features_"] = self.stack_features_;
        }
        if self.statistics_ != null {
            out["statistics_"] = self.statistics_;
        }
        if self.subcluster_centers_ != null {
            out["subcluster_centers_"] = self.subcluster_centers_;
        }
        if self.subcluster_sizes_ != null {
            out["subcluster_sizes_"] = self.subcluster_sizes_;
        }
        if self.support_ != null {
            out["support_"] = self.support_;
        }
        if self.support_indices_ != null {
            out["support_indices_"] = self.support_indices_;
        }
        if self.support_vectors_ != null {
            out["support_vectors_"] = self.support_vectors_;
        }
        if self.svc_ != null {
            out["svc_"] = self.svc_;
        }
        if self.tables_ != null {
            out["tables_"] = self.tables_;
        }
        if self.theta_ != null {
            out["theta_"] = self.theta_;
        }
        if self.threshold_ != null {
            out["threshold_"] = self.threshold_;
        }
        if self.train_loss_ != null {
            out["train_loss_"] = self.train_loss_;
        }
        if self.tree_ != null {
            out["tree_"] = self.tree_;
        }
        if self.upper_ != null {
            out["upper_"] = self.upper_;
        }
        if self.trend_ != null {
            out["trend_"] = self.trend_;
        }
        if self.var_ != null {
            out["var_"] = self.var_;
        }
        if self.variances_ != null {
            out["variances_"] = self.variances_;
        }
        if self.weights_ != null {
            out["weights_"] = self.weights_;
        }
        if self.whitening_ != null {
            out["whitening_"] = self.whitening_;
        }
        if self.widths_ != null {
            out["widths_"] = self.widths_;
        }
        if self.y_mean_ != null {
            out["y_mean_"] = self.y_mean_;
        }
        if self.y_train_ != null {
            out["y_train_"] = self.y_train_;
        }
        return out;
    }

    /// Restore a snapshot produced by `get_state`.
    public fn set_state(self, m: map) {
        if m.has("n_features_in_") {
            self.n_features_in_ = m["n_features_in_"];
        }
        if m.has("n_iter_") {
            self.n_iter_ = m["n_iter_"];
        }
        if m.has("converged_") {
            self.converged_ = m["converged_"];
        }
        if m.has("_fitted") {
            self._fitted = m["_fitted"];
        }
        if m.has("X_fit_") {
            self.X_fit_ = m["X_fit_"];
        }
        if m.has("X_train_") {
            self.X_train_ = m["X_train_"];
        }
        if m.has("affinity_matrix_") {
            self.affinity_matrix_ = m["affinity_matrix_"];
        }
        if m.has("aic_") {
            self.aic_ = m["aic_"];
        }
        if m.has("alpha_") {
            self.alpha_ = m["alpha_"];
        }
        if m.has("ar_") {
            self.ar_ = m["ar_"];
        }
        if m.has("b_") {
            self.b_ = m["b_"];
        }
        if m.has("base_") {
            self.base_ = m["base_"];
        }
        if m.has("best_estimator_") {
            self.best_estimator_ = m["best_estimator_"];
        }
        if m.has("best_index_") {
            self.best_index_ = m["best_index_"];
        }
        if m.has("best_params_") {
            self.best_params_ = m["best_params_"];
        }
        if m.has("best_score_") {
            self.best_score_ = m["best_score_"];
        }
        if m.has("bic_") {
            self.bic_ = m["bic_"];
        }
        if m.has("beta_") {
            self.beta_ = m["beta_"];
        }
        if m.has("bin_edges_") {
            self.bin_edges_ = m["bin_edges_"];
        }
        if m.has("blend_features_") {
            self.blend_features_ = m["blend_features_"];
        }
        if m.has("calibrators_") {
            self.calibrators_ = m["calibrators_"];
        }
        if m.has("categories_") {
            self.categories_ = m["categories_"];
        }
        if m.has("category_count_") {
            self.category_count_ = m["category_count_"];
        }
        if m.has("center_") {
            self.center_ = m["center_"];
        }
        if m.has("class_log_prior_") {
            self.class_log_prior_ = m["class_log_prior_"];
        }
        if m.has("class_prior_") {
            self.class_prior_ = m["class_prior_"];
        }
        if m.has("classes_") {
            self.classes_ = m["classes_"];
        }
        if m.has("cluster_centers_") {
            self.cluster_centers_ = m["cluster_centers_"];
        }
        if m.has("cluster_centers_indices_") {
            self.cluster_centers_indices_ = m["cluster_centers_indices_"];
        }
        if m.has("cluster_sizes_") {
            self.cluster_sizes_ = m["cluster_sizes_"];
        }
        if m.has("code_maps_") {
            self.code_maps_ = m["code_maps_"];
        }
        if m.has("coef_") {
            self.coef_ = m["coef_"];
        }
        if m.has("components_") {
            self.components_ = m["components_"];
        }
        if m.has("core_distances_") {
            self.core_distances_ = m["core_distances_"];
        }
        if m.has("core_sample_indices_") {
            self.core_sample_indices_ = m["core_sample_indices_"];
        }
        if m.has("covariance_") {
            self.covariance_ = m["covariance_"];
        }
        if m.has("covariances_") {
            self.covariances_ = m["covariances_"];
        }
        if m.has("cv_results_") {
            self.cv_results_ = m["cv_results_"];
        }
        if m.has("cv_scores_") {
            self.cv_scores_ = m["cv_scores_"];
        }
        if m.has("data_max_") {
            self.data_max_ = m["data_max_"];
        }
        if m.has("data_min_") {
            self.data_min_ = m["data_min_"];
        }
        if m.has("decision_scores_") {
            self.decision_scores_ = m["decision_scores_"];
        }
        if m.has("depth_") {
            self.depth_ = m["depth_"];
        }
        if m.has("distances_") {
            self.distances_ = m["distances_"];
        }
        if m.has("dual_coef_") {
            self.dual_coef_ = m["dual_coef_"];
        }
        if m.has("edges_") {
            self.edges_ = m["edges_"];
        }
        if m.has("eigenvalues_") {
            self.eigenvalues_ = m["eigenvalues_"];
        }
        if m.has("eigenvectors_") {
            self.eigenvectors_ = m["eigenvectors_"];
        }
        if m.has("embedding_") {
            self.embedding_ = m["embedding_"];
        }
        if m.has("encodings_") {
            self.encodings_ = m["encodings_"];
        }
        if m.has("estimator_") {
            self.estimator_ = m["estimator_"];
        }
        if m.has("estimator_names_") {
            self.estimator_names_ = m["estimator_names_"];
        }
        if m.has("estimator_weights_") {
            self.estimator_weights_ = m["estimator_weights_"];
        }
        if m.has("estimators_") {
            self.estimators_ = m["estimators_"];
        }
        if m.has("estimators_features_") {
            self.estimators_features_ = m["estimators_features_"];
        }
        if m.has("explained_variance_") {
            self.explained_variance_ = m["explained_variance_"];
        }
        if m.has("explained_variance_ratio_") {
            self.explained_variance_ratio_ = m["explained_variance_ratio_"];
        }
        if m.has("f_star_") {
            self.f_star_ = m["f_star_"];
        }
        if m.has("feature_importances_") {
            self.feature_importances_ = m["feature_importances_"];
        }
        if m.has("feature_names_in_") {
            self.feature_names_in_ = m["feature_names_in_"];
        }
        if m.has("feature_log_prob_") {
            self.feature_log_prob_ = m["feature_log_prob_"];
        }
        if m.has("features_") {
            self.features_ = m["features_"];
        }
        if m.has("final_estimator_") {
            self.final_estimator_ = m["final_estimator_"];
        }
        if m.has("fitted_") {
            self.fitted_ = m["fitted_"];
        }
        if m.has("fit_intercept_") {
            self.fit_intercept_ = m["fit_intercept_"];
        }
        if m.has("frequencies_") {
            self.frequencies_ = m["frequencies_"];
        }
        if m.has("gamma_") {
            self.gamma_ = m["gamma_"];
        }
        if m.has("global_mean_") {
            self.global_mean_ = m["global_mean_"];
        }
        if m.has("grid_sizes_") {
            self.grid_sizes_ = m["grid_sizes_"];
        }
        if m.has("histograms_") {
            self.histograms_ = m["histograms_"];
        }
        if m.has("history_") {
            self.history_ = m["history_"];
        }
        if m.has("hits_") {
            self.hits_ = m["hits_"];
        }
        if m.has("importances_") {
            self.importances_ = m["importances_"];
        }
        if m.has("infrequent_categories_") {
            self.infrequent_categories_ = m["infrequent_categories_"];
        }
        if m.has("importance_sums_") {
            self.importance_sums_ = m["importance_sums_"];
        }
        if m.has("inertia_") {
            self.inertia_ = m["inertia_"];
        }
        if m.has("init_") {
            self.init_ = m["init_"];
        }
        if m.has("init_scores_") {
            self.init_scores_ = m["init_scores_"];
        }
        if m.has("inlier_mask_") {
            self.inlier_mask_ = m["inlier_mask_"];
        }
        if m.has("intercept_") {
            self.intercept_ = m["intercept_"];
        }
        if m.has("kernel_") {
            self.kernel_ = m["kernel_"];
        }
        if m.has("labels_") {
            self.labels_ = m["labels_"];
        }
        if m.has("lambda_") {
            self.lambda_ = m["lambda_"];
        }
        if m.has("lambdas_") {
            self.lambdas_ = m["lambdas_"];
        }
        if m.has("length_scale_") {
            self.length_scale_ = m["length_scale_"];
        }
        if m.has("linkage_") {
            self.linkage_ = m["linkage_"];
        }
        if m.has("level_") {
            self.level_ = m["level_"];
        }
        if m.has("location_") {
            self.location_ = m["location_"];
        }
        if m.has("log_det_") {
            self.log_det_ = m["log_det_"];
        }
        if m.has("loglike_") {
            self.loglike_ = m["loglike_"];
        }
        if m.has("lower_") {
            self.lower_ = m["lower_"];
        }
        if m.has("lower_bound_") {
            self.lower_bound_ = m["lower_bound_"];
        }
        if m.has("max_samples_") {
            self.max_samples_ = m["max_samples_"];
        }
        if m.has("ma_") {
            self.ma_ = m["ma_"];
        }
        if m.has("mean_") {
            self.mean_ = m["mean_"];
        }
        if m.has("means_") {
            self.means_ = m["means_"];
        }
        if m.has("medoid_indices_") {
            self.medoid_indices_ = m["medoid_indices_"];
        }
        if m.has("membership_") {
            self.membership_ = m["membership_"];
        }
        if m.has("min_") {
            self.min_ = m["min_"];
        }
        if m.has("misses_") {
            self.misses_ = m["misses_"];
        }
        if m.has("missing_mask_") {
            self.missing_mask_ = m["missing_mask_"];
        }
        if m.has("mixing_") {
            self.mixing_ = m["mixing_"];
        }
        if m.has("n_bits_") {
            self.n_bits_ = m["n_bits_"];
        }
        if m.has("n_candidates_") {
            self.n_candidates_ = m["n_candidates_"];
        }
        if m.has("n_classes_") {
            self.n_classes_ = m["n_classes_"];
        }
        if m.has("n_clusters_") {
            self.n_clusters_ = m["n_clusters_"];
        }
        if m.has("n_clusters_cf_") {
            self.n_clusters_cf_ = m["n_clusters_cf_"];
        }
        if m.has("n_components_") {
            self.n_components_ = m["n_components_"];
        }
        if m.has("n_estimators_") {
            self.n_estimators_ = m["n_estimators_"];
        }
        if m.has("n_features_") {
            self.n_features_ = m["n_features_"];
        }
        if m.has("n_inliers_") {
            self.n_inliers_ = m["n_inliers_"];
        }
        if m.has("n_leaves_") {
            self.n_leaves_ = m["n_leaves_"];
        }
        if m.has("n_noise_") {
            self.n_noise_ = m["n_noise_"];
        }
        if m.has("n_outliers_") {
            self.n_outliers_ = m["n_outliers_"];
        }
        if m.has("n_outputs_") {
            self.n_outputs_ = m["n_outputs_"];
        }
        if m.has("n_output_features_") {
            self.n_output_features_ = m["n_output_features_"];
        }
        if m.has("n_samples_seen_") {
            self.n_samples_seen_ = m["n_samples_seen_"];
        }
        if m.has("n_support_") {
            self.n_support_ = m["n_support_"];
        }
        if m.has("n_transform_steps_") {
            self.n_transform_steps_ = m["n_transform_steps_"];
        }
        if m.has("negative_outlier_factor_") {
            self.negative_outlier_factor_ = m["negative_outlier_factor_"];
        }
        if m.has("noise_") {
            self.noise_ = m["noise_"];
        }
        if m.has("noise_variance_") {
            self.noise_variance_ = m["noise_variance_"];
        }
        if m.has("objective_") {
            self.objective_ = m["objective_"];
        }
        if m.has("offset_") {
            self.offset_ = m["offset_"];
        }
        if m.has("ordering_") {
            self.ordering_ = m["ordering_"];
        }
        if m.has("output_columns_") {
            self.output_columns_ = m["output_columns_"];
        }
        if m.has("output_widths_") {
            self.output_widths_ = m["output_widths_"];
        }
        if m.has("pairs_") {
            self.pairs_ = m["pairs_"];
        }
        if m.has("powers_") {
            self.powers_ = m["powers_"];
        }
        if m.has("precision_") {
            self.precision_ = m["precision_"];
        }
        if m.has("precisions_") {
            self.precisions_ = m["precisions_"];
        }
        if m.has("priors_") {
            self.priors_ = m["priors_"];
        }
        if m.has("probabilities_") {
            self.probabilities_ = m["probabilities_"];
        }
        if m.has("quantiles_") {
            self.quantiles_ = m["quantiles_"];
        }
        if m.has("ranking_") {
            self.ranking_ = m["ranking_"];
        }
        if m.has("reachability_") {
            self.reachability_ = m["reachability_"];
        }
        if m.has("reconstruction_err_") {
            self.reconstruction_err_ = m["reconstruction_err_"];
        }
        if m.has("references_") {
            self.references_ = m["references_"];
        }
        if m.has("refit_time_") {
            self.refit_time_ = m["refit_time_"];
        }
        if m.has("remainder_columns_") {
            self.remainder_columns_ = m["remainder_columns_"];
        }
        if m.has("resid_") {
            self.resid_ = m["resid_"];
        }
        if m.has("rotations_") {
            self.rotations_ = m["rotations_"];
        }
        if m.has("scale_") {
            self.scale_ = m["scale_"];
        }
        if m.has("scalings_") {
            self.scalings_ = m["scalings_"];
        }
        if m.has("scores_") {
            self.scores_ = m["scores_"];
        }
        if m.has("selected_features_") {
            self.selected_features_ = m["selected_features_"];
        }
        if m.has("seasonal_") {
            self.seasonal_ = m["seasonal_"];
        }
        if m.has("sigma_") {
            self.sigma_ = m["sigma_"];
        }
        if m.has("singular_values_") {
            self.singular_values_ = m["singular_values_"];
        }
        if m.has("skews_") {
            self.skews_ = m["skews_"];
        }
        if m.has("sigma2_") {
            self.sigma2_ = m["sigma2_"];
        }
        if m.has("sorted_columns_") {
            self.sorted_columns_ = m["sorted_columns_"];
        }
        if m.has("sparsity_") {
            self.sparsity_ = m["sparsity_"];
        }
        if m.has("stack_features_") {
            self.stack_features_ = m["stack_features_"];
        }
        if m.has("statistics_") {
            self.statistics_ = m["statistics_"];
        }
        if m.has("subcluster_centers_") {
            self.subcluster_centers_ = m["subcluster_centers_"];
        }
        if m.has("subcluster_sizes_") {
            self.subcluster_sizes_ = m["subcluster_sizes_"];
        }
        if m.has("support_") {
            self.support_ = m["support_"];
        }
        if m.has("support_indices_") {
            self.support_indices_ = m["support_indices_"];
        }
        if m.has("support_vectors_") {
            self.support_vectors_ = m["support_vectors_"];
        }
        if m.has("svc_") {
            self.svc_ = m["svc_"];
        }
        if m.has("tables_") {
            self.tables_ = m["tables_"];
        }
        if m.has("theta_") {
            self.theta_ = m["theta_"];
        }
        if m.has("threshold_") {
            self.threshold_ = m["threshold_"];
        }
        if m.has("train_loss_") {
            self.train_loss_ = m["train_loss_"];
        }
        if m.has("tree_") {
            self.tree_ = m["tree_"];
        }
        if m.has("upper_") {
            self.upper_ = m["upper_"];
        }
        if m.has("trend_") {
            self.trend_ = m["trend_"];
        }
        if m.has("var_") {
            self.var_ = m["var_"];
        }
        if m.has("variances_") {
            self.variances_ = m["variances_"];
        }
        if m.has("weights_") {
            self.weights_ = m["weights_"];
        }
        if m.has("whitening_") {
            self.whitening_ = m["whitening_"];
        }
        if m.has("widths_") {
            self.widths_ = m["widths_"];
        }
        if m.has("y_mean_") {
            self.y_mean_ = m["y_mean_"];
        }
        if m.has("y_train_") {
            self.y_train_ = m["y_train_"];
        }
        return self;
    }

    fn new() {
        self._init("estimator");
    }

    /// Initialise every BaseEstimator field. Subclasses must call one of the
    /// `_init_*` helpers from their own constructor (Spid3r does not chain
    /// constructors automatically).
    public fn _init(self, kind: string) {
        self._params = map();
        self._fitted = false;
        self.n_features_in_ = 0;
        self.feature_names_in_ = null;
        self.importance_sums_ = null;
        self._meta = map();
        self._kind = kind;
        self._family = "estimator";
        self.n_iter_ = 0;
        self.converged_ = false;
        return self;
    }

    /// Short human readable name of this estimator family.
    public fn kind(self) -> string {
        return self._kind;
    }

    /// Estimator family — "regressor", "classifier", "clusterer",
    /// "transformer", "outlier_detector", or "estimator". Unlike `kind()` this
    /// is not the class name, so it is safe to compare against those strings.
    public fn family(self) -> string {
        return self._family;
    }

    /// Copy of the hyper-parameter map.
    public fn get_params(self) -> map {
        return u.copy_map(self._params);
    }

    /// Read one hyper-parameter.
    public fn param(self, name: string) {
        if not self._params.has(name) {
            throw self._kind + ".param: unknown parameter '" + name + "' (valid: " + u.join_keys(self._params) + ")";
        }
        return self._params[name];
    }

    /// Merge new hyper-parameters. Unknown keys are rejected loudly so that a
    /// typo can never be silently ignored.
    public fn set_params(self, params: map) {
        for k in params {
            if not self._params.has(k) {
                throw self._kind + ".set_params: unknown parameter '" + k + "' (valid: " +
                    u.join_keys(self._params) + ")";
            }
        }
        for k in params {
            self._params[k] = params[k];
        }
        return self;
    }

    /// Convenience wrapper around set_params for a single value.
    public fn set_param(self, name: string, value) {
        let one = map();
        one[name] = value;
        return self.set_params(one);
    }

    /// True after a successful fit().
    public fn is_fitted(self) -> bool {
        return self._fitted;
    }

    /// Free-form metadata gathered during fit.
    public fn get_metadata(self) -> map {
        return u.copy_map(self._meta);
    }

    /// Convenience: record a metadata entry.
    public fn set_metadata(self, key: string, value) {
        self._meta[key] = value;
        return self;
    }

    /// Copy hyper-parameters onto a freshly constructed sibling and return it.
    /// Concrete estimators use this from their `clone()`.
    public fn _inherit_params(self, fresh) {
        fresh._params = u.copy_map(self._params);
        return fresh;
    }

    // --- to be overridden -------------------------------------------------

    public fn fit(self, X, y = null) {
        throw self._kind + ".fit: not implemented";
        return self;
    }

    public fn predict(self, X) {
        throw self._kind + ".predict: not implemented";
        return null;
    }

    public fn predict_proba(self, X) {
        throw self._kind + ".predict_proba: not implemented";
        return null;
    }

    public fn transform(self, X) {
        throw self._kind + ".transform: not implemented";
        return null;
    }

    public fn fit_transform(self, X, y = null) {
        self.fit(X, y);
        return self.transform(X);
    }

    public fn score(self, X, y) {
        throw self._kind + ".score: not implemented";
        return 0.0;
    }

    public fn clone(self) {
        throw self._kind + ".clone: not implemented";
        return null;
    }

    /// One-line description, handy in notebooks and reports.
    public fn describe(self) -> string {
        let out = self._kind + "(";
        let first = true;
        for k in self._params {
            if not first {
                out += ", ";
            }
            first = false;
            out += string(k) + "=" + string(self._params[k]);
        }
        out += ")";
        return out;
    }
}

// ---------------------------------------------------------------------------
// BaseRegressor
// ---------------------------------------------------------------------------

public class BaseRegressor extends BaseEstimator {
    /// Fitted coefficients (length = n_features).
    public let coef_: list;
    /// Fitted intercept.
    public let intercept_: float;

    fn new() {
        self._init_reg("regressor");
    }

    /// Initialise BaseRegressor fields.
    public fn _init_reg(self, kind: string) {
        self._init(kind);
        self._family = "regressor";
        self.coef_ = list();
        self.intercept_ = 0.0;
        return self;
    }

    /// Coefficient of determination R^2 on (X, y).
    public fn score(self, X, y) -> float {
        let Xa = check_X(self._kind + ".score", X);
        check_n_features(self._kind + ".score", self, Xa);
        let ya = to_1d(y, self._kind + ".score");
        let yh = self.predict(Xa);
        let n = ya.shape[0];
        let mean = ll.mean(ya, null);
        let ss_res = 0.0;
        let ss_tot = 0.0;
        let i = 0;
        while i < n {
            let d1 = ya.data[i] - yh.data[i];
            let d2 = ya.data[i] - mean;
            ss_res += d1 * d1;
            ss_tot += d2 * d2;
            i += 1;
        }
        if ss_tot == 0.0 {
            if ss_res == 0.0 {
                return 1.0;
            }
            return 0.0;
        }
        return 1.0 - ss_res / ss_tot;
    }
}

// ---------------------------------------------------------------------------
// BaseClassifier
// ---------------------------------------------------------------------------

public class BaseClassifier extends BaseEstimator {
    /// Sorted class labels seen during fit.
    public let classes_: list;
    /// Number of classes.
    public let n_classes_: int;

    fn new() {
        self._init_clf("classifier");
    }

    /// Initialise BaseClassifier fields.
    public fn _init_clf(self, kind: string) {
        self._init(kind);
        self._family = "classifier";
        self.classes_ = list();
        self.n_classes_ = 0;
        return self;
    }

    /// Record the class list observed in y.
    public fn _set_classes(self, y) {
        let vals = list();
        let i = 0;
        while i < len(y.data) {
            vals.push(ll.to_float_safe(y.data[i]));
            i += 1;
        }
        self.classes_ = u.unique_floats(vals);
        self.n_classes_ = len(self.classes_);
        return self;
    }

    /// Accuracy on (X, y).
    public fn score(self, X, y) -> float {
        let Xa = check_X(self._kind + ".score", X);
        check_n_features(self._kind + ".score", self, Xa);
        let ya = to_1d(y, self._kind + ".score");
        let yh = self.predict(Xa);
        let n = ya.shape[0];
        let ok = 0;
        let i = 0;
        while i < n {
            if ya.data[i] == yh.data[i] {
                ok += 1;
            }
            i += 1;
        }
        return u.safe_div(float(ok), float(n));
    }

    /// log p, derived from predict_proba by default.
    public fn predict_log_proba(self, X) {
        let P = self.predict_proba(X);
        let n = P.shape[0];
        let k = P.shape[1];
        let out = list();
        let i = 0;
        while i < n * k {
            out.push(ln(u.clip_prob(P.data[i])));
            i += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    /// True when the fitted problem had more than two classes.
    public fn is_multiclass(self) -> bool {
        return self.n_classes_ > 2;
    }
}

// ---------------------------------------------------------------------------
// BaseClusterer
// ---------------------------------------------------------------------------

public class BaseClusterer extends BaseEstimator {
    /// Cluster assignment per training sample.
    public let labels_: list;
    /// Number of clusters discovered (may differ from the `n_clusters` hint).
    public let n_clusters_: int;
    /// Centroids when the algorithm defines them (null otherwise).
    public let cluster_centers_: NDArray;

    fn new() {
        self._init_clu("clusterer");
    }

    /// Initialise BaseClusterer fields.
    public fn _init_clu(self, kind: string) {
        self._init(kind);
        self._family = "clusterer";
        self.labels_ = list();
        self.n_clusters_ = 0;
        self.cluster_centers_ = null;
        return self;
    }

    /// Fit and return the training labels.
    public fn fit_predict(self, X, y = null) {
        self.fit(X, y);
        return u.from_list(self.labels_);
    }

    /// Labels as a 1-D array.
    public fn labels_array(self) {
        return u.from_list(self.labels_);
    }
}

// ---------------------------------------------------------------------------
// BaseTransformer
// ---------------------------------------------------------------------------

public class BaseTransformer extends BaseEstimator {
    fn new() {
        self._init_tr("transformer");
    }

    /// Initialise BaseTransformer fields.
    public fn _init_tr(self, kind: string) {
        self._init(kind);
        self._family = "transformer";
        return self;
    }

    /// Fit, then transform the same data.
    public fn fit_transform(self, X, y = null) {
        self.fit(X, y);
        return self.transform(X);
    }

    public fn inverse_transform(self, X) {
        throw self._kind + ".inverse_transform: not implemented";
        return null;
    }

    /// Names of the output columns; identity by default.
    ///
    /// `input_features` is what the caller's data was called. When it is given
    /// (or when `fit` recorded `feature_names_in_`) and the width is unchanged,
    /// those names are the answer — that is how a `ColumnTransformer` fed a
    /// landlord `Frame` hands real column names down to its sub-transformers
    /// instead of synthesised `x0 …`. A transformer that changes the width must
    /// override this.
    public fn get_feature_names_out(self, input_features = null) -> list {
        let src = input_features;
        if src == null {
            try {
                src = self.feature_names_in_;
            } catch (e) {
                src = null;
            }
        }
        if src != null and len(src) == self.n_features_in_ {
            return u.copy_list_plain(src);
        }
        let out = list();
        let i = 0;
        while i < self.n_features_in_ {
            out.push("x" + string(i));
            i += 1;
        }
        return out;
    }
}

// ---------------------------------------------------------------------------
// BaseOutlierDetector
// ---------------------------------------------------------------------------

public class BaseOutlierDetector extends BaseEstimator {
    /// +1 for inliers, -1 for outliers, per training sample.
    public let labels_: list;
    /// Raw anomaly score per training sample (higher = more normal).
    public let decision_scores_: list;

    fn new() {
        self._init_od("outlier detector");
    }

    /// Initialise BaseOutlierDetector fields.
    public fn _init_od(self, kind: string) {
        self._init(kind);
        self._family = "outlier_detector";
        self.labels_ = list();
        self.decision_scores_ = list();
        return self;
    }

    /// Anomaly score per sample: negative means "more anomalous".
    public fn decision_function(self, X) {
        throw self._kind + ".decision_function: not implemented";
        return null;
    }

    /// +1 / -1 predictions.
    public fn predict(self, X) {
        let s = self.decision_function(X);
        let out = list();
        let i = 0;
        while i < len(s.data) {
            if s.data[i] < 0.0 {
                out.push(-1.0);
            } else {
                out.push(1.0);
            }
            i += 1;
        }
        return u.from_list(out);
    }

    /// Fraction of training samples flagged as outliers.
    public fn contamination_rate(self) -> float {
        let c = 0;
        let i = 0;
        while i < len(self.labels_) {
            if self.labels_[i] < 0.0 {
                c += 1;
            }
            i += 1;
        }
        return u.safe_div(float(c), float(len(self.labels_)));
    }
}

// ---------------------------------------------------------------------------
// small shared helpers used by many algorithms
// ---------------------------------------------------------------------------

/// Weighted mean of a list of floats.
public fn wmean(xs: list, w: list) -> float {
    let s = 0.0;
    let sw = 0.0;
    let i = 0;
    while i < len(xs) {
        s += xs[i] * w[i];
        sw += w[i];
        i += 1;
    }
    return u.safe_div(s, sw);
}

/// Weighted variance (population).
public fn wvar(xs: list, w: list, mu: float) -> float {
    let s = 0.0;
    let sw = 0.0;
    let i = 0;
    while i < len(xs) {
        let d = xs[i] - mu;
        s += w[i] * d * d;
        sw += w[i];
        i += 1;
    }
    return u.safe_div(s, sw);
}

/// Gini impurity of weighted class counts.
public fn gini(counts: list) -> float {
    let total = 0.0;
    let i = 0;
    while i < len(counts) {
        total += counts[i];
        i += 1;
    }
    if total <= 0.0 {
        return 0.0;
    }
    let s = 0.0;
    let j = 0;
    while j < len(counts) {
        let p = counts[j] / total;
        s += p * p;
        j += 1;
    }
    return 1.0 - s;
}

/// Shannon entropy of weighted class counts (base 2).
public fn entropy2(counts: list) -> float {
    let total = 0.0;
    let i = 0;
    while i < len(counts) {
        total += counts[i];
        i += 1;
    }
    if total <= 0.0 {
        return 0.0;
    }
    let s = 0.0;
    let j = 0;
    while j < len(counts) {
        let p = counts[j] / total;
        if p > 0.0 {
            s -= p * (ln(p) / ln(2.0));
        }
        j += 1;
    }
    return s;
}

/// Squared error of weighted targets around their mean (variance * weight).
public fn squared_error(counts_sum: float, counts_sq_sum: float, weight: float) -> float {
    if weight <= 0.0 {
        return 0.0;
    }
    return counts_sq_sum - counts_sum * counts_sum / weight;
}

/// Cumulative sum of a list of floats.
public fn cumsum_list(xs: list) -> list {
    let out = list();
    let s = 0.0;
    let i = 0;
    while i < len(xs) {
        s += xs[i];
        out.push(s);
        i += 1;
    }
    return out;
}

/// Column indices sorted by descending importance.
public fn rank_desc(values: list) -> list {
    return u.argsort_floats(values, true);
}

/// Argmax over a list (first maximum wins); -1 for an empty list.
public fn argmax_list(xs: list) -> int {
    if len(xs) == 0 {
        return -1;
    }
    let best = 0;
    let i = 1;
    while i < len(xs) {
        if xs[i] > xs[best] {
            best = i;
        }
        i += 1;
    }
    return best;
}

/// Argmin over a list (first minimum wins); -1 for an empty list.
public fn argmin_list(xs: list) -> int {
    if len(xs) == 0 {
        return -1;
    }
    let best = 0;
    let i = 1;
    while i < len(xs) {
        if xs[i] < xs[best] {
            best = i;
        }
        i += 1;
    }
    return best;
}

/// One-hot encoding of integer class indices into an (n, k) float array.
public fn one_hot_matrix(idx: list, k: int) {
    let n = len(idx);
    let out = list();
    let i = 0;
    while i < n * k {
        out.push(0.0);
        i += 1;
    }
    let r = 0;
    while r < n {
        out[r * k + idx[r]] = 1.0;
        r += 1;
    }
    return new NDArray(list(n, k), out, "float");
}

/// Dot product of two plain float lists.
public fn dot_list(a: list, b: list) -> float {
    let s = 0.0;
    let i = 0;
    while i < len(a) {
        s += a[i] * b[i];
        i += 1;
    }
    return s;
}

/// Add `b` (times `scale`) into `a` in place; returns a.
public fn axpy(a: list, b: list, scale: float) -> list {
    let i = 0;
    while i < len(a) {
        a[i] += scale * b[i];
        i += 1;
    }
    return a;
}
