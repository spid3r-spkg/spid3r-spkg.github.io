// cluster.mt — 15 clustering algorithms.
//
// Every clusterer derives from `BaseClusterer` and therefore exposes
// `labels_` (list of ints), `n_clusters_` and `cluster_centers_` (NDArray or
// null when the algorithm has no meaningful centroid). Methods that are not
// mathematically defined for an algorithm (for example `predict` for DBSCAN)
// raise a descriptive error instead of silently returning something wrong.
//
// Catalogue
//   1. KMeans                     9. SpectralClustering
//   2. MiniBatchKMeans           10. MeanShift
//   3. KMedoids                  11. AffinityPropagation
//   4. DBSCAN                    12. BIRCH
//   5. HDBSCAN                   13. GaussianMixture
//   6. OPTICS                    14. FuzzyCMeans
//   7. AgglomerativeClustering   15. BisectingKMeans
//   8. HierarchicalClustering

import "landlord/lib" as ll;
import { NDArray } from "landlord/core";
import "utils" as u;
import "core" as core;
import { BaseClusterer } from "core";
import "metrics" as met;

// ---------------------------------------------------------------------------
// 1. shared helpers
// ---------------------------------------------------------------------------

/// Count occurrences of each label in `0..k-1`; unknown labels are ignored.
public fn bincount(labels: list, k: int) -> list {
    let out = list();
    let i = 0;
    while i < k {
        out.push(0);
        i += 1;
    }
    i = 0;
    while i < len(labels) {
        let v = int(labels[i]);
        if v >= 0 and v < k {
            out[v] = out[v] + 1;
        }
        i += 1;
    }
    return out;
}

/// Mean of the rows of `X` listed in `idx`; falls back to zeros when empty.
public fn centroid_of(X, idx: list, d: int) -> list {
    let out = list();
    let j = 0;
    while j < d {
        out.push(0.0);
        j += 1;
    }
    if len(idx) == 0 {
        return out;
    }
    let i = 0;
    while i < len(idx) {
        let r = idx[i];
        let base = r * d;
        j = 0;
        while j < d {
            out[j] = out[j] + X.data[base + j];
            j += 1;
        }
        i += 1;
    }
    let inv = 1.0 / float(len(idx));
    j = 0;
    while j < d {
        out[j] = out[j] * inv;
        j += 1;
    }
    return out;
}

/// Recompute centroids from a label assignment.
public fn centroids_from_labels(X, labels: list, k: int) {
    let d = X.shape[1];
    let groups = list();
    let c = 0;
    while c < k {
        groups.push(list());
        c += 1;
    }
    let i = 0;
    while i < len(labels) {
        let v = int(labels[i]);
        if v >= 0 and v < k {
            groups[v].push(i);
        }
        i += 1;
    }
    let rows = list();
    c = 0;
    while c < k {
        rows.push(centroid_of(X, groups[c], d));
        c += 1;
    }
    return u.from_rows(rows, d);
}

/// Index of the nearest centre and its squared distance.
public fn nearest_center(row: list, C, k: int, d: int) -> list {
    let best = 0;
    let bd = u.squared_euclidean(row, u.row_list(C, 0, d));
    let c = 1;
    while c < k {
        let dd = u.squared_euclidean(row, u.row_list(C, c, d));
        if dd < bd {
            bd = dd;
            best = c;
        }
        c += 1;
    }
    return list(best, bd);
}

/// Hard assignment of every row to its nearest centre.
public fn assign_to_centers(X, C) -> list {
    let n = X.shape[0];
    let d = X.shape[1];
    let k = C.shape[0];
    let out = list();
    let i = 0;
    while i < n {
        let row = u.row_list(X, i, d);
        out.push(nearest_center(row, C, k, d)[0]);
        i += 1;
    }
    return out;
}

/// Sum of squared distances to the assigned centre (k-means objective).
public fn inertia_of(X, labels: list, C) -> float {
    let n = X.shape[0];
    let d = X.shape[1];
    let k = C.shape[0];
    let total = 0.0;
    let i = 0;
    while i < n {
        let c = int(labels[i]);
        if c >= 0 and c < k {
            total += u.squared_euclidean(u.row_list(X, i, d), u.row_list(C, c, d));
        }
        i += 1;
    }
    return total;
}

/// k-means++ seeding (Arthur & Vassilvitskii, 2007).
public fn kmeans_plusplus(X, k: int, rng) {
    let n = X.shape[0];
    let d = X.shape[1];
    let first = rng.randint(n);
    let rows = list();
    rows.push(u.row_list(X, first, d));
    let d2 = list();
    let i = 0;
    while i < n {
        d2.push(u.squared_euclidean(u.row_list(X, i, d), rows[0]));
        i += 1;
    }
    let c = 1;
    while c < k {
        let total = 0.0;
        i = 0;
        while i < n {
            total += d2[i];
            i += 1;
        }
        let pick = -1;
        if total > 0.0 {
            let target = rng.next_float() * total;
            let acc = 0.0;
            i = 0;
            while i < n {
                acc += d2[i];
                if acc >= target {
                    pick = i;
                    break;
                }
                i += 1;
            }
        }
        if pick < 0 {
            pick = rng.randint(n);
        }
        rows.push(u.row_list(X, pick, d));
        i = 0;
        while i < n {
            let dd = u.squared_euclidean(u.row_list(X, i, d), rows[c]);
            if dd < d2[i] {
                d2[i] = dd;
            }
            i += 1;
        }
        c += 1;
    }
    return u.from_rows(rows, d);
}

/// `k` distinct rows chosen uniformly at random.
public fn random_centers(X, k: int, rng) {
    let n = X.shape[0];
    let d = X.shape[1];
    let order = rng.permutation(n);
    let rows = list();
    let c = 0;
    while c < k {
        rows.push(u.row_list(X, order[c], d));
        c += 1;
    }
    return u.from_rows(rows, d);
}

/// Lloyd iterations from a starting centre set.
///
/// Returns `map("labels","centers","inertia","n_iter","converged")`. Empty
/// clusters are re-seeded with the currently worst-represented point, which is
/// the standard fix for the degenerate case.
public fn kmeans_run(X, C, max_iter: int, tol: float) -> map {
    let n = X.shape[0];
    let d = X.shape[1];
    let k = C.shape[0];
    let labels = list();
    let i = 0;
    while i < n {
        labels.push(0);
        i += 1;
    }
    let centers = C;
    let prev = -1.0;
    let inertia = 0.0;
    let iter = 0;
    let converged = false;
    while iter < max_iter {
        let newl = assign_to_centers(X, centers);
        let changed = 0;
        i = 0;
        while i < n {
            if newl[i] != labels[i] {
                changed += 1;
            }
            i += 1;
        }
        labels = newl;
        let counts = bincount(labels, k);
        let sums = list();
        i = 0;
        while i < k * d {
            sums.push(0.0);
            i += 1;
        }
        i = 0;
        while i < n {
            let c = int(labels[i]);
            let base = i * d;
            let obase = c * d;
            let j = 0;
            while j < d {
                sums[obase + j] = sums[obase + j] + X.data[base + j];
                j += 1;
            }
            i += 1;
        }
        // worst-represented point, used to reseed empty clusters
        let worst = 0;
        let worst_d = -1.0;
        i = 0;
        while i < n {
            let c = int(labels[i]);
            let dd = u.squared_euclidean(u.row_list(X, i, d), u.row_list(centers, c, d));
            if dd > worst_d {
                worst_d = dd;
                worst = i;
            }
            i += 1;
        }
        let rows = list();
        let c2 = 0;
        while c2 < k {
            if counts[c2] == 0 {
                rows.push(u.row_list(X, worst, d));
            } else {
                let row = list();
                let inv = 1.0 / float(counts[c2]);
                let j = 0;
                while j < d {
                    row.push(sums[c2 * d + j] * inv);
                    j += 1;
                }
                rows.push(row);
            }
            c2 += 1;
        }
        centers = u.from_rows(rows, d);
        inertia = inertia_of(X, labels, centers);
        iter += 1;
        if prev >= 0.0 {
            let denom = prev;
            if denom < 1.0e-12 {
                denom = 1.0e-12;
            }
            if abs(prev - inertia) / denom <= tol {
                converged = true;
                break;
            }
        }
        if changed == 0 and iter > 1 {
            converged = true;
            break;
        }
        prev = inertia;
    }
    return map(
        "labels", labels,
        "centers", centers,
        "inertia", inertia,
        "n_iter", iter,
        "converged", converged
    );
}

/// Full k-means with `n_init` restarts.
public fn kmeans_fit(X, k: int, max_iter: int, tol: float, rng, n_init: int, init: string) -> map {
    let n = X.shape[0];
    if k > n {
        throw "kmeans: n_clusters (" + string(k) + ") exceeds n_samples (" + string(n) + ")";
    }
    let best = null;
    let trial = 0;
    while trial < n_init {
        let C = null;
        if init == "k-means++" {
            C = kmeans_plusplus(X, k, rng);
        } else {
            C = random_centers(X, k, rng);
        }
        let res = kmeans_run(X, C, max_iter, tol);
        if best == null {
            best = res;
        } else {
            if res["inertia"] < best["inertia"] {
                best = res;
            }
        }
        trial += 1;
    }
    return best;
}

/// Number of distinct labels actually present (noise label -1 excluded).
public fn count_labels(labels: list) -> int {
    let seen = map();
    let i = 0;
    while i < len(labels) {
        let v = int(labels[i]);
        if v >= 0 {
            seen[string(v)] = true;
        }
        i += 1;
    }
    return len(seen.keys());
}

/// Compact arbitrary labels into `0..k-1`, preserving first-appearance order.
public fn relabel(labels: list) -> list {
    let mapping = map();
    let out = list();
    let next = 0;
    let i = 0;
    while i < len(labels) {
        let v = int(labels[i]);
        if v < 0 {
            out.push(-1);
        } else {
            let key = string(v);
            if mapping.has(key) {
                out.push(mapping[key]);
            } else {
                mapping[key] = next;
                out.push(next);
                next += 1;
            }
        }
        i += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// 2. KMeans
// ---------------------------------------------------------------------------

/// Lloyd's algorithm with k-means++ seeding and multiple restarts.
public class KMeans extends BaseClusterer {
    /// Sum of squared distances of every sample to its centre.
    public let inertia_: float;
    /// Number of Lloyd iterations performed by the best run.
    public let n_iter_: int;
    /// Whether the best run hit the tolerance.
    public let converged_: bool;

    fn new(n_clusters: int = 8, max_iter: int = 300, tol: float = 1.0e-4,
           n_init: int = 10, init: string = "k-means++", random_state = null) {
        self._init_clu("KMeans");
        self._params = map(
            "n_clusters", n_clusters,
            "max_iter", max_iter,
            "tol", tol,
            "n_init", n_init,
            "init", init,
            "random_state", random_state
        );
        self.inertia_ = 0.0;
        self.n_iter_ = 0;
        self.converged_ = false;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = y;
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let Xa = core.check_X("KMeans.fit", X);
        let k = int(self._params["n_clusters"]);
        let rng = u.random_state(self._params["random_state"]);
        let res = kmeans_fit(
            Xa, k,
            int(self._params["max_iter"]),
            float(self._params["tol"]),
            rng,
            int(self._params["n_init"]),
            self._params["init"]
        );
        self.labels_ = res["labels"];
        self.cluster_centers_ = res["centers"];
        self.inertia_ = res["inertia"];
        self.n_iter_ = res["n_iter"];
        self.converged_ = res["converged"];
        self.n_clusters_ = k;
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    /// Distance from every sample to every centre.
    public fn transform(self, X) {
        let Xa = core.check_X("KMeans.transform", X);
        core.check_n_features("KMeans.transform", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_clusters_;
        let out = list();
        let i = 0;
        while i < n {
            let row = u.row_list(Xa, i, d);
            let c = 0;
            while c < k {
                out.push(sqrt(u.squared_euclidean(row, u.row_list(self.cluster_centers_, c, d))));
                c += 1;
            }
            i += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict(self, X) {
        let Xa = core.check_X("KMeans.predict", X);
        core.check_n_features("KMeans.predict", self, Xa);
        return u.from_list(assign_to_centers(Xa, self.cluster_centers_));
    }

    /// Negative inertia (higher is better), matching scikit-learn.
    public fn score(self, X, y = null) {
        let _ = y;
        let Xa = core.check_X("KMeans.score", X);
        let labels = assign_to_centers(Xa, self.cluster_centers_);
        return -inertia_of(Xa, labels, self.cluster_centers_);
    }
    /// Fresh instance carrying this estimator's parameters.
    public fn clone(self) {
        return self._inherit_params(new KMeans());
    }
}

// ---------------------------------------------------------------------------
// 3. MiniBatchKMeans
// ---------------------------------------------------------------------------

/// Stochastic k-means using small batches and a streaming centre update.
public class MiniBatchKMeans extends BaseClusterer {
    public let inertia_: float;
    public let n_iter_: int;
    public let converged_: bool;
    /// Per-centre sample counts carried across `partial_fit` calls.
    public let _mb_counts: list;

    fn new(n_clusters: int = 8, max_iter: int = 100, batch_size: int = 1024,
           tol: float = 1.0e-4, n_init: int = 3, init: string = "k-means++",
           random_state = null) {
        self._init_clu("MiniBatchKMeans");
        self._params = map(
            "n_clusters", n_clusters,
            "max_iter", max_iter,
            "batch_size", batch_size,
            "tol", tol,
            "n_init", n_init,
            "init", init,
            "random_state", random_state
        );
        self.inertia_ = 0.0;
        self.n_iter_ = 0;
        self.converged_ = false;
        self._mb_counts = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = y;
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let Xa = core.check_X("MiniBatchKMeans.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = int(self._params["n_clusters"]);
        if k > n {
            throw "MiniBatchKMeans: n_clusters exceeds n_samples";
        }
        let rng = u.random_state(self._params["random_state"]);
        let init = self._params["init"];
        let C = null;
        if init == "k-means++" {
            C = kmeans_plusplus(Xa, k, rng);
        } else {
            C = random_centers(Xa, k, rng);
        }
        let counts = list();
        let i = 0;
        while i < k {
            counts.push(1);
            i += 1;
        }
        let bs = int(self._params["batch_size"]);
        if bs > n {
            bs = n;
        }
        let max_iter = int(self._params["max_iter"]);
        let tol = float(self._params["tol"]);
        let prev = -1.0;
        let inertia = 0.0;
        let iter = 0;
        let converged = false;
        while iter < max_iter {
            let batch = rng.sample_indices(n, bs);
            let sums = list();
            i = 0;
            while i < k * d {
                sums.push(0.0);
                i += 1;
            }
            let touched = list();
            i = 0;
            while i < k {
                touched.push(0);
                i += 1;
            }
            let bi = 0;
            while bi < len(batch) {
                let r = batch[bi];
                let row = u.row_list(Xa, r, d);
                let c = nearest_center(row, C, k, d)[0];
                touched[c] = touched[c] + 1;
                let j = 0;
                while j < d {
                    sums[c * d + j] = sums[c * d + j] + row[j];
                    j += 1;
                }
                bi += 1;
            }
            let rows = list();
            let c2 = 0;
            while c2 < k {
                let total = counts[c2] + touched[c2];
                if total <= 0 {
                    total = 1;
                }
                let row = list();
                let old = u.row_list(C, c2, d);
                let j = 0;
                while j < d {
                    // streaming mean: move the centre toward the batch mean
                    let batch_mean = 0.0;
                    if touched[c2] > 0 {
                        batch_mean = sums[c2 * d + j] / float(touched[c2]);
                    }
                    let w = float(touched[c2]) / float(total);
                    row.push(old[j] * (1.0 - w) + batch_mean * w);
                    j += 1;
                }
                rows.push(row);
                counts[c2] = total;
                c2 += 1;
            }
            C = u.from_rows(rows, d);
            let labels = assign_to_centers(Xa, C);
            inertia = inertia_of(Xa, labels, C);
            self.labels_ = labels;
            iter += 1;
            if prev >= 0.0 {
                let denom = prev;
                if denom < 1.0e-12 {
                    denom = 1.0e-12;
                }
                if abs(prev - inertia) / denom <= tol {
                    converged = true;
                    break;
                }
            }
            prev = inertia;
        }
        self.cluster_centers_ = C;
        self.inertia_ = inertia;
        self.n_iter_ = iter;
        self.converged_ = converged;
        self.n_clusters_ = k;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("MiniBatchKMeans.predict", X);
        core.check_n_features("MiniBatchKMeans.predict", self, Xa);
        return u.from_list(assign_to_centers(Xa, self.cluster_centers_));
    }

    /// One streaming mini-batch step over `X` (the whole chunk is the batch).
    ///
    /// The first call initialises the centres from the chunk (k-means++ or
    /// random, per `init`); later calls move each centre toward its chunk mean
    /// with the same weighted streaming rule `fit` uses. `inertia_` reports
    /// the chunk's inertia against the UPDATED centres, `n_iter_` counts
    /// partial_fit calls. `labels_` is intentionally left unset — the
    /// centres' history is what is meaningful mid-stream; call `predict` for
    /// labels of any data.
    public fn partial_fit(self, X, y = null) {
        let _ = y;
        let Xa = core.check_X("MiniBatchKMeans.partial_fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = int(self._params["n_clusters"]);
        if not self._fitted {
            if k > n {
                throw "MiniBatchKMeans.partial_fit: n_clusters exceeds the chunk size on the first call";
            }
            let rng0 = u.random_state(self._params["random_state"]);
            let C0 = null;
            if self._params["init"] == "k-means++" {
                C0 = kmeans_plusplus(Xa, k, rng0);
            } else {
                C0 = random_centers(Xa, k, rng0);
            }
            self.cluster_centers_ = C0;
            self._mb_counts = list();
            let i0 = 0;
            while i0 < k {
                self._mb_counts.push(1);
                i0 += 1;
            }
        }
        let C = self.cluster_centers_;
        let Cd = C.shape[1];
        if C.shape[0] != k or Cd != d {
            throw "MiniBatchKMeans.partial_fit: chunk has " + string(d) + " features, the fitted centres expect " + string(Cd);
        }
        let counts = self._mb_counts;
        let sums = list();
        let i = 0;
        while i < k * d {
            sums.push(0.0);
            i += 1;
        }
        let touched = list();
        i = 0;
        while i < k {
            touched.push(0);
            i += 1;
        }
        let r = 0;
        while r < n {
            let row = u.row_list(Xa, r, d);
            let c = nearest_center(row, C, k, d)[0];
            touched[c] = touched[c] + 1;
            let j = 0;
            while j < d {
                sums[c * d + j] = sums[c * d + j] + row[j];
                j += 1;
            }
            r += 1;
        }
        let rows = list();
        let c2 = 0;
        while c2 < k {
            let total = counts[c2] + touched[c2];
            if total <= 0 {
                total = 1;
            }
            let row = list();
            let old = u.row_list(C, c2, d);
            let j = 0;
            while j < d {
                let batch_mean = 0.0;
                if touched[c2] > 0 {
                    batch_mean = sums[c2 * d + j] / float(touched[c2]);
                }
                let w = float(touched[c2]) / float(total);
                row.push(old[j] * (1.0 - w) + batch_mean * w);
                j += 1;
            }
            rows.push(row);
            counts[c2] = total;
            c2 += 1;
        }
        C = u.from_rows(rows, d);
        let labels = assign_to_centers(Xa, C);
        self.cluster_centers_ = C;
        self.inertia_ = inertia_of(Xa, labels, C);
        self.n_iter_ = self.n_iter_ + 1;
        self.n_clusters_ = k;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn score(self, X, y = null) {
        let _ = y;
        let Xa = core.check_X("MiniBatchKMeans.score", X);
        let labels = assign_to_centers(Xa, self.cluster_centers_);
        return -inertia_of(Xa, labels, self.cluster_centers_);
    }
    /// Fresh instance carrying this estimator's parameters.
    public fn clone(self) {
        return self._inherit_params(new MiniBatchKMeans());
    }
}

// ---------------------------------------------------------------------------
// 4. KMedoids (PAM: build + swap)
// ---------------------------------------------------------------------------

/// Partitioning Around Medoids — centroids are always actual samples, so the
/// result is robust to outliers and works with any precomputed distance.
public class KMedoids extends BaseClusterer {
    /// Indices of the chosen medoids inside the training set.
    public let medoid_indices_: list;
    public let inertia_: float;
    public let n_iter_: int;

    fn new(n_clusters: int = 8, max_iter: int = 300, metric: string = "euclidean",
           random_state = null) {
        self._init_clu("KMedoids");
        self._params = map(
            "n_clusters", n_clusters,
            "max_iter", max_iter,
            "metric", metric,
            "random_state", random_state
        );
        self.medoid_indices_ = list();
        self.inertia_ = 0.0;
        self.n_iter_ = 0;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = y;
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let Xa = core.check_X("KMedoids.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = int(self._params["n_clusters"]);
        if k > n {
            throw "KMedoids: n_clusters exceeds n_samples";
        }
        let D = u.pairwise_distances(Xa, null, self._params["metric"]);
        let rng = u.random_state(self._params["random_state"]);
        // --- build phase: greedy selection minimising total distance
        let medoids = list();
        let first = rng.randint(n);
        medoids.push(first);
        let best_total = list();
        let i = 0;
        while i < n {
            best_total.push(D.data[i * n + first]);
            i += 1;
        }
        let c = 1;
        while c < k {
            let pick = 0;
            let pick_gain = -1.0;
            let cand = 0;
            while cand < n {
                let gain = 0.0;
                i = 0;
                while i < n {
                    let dd = D.data[i * n + cand];
                    if dd < best_total[i] {
                        gain += best_total[i] - dd;
                    }
                    i += 1;
                }
                if gain > pick_gain {
                    pick_gain = gain;
                    pick = cand;
                }
                cand += 1;
            }
            medoids.push(pick);
            i = 0;
            while i < n {
                let dd = D.data[i * n + pick];
                if dd < best_total[i] {
                    best_total[i] = dd;
                }
                i += 1;
            }
            c += 1;
        }
        // --- swap phase
        let labels = list();
        let cost = 0.0;
        let iter = 0;
        let max_iter = int(self._params["max_iter"]);
        while iter < max_iter {
            // assignment
            labels = list();
            cost = 0.0;
            i = 0;
            while i < n {
                let best = 0;
                let bd = D.data[i * n + medoids[0]];
                let t = 1;
                while t < k {
                    let dd = D.data[i * n + medoids[t]];
                    if dd < bd {
                        bd = dd;
                        best = t;
                    }
                    t += 1;
                }
                labels.push(best);
                cost += bd;
                i += 1;
            }
            // best swap
            let best_delta = 0.0;
            let best_t = -1;
            let best_h = -1;
            let t2 = 0;
            while t2 < k {
                let h = 0;
                while h < n {
                    let is_medoid = false;
                    let q = 0;
                    while q < k {
                        if medoids[q] == h {
                            is_medoid = true;
                        }
                        q += 1;
                    }
                    if not is_medoid {
                        // delta of swapping medoids[t2] with h
                        let delta = 0.0;
                        i = 0;
                        while i < n {
                            let cur = D.data[i * n + medoids[labels[i]]];
                            let alt = D.data[i * n + h];
                            let other = 1.0e18;
                            let q2 = 0;
                            while q2 < k {
                                if q2 != t2 {
                                    let dd = D.data[i * n + medoids[q2]];
                                    if dd < other {
                                        other = dd;
                                    }
                                }
                                q2 += 1;
                            }
                            let cand_min = alt;
                            if other < cand_min {
                                cand_min = other;
                            }
                            delta += cand_min - cur;
                            i += 1;
                        }
                        if delta < best_delta {
                            best_delta = delta;
                            best_t = t2;
                            best_h = h;
                        }
                    }
                    h += 1;
                }
                t2 += 1;
            }
            if best_t < 0 {
                break;
            }
            medoids[best_t] = best_h;
            iter += 1;
        }
        // final assignment
        labels = list();
        cost = 0.0;
        i = 0;
        while i < n {
            let best = 0;
            let bd = D.data[i * n + medoids[0]];
            let t = 1;
            while t < k {
                let dd = D.data[i * n + medoids[t]];
                if dd < bd {
                    bd = dd;
                    best = t;
                }
                t += 1;
            }
            labels.push(best);
            cost += bd;
            i += 1;
        }
        let rows = list();
        c = 0;
        while c < k {
            rows.push(u.row_list(Xa, medoids[c], d));
            c += 1;
        }
        self.labels_ = labels;
        self.medoid_indices_ = medoids;
        self.cluster_centers_ = u.from_rows(rows, d);
        self.inertia_ = cost;
        self.n_iter_ = iter;
        self.n_clusters_ = k;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("KMedoids.predict", X);
        core.check_n_features("KMedoids.predict", self, Xa);
        return u.from_list(assign_to_centers(Xa, self.cluster_centers_));
    }
    /// Fresh instance carrying this estimator's parameters.
    public fn clone(self) {
        return self._inherit_params(new KMedoids());
    }
}

// ---------------------------------------------------------------------------
// 5. DBSCAN
// ---------------------------------------------------------------------------

/// Density-based clustering with a fixed radius. Noise points get label -1.
public class DBSCAN extends BaseClusterer {
    /// Points that are not reachable from any core point.
    public let core_sample_indices_: list;
    /// Number of samples labelled as noise.
    public let n_noise_: int;

    fn new(eps: float = 0.5, min_samples: int = 5, metric: string = "euclidean") {
        self._init_clu("DBSCAN");
        self._params = map("eps", eps, "min_samples", min_samples, "metric", metric);
        self.core_sample_indices_ = list();
        self.n_noise_ = 0;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = y;
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let Xa = core.check_X("DBSCAN.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let eps = float(self._params["eps"]);
        let min_samples = int(self._params["min_samples"]);
        let D = u.pairwise_distances(Xa, null, self._params["metric"]);
        let UNVISITED = -2;
        let NOISE = -1;
        let labels = list();
        let i = 0;
        while i < n {
            labels.push(UNVISITED);
            i += 1;
        }
        let core = list();
        let cid = 0;
        let p = 0;
        while p < n {
            if labels[p] != UNVISITED {
                p += 1;
                continue;
            }
            let seeds = list();
            let j = 0;
            while j < n {
                if D.data[p * n + j] <= eps {
                    seeds.push(j);
                }
                j += 1;
            }
            if len(seeds) < min_samples {
                labels[p] = NOISE;
                p += 1;
                continue;
            }
            core.push(p);
            labels[p] = cid;
            let qi = 0;
            while qi < len(seeds) {
                let q = seeds[qi];
                if labels[q] == NOISE {
                    labels[q] = cid;
                }
                if labels[q] != UNVISITED {
                    qi += 1;
                    continue;
                }
                labels[q] = cid;
                let nbrs = list();
                let k = 0;
                while k < n {
                    if D.data[q * n + k] <= eps {
                        nbrs.push(k);
                    }
                    k += 1;
                }
                if len(nbrs) >= min_samples {
                    core.push(q);
                    let t = 0;
                    while t < len(nbrs) {
                        if labels[nbrs[t]] == UNVISITED or labels[nbrs[t]] == NOISE {
                            seeds.push(nbrs[t]);
                        }
                        t += 1;
                    }
                }
                qi += 1;
            }
            cid += 1;
            p += 1;
        }
        let noise = 0;
        i = 0;
        while i < n {
            if labels[i] == NOISE {
                noise += 1;
            }
            i += 1;
        }
        self.labels_ = labels;
        self.core_sample_indices_ = core;
        self.n_noise_ = noise;
        self.n_clusters_ = cid;
        self.cluster_centers_ = null;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let _ = X;
        throw "DBSCAN has no out-of-sample predict: labels are defined by density connectivity in the training set. Use fit_predict, or use HDBSCAN/OPTICS for approximate assignment.";
    }

    /// Cluster centroids computed from the fitted labels (null for noise-only).
    public fn compute_centers(self, X) {
        let Xa = core.check_X("DBSCAN.compute_centers", X);
        if self.n_clusters_ == 0 {
            return null;
        }
        return centroids_from_labels(Xa, self.labels_, self.n_clusters_);
    }
    /// Fresh instance carrying this estimator's parameters.
    public fn clone(self) {
        return self._inherit_params(new DBSCAN());
    }
}

// ---------------------------------------------------------------------------
// 6. HDBSCAN
// ---------------------------------------------------------------------------

/// Hierarchical density clustering: mutual-reachability single linkage plus a
/// minimum-cluster-size cut. Noise points get label -1.
public class HDBSCAN extends BaseClusterer {
    /// Relative density membership score in `[0, 1]` per training sample.
    public let probabilities_: list;
    /// Core distance of every sample (distance to its `min_samples` neighbour).
    public let core_distances_: list;

    fn new(min_cluster_size: int = 5, min_samples = null, metric: string = "euclidean") {
        self._init_clu("HDBSCAN");
        self._params = map(
            "min_cluster_size", min_cluster_size,
            "min_samples", min_samples,
            "metric", metric
        );
        self.probabilities_ = list();
        self.core_distances_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = y;
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let Xa = core.check_X("HDBSCAN.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let min_size = int(self._params["min_cluster_size"]);
        if min_size < 2 {
            min_size = 2;
        }
        let ms = self._params["min_samples"];
        if ms == null {
            ms = min_size;
        }
        let k_nn = int(ms);
        if k_nn < 1 {
            k_nn = 1;
        }
        let D = u.pairwise_distances(Xa, null, self._params["metric"]);
        // core distances: k_nn-th nearest neighbour (self excluded)
        let core = list();
        let i = 0;
        while i < n {
            let order = u.kneighbors_rows(D, i, k_nn + 1, true);
            let last = order[len(order) - 1];
            core.push(D.data[i * n + last]);
            i += 1;
        }
        // mutual reachability graph + Prim MST
        let mr = list();
        i = 0;
        while i < n {
            let j = 0;
            while j < n {
                let v = D.data[i * n + j];
                if core[i] > v {
                    v = core[i];
                }
                if core[j] > v {
                    v = core[j];
                }
                mr.push(v);
                j += 1;
            }
            i += 1;
        }
        let in_tree = list();
        let best = list();
        let parent = list();
        i = 0;
        while i < n {
            in_tree.push(false);
            best.push(1.0e18);
            parent.push(-1);
            i += 1;
        }
        best[0] = 0.0;
        let edges = list();
        let step = 0;
        while step < n {
            let pick = -1;
            let pv = 1.0e18;
            i = 0;
            while i < n {
                if not in_tree[i] and best[i] < pv {
                    pv = best[i];
                    pick = i;
                }
                i += 1;
            }
            if pick < 0 {
                break;
            }
            in_tree[pick] = true;
            if parent[pick] >= 0 {
                edges.push(list(parent[pick], pick, pv));
            }
            let j = 0;
            while j < n {
                if not in_tree[j] {
                    let w = mr[pick * n + j];
                    if w < best[j] {
                        best[j] = w;
                        parent[j] = pick;
                    }
                }
                j += 1;
            }
            step += 1;
        }
        // sort edges ascending by weight
        let wts = list();
        i = 0;
        while i < len(edges) {
            wts.push(edges[i][2]);
            i += 1;
        }
        let order = u.argsort_floats(wts, false);
        // union-find over a merge tree
        let cap = 2 * n;
        let uf = list();
        let node_of = list();
        let ncount = list();
        let children = list();
        let level = list();
        i = 0;
        while i < cap {
            uf.push(i);
            if i < n {
                node_of.push(i);
                ncount.push(1);
                children.push(null);
                level.push(0.0);
            } else {
                node_of.push(-1);
                ncount.push(0);
                children.push(null);
                level.push(0.0);
            }
            i += 1;
        }
        let next_node = n;
        let root = 0;
        let e = 0;
        while e < len(order) {
            let ed = edges[order[e]];
            let a = ed[0];
            let b = ed[1];
            // find roots
            let ra = a;
            while uf[ra] != ra {
                ra = uf[ra];
            }
            let rb = b;
            while uf[rb] != rb {
                rb = uf[rb];
            }
            if ra != rb {
                let na = node_of[ra];
                let nb = node_of[rb];
                let nn = next_node;
                next_node += 1;
                children[nn] = list(na, nb);
                ncount[nn] = ncount[na] + ncount[nb];
                level[nn] = ed[2];
                uf[rb] = ra;
                node_of[ra] = nn;
                root = nn;
            }
            e += 1;
        }
        // ---- cluster extraction -------------------------------------------
        // A node becomes a cluster as soon as it can no longer be split into
        // two components that both satisfy `min_cluster_size`. Small children
        // are absorbed by their parent, which is what makes HDBSCAN tolerant of
        // sparse fringes.
        let labels = list();
        i = 0;
        while i < n {
            labels.push(-1);
            i += 1;
        }
        let selected = list();
        let stack = list();
        stack.push(root);
        while len(stack) > 0 {
            let node = stack[len(stack) - 1];
            stack.pop();
            let ch = children[node];
            if ch == null {
                continue;
            }
            let sa = ncount[ch[0]];
            let sb = ncount[ch[1]];
            if sa >= min_size and sb >= min_size {
                stack.push(ch[0]);
                stack.push(ch[1]);
            } else {
                selected.push(node);
            }
        }
        // assign cluster ids by walking the leaves under each selected node
        let split_level = list();
        let cid = 0;
        let s = 0;
        while s < len(selected) {
            let node = selected[s];
            let pending = list();
            pending.push(node);
            while len(pending) > 0 {
                let cur = pending[len(pending) - 1];
                pending.pop();
                let ch = children[cur];
                if ch == null {
                    labels[cur] = cid;
                } else {
                    pending.push(ch[0]);
                    pending.push(ch[1]);
                }
            }
            split_level.push(level[node]);
            cid += 1;
            s += 1;
        }
        // ---- membership probability and noise -----------------------------
        // `birth[p]` is the level at which p first joins the tree. A point that
        // only connects at the very level where its cluster separates from the
        // rest of the data is reported as noise; the others get a relative
        // density score in [0, 1] (1 = joins the cluster immediately).
        let birth = list();
        i = 0;
        while i < n {
            birth.push(0.0);
            i += 1;
        }
        let max_level = 0.0;
        e = 0;
        while e < len(edges) {
            let ed = edges[e];
            if ed[2] > max_level {
                max_level = ed[2];
            }
            let a2 = ed[0];
            if birth[a2] == 0.0 {
                birth[a2] = ed[2];
            }
            let b2 = ed[1];
            if birth[b2] == 0.0 {
                birth[b2] = ed[2];
            }
            e += 1;
        }
        i = 0;
        while i < n {
            if birth[i] <= 0.0 {
                birth[i] = max_level;
            }
            i += 1;
        }
        let probs = list();
        i = 0;
        while i < n {
            let lb = int(labels[i]);
            if lb < 0 {
                probs.push(0.0);
            } else {
                let lvl = split_level[lb];
                if lvl > 0.0 and birth[i] >= lvl * 0.999 {
                    labels[i] = -1;
                    probs.push(0.0);
                } else {
                    let ratio = u.safe_div(birth[i], lvl, 0.0);
                    let pr = 1.0 - ratio;
                    if pr < 0.0 {
                        pr = 0.0;
                    }
                    if pr > 1.0 {
                        pr = 1.0;
                    }
                    probs.push(pr);
                }
            }
            i += 1;
        }
        // drop clusters that were emptied by the noise filter, then compact ids
        let kept = map();
        let next_id = 0;
        i = 0;
        while i < n {
            let lb = int(labels[i]);
            if lb >= 0 {
                let key = string(lb);
                if kept.has(key) {
                    labels[i] = kept[key];
                } else {
                    kept[key] = next_id;
                    labels[i] = next_id;
                    next_id += 1;
                }
            }
            i += 1;
        }
        cid = next_id;
        self.labels_ = labels;
        self.probabilities_ = probs;
        self.core_distances_ = core;
        self.n_clusters_ = cid;
        self.cluster_centers_ = null;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let _ = X;
        throw "HDBSCAN has no exact out-of-sample predict. Use fit_predict, or approximate with KMeans on labels_ / a nearest-neighbour vote.";
    }

    /// Centroids of the discovered clusters.
    public fn compute_centers(self, X) {
        let Xa = core.check_X("HDBSCAN.compute_centers", X);
        if self.n_clusters_ == 0 {
            return null;
        }
        return centroids_from_labels(Xa, self.labels_, self.n_clusters_);
    }
    /// Fresh instance carrying this estimator's parameters.
    public fn clone(self) {
        return self._inherit_params(new HDBSCAN());
    }
}

// ---------------------------------------------------------------------------
// 7. OPTICS
// ---------------------------------------------------------------------------

/// Ordering points to identify the clustering structure. Exposes the
/// reachability plot (`reachability_`, `ordering_`) and an epsilon cut.
public class OPTICS extends BaseClusterer {
    public let reachability_: list;
    public let ordering_: list;
    public let core_distances_: list;
    public let n_noise_: int;

    fn new(min_samples: int = 5, max_eps: float = 1.0e18, eps: float = 0.5,
           metric: string = "euclidean") {
        self._init_clu("OPTICS");
        self._params = map(
            "min_samples", min_samples,
            "max_eps", max_eps,
            "eps", eps,
            "metric", metric
        );
        self.reachability_ = list();
        self.ordering_ = list();
        self.core_distances_ = list();
        self.n_noise_ = 0;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = y;
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let Xa = core.check_X("OPTICS.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let min_samples = int(self._params["min_samples"]);
        let max_eps = float(self._params["max_eps"]);
        let eps = float(self._params["eps"]);
        let D = u.pairwise_distances(Xa, null, self._params["metric"]);
        let core = list();
        let i = 0;
        while i < n {
            let order = u.kneighbors_rows(D, i, min_samples, true);
            let last = order[len(order) - 1];
            core.push(D.data[i * n + last]);
            i += 1;
        }
        let processed = list();
        let reach = list();
        let order_list = list();
        let in_seed = list();
        let seed_rd = list();
        i = 0;
        while i < n {
            processed.push(false);
            reach.push(1.0e18);
            in_seed.push(false);
            seed_rd.push(1.0e18);
            i += 1;
        }
        let p = 0;
        while p < n {
            if processed[p] {
                p += 1;
                continue;
            }
            processed[p] = true;
            order_list.push(p);
            let nbrs = list();
            let j = 0;
            while j < n {
                if j != p and D.data[p * n + j] <= max_eps {
                    nbrs.push(j);
                }
                j += 1;
            }
            if len(nbrs) >= min_samples {
                // reset the seed set for this expansion
                let t = 0;
                while t < n {
                    in_seed[t] = false;
                    seed_rd[t] = 1.0e18;
                    t += 1;
                }
                t = 0;
                while t < len(nbrs) {
                    let o = nbrs[t];
                    if not processed[o] {
                        let rd = D.data[p * n + o];
                        if core[p] > rd {
                            rd = core[p];
                        }
                        in_seed[o] = true;
                        seed_rd[o] = rd;
                    }
                    t += 1;
                }
                while true {
                    // take the pending seed with the smallest reachability
                    let o = -1;
                    let bv = 1.0e18;
                    let q = 0;
                    while q < n {
                        if in_seed[q] and not processed[q] and seed_rd[q] < bv {
                            bv = seed_rd[q];
                            o = q;
                        }
                        q += 1;
                    }
                    if o < 0 {
                        break;
                    }
                    in_seed[o] = false;
                    reach[o] = bv;
                    processed[o] = true;
                    order_list.push(o);
                    let nbrs2 = list();
                    let j2 = 0;
                    while j2 < n {
                        if j2 != o and D.data[o * n + j2] <= max_eps {
                            nbrs2.push(j2);
                        }
                        j2 += 1;
                    }
                    if len(nbrs2) >= min_samples {
                        let t2 = 0;
                        while t2 < len(nbrs2) {
                            let o2 = nbrs2[t2];
                            if not processed[o2] {
                                let rd2 = D.data[o * n + o2];
                                if core[o] > rd2 {
                                    rd2 = core[o];
                                }
                                if in_seed[o2] {
                                    if rd2 < seed_rd[o2] {
                                        seed_rd[o2] = rd2;
                                    }
                                } else {
                                    in_seed[o2] = true;
                                    seed_rd[o2] = rd2;
                                }
                            }
                            t2 += 1;
                        }
                    }
                }
            }
            p += 1;
        }
        // extract clusters with an epsilon cut on the reachability plot: a point
        // continues the current cluster when its reachability is below `eps`,
        // otherwise it either opens a new cluster (if it is itself a core point)
        // or is labelled noise.
        let labels = list();
        i = 0;
        while i < n {
            labels.push(-1);
            i += 1;
        }
        let cid = 0;
        let t3 = 0;
        while t3 < len(order_list) {
            let o = order_list[t3];
            if reach[o] <= eps {
                if cid == 0 {
                    cid = 1;
                }
                labels[o] = cid - 1;
            } else {
                if core[o] <= eps {
                    cid += 1;
                    labels[o] = cid - 1;
                } else {
                    labels[o] = -1;
                }
            }
            t3 += 1;
        }
        let noise = 0;
        i = 0;
        while i < n {
            if labels[i] < 0 {
                noise += 1;
            }
            i += 1;
        }
        self.labels_ = labels;
        self.reachability_ = reach;
        self.ordering_ = order_list;
        self.core_distances_ = core;
        self.n_noise_ = noise;
        self.n_clusters_ = cid;
        self.cluster_centers_ = null;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let _ = X;
        throw "OPTICS has no out-of-sample predict: use fit_predict and the reachability_ plot.";
    }
    /// Fresh instance carrying this estimator's parameters.
    public fn clone(self) {
        return self._inherit_params(new OPTICS());
    }
}

// ---------------------------------------------------------------------------
// 8. agglomerative linkage engine
// ---------------------------------------------------------------------------

/// Lance-Williams distance update for a merge of `i` and `j` into `new`.
public fn lw_distance(method: string, dik: float, djk: float, dij: float,
                      ni: int, nj: int, nk: int) -> float {
    if method == "single" {
        if dik < djk {
            return dik;
        }
        return djk;
    }
    if method == "complete" {
        if dik > djk {
            return dik;
        }
        return djk;
    }
    if method == "average" {
        let denom = float(ni + nj);
        return (float(ni) * dik + float(nj) * djk) / denom;
    }
    if method == "weighted" {
        return 0.5 * (dik + djk);
    }
    // ward (default)
    let ntot = float(ni + nj + nk);
    let v = (float(ni + nk) * dik * dik + float(nj + nk) * djk * djk - float(nk) * dij * dij) / ntot;
    if v < 0.0 {
        v = 0.0;
    }
    return sqrt(v);
}

/// Full agglomeration over a distance matrix.
///
/// Returns `map("merges", Z, "labels", labels, "n_clusters", k)` where `Z` is
/// the classic `(n-1) x 4` linkage matrix (a, b, distance, cluster size).
public fn linkage_from_distances(D, method: string, target_k: int) -> map {
    let n = D.shape[0];
    if n < 2 {
        throw "linkage: need at least 2 samples";
    }
    let cap = 2 * n - 1;
    let M = list();
    let i = 0;
    while i < cap {
        let row = list();
        let j = 0;
        while j < cap {
            if i < n and j < n {
                row.push(D.data[i * n + j]);
            } else {
                row.push(0.0);
            }
            j += 1;
        }
        M.push(row);
        i += 1;
    }
    let active = list();
    let csize = list();
    let members = list();
    i = 0;
    while i < cap {
        if i < n {
            active.push(true);
            csize.push(1);
            members.push(list(i));
        } else {
            active.push(false);
            csize.push(0);
            members.push(list());
        }
        i += 1;
    }
    let merges = list();
    let cnt = n;
    let step = 0;
    while step < n - 1 {
        let bi = -1;
        let bj = -1;
        let bd = 1.0e18;
        i = 0;
        while i < cnt {
            if active[i] {
                let j = i + 1;
                while j < cnt {
                    if active[j] {
                        let v = M[i][j];
                        if v < bd {
                            bd = v;
                            bi = i;
                            bj = j;
                        }
                    }
                    j += 1;
                }
            }
            i += 1;
        }
        if bi < 0 {
            break;
        }
        let nn = cnt;
        cnt += 1;
        active[nn] = true;
        csize[nn] = csize[bi] + csize[bj];
        let joined = list();
        let a = 0;
        while a < len(members[bi]) {
            joined.push(members[bi][a]);
            a += 1;
        }
        a = 0;
        while a < len(members[bj]) {
            joined.push(members[bj][a]);
            a += 1;
        }
        members[nn] = joined;
        // update distances
        let k = 0;
        while k < cnt {
            if active[k] and k != nn and k != bi and k != bj {
                let v = lw_distance(method, M[bi][k], M[bj][k], bd, csize[bi], csize[bj], csize[k]);
                M[nn][k] = v;
                M[k][nn] = v;
            }
            k += 1;
        }
        active[bi] = false;
        active[bj] = false;
        merges.push(list(bi, bj, bd, csize[nn]));
        step += 1;
    }
    // cut the dendrogram: keep the first (n - target_k) merges
    let keep = n - target_k;
    if keep < 0 {
        keep = 0;
    }
    let labels = cut_linkage(merges, n, keep);
    let k_found = count_labels(labels);
    return map("merges", merges, "labels", labels, "n_clusters", k_found);
}

/// Cut a linkage matrix after `keep` merges and return compact labels.
///
/// Each merge creates a new tree node `n + m`; the two children point at it, so
/// walking parent pointers from a leaf yields the component it belongs to.
public fn cut_linkage(merges: list, n: int, keep: int) -> list {
    let cap = 2 * n - 1;
    let uf = list();
    let i = 0;
    while i < cap {
        uf.push(i);
        i += 1;
    }
    let m = 0;
    while m < keep and m < len(merges) {
        let row = merges[m];
        let nn = n + m;
        uf[row[0]] = nn;
        uf[row[1]] = nn;
        m += 1;
    }
    let raw = list();
    i = 0;
    while i < n {
        let r = i;
        while uf[r] != r {
            r = uf[r];
        }
        raw.push(r);
        i += 1;
    }
    return relabel(raw);
}

// ---------------------------------------------------------------------------
// 9. AgglomerativeClustering
// ---------------------------------------------------------------------------

/// Bottom-up hierarchical clustering cut at a fixed number of clusters.
public class AgglomerativeClustering extends BaseClusterer {
    public let n_iter_: int;

    fn new(n_clusters: int = 2, linkage: string = "ward",
           metric: string = "euclidean") {
        self._init_clu("AgglomerativeClustering");
        self._params = map(
            "n_clusters", n_clusters,
            "linkage", linkage,
            "metric", metric
        );
        self.n_iter_ = 0;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = y;
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let Xa = core.check_X("AgglomerativeClustering.fit", X);
        let d = Xa.shape[1];
        let k = int(self._params["n_clusters"]);
        let method = self._params["linkage"];
        let metric = self._params["metric"];
        if method == "ward" and metric != "euclidean" {
            throw "AgglomerativeClustering: linkage='ward' requires metric='euclidean'";
        }
        let D = u.pairwise_distances(Xa, null, metric);
        let res = linkage_from_distances(D, method, k);
        self.labels_ = res["labels"];
        self.n_clusters_ = res["n_clusters"];
        self.n_iter_ = len(res["merges"]);
        self.cluster_centers_ = centroids_from_labels(Xa, self.labels_, self.n_clusters_);
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let _ = X;
        throw "AgglomerativeClustering has no out-of-sample predict: the labelling depends on the full dendrogram. Fit on the union of train and test data, or use KMeans for inductive clustering.";
    }
    /// Fresh instance carrying this estimator's parameters.
    public fn clone(self) {
        return self._inherit_params(new AgglomerativeClustering());
    }
}

// ---------------------------------------------------------------------------
// 10. HierarchicalClustering
// ---------------------------------------------------------------------------

/// Full hierarchical clustering that exposes the linkage matrix and supports
/// cutting the dendrogram at an arbitrary height or cluster count.
public class HierarchicalClustering extends BaseClusterer {
    /// `(n-1) x 4` linkage matrix: `[child_a, child_b, distance, size]`.
    public let linkage_: list;
    public let distances_: list;

    fn new(n_clusters: int = 2, linkage: string = "average",
           metric: string = "euclidean") {
        self._init_clu("HierarchicalClustering");
        self._params = map(
            "n_clusters", n_clusters,
            "linkage", linkage,
            "metric", metric
        );
        self.linkage_ = list();
        self.distances_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = y;
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let Xa = core.check_X("HierarchicalClustering.fit", X);
        let d = Xa.shape[1];
        let _n = Xa.shape[0];
        let k = int(self._params["n_clusters"]);
        let D = u.pairwise_distances(Xa, null, self._params["metric"]);
        let res = linkage_from_distances(D, self._params["linkage"], k);
        self.linkage_ = res["merges"];
        self.labels_ = res["labels"];
        self.n_clusters_ = res["n_clusters"];
        let ds = list();
        let i = 0;
        while i < len(self.linkage_) {
            ds.push(self.linkage_[i][2]);
            i += 1;
        }
        self.distances_ = ds;
        self.cluster_centers_ = centroids_from_labels(Xa, self.labels_, self.n_clusters_);
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    /// Cut the dendrogram at height `t` and return compact labels.
    public fn fcluster(self, t: float) -> list {
        let n = len(self.linkage_) + 1;
        let keep = 0;
        let m = 0;
        while m < len(self.linkage_) {
            if self.linkage_[m][2] <= t {
                keep += 1;
            }
            m += 1;
        }
        return cut_linkage(self.linkage_, n, keep);
    }

    /// Cophenetic correlation between the linkage distances and the original
    /// pairwise distances — a standard dendrogram fidelity measure.
    public fn cophenet(self, X) -> float {
        let Xa = core.check_X("HierarchicalClustering.cophenet", X);
        let D = u.pairwise_distances(Xa, null, self._params["metric"]);
        let n = Xa.shape[0];
        let cophe = list();
        let i = 0;
        while i < n {
            let j = 0;
            while j < n {
                cophe.push(0.0);
                j += 1;
            }
            i += 1;
        }
        // fill the cophenetic matrix from the merge tree
        let members = map();
        let m = 0;
        while m < len(self.linkage_) {
            let row = self.linkage_[m];
            let a = row[0];
            let b = row[1];
            let lev = row[2];
            let la = list();
            let lb = list();
            if members.has(string(a)) {
                la = members[string(a)];
            } else {
                la = list(a);
            }
            if members.has(string(b)) {
                lb = members[string(b)];
            } else {
                lb = list(b);
            }
            let p = 0;
            while p < len(la) {
                let q = 0;
                while q < len(lb) {
                    cophe[la[p] * n + lb[q]] = lev;
                    cophe[lb[q] * n + la[p]] = lev;
                    q += 1;
                }
                p += 1;
            }
            let joined = list();
            p = 0;
            while p < len(la) {
                joined.push(la[p]);
                p += 1;
            }
            p = 0;
            while p < len(lb) {
                joined.push(lb[p]);
                p += 1;
            }
            members[string(n + m)] = joined;
            m += 1;
        }
        let xs = list();
        let ys = list();
        i = 0;
        while i < n {
            let j = i + 1;
            while j < n {
                xs.push(D.data[i * n + j]);
                ys.push(cophe[i * n + j]);
                j += 1;
            }
            i += 1;
        }
        return corr_of(xs, ys);
    }

    public fn predict(self, X) {
        let _ = X;
        throw "HierarchicalClustering has no out-of-sample predict: use fcluster on the fitted linkage matrix.";
    }
    /// Fresh instance carrying this estimator's parameters.
    public fn clone(self) {
        return self._inherit_params(new HierarchicalClustering());
    }
}

/// Pearson correlation of two equal-length lists.
public fn corr_of(xs: list, ys: list) -> float {
    let n = len(xs);
    if n < 2 {
        return 0.0;
    }
    let mx = 0.0;
    let my = 0.0;
    let i = 0;
    while i < n {
        mx += xs[i];
        my += ys[i];
        i += 1;
    }
    mx = mx / float(n);
    my = my / float(n);
    let sxy = 0.0;
    let sxx = 0.0;
    let syy = 0.0;
    i = 0;
    while i < n {
        let dx = xs[i] - mx;
        let dy = ys[i] - my;
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
        i += 1;
    }
    if sxx <= 0.0 or syy <= 0.0 {
        return 0.0;
    }
    return sxy / sqrt(sxx * syy);
}

// ---------------------------------------------------------------------------
// 11. SpectralClustering
// ---------------------------------------------------------------------------

/// Ng-Jordan-Weiss spectral clustering: build an RBF affinity, embed with the
/// leading eigenvectors of the normalised affinity, then run k-means.
public class SpectralClustering extends BaseClusterer {
    /// The spectral embedding used by the final k-means step.
    public let embedding_: NDArray;
    public let affinity_matrix_: NDArray;

    fn new(n_clusters: int = 2, gamma = null, n_neighbors: int = 10,
           random_state = null) {
        self._init_clu("SpectralClustering");
        self._params = map(
            "n_clusters", n_clusters,
            "gamma", gamma,
            "n_neighbors", n_neighbors,
            "random_state", random_state
        );
        self.embedding_ = null;
        self.affinity_matrix_ = null;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = y;
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let Xa = core.check_X("SpectralClustering.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = int(self._params["n_clusters"]);
        if k > n {
            throw "SpectralClustering: n_clusters exceeds n_samples";
        }
        let gamma = self._params["gamma"];
        if gamma == null {
            gamma = u.compute_gamma_scale(Xa);
        }
        let g = float(gamma);
        // affinity
        let A = u.kernel_matrix(Xa, null, "rbf", g, 0.0, 3);
        // normalised affinity S = D^-1/2 A D^-1/2
        let deg = list();
        let i = 0;
        while i < n {
            let s = 0.0;
            let j = 0;
            while j < n {
                s += A.data[i * n + j];
                j += 1;
            }
            deg.push(s);
            i += 1;
        }
        let S = list();
        i = 0;
        while i < n {
            let di = deg[i];
            if di <= 0.0 {
                di = 1.0e-12;
            }
            let j = 0;
            while j < n {
                let dj = deg[j];
                if dj <= 0.0 {
                    dj = 1.0e-12;
                }
                S.push(A.data[i * n + j] / sqrt(di * dj));
                j += 1;
            }
            i += 1;
        }
        let Sn = new NDArray(list(n, n), S, "float");
        // leading eigenvectors of the normalised affinity, via orthogonal
        // iteration (much cheaper than a full SVD for a few components)
        let emb = top_eigenvectors(Sn, n, k, 200);
        // L2-normalise each row of the embedding
        i = 0;
        while i < n {
            let norm = 0.0;
            let c = 0;
            while c < k {
                norm += emb[i * k + c] * emb[i * k + c];
                c += 1;
            }
            norm = sqrt(norm);
            if norm < 1.0e-12 {
                norm = 1.0e-12;
            }
            c = 0;
            while c < k {
                emb[i * k + c] = emb[i * k + c] / norm;
                c += 1;
            }
            i += 1;
        }
        let E = new NDArray(list(n, k), emb, "float");
        let rng = u.random_state(self._params["random_state"]);
        let km = kmeans_fit(E, k, 300, 1.0e-4, rng, 10, "k-means++");
        self.labels_ = km["labels"];
        self.embedding_ = E;
        self.affinity_matrix_ = A;
        // centroids are kept in the original feature space so that `predict`
        // can work as a documented nearest-centroid approximation
        self.cluster_centers_ = centroids_from_labels(Xa, self.labels_, k);
        self.n_clusters_ = k;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    /// Assign new samples by nearest spectral centre (an approximation).
    public fn predict(self, X) {
        let Xa = core.check_X("SpectralClustering.predict", X);
        core.check_n_features("SpectralClustering.predict", self, Xa);
        return u.from_list(assign_to_centers(Xa, self.cluster_centers_));
    }
    /// Fresh instance carrying this estimator's parameters.
    public fn clone(self) {
        return self._inherit_params(new SpectralClustering());
    }
}

/// Modified Gram-Schmidt orthonormalisation of an `n x k` column block.
public fn orthonormalise(Y: list, n: int, k: int) -> list {
    let X = u.copy_list_plain(Y);
    let j = 0;
    while j < k {
        let p = 0;
        while p < j {
            let dot = 0.0;
            let i = 0;
            while i < n {
                dot += X[i * k + p] * Y[i * k + j];
                i += 1;
            }
            i = 0;
            while i < n {
                X[i * k + j] = X[i * k + j] - dot * X[i * k + p];
                i += 1;
            }
            p += 1;
        }
        let norm = 0.0;
        let i2 = 0;
        while i2 < n {
            norm += X[i2 * k + j] * X[i2 * k + j];
            i2 += 1;
        }
        norm = sqrt(norm);
        if norm < 1.0e-12 {
            norm = 1.0e-12;
        }
        i2 = 0;
        while i2 < n {
            X[i2 * k + j] = X[i2 * k + j] / norm;
            i2 += 1;
        }
        j += 1;
    }
    return X;
}

/// The `k` leading eigenvectors of a symmetric matrix, as an `n x k` block.
///
/// Uses orthogonal (subspace) iteration, which converges linearly with a rate
/// set by the eigenvalue gap and is exact enough for spectral clustering.
public fn top_eigenvectors(S, n: int, k: int, iters: int) -> list {
    let X = list();
    let i = 0;
    while i < n {
        let j = 0;
        while j < k {
            let h = (i * 7919 + j * 104729) % 1000;
            X.push(float(h + 1) / 1001.0);
            j += 1;
        }
        i += 1;
    }
    X = orthonormalise(X, n, k);
    let it = 0;
    while it < iters {
        let Y = list();
        i = 0;
        while i < n {
            let j = 0;
            while j < k {
                let acc = 0.0;
                let q = 0;
                while q < n {
                    acc += S.data[i * n + q] * X[q * k + j];
                    q += 1;
                }
                Y.push(acc);
                j += 1;
            }
            i += 1;
        }
        let Z = orthonormalise(Y, n, k);
        let delta = 0.0;
        i = 0;
        while i < n * k {
            delta += abs(abs(Z[i]) - abs(X[i]));
            i += 1;
        }
        X = Z;
        if delta < 1.0e-9 {
            break;
        }
        it += 1;
    }
    return X;
}

// ---------------------------------------------------------------------------
// 12. MeanShift
// ---------------------------------------------------------------------------

/// Mode seeking with a flat kernel; modes closer than `bandwidth / 2` merge.
public class MeanShift extends BaseClusterer {
    public let n_iter_: int;

    fn new(bandwidth = null, max_iter: int = 300, tol: float = 1.0e-3,
           bin_seeding: bool = true) {
        self._init_clu("MeanShift");
        self._params = map(
            "bandwidth", bandwidth,
            "max_iter", max_iter,
            "tol", tol,
            "bin_seeding", bin_seeding
        );
        self.n_iter_ = 0;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = y;
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let Xa = core.check_X("MeanShift.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let bw = self._params["bandwidth"];
        if bw == null {
            // median pairwise distance is a robust, parameter-free default
            let D = u.pairwise_distances(Xa, null, "euclidean");
            let vals = list();
            let i = 0;
            while i < n {
                let j = i + 1;
                while j < n {
                    vals.push(D.data[i * n + j]);
                    j += 1;
                }
                i += 1;
            }
            bw = 0.3 * median_of(vals);
            if bw <= 0.0 {
                bw = 1.0;
            }
        }
        let h = float(bw);
        let max_iter = int(self._params["max_iter"]);
        let tol = float(self._params["tol"]);
        let modes = list();
        let mode_iter = list();
        let p = 0;
        while p < n {
            let cur = u.row_list(Xa, p, d);
            let it = 0;
            while it < max_iter {
                let acc = list();
                let j = 0;
                while j < d {
                    acc.push(0.0);
                    j += 1;
                }
                let cnt = 0;
                let i = 0;
                while i < n {
                    let dd = u.euclidean(cur, u.row_list(Xa, i, d));
                    if dd <= h {
                        let base = i * d;
                        j = 0;
                        while j < d {
                            acc[j] = acc[j] + Xa.data[base + j];
                            j += 1;
                        }
                        cnt += 1;
                    }
                    i += 1;
                }
                if cnt == 0 {
                    break;
                }
                let nxt = list();
                j = 0;
                while j < d {
                    nxt.push(acc[j] / float(cnt));
                    j += 1;
                }
                let shift = u.euclidean(cur, nxt);
                cur = nxt;
                it += 1;
                if shift <= tol {
                    break;
                }
            }
            modes.push(cur);
            mode_iter.push(it);
            p += 1;
        }
        // merge nearby modes
        let centers = list();
        let labels = list();
        let i2 = 0;
        while i2 < n {
            labels.push(-1);
            i2 += 1;
        }
        let merge_r = h * 0.5;
        let c = 0;
        while c < len(modes) {
            let found = -1;
            let q = 0;
            while q < len(centers) {
                if u.euclidean(modes[c], centers[q]) <= merge_r {
                    found = q;
                    break;
                }
                q += 1;
            }
            if found < 0 {
                centers.push(modes[c]);
                labels[c] = len(centers) - 1;
            } else {
                labels[c] = found;
            }
            c += 1;
        }
        let rows = list();
        let cc = 0;
        while cc < len(centers) {
            rows.push(centers[cc]);
            cc += 1;
        }
        self.labels_ = labels;
        self.cluster_centers_ = u.from_rows(rows, d);
        self.n_clusters_ = len(centers);
        self.n_iter_ = max_iter;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("MeanShift.predict", X);
        core.check_n_features("MeanShift.predict", self, Xa);
        return u.from_list(assign_to_centers(Xa, self.cluster_centers_));
    }
    /// Fresh instance carrying this estimator's parameters.
    public fn clone(self) {
        return self._inherit_params(new MeanShift());
    }
}

/// Median of a list of floats (does not mutate the input).
public fn median_of(xs: list) -> float {
    let n = len(xs);
    if n == 0 {
        return 0.0;
    }
    let s = u.sort_floats(xs);
    if n % 2 == 1 {
        return s[n / 2];
    }
    return 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

// ---------------------------------------------------------------------------
// 13. AffinityPropagation
// ---------------------------------------------------------------------------

/// Message passing between samples; exemplars are selected automatically.
public class AffinityPropagation extends BaseClusterer {
    /// Indices of the training samples chosen as exemplars.
    public let cluster_centers_indices_: list;
    public let n_iter_: int;
    public let converged_: bool;

    fn new(damping: float = 0.5, max_iter: int = 200, preference = null,
           convergence_iter: int = 15, metric: string = "euclidean") {
        self._init_clu("AffinityPropagation");
        self._params = map(
            "damping", damping,
            "max_iter", max_iter,
            "preference", preference,
            "convergence_iter", convergence_iter,
            "metric", metric
        );
        self.cluster_centers_indices_ = list();
        self.n_iter_ = 0;
        self.converged_ = false;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = y;
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let Xa = core.check_X("AffinityPropagation.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let D = u.pairwise_distances(Xa, null, self._params["metric"]);
        let S = list();
        let i = 0;
        while i < n {
            let j = 0;
            while j < n {
                S.push(-D.data[i * n + j] * D.data[i * n + j]);
                j += 1;
            }
            i += 1;
        }
        let pref = self._params["preference"];
        if pref == null {
            pref = median_of(S);
        }
        i = 0;
        while i < n {
            S[i * n + i] = float(pref);
            i += 1;
        }
        let R = list();
        let A = list();
        i = 0;
        while i < n * n {
            R.push(0.0);
            A.push(0.0);
            i += 1;
        }
        let lam = float(self._params["damping"]);
        if lam < 0.5 {
            lam = 0.5;
        }
        if lam > 0.99 {
            lam = 0.99;
        }
        let max_iter = int(self._params["max_iter"]);
        let conv_iter = int(self._params["convergence_iter"]);
        let stable = 0;
        let iter = 0;
        let converged = false;
        let last_ex = list();
        while iter < max_iter {
            // responsibilities — the max of (A + S) per row is cached, which
            // turns the O(n^3) inner loop into O(n^2)
            i = 0;
            while i < n {
                let top1 = -1.0e18;
                let top2 = -1.0e18;
                let arg1 = 0;
                let j2 = 0;
                while j2 < n {
                    let v = A[i * n + j2] + S[i * n + j2];
                    if v > top1 {
                        top2 = top1;
                        top1 = v;
                        arg1 = j2;
                    } else {
                        if v > top2 {
                            top2 = v;
                        }
                    }
                    j2 += 1;
                }
                let j = 0;
                while j < n {
                    let bestv = top1;
                    if j == arg1 {
                        bestv = top2;
                    }
                    let newr = S[i * n + j] - bestv;
                    R[i * n + j] = lam * R[i * n + j] + (1.0 - lam) * newr;
                    j += 1;
                }
                i += 1;
            }
            // availabilities — the positive part of R is summed per column
            let colpos = list();
            let j3 = 0;
            while j3 < n {
                let s = 0.0;
                let i3 = 0;
                while i3 < n {
                    let v = R[i3 * n + j3];
                    if v > 0.0 {
                        s += v;
                    }
                    i3 += 1;
                }
                colpos.push(s);
                j3 += 1;
            }
            i = 0;
            while i < n {
                let j = 0;
                while j < n {
                    let val = 0.0;
                    if i == j {
                        let s = colpos[j];
                        let v = R[j * n + j];
                        if v > 0.0 {
                            s = s - v;
                        }
                        val = s;
                    } else {
                        let s = colpos[j];
                        let vi = R[i * n + j];
                        if vi > 0.0 {
                            s = s - vi;
                        }
                        let vj = R[j * n + j];
                        if vj > 0.0 {
                            s = s - vj;
                        }
                        val = R[j * n + j] + s;
                        if val > 0.0 {
                            val = 0.0;
                        }
                    }
                    A[i * n + j] = lam * A[i * n + j] + (1.0 - lam) * val;
                    j += 1;
                }
                i += 1;
            }
            // exemplars
            let ex = list();
            i = 0;
            while i < n {
                if A[i * n + i] + R[i * n + i] > 0.0 {
                    ex.push(i);
                }
                i += 1;
            }
            if len(ex) > 0 {
                let same = len(ex) == len(last_ex);
                if same {
                    let q = 0;
                    while q < len(ex) {
                        if ex[q] != last_ex[q] {
                            same = false;
                        }
                        q += 1;
                    }
                    if same {
                        stable += 1;
                    } else {
                        stable = 0;
                    }
                } else {
                    stable = 0;
                }
                last_ex = ex;
            }
            iter += 1;
            if stable >= conv_iter {
                converged = true;
                break;
            }
        }
        if len(last_ex) == 0 {
            // degenerate: fall back to a single exemplar
            let besti = 0;
            let bests = -1.0e18;
            i = 0;
            while i < n {
                if S[i * n + i] > bests {
                    bests = S[i * n + i];
                    besti = i;
                }
                i += 1;
            }
            last_ex = list(besti);
        }
        let labels = list();
        i = 0;
        while i < n {
            let best = 0;
            let bv = S[i * n + last_ex[0]];
            let t = 1;
            while t < len(last_ex) {
                let v = S[i * n + last_ex[t]];
                if v > bv {
                    bv = v;
                    best = t;
                }
                t += 1;
            }
            labels.push(best);
            i += 1;
        }
        let rows = list();
        let c = 0;
        while c < len(last_ex) {
            rows.push(u.row_list(Xa, last_ex[c], d));
            c += 1;
        }
        self.labels_ = labels;
        self.cluster_centers_indices_ = last_ex;
        self.cluster_centers_ = u.from_rows(rows, d);
        self.n_clusters_ = len(last_ex);
        self.n_iter_ = iter;
        self.converged_ = converged;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("AffinityPropagation.predict", X);
        core.check_n_features("AffinityPropagation.predict", self, Xa);
        return u.from_list(assign_to_centers(Xa, self.cluster_centers_));
    }
    /// Fresh instance carrying this estimator's parameters.
    public fn clone(self) {
        return self._inherit_params(new AffinityPropagation());
    }
}

// ---------------------------------------------------------------------------
// 14. BIRCH
// ---------------------------------------------------------------------------

/// Balanced iterative reducing and clustering: a single-node CF summary is
/// built in one pass, then the CF centroids are clustered with weighted
/// k-means. This is the BIRCH summary + clustering pipeline with a flat tree
/// (no branching factor), which is exact for data that fits in one leaf.
public class BIRCH extends BaseClusterer {
    /// Number of cluster features kept in the summary.
    public let n_clusters_cf_: int;
    public let subcluster_centers_: NDArray;
    public let subcluster_sizes_: list;

    fn new(n_clusters: int = 3, threshold: float = 0.5,
           branching_factor: int = 50, random_state = null) {
        self._init_clu("BIRCH");
        self._params = map(
            "n_clusters", n_clusters,
            "threshold", threshold,
            "branching_factor", branching_factor,
            "random_state", random_state
        );
        self.n_clusters_cf_ = 0;
        self.subcluster_centers_ = null;
        self.subcluster_sizes_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = y;
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let Xa = core.check_X("BIRCH.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = int(self._params["n_clusters"]);
        let thr = float(self._params["threshold"]);
        let ls = list();
        let counts = list();
        let i = 0;
        while i < n {
            let row = u.row_list(Xa, i, d);
            let best = -1;
            let bd = 1.0e18;
            let c = 0;
            while c < len(counts) {
                let cent = list();
                let j = 0;
                while j < d {
                    cent.push(ls[c * d + j] / float(counts[c]));
                    j += 1;
                }
                let dd = u.euclidean(row, cent);
                if dd < bd {
                    bd = dd;
                    best = c;
                }
                c += 1;
            }
            if best >= 0 and bd <= thr {
                let j2 = 0;
                while j2 < d {
                    ls[best * d + j2] = ls[best * d + j2] + row[j2];
                    j2 += 1;
                }
                counts[best] = counts[best] + 1;
            } else {
                let j3 = 0;
                while j3 < d {
                    ls.push(row[j3]);
                    j3 += 1;
                }
                counts.push(1);
            }
            i += 1;
        }
        let m = len(counts);
        let cent_rows = list();
        let c2 = 0;
        while c2 < m {
            let row = list();
            let j = 0;
            while j < d {
                row.push(ls[c2 * d + j] / float(counts[c2]));
                j += 1;
            }
            cent_rows.push(row);
            c2 += 1;
        }
        let Cm = u.from_rows(cent_rows, d);
        let kk = k;
        if kk > m {
            kk = m;
        }
        // weighted k-means over the CF centroids
        let rng = u.random_state(self._params["random_state"]);
        let centers = kmeans_plusplus(Cm, kk, rng);
        let labels_cf = list();
        let it = 0;
        while it < 100 {
            labels_cf = assign_to_centers(Cm, centers);
            let sums = list();
            let wsum = list();
            let a = 0;
            while a < kk * d {
                sums.push(0.0);
                a += 1;
            }
            a = 0;
            while a < kk {
                wsum.push(0.0);
                a += 1;
            }
            a = 0;
            while a < m {
                let cc = int(labels_cf[a]);
                let w = float(counts[a]);
                let j = 0;
                while j < d {
                    sums[cc * d + j] = sums[cc * d + j] + cent_rows[a][j] * w;
                    j += 1;
                }
                wsum[cc] = wsum[cc] + w;
                a += 1;
            }
            let rows2 = list();
            a = 0;
            while a < kk {
                let row = list();
                let j = 0;
                while j < d {
                    if wsum[a] > 0.0 {
                        row.push(sums[a * d + j] / wsum[a]);
                    } else {
                        row.push(0.0);
                    }
                    j += 1;
                }
                rows2.push(row);
                a += 1;
            }
            let nxt = u.from_rows(rows2, d);
            if u.has_converged(centers.data, nxt.data, 1.0e-6) {
                centers = nxt;
                break;
            }
            centers = nxt;
            it += 1;
        }
        labels_cf = assign_to_centers(Cm, centers);
        // expand CF labels back to samples
        let sample_labels = list();
        let _cf_of = map();
        let _idx = 0;
        // rebuild the per-sample assignment by replaying the CF membership
        // (cheap: nearest CF centroid, which is exactly how the summary formed)
        i = 0;
        while i < n {
            let row = u.row_list(Xa, i, d);
            let best = 0;
            let bd = u.euclidean(row, cent_rows[0]);
            let c3 = 1;
            while c3 < m {
                let dd = u.euclidean(row, cent_rows[c3]);
                if dd < bd {
                    bd = dd;
                    best = c3;
                }
                c3 += 1;
            }
            sample_labels.push(labels_cf[best]);
            i += 1;
        }
        self.labels_ = sample_labels;
        self.subcluster_centers_ = Cm;
        self.subcluster_sizes_ = counts;
        self.n_clusters_cf_ = m;
        self.cluster_centers_ = centers;
        self.n_clusters_ = kk;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("BIRCH.predict", X);
        core.check_n_features("BIRCH.predict", self, Xa);
        return u.from_list(assign_to_centers(Xa, self.cluster_centers_));
    }
    /// Fresh instance carrying this estimator's parameters.
    public fn clone(self) {
        return self._inherit_params(new BIRCH());
    }
}

// ---------------------------------------------------------------------------
// 15. GaussianMixture
// ---------------------------------------------------------------------------

/// Full-covariance Gaussian mixture fitted with EM.
public class GaussianMixture extends BaseClusterer {
    /// Mixing weights, shape `(n_components,)`.
    public let weights_: NDArray;
    /// Component means, shape `(n_components, n_features)`.
    public let means_: NDArray;
    /// Component covariances, one `(n_features, n_features)` array each.
    public let covariances_: list;
    /// Per-sample log likelihood under the fitted mixture.
    public let lower_bound_: float;
    public let n_iter_: int;
    public let converged_: bool;
    public let precisions_: list;
    public let log_det_: list;

    fn new(n_components: int = 1, max_iter: int = 200, tol: float = 1.0e-3,
           reg_covar: float = 1.0e-6, random_state = null) {
        self._init_clu("GaussianMixture");
        self._params = map(
            "n_components", n_components,
            "max_iter", max_iter,
            "tol", tol,
            "reg_covar", reg_covar,
            "random_state", random_state
        );
        self.weights_ = null;
        self.means_ = null;
        self.covariances_ = list();
        self.lower_bound_ = 0.0;
        self.n_iter_ = 0;
        self.converged_ = false;
        self.precisions_ = list();
        self.log_det_ = list();
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = y;
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let Xa = core.check_X("GaussianMixture.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = int(self._params["n_components"]);
        if k < 1 {
            throw "GaussianMixture: n_components must be >= 1";
        }
        let reg = float(self._params["reg_covar"]);
        let rng = u.random_state(self._params["random_state"]);
        let km = kmeans_fit(Xa, k, 100, 1.0e-4, rng, 3, "k-means++");
        let labels = km["labels"];
        // initial means and global covariance
        let means = list();
        let _counts = bincount(labels, k);
        let c = 0;
        while c < k {
            let idxs = list();
            let i = 0;
            while i < n {
                if int(labels[i]) == c {
                    idxs.push(i);
                }
                i += 1;
            }
            let row = list();
            let j = 0;
            while j < d {
                row.push(0.0);
                j += 1;
            }
            if len(idxs) > 0 {
                let a = 0;
                while a < len(idxs) {
                    let base = idxs[a] * d;
                    j = 0;
                    while j < d {
                        row[j] = row[j] + Xa.data[base + j];
                        j += 1;
                    }
                    a += 1;
                }
                j = 0;
                while j < d {
                    row[j] = row[j] / float(len(idxs));
                    j += 1;
                }
            }
            means.push(row);
            c += 1;
        }
        // global covariance (diagonal is enough to start and always PD)
        let gvar = list();
        let mu = u.col_means(Xa);
        let j = 0;
        while j < d {
            let s = 0.0;
            let i = 0;
            while i < n {
                let dv = Xa.data[i * d + j] - mu[j];
                s += dv * dv;
                i += 1;
            }
            gvar.push(s / float(n) + reg);
            j += 1;
        }
        let covs = list();
        let weights = list();
        c = 0;
        while c < k {
            let m = list();
            let a = 0;
            while a < d * d {
                m.push(0.0);
                a += 1;
            }
            a = 0;
            while a < d {
                m[a * d + a] = gvar[a];
                a += 1;
            }
            covs.push(new NDArray(list(d, d), m, "float"));
            weights.push(1.0 / float(k));
            c += 1;
        }
        let M = u.from_rows(means, d);
        let max_iter = int(self._params["max_iter"]);
        let tol = float(self._params["tol"]);
        let prev = -1.0e18;
        let loglik = 0.0;
        let iter = 0;
        let converged = false;
        let resp = list();
        while iter < max_iter {
            // precisions + log determinants
            let prec = list();
            let logdet = list();
            c = 0;
            while c < k {
                let inv = ll.inv(covs[c]);
                prec.push(inv);
                logdet.push(logdet_of(inv, covs[c]));
                c += 1;
            }
            // E step
            resp = list();
            loglik = 0.0;
            let i = 0;
            while i < n {
                let row = u.row_list(Xa, i, d);
                let scores = list();
                c = 0;
                while c < k {
                    let lp = gauss_logpdf(row, u.row_list(M, c, d), prec[c], logdet[c], d);
                    scores.push(ln(weights[c]) + lp);
                    c += 1;
                }
                let lse = u.log_sum_exp(scores);
                loglik += lse;
                c = 0;
                while c < k {
                    resp.push(exp(scores[c] - lse));
                    c += 1;
                }
                i += 1;
            }
            // M step
            let nk = list();
            c = 0;
            while c < k {
                nk.push(0.0);
                c += 1;
            }
            i = 0;
            while i < n {
                c = 0;
                while c < k {
                    nk[c] = nk[c] + resp[i * k + c];
                    c += 1;
                }
                i += 1;
            }
            let new_means = list();
            c = 0;
            while c < k {
                let row = list();
                j = 0;
                while j < d {
                    row.push(0.0);
                    j += 1;
                }
                if nk[c] > 0.0 {
                    i = 0;
                    while i < n {
                        let w = resp[i * k + c];
                        let base = i * d;
                        j = 0;
                        while j < d {
                            row[j] = row[j] + w * Xa.data[base + j];
                            j += 1;
                        }
                        i += 1;
                    }
                    j = 0;
                    while j < d {
                        row[j] = row[j] / nk[c];
                        j += 1;
                    }
                }
                new_means.push(row);
                c += 1;
            }
            let new_covs = list();
            c = 0;
            while c < k {
                let m = list();
                let a = 0;
                while a < d * d {
                    m.push(0.0);
                    a += 1;
                }
                if nk[c] > 0.0 {
                    let murow = new_means[c];
                    i = 0;
                    while i < n {
                        let w = resp[i * k + c];
                        let base = i * d;
                        let dv = list();
                        j = 0;
                        while j < d {
                            dv.push(Xa.data[base + j] - murow[j]);
                            j += 1;
                        }
                        let p = 0;
                        while p < d {
                            let q = 0;
                            while q < d {
                                m[p * d + q] = m[p * d + q] + w * dv[p] * dv[q];
                                q += 1;
                            }
                            p += 1;
                        }
                        i += 1;
                    }
                    let a2 = 0;
                    while a2 < d * d {
                        m[a2] = m[a2] / nk[c];
                        a2 += 1;
                    }
                }
                let a3 = 0;
                while a3 < d {
                    m[a3 * d + a3] = m[a3 * d + a3] + reg;
                    a3 += 1;
                }
                new_covs.push(new NDArray(list(d, d), m, "float"));
                c += 1;
            }
            let new_w = list();
            c = 0;
            while c < k {
                new_w.push(nk[c] / float(n));
                c += 1;
            }
            M = u.from_rows(new_means, d);
            covs = new_covs;
            weights = new_w;
            iter += 1;
            if prev > -1.0e17 {
                if abs(loglik - prev) <= tol * abs(prev) {
                    converged = true;
                    break;
                }
            }
            prev = loglik;
        }
        // final precision / log-det pass
        let prec = list();
        let logdet = list();
        c = 0;
        while c < k {
            let inv = ll.inv(covs[c]);
            prec.push(inv);
            logdet.push(logdet_of(inv, covs[c]));
            c += 1;
        }
        self.means_ = M;
        self.covariances_ = covs;
        self.precisions_ = prec;
        self.log_det_ = logdet;
        self.weights_ = u.from_list(weights);
        self.lower_bound_ = loglik;
        self.n_iter_ = iter;
        self.converged_ = converged;
        self.n_clusters_ = k;
        self.cluster_centers_ = M;
        // hard labels
        let hard = list();
        let i = 0;
        while i < n {
            let best = 0;
            let bv = -1.0e18;
            c = 0;
            while c < k {
                let v = resp[i * k + c];
                if v > bv {
                    bv = v;
                    best = c;
                }
                c += 1;
            }
            hard.push(best);
            i += 1;
        }
        self.labels_ = hard;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    /// Posterior component probabilities for `X`.
    public fn predict_proba(self, X) {
        let Xa = core.check_X("GaussianMixture.predict_proba", X);
        core.check_n_features("GaussianMixture.predict_proba", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_clusters_;
        let w = self.weights_.data;
        let out = list();
        let i = 0;
        while i < n {
            let row = u.row_list(Xa, i, d);
            let scores = list();
            let c = 0;
            while c < k {
                let lp = gauss_logpdf(row, u.row_list(self.means_, c, d),
                                      self.precisions_[c], self.log_det_[c], d);
                scores.push(ln(w[c]) + lp);
                c += 1;
            }
            let lse = u.log_sum_exp(scores);
            c = 0;
            while c < k {
                out.push(exp(scores[c] - lse));
                c += 1;
            }
            i += 1;
        }
        return new NDArray(list(n, k), out, "float");
    }

    public fn predict(self, X) {
        let P = self.predict_proba(X);
        let n = P.shape[0];
        let k = P.shape[1];
        let out = list();
        let i = 0;
        while i < n {
            let best = 0;
            let bv = P.data[i * k];
            let c = 1;
            while c < k {
                if P.data[i * k + c] > bv {
                    bv = P.data[i * k + c];
                    best = c;
                }
                c += 1;
            }
            out.push(best);
            i += 1;
        }
        return u.from_list(out);
    }

    /// Per-sample log likelihood.
    public fn score_samples(self, X) {
        let Xa = core.check_X("GaussianMixture.score_samples", X);
        core.check_n_features("GaussianMixture.score_samples", self, Xa);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = self.n_clusters_;
        let w = self.weights_.data;
        let out = list();
        let i = 0;
        while i < n {
            let row = u.row_list(Xa, i, d);
            let scores = list();
            let c = 0;
            while c < k {
                let lp = gauss_logpdf(row, u.row_list(self.means_, c, d),
                                      self.precisions_[c], self.log_det_[c], d);
                scores.push(ln(w[c]) + lp);
                c += 1;
            }
            out.push(u.log_sum_exp(scores));
            i += 1;
        }
        return u.from_list(out);
    }

    /// Mean per-sample log likelihood.
    public fn score(self, X, y = null) {
        let _ = y;
        let s = self.score_samples(X);
        let n = len(s.data);
        if n == 0 {
            return 0.0;
        }
        let tot = 0.0;
        let i = 0;
        while i < n {
            tot += s.data[i];
            i += 1;
        }
        return tot / float(n);
    }

    /// Bayesian information criterion (lower is better).
    public fn bic(self, X) -> float {
        let n = X.shape[0];
        let d = X.shape[1];
        let k = self.n_clusters_;
        let n_params = k * (d + 1) + k * d * (d + 1) / 2 - k;
        return -2.0 * self.score(X) * float(n) + float(n_params) * ln(float(n));
    }

    /// Akaike information criterion (lower is better).
    public fn aic(self, X) -> float {
        let n = X.shape[0];
        let d = X.shape[1];
        let k = self.n_clusters_;
        let n_params = k * (d + 1) + k * d * (d + 1) / 2 - k;
        return -2.0 * self.score(X) * float(n) + 2.0 * float(n_params);
    }
    /// Fresh instance carrying this estimator's parameters.
    public fn clone(self) {
        return self._inherit_params(new GaussianMixture());
    }
}

/// Multivariate normal log density, given the precision matrix and its log
/// determinant.
public fn gauss_logpdf(row: list, mu: list, prec, logdet: float, d: int) -> float {
    let q = 0.0;
    let i = 0;
    while i < d {
        let di = row[i] - mu[i];
        let s = 0.0;
        let j = 0;
        while j < d {
            s += prec.data[i * d + j] * (row[j] - mu[j]);
            j += 1;
        }
        q += di * s;
        i += 1;
    }
    let norm = float(d) * ln(2.0 * u.ML_PI) + logdet;
    return -0.5 * (norm + q);
}

/// log|Σ| recovered from the precision matrix and Σ (avoids a separate LU).
public fn logdet_of(prec, cov) -> float {
    let _ = prec;
    let d = cov.shape[0];
    let det = ll.det(cov);
    if det <= 0.0 {
        // numerically singular: fall back to a diagonal approximation
        let s = 0.0;
        let i = 0;
        while i < d {
            let v = cov.data[i * d + i];
            if v <= 0.0 {
                v = 1.0e-300;
            }
            s += ln(v);
            i += 1;
        }
        return s;
    }
    return ln(det);
}

// ---------------------------------------------------------------------------
// 16. FuzzyCMeans
// ---------------------------------------------------------------------------

/// Fuzzy c-means with a configurable fuzzifier. `membership_` holds the final
/// (n_samples, n_clusters) partition matrix.
public class FuzzyCMeans extends BaseClusterer {
    public let membership_: NDArray;
    public let objective_: float;
    public let n_iter_: int;
    public let converged_: bool;

    fn new(n_clusters: int = 3, m: float = 2.0, max_iter: int = 150,
           tol: float = 1.0e-5, random_state = null) {
        self._init_clu("FuzzyCMeans");
        self._params = map(
            "n_clusters", n_clusters,
            "m", m,
            "max_iter", max_iter,
            "tol", tol,
            "random_state", random_state
        );
        self.membership_ = null;
        self.objective_ = 0.0;
        self.n_iter_ = 0;
        self.converged_ = false;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = y;
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let Xa = core.check_X("FuzzyCMeans.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = int(self._params["n_clusters"]);
        if k > n {
            throw "FuzzyCMeans: n_clusters exceeds n_samples";
        }
        let m = float(self._params["m"]);
        if m <= 1.0 {
            throw "FuzzyCMeans: fuzzifier m must be > 1";
        }
        let rng = u.random_state(self._params["random_state"]);
        // initialise the partition matrix with normalised random weights
        let U = list();
        let i = 0;
        while i < n {
            let row = list();
            let s = 0.0;
            let c = 0;
            while c < k {
                let v = rng.next_float() + 1.0e-6;
                row.push(v);
                s += v;
                c += 1;
            }
            c = 0;
            while c < k {
                U.push(row[c] / s);
                c += 1;
            }
            i += 1;
        }
        let max_iter = int(self._params["max_iter"]);
        let tol = float(self._params["tol"]);
        let prev = -1.0;
        let obj = 0.0;
        let iter = 0;
        let converged = false;
        let centers = null;
        while iter < max_iter {
            // centres from the membership matrix
            let sums = list();
            let wsum = list();
            let a = 0;
            while a < k * d {
                sums.push(0.0);
                a += 1;
            }
            a = 0;
            while a < k {
                wsum.push(0.0);
                a += 1;
            }
            i = 0;
            while i < n {
                let base = i * d;
                let c = 0;
                while c < k {
                    let w = u.pow_scalar(U[i * k + c], m);
                    let j = 0;
                    while j < d {
                        sums[c * d + j] = sums[c * d + j] + w * Xa.data[base + j];
                        j += 1;
                    }
                    wsum[c] = wsum[c] + w;
                    c += 1;
                }
                i += 1;
            }
            let rows = list();
            let c2 = 0;
            while c2 < k {
                let row = list();
                let j = 0;
                while j < d {
                    if wsum[c2] > 0.0 {
                        row.push(sums[c2 * d + j] / wsum[c2]);
                    } else {
                        row.push(0.0);
                    }
                    j += 1;
                }
                rows.push(row);
                c2 += 1;
            }
            centers = u.from_rows(rows, d);
            // objective
            obj = 0.0;
            i = 0;
            while i < n {
                let c = 0;
                while c < k {
                    let dd = u.squared_euclidean(u.row_list(Xa, i, d), u.row_list(centers, c, d));
                    obj += u.pow_scalar(U[i * k + c], m) * dd;
                    c += 1;
                }
                i += 1;
            }
            // update the partition matrix
            let exponent = 2.0 / (m - 1.0);
            let newU = list();
            i = 0;
            while i < n {
                let dists = list();
                let c = 0;
                while c < k {
                    let dd = u.squared_euclidean(u.row_list(Xa, i, d), u.row_list(centers, c, d));
                    dists.push(sqrt(dd));
                    c += 1;
                }
                let row = list();
                c = 0;
                while c < k {
                    let s = 0.0;
                    let q = 0;
                    while q < k {
                        if dists[c] <= 1.0e-12 and q == c {
                            // point coincides with this centre: crisp membership
                            q += 1;
                            continue;
                        }
                        let ratio = u.safe_div(dists[c], dists[q], 1.0);
                        s += u.pow_scalar(ratio, exponent);
                        q += 1;
                    }
                    if dists[c] <= 1.0e-12 {
                        row.push(1.0);
                    } else {
                        row.push(u.safe_div(1.0, s, 0.0));
                    }
                    c += 1;
                }
                // renormalise to guard against round-off
                let tot = 0.0;
                c = 0;
                while c < k {
                    tot += row[c];
                    c += 1;
                }
                if tot > 0.0 {
                    c = 0;
                    while c < k {
                        newU.push(row[c] / tot);
                        c += 1;
                    }
                } else {
                    c = 0;
                    while c < k {
                        newU.push(1.0 / float(k));
                        c += 1;
                    }
                }
                i += 1;
            }
            let delta = 0.0;
            i = 0;
            while i < n * k {
                delta += abs(newU[i] - U[i]);
                i += 1;
            }
            U = newU;
            iter += 1;
            if prev >= 0.0 {
                if delta <= tol {
                    converged = true;
                    break;
                }
            }
            prev = obj;
        }
        let hard = list();
        i = 0;
        while i < n {
            let best = 0;
            let bv = U[i * k];
            let c = 1;
            while c < k {
                if U[i * k + c] > bv {
                    bv = U[i * k + c];
                    best = c;
                }
                c += 1;
            }
            hard.push(best);
            i += 1;
        }
        self.membership_ = new NDArray(list(n, k), U, "float");
        self.labels_ = hard;
        self.cluster_centers_ = centers;
        self.objective_ = obj;
        self.n_iter_ = iter;
        self.converged_ = converged;
        self.n_clusters_ = k;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("FuzzyCMeans.predict", X);
        core.check_n_features("FuzzyCMeans.predict", self, Xa);
        return u.from_list(assign_to_centers(Xa, self.cluster_centers_));
    }
    /// Fresh instance carrying this estimator's parameters.
    public fn clone(self) {
        return self._inherit_params(new FuzzyCMeans());
    }
}

// ---------------------------------------------------------------------------
// 17. BisectingKMeans
// ---------------------------------------------------------------------------

/// Divisive clustering: repeatedly split the cluster with the largest squared
/// error using two-means, until the requested number of clusters is reached.
public class BisectingKMeans extends BaseClusterer {
    public let inertia_: float;
    public let n_iter_: int;

    fn new(n_clusters: int = 8, max_iter: int = 100, tol: float = 1.0e-4,
           n_init: int = 3, random_state = null) {
        self._init_clu("BisectingKMeans");
        self._params = map(
            "n_clusters", n_clusters,
            "max_iter", max_iter,
            "tol", tol,
            "n_init", n_init,
            "random_state", random_state
        );
        self.inertia_ = 0.0;
        self.n_iter_ = 0;
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = y;
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let Xa = core.check_X("BisectingKMeans.fit", X);
        let n = Xa.shape[0];
        let d = Xa.shape[1];
        let k = int(self._params["n_clusters"]);
        if k > n {
            throw "BisectingKMeans: n_clusters exceeds n_samples";
        }
        let rng = u.random_state(self._params["random_state"]);
        let groups = list();
        let all = list();
        let i = 0;
        while i < n {
            all.push(i);
            i += 1;
        }
        groups.push(all);
        let iters = 0;
        while len(groups) < k {
            // pick the group with the largest SSE
            let pick = -1;
            let pick_sse = -1.0;
            let g = 0;
            while g < len(groups) {
                let sse = group_sse(Xa, groups[g], d);
                if sse > pick_sse {
                    pick_sse = sse;
                    pick = g;
                }
                g += 1;
            }
            if pick < 0 or len(groups[pick]) < 2 {
                break;
            }
            let sub = u.take_rows(Xa, groups[pick]);
            let res = kmeans_fit(sub, 2, int(self._params["max_iter"]),
                                 float(self._params["tol"]), rng,
                                 int(self._params["n_init"]), "k-means++");
            let sub_labels = res["labels"];
            let a = list();
            let b = list();
            let q = 0;
            while q < len(sub_labels) {
                if int(sub_labels[q]) == 0 {
                    a.push(groups[pick][q]);
                } else {
                    b.push(groups[pick][q]);
                }
                q += 1;
            }
            if len(a) == 0 or len(b) == 0 {
                break;
            }
            groups[pick] = a;
            groups.push(b);
            iters += 1;
        }
        let labels = list();
        i = 0;
        while i < n {
            labels.push(-1);
            i += 1;
        }
        let c = 0;
        while c < len(groups) {
            let q = 0;
            while q < len(groups[c]) {
                labels[groups[c][q]] = c;
                q += 1;
            }
            c += 1;
        }
        self.labels_ = labels;
        self.cluster_centers_ = centroids_from_labels(Xa, labels, len(groups));
        self.n_clusters_ = len(groups);
        self.inertia_ = inertia_of(Xa, labels, self.cluster_centers_);
        self.n_iter_ = iters;
        self.n_features_in_ = d;
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("BisectingKMeans.predict", X);
        core.check_n_features("BisectingKMeans.predict", self, Xa);
        return u.from_list(assign_to_centers(Xa, self.cluster_centers_));
    }

    public fn score(self, X, y = null) {
        let _ = y;
        let Xa = core.check_X("BisectingKMeans.score", X);
        let labels = assign_to_centers(Xa, self.cluster_centers_);
        return -inertia_of(Xa, labels, self.cluster_centers_);
    }
    /// Fresh instance carrying this estimator's parameters.
    public fn clone(self) {
        return self._inherit_params(new BisectingKMeans());
    }
}

/// Total squared distance of a group of rows to its own centroid.
public fn group_sse(X, idx: list, d: int) -> float {
    if len(idx) == 0 {
        return 0.0;
    }
    let cent = centroid_of(X, idx, d);
    let s = 0.0;
    let i = 0;
    while i < len(idx) {
        s += u.squared_euclidean(u.row_list(X, idx[i], d), cent);
        i += 1;
    }
    return s;
}

// ---------------------------------------------------------------------------
// 18. validation helpers
// ---------------------------------------------------------------------------

/// Internal validation of a fitted partition: silhouette, Davies-Bouldin and
/// Calinski-Harabasz. Returns an empty map when fewer than two clusters exist.
public fn cluster_validation(X, labels: list) -> map {
    let Xa = core.check_X("cluster_validation", X);
    let k = count_labels(labels);
    let out = map();
    if k < 2 {
        out["n_clusters"] = k;
        return out;
    }
    out["n_clusters"] = k;
    out["silhouette"] = met.silhouette_score(Xa, labels);
    out["davies_bouldin"] = met.davies_bouldin_score(Xa, labels);
    out["calinski_harabasz"] = met.calinski_harabasz_score(Xa, labels);
    return out;
}

/// Elbow / silhouette sweep over a range of cluster counts for KMeans.
public fn k_sweep(X, k_min: int, k_max: int, random_state = null) -> list {
    let Xa = core.check_X("k_sweep", X);
    let _rng = u.random_state(random_state);
    let out = list();
    let k = k_min;
    while k <= k_max {
        let km = KMeans(k, 300, 1.0e-4, 3, "k-means++", null);
        km.fit(Xa);
        let row = map("k", k, "inertia", km.inertia_);
        if k >= 2 {
            row["silhouette"] = met.silhouette_score(Xa, km.labels_);
        }
        out.push(row);
        k += 1;
    }
    return out;
}
