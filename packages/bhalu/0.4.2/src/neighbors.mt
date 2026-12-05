// neighbors.mt — nearest-neighbour queries and radius-based estimators.
//
//   NearestNeighbors      — kneighbors / kneighbors_graph, unsupervised
//   RadiusNeighborsClassifier / RadiusNeighborsRegressor
//
// Every query is brute force over the training matrix via
// `utils.pairwise_distances`, so cost is O(n_query · n_train · d) — the same
// cost class as the k-NN estimators in regression/classification, and the
// same honest envelope documented in limitations.md. No KD-trees: on the VM
// their constant factors drown the asymptotic gain.

import { NDArray } from "landlord/core";
import "utils" as u;
import "core" as core;
import { BaseEstimator, BaseClassifier, BaseRegressor } from "core";

/// Unsupervised nearest-neighbour queries.
///
/// `fit(X)` stores the training matrix; `kneighbors(X = null, k = null)`
/// returns a map with `distances` and `indices`, both `(n_query, k)` NDArrays
/// sorted by distance. Querying without `X` searches the training set and
/// skips each row's self-match, like sklearn.
public class NearestNeighbors extends BaseEstimator {
    fn new(n_neighbors: int = 5, metric: string = "euclidean") {
        self._init("nearest_neighbors");
        self._params = map("n_neighbors", n_neighbors, "metric", metric);
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = y;
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let Xa = core.check_X("NearestNeighbors.fit", X);
        self.X_train_ = Xa;
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    /// Neighbour indices and distances for every query row.
    public fn kneighbors(self, X = null, n_neighbors = null) -> map {
        let k = int(self._params["n_neighbors"]);
        if n_neighbors != null {
            k = int(n_neighbors);
        }
        if k < 1 {
            throw "NearestNeighbors.kneighbors: n_neighbors must be >= 1";
        }
        let self_query = X == null;
        let Xq = self.X_train_;
        if not self_query {
            Xq = core.check_X("NearestNeighbors.kneighbors", X);
            core.check_n_features("NearestNeighbors.kneighbors", self, Xq);
        }
        let D = u.pairwise_distances(Xq, self.X_train_, self._params["metric"]);
        let m = Xq.shape[0];
        let ntrain = self.X_train_.shape[0];
        if k > ntrain - 1 and self_query {
            throw "NearestNeighbors.kneighbors: n_neighbors (" + string(k) +
                  ") exceeds the number of training rows minus one";
        }
        if k > ntrain and not self_query {
            throw "NearestNeighbors.kneighbors: n_neighbors (" + string(k) +
                  ") exceeds the number of training rows";
        }
        let dist_out = list();
        let idx_out = list();
        let r = 0;
        while r < m {
            // take the k nearest, skipping self when querying the training set
            let dist = list();
            let idx = list();
            let j = 0;
            while j < ntrain {
                if not (self_query and j == r) {
                    dist.push(D.data[r * ntrain + j]);
                    idx.push(j);
                }
                j += 1;
            }
            let order = u.argsort_floats(dist, false);
            let t = 0;
            while t < k {
                dist_out.push(dist[order[t]]);
                idx_out.push(idx[order[t]]);
                t += 1;
            }
            r += 1;
        }
        return map(
            "distances", u.from_rows(rows_of(dist_out, m, k), k),
            "indices", u.from_rows(rows_of(idx_out, m, k), k)
        );
    }

    /// Dense (n_query, n_train) adjacency: 1/0 for `mode="connectivity"`,
    /// the distance for `mode="distance"` (0 where not a neighbour).
    public fn kneighbors_graph(self, X = null, n_neighbors = null,
                               mode: string = "connectivity") {
        if mode != "connectivity" and mode != "distance" {
            throw "NearestNeighbors.kneighbors_graph: mode must be 'connectivity' or 'distance'";
        }
        let k = int(self._params["n_neighbors"]);
        if n_neighbors != null {
            k = int(n_neighbors);
        }
        let nn = self.kneighbors(X, k);
        let m = nn["indices"].shape[0];
        let ntrain = self.X_train_.shape[0];
        let flat = list();
        let i = 0;
        while i < m * ntrain {
            flat.push(0.0);
            i += 1;
        }
        let r = 0;
        while r < m {
            let c = 0;
            while c < k {
                let col = int(nn["indices"].data[r * k + c]);
                if mode == "connectivity" {
                    flat[r * ntrain + col] = 1.0;
                } else {
                    flat[r * ntrain + col] = nn["distances"].data[r * k + c];
                }
                c += 1;
            }
            r += 1;
        }
        return new NDArray(list(m, ntrain), flat, "float");
    }

    public fn clone(self) {
        return self._inherit_params(new NearestNeighbors());
    }
}

/// Split a flat list into `m` rows of `k` (helper for NDArray construction).
fn rows_of(flat: list, m: int, k: int) -> list {
    let rows = list();
    let r = 0;
    while r < m {
        let row = list();
        let c = 0;
        while c < k {
            row.push(flat[r * k + c]);
            c += 1;
        }
        rows.push(row);
        r += 1;
    }
    return rows;
}

/// Indices of the training rows within `radius` of query row `i`, plus their
/// distances — the radius analogue of `kneighbors_rows`.
fn radius_neighbors_row(D, i: int, ntrain: int, radius: float, self_query: bool) -> map {
    let idx = list();
    let dist = list();
    let j = 0;
    while j < ntrain {
        if not (self_query and j == i) {
            let dj = D.data[i * ntrain + j];
            if dj <= radius {
                idx.push(j);
                dist.push(dj);
            }
        }
        j += 1;
    }
    return map("indices", idx, "distances", dist);
}

/// Majority vote among the training rows within `radius`.
///
/// `weights="distance"` weights each vote by 1/d (a zero distance dominates);
/// with no neighbour inside the radius the row gets `outlier_label`, or throws
/// when that is null — sklearn's behaviour. `predict_proba` returns class
/// proportions, one row per query.
public class RadiusNeighborsClassifier extends BaseClassifier {
    fn new(radius: float = 1.0, weights: string = "uniform",
           metric: string = "euclidean", outlier_label = null) {
        self._init_clf("RadiusNeighborsClassifier");
        self._params = map("radius", radius, "weights", weights,
                           "metric", metric, "outlier_label", outlier_label);
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("RadiusNeighborsClassifier.fit", X, y);
        let Xa = d0["X"];
        let ya = d0["y"];
        let radius = float(self._params["radius"]);
        if radius <= 0.0 {
            throw "RadiusNeighborsClassifier.fit: radius must be positive";
        }
        self._set_classes(ya);
        self.X_train_ = Xa;
        self.y_train_ = ya;
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    /// Per-class vote weights for one query row.
    fn row_votes(self, D, i: int, ntrain: int, self_query: bool) -> map {
        let nb = radius_neighbors_row(D, i, ntrain,
                                      float(self._params["radius"]), self_query);
        let idx = nb["indices"];
        let dist = nb["distances"];
        let k = self.n_classes_;
        let votes = list();
        let c = 0;
        while c < k {
            votes.push(0.0);
            c += 1;
        }
        let cls = self.classes_;
        let cidx = u.build_class_index(cls);
        let use_dist = self._params["weights"] == "distance";
        let t = 0;
        while t < len(idx) {
            let lab = self.y_train_.data[idx[t]];
            let ci = u.class_index_of(cidx, lab);
            let w = 1.0;
            if use_dist {
                if dist[t] <= 0.0 {
                    w = 1.0e12;
                } else {
                    w = 1.0 / dist[t];
                }
            }
            votes[ci] += w;
            t += 1;
        }
        return map("votes", votes, "count", len(idx));
    }

    public fn predict(self, X) {
        let Xa = core.check_X("RadiusNeighborsClassifier.predict", X);
        core.check_n_features("RadiusNeighborsClassifier.predict", self, Xa);
        let D = u.pairwise_distances(Xa, self.X_train_, self._params["metric"]);
        let ntrain = self.X_train_.shape[0];
        let m = Xa.shape[0];
        let out = list();
        let r = 0;
        while r < m {
            let v = self.row_votes(D, r, ntrain, false);
            let votes = v["votes"];
            if v["count"] == 0 {
                let ol = self._params["outlier_label"];
                if ol == null {
                    throw "RadiusNeighborsClassifier.predict: no neighbour within radius " +
                          string(self._params["radius"]) + " for row " + string(r) +
                          " (set outlier_label to label such rows)";
                }
                out.push(float(ol));
            } else {
                // argmax, ties to the lowest class index (sklearn's rule)
                let best = 0;
                let c = 1;
                while c < len(votes) {
                    if votes[c] > votes[best] {
                        best = c;
                    }
                    c += 1;
                }
                out.push(self.classes_[best]);
            }
            r += 1;
        }
        return u.from_list(out);
    }

    /// Class proportions among the in-radius neighbours, (n, n_classes).
    public fn predict_proba(self, X) {
        let Xa = core.check_X("RadiusNeighborsClassifier.predict_proba", X);
        core.check_n_features("RadiusNeighborsClassifier.predict_proba", self, Xa);
        let D = u.pairwise_distances(Xa, self.X_train_, self._params["metric"]);
        let ntrain = self.X_train_.shape[0];
        let m = Xa.shape[0];
        let k = self.n_classes_;
        let rows = list();
        let r = 0;
        while r < m {
            let v = self.row_votes(D, r, ntrain, false);
            let votes = v["votes"];
            let total = 0.0;
            let c = 0;
            while c < k {
                total += votes[c];
                c += 1;
            }
            let row = list();
            c = 0;
            while c < k {
                if total <= 0.0 {
                    row.push(0.0);
                } else {
                    row.push(votes[c] / total);
                }
                c += 1;
            }
            rows.push(row);
            r += 1;
        }
        return u.from_rows(rows, k);
    }

    public fn clone(self) {
        return self._inherit_params(new RadiusNeighborsClassifier());
    }
}

/// Mean target of the training rows within `radius` (`weights="distance"`
/// uses 1/d). Rows with no neighbour throw, as in sklearn.
public class RadiusNeighborsRegressor extends BaseRegressor {
    fn new(radius: float = 1.0, weights: string = "uniform",
           metric: string = "euclidean") {
        self._init_reg("RadiusNeighborsRegressor");
        self._params = map("radius", radius, "weights", weights,
                           "metric", metric);
    }

    public fn fit(self, X, y = null, sample_weight = null) {
        let _ = sample_weight;
        core.note_feature_names(self, X);
        let d0 = core.check_Xy("RadiusNeighborsRegressor.fit", X, y);
        let Xa = d0["X"];
        let radius = float(self._params["radius"]);
        if radius <= 0.0 {
            throw "RadiusNeighborsRegressor.fit: radius must be positive";
        }
        self.X_train_ = Xa;
        self.y_train_ = d0["y"];
        self.n_features_in_ = Xa.shape[1];
        self._fitted = true;
        return self;
    }

    public fn predict(self, X) {
        let Xa = core.check_X("RadiusNeighborsRegressor.predict", X);
        core.check_n_features("RadiusNeighborsRegressor.predict", self, Xa);
        let D = u.pairwise_distances(Xa, self.X_train_, self._params["metric"]);
        let ntrain = self.X_train_.shape[0];
        let m = Xa.shape[0];
        let use_dist = self._params["weights"] == "distance";
        let out = list();
        let r = 0;
        while r < m {
            let nb = radius_neighbors_row(D, r, ntrain,
                                          float(self._params["radius"]), false);
            let idx = nb["indices"];
            let dist = nb["distances"];
            if len(idx) == 0 {
                throw "RadiusNeighborsRegressor.predict: no neighbour within radius " +
                      string(self._params["radius"]) + " for row " + string(r);
            }
            let wsum = 0.0;
            let acc = 0.0;
            let t = 0;
            while t < len(idx) {
                let w = 1.0;
                if use_dist {
                    if dist[t] <= 0.0 {
                        w = 1.0e12;
                    } else {
                        w = 1.0 / dist[t];
                    }
                }
                acc += w * self.y_train_.data[idx[t]];
                wsum += w;
                t += 1;
            }
            out.push(acc / wsum);
            r += 1;
        }
        return u.from_list(out);
    }

    public fn clone(self) {
        return self._inherit_params(new RadiusNeighborsRegressor());
    }
}
