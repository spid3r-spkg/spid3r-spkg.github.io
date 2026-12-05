// persistence.mt — versioned, checksummed, code-free model serialisation.
//
// Format
// ------
// A saved model is a UTF-8 text file with a small header and a recursive
// payload.  It is deliberately *not* pickled and contains **no executable
// code**: only class names, numbers, strings, lists, maps and arrays.  Loading
// therefore requires a registry that maps a class name to a constructor, and an
// unknown class name is a hard error rather than an attempt to guess.
//
//     spid3r-ml-model
//     format_version 1
//     ml_version 0.1.0
//     created_ms 1700000000000
//     checksum 123456789
//     kind RandomForestRegressor
//     M 6                              <- start of the recursive payload
//     S _fitted
//     B 1
//     ...
//
// Payload encoding — one value per line, prefixes are:
//
//     N                        null
//     B 0 | B 1                boolean
//     I <int>                  integer
//     F <float>                float (NaN / inf / -inf are spelled literally)
//     S <escaped text>         string (\\ \n \r are escaped)
//     L <n>                    list, followed by n values
//     M <n>                    map, followed by n key/value pairs
//     A <ndim> <dims...> <n> <v...>   NDArray, all on one line
//     O <class>                estimator, followed by its state map
//
// Integrity
// ---------
// `checksum` is a rolling 31-bit hash over the payload lines.  It catches
// truncation and accidental edits; it is not a cryptographic signature, so a
// malicious editor can recompute it.  Treat model files as trusted artefacts —
// the format protects against *corruption*, not against a hostile author.  The
// code-free payload is what actually prevents code execution on load.
//
// Compatibility
// -------------
// `format_version` is bumped only on an incompatible encoding change, and
// `check_compatibility` reports a mismatch instead of guessing.  A newer file
// is refused; an older file is accepted when the payload only gained keys.

import "landlord/lib" as ll;
import { NDArray } from "landlord/core";
import "utils" as u;
import "core" as core;
import { BaseEstimator } from "core";
import "preprocessing" as pp;
import "regression" as reg;
import "forecast" as fc;
import "classification" as clf;
import "cluster" as clu;
import "ensemble" as ens;
import "decomposition" as dc;
import "feature" as feat;
import "anomaly" as anom;
import "pipeline" as pl;
import { Pipeline, FeatureUnion, ColumnTransformer, CachedTransformer } from "pipeline";

/// On-disk format identifier written as the first line of every file.
public const MODEL_MAGIC: string = "spid3r-ml-model";
/// Encoding revision.  Bump only for an incompatible payload change.
public const FORMAT_VERSION: int = 1;

// ---------------------------------------------------------------------------
// checksum
// ---------------------------------------------------------------------------

/// Rolling 31-bit hash of a list of strings.
public fn hash_lines(lines: list) -> int {
    let h = 216613;
    let i = 0;
    while i < len(lines) {
        let s = lines[i];
        let j = 0;
        while j < len(s) {
            h = (h * 131 + ord(s[j])) % 1000000007;
            if h < 0 {
                h = h + 1000000007;
            }
            j += 1;
        }
        h = (h * 131 + 10) % 1000000007;
        i += 1;
    }
    return h;
}

// ---------------------------------------------------------------------------
// escaping
// ---------------------------------------------------------------------------

fn escape_text(s: string) -> string {
    let out = "";
    let i = 0;
    while i < len(s) {
        let c = s[i];
        if c == "\\" {
            out += "\\\\";
        } else if c == "\n" {
            out += "\\n";
        } else if c == "\r" {
            out += "\\r";
        } else {
            out += c;
        }
        i += 1;
    }
    return out;
}

fn unescape_text(s: string) -> string {
    let out = "";
    let i = 0;
    while i < len(s) {
        let c = s[i];
        if c == "\\" and i + 1 < len(s) {
            let n = s[i + 1];
            if n == "n" {
                out += "\n";
            } else if n == "r" {
                out += "\r";
            } else if n == "\\" {
                out += "\\";
            } else {
                out += n;
            }
            i += 2;
        } else {
            out += c;
            i += 1;
        }
    }
    return out;
}

fn join_floats(xs: list) -> string {
    let out = "";
    let i = 0;
    while i < len(xs) {
        if i > 0 {
            out += " ";
        }
        out += string(xs[i]);
        i += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// encoder
// ---------------------------------------------------------------------------

/// Hyper-parameters worth writing to disk.
///
/// Two groups are dropped because they are already represented elsewhere:
/// nested `step__param` aliases (they duplicate the step's own parameters) and
/// the structural lists (`steps`, `transformers`, `memory`), which live in the
/// fitted state and would otherwise be decoded twice.
public fn serialisable_params(est) -> map {
    let p = est.get_params();
    let out = map();
    let ks = p.keys();
    let i = 0;
    while i < len(ks) {
        let k = ks[i];
        if k.contains("__") {
            i += 1;
            continue;
        }
        if k == "steps" or k == "transformers" or k == "memory" or k == "store" {
            i += 1;
            continue;
        }
        out[k] = p[k];
        i += 1;
    }
    return out;
}

fn is_estimator(v) -> bool {
    // Spid3r 1.5.5: type_of(instance) returns the class name, so there is no
    // generic "instance" tag any more — probe the protocol instead. Calling a
    // method on a non-instance throws and is caught below.
    try {
        let k = v.kind();
        return type_of(k) == "string";
    } catch (e) {
        return false;
    }
}

/// Append the encoding of `v` to `out` (one or more lines).
public fn encode_value(v, out: list) {
    if v == null {
        out.push("N");
        return;
    }
    let t = type_of(v);
    if t == "bool" {
        if v {
            out.push("B 1");
        } else {
            out.push("B 0");
        }
        return;
    }
    if t == "int" {
        out.push("I " + string(v));
        return;
    }
    if t == "float" {
        out.push("F " + string(v));
        return;
    }
    if t == "string" {
        out.push("S " + escape_text(v));
        return;
    }
    if ll.is_array(v) {
        let shape = v.shape;
        let head = "A " + string(len(shape));
        let i = 0;
        let count = 1;
        while i < len(shape) {
            head += " " + string(shape[i]);
            count = count * shape[i];
            i += 1;
        }
        head += " " + string(count);
        let data = "";
        i = 0;
        while i < count and i < len(v.data) {
            data += " " + string(v.data[i]);
            i += 1;
        }
        out.push(head + data);
        return;
    }
    if t == "list" {
        out.push("L " + string(len(v)));
        let i = 0;
        while i < len(v) {
            encode_value(v[i], out);
            i += 1;
        }
        return;
    }
    if t == "map" {
        let ks = v.keys();
        out.push("M " + string(len(ks)));
        let i = 0;
        while i < len(ks) {
            out.push("S " + escape_text(ks[i]));
            encode_value(v[ks[i]], out);
            i += 1;
        }
        return;
    }
    if is_estimator(v) {
        out.push("O " + v.kind());
        encode_value(map("params", serialisable_params(v), "state", v.get_state()), out);
        return;
    }
    throw "persistence.encode_value: cannot serialise a value of type '" + t + "'";
}

// ---------------------------------------------------------------------------
// decoder
// ---------------------------------------------------------------------------

fn cursor_next(st: map) -> string {
    let i = st["i"];
    if i >= len(st["lines"]) {
        throw "persistence: unexpected end of payload (truncated model file)";
    }
    st["i"] = i + 1;
    return st["lines"][i];
}

fn split_tokens(line: string) -> list {
    let parts = line.split(" ");
    let out = list();
    let i = 0;
    while i < len(parts) {
        if len(parts[i]) > 0 {
            out.push(parts[i]);
        }
        i += 1;
    }
    return out;
}

/// Decode the value whose encoding starts at the cursor.
public fn decode_value(st: map, registry: map) {
    let line = cursor_next(st);
    if len(line) == 0 {
        throw "persistence: empty payload line";
    }
    let tag = line[0];
    if tag == "N" {
        return null;
    }
    if tag == "B" {
        return line[2] == "1";
    }
    if tag == "I" {
        return int(line.slice(2, len(line)));
    }
    if tag == "F" {
        return float(line.slice(2, len(line)));
    }
    if tag == "S" {
        return unescape_text(line.slice(2, len(line)));
    }
    if tag == "L" {
        let n = int(line.slice(2, len(line)));
        if n < 0 or n > 100000000 {
            throw "persistence: implausible list length " + string(n) + " (corrupt file?)";
        }
        let out = list();
        let i = 0;
        while i < n {
            out.push(decode_value(st, registry));
            i += 1;
        }
        return out;
    }
    if tag == "M" {
        let n = int(line.slice(2, len(line)));
        if n < 0 or n > 100000000 {
            throw "persistence: implausible map size " + string(n) + " (corrupt file?)";
        }
        let out = map();
        let i = 0;
        while i < n {
            let k = decode_value(st, registry);
            if type_of(k) != "string" {
                throw "persistence: map key must be a string, got " + type_of(k);
            }
            out[k] = decode_value(st, registry);
            i += 1;
        }
        return out;
    }
    if tag == "A" {
        let tk = split_tokens(line);
        let nd = int(tk[1]);
        let shape = list();
        let count = 1;
        let i = 0;
        while i < nd {
            let dim = int(tk[2 + i]);
            shape.push(dim);
            count = count * dim;
            i += 1;
        }
        let stored = int(tk[2 + nd]);
        if stored != count {
            throw "persistence: array header says " + string(stored) +
                " values but the shape needs " + string(count);
        }
        let data = list();
        i = 0;
        while i < stored {
            let idx = 3 + nd + i;
            if idx >= len(tk) {
                throw "persistence: array payload truncated";
            }
            data.push(float(tk[idx]));
            i += 1;
        }
        return new NDArray(shape, data, "float");
    }
    if tag == "O" {
        let cls = line.slice(2, len(line));
        if not registry.has(cls) {
            throw "persistence: unknown class '" + cls + "' — add it to the registry " +
                  "passed to load_model() (nothing is executed from the file)";
        }
        let make = registry[cls];
        let est = make();
        let body = decode_value(st, registry);
        if type_of(body) != "map" {
            throw "persistence: estimator body for '" + cls + "' is not a map";
        }
        if body.has("params") {
            est.set_params(body["params"]);
        }
        if body.has("state") {
            est.set_state(body["state"]);
        }
        return est;
    }
    throw "persistence: unknown payload tag '" + tag + "'";
}

// ---------------------------------------------------------------------------
// registry
// ---------------------------------------------------------------------------

/// Registry covering every concrete estimator in the package.
///
/// Pass it to `load_model` (or extend a copy with your own classes).  Keeping
/// the list explicit is what makes loading safe: a file can only ever name a
/// class that appears here.
public fn default_registry() -> map {
    let r = map();

    r["Pipeline"] = fn() { return Pipeline(list()); };
    r["FeatureUnion"] = fn() { return FeatureUnion(list()); };
    r["ColumnTransformer"] = fn() { return ColumnTransformer(list()); };

    r["StandardScaler"] = fn() { return pp.StandardScaler(); };
    r["MinMaxScaler"] = fn() { return pp.MinMaxScaler(); };
    r["RobustScaler"] = fn() { return pp.RobustScaler(); };
    r["MaxAbsScaler"] = fn() { return pp.MaxAbsScaler(); };
    r["Normalizer"] = fn() { return pp.Normalizer(); };
    r["QuantileTransformer"] = fn() { return pp.QuantileTransformer(); };
    r["PowerTransformer"] = fn() { return pp.PowerTransformer(); };
    r["LabelEncoder"] = fn() { return pp.LabelEncoder(); };
    r["OneHotEncoder"] = fn() { return pp.OneHotEncoder(); };
    r["OrdinalEncoder"] = fn() { return pp.OrdinalEncoder(); };
    r["TargetEncoder"] = fn() { return pp.TargetEncoder(); };
    r["BinaryEncoder"] = fn() { return pp.BinaryEncoder(); };
    r["FrequencyEncoder"] = fn() { return pp.FrequencyEncoder(); };
    r["SimpleImputer"] = fn() { return pp.SimpleImputer(); };
    r["MissingIndicator"] = fn() { return pp.MissingIndicator(); };
    r["KNNImputer"] = fn() { return pp.KNNImputer(); };
    r["IterativeImputer"] = fn() { return pp.IterativeImputer(); };
    r["PolynomialFeatures"] = fn() { return pp.PolynomialFeatures(); };
    r["Binarizer"] = fn() { return pp.Binarizer(); };
    r["KBinsDiscretizer"] = fn() { return pp.KBinsDiscretizer(); };
    r["OutlierClipper"] = fn() { return pp.OutlierClipper(); };

    r["LinearRegression"] = fn() { return reg.LinearRegression(); };
    r["PolynomialRegression"] = fn() { return reg.PolynomialRegression(); };
    r["Ridge"] = fn() { return reg.Ridge(); };
    r["RidgeCV"] = fn() { return reg.RidgeCV(); };
    r["StepwiseRegressor"] = fn() { return reg.StepwiseRegressor(); };
    r["MLPRegressor"] = fn() { return reg.MLPRegressor(); };
    r["ExponentialSmoothing"] = fn() { return fc.ExponentialSmoothing(); };
    r["ARIMA"] = fn() { return fc.ARIMA(); };
    r["LassoCV"] = fn() { return reg.LassoCV(); };
    r["ElasticNetCV"] = fn() { return reg.ElasticNetCV(); };
    r["IsotonicRegression"] = fn() { return reg.IsotonicRegression(); };
    r["PoissonRegressor"] = fn() { return reg.PoissonRegressor(); };
    r["GammaRegressor"] = fn() { return reg.GammaRegressor(); };
    r["TweedieRegressor"] = fn() { return reg.TweedieRegressor(); };
    r["MultiOutputRegressor"] = fn() { return reg.MultiOutputRegressor(); };
    r["Lasso"] = fn() { return reg.Lasso(); };
    r["ElasticNet"] = fn() { return reg.ElasticNet(); };
    r["BayesianRidge"] = fn() { return reg.BayesianRidge(); };
    r["SGDRegressor"] = fn() { return reg.SGDRegressor(); };
    r["HuberRegressor"] = fn() { return reg.HuberRegressor(); };
    r["RANSACRegressor"] = fn() { return reg.RANSACRegressor(); };
    r["TheilSenRegressor"] = fn() { return reg.TheilSenRegressor(); };
    r["QuantileRegressor"] = fn() { return reg.QuantileRegressor(); };
    r["DecisionTreeRegressor"] = fn() { return reg.DecisionTreeRegressor(); };
    r["RandomForestRegressor"] = fn() { return reg.RandomForestRegressor(); };
    r["ExtraTreesRegressor"] = fn() { return reg.ExtraTreesRegressor(); };
    r["GradientBoostingRegressor"] = fn() { return reg.GradientBoostingRegressor(); };
    r["AdaBoostRegressor"] = fn() { return reg.AdaBoostRegressor(); };
    r["HistGradientBoostingRegressor"] = fn() { return reg.HistGradientBoostingRegressor(); };
    r["KNeighborsRegressor"] = fn() { return reg.KNeighborsRegressor(); };
    r["SVR"] = fn() { return reg.SVR(); };
    r["GaussianProcessRegressor"] = fn() { return reg.GaussianProcessRegressor(); };

    r["LogisticRegression"] = fn() { return clf.LogisticRegression(); };
    r["RidgeClassifier"] = fn() { return clf.RidgeClassifier(); };
    r["Perceptron"] = fn() { return clf.Perceptron(); };
    r["SGDClassifier"] = fn() { return clf.SGDClassifier(); };
    r["PassiveAggressiveClassifier"] = fn() { return clf.PassiveAggressiveClassifier(); };
    r["DecisionTreeClassifier"] = fn() { return clf.DecisionTreeClassifier(); };
    r["RandomForestClassifier"] = fn() { return clf.RandomForestClassifier(); };
    r["ExtraTreesClassifier"] = fn() { return clf.ExtraTreesClassifier(); };
    r["GradientBoostingClassifier"] = fn() { return clf.GradientBoostingClassifier(); };
    r["AdaBoostClassifier"] = fn() { return clf.AdaBoostClassifier(); };
    r["HistGradientBoostingClassifier"] = fn() { return clf.HistGradientBoostingClassifier(); };
    r["KNeighborsClassifier"] = fn() { return clf.KNeighborsClassifier(); };
    r["SVC"] = fn() { return clf.SVC(); };
    r["LinearSVC"] = fn() { return clf.LinearSVC(); };
    r["KernelSVM"] = fn() { return clf.KernelSVM(); };
    r["GaussianNB"] = fn() { return clf.GaussianNB(); };
    r["MultinomialNB"] = fn() { return clf.MultinomialNB(); };
    r["BernoulliNB"] = fn() { return clf.BernoulliNB(); };
    r["ComplementNB"] = fn() { return clf.ComplementNB(); };
    r["CategoricalNB"] = fn() { return clf.CategoricalNB(); };
    r["LinearDiscriminantAnalysis"] = fn() { return clf.LinearDiscriminantAnalysis(); };
    r["QuadraticDiscriminantAnalysis"] = fn() { return clf.QuadraticDiscriminantAnalysis(); };
    r["GaussianProcessClassifier"] = fn() { return clf.GaussianProcessClassifier(); };
    r["MultiOutputClassifier"] = fn() { return clf.MultiOutputClassifier(); };
    r["OneVsRestClassifier"] = fn() { return clf.OneVsRestClassifier(); };
    r["CalibratedClassifierCV"] = fn() { return clf.CalibratedClassifierCV(); };

    r["KMeans"] = fn() { return clu.KMeans(); };
    r["MiniBatchKMeans"] = fn() { return clu.MiniBatchKMeans(); };
    r["KMedoids"] = fn() { return clu.KMedoids(); };
    r["DBSCAN"] = fn() { return clu.DBSCAN(); };
    r["HDBSCAN"] = fn() { return clu.HDBSCAN(); };
    r["OPTICS"] = fn() { return clu.OPTICS(); };
    r["AgglomerativeClustering"] = fn() { return clu.AgglomerativeClustering(); };
    r["HierarchicalClustering"] = fn() { return clu.HierarchicalClustering(); };
    r["SpectralClustering"] = fn() { return clu.SpectralClustering(); };
    r["MeanShift"] = fn() { return clu.MeanShift(); };
    r["AffinityPropagation"] = fn() { return clu.AffinityPropagation(); };
    r["BIRCH"] = fn() { return clu.BIRCH(); };
    r["GaussianMixture"] = fn() { return clu.GaussianMixture(); };
    r["FuzzyCMeans"] = fn() { return clu.FuzzyCMeans(); };
    r["BisectingKMeans"] = fn() { return clu.BisectingKMeans(); };

    r["BaggingClassifier"] = fn() { return ens.BaggingClassifier(); };
    r["BaggingRegressor"] = fn() { return ens.BaggingRegressor(); };
    r["VotingClassifier"] = fn() { return ens.VotingClassifier(); };
    r["VotingRegressor"] = fn() { return ens.VotingRegressor(); };
    r["StackingClassifier"] = fn() { return ens.StackingClassifier(); };
    r["StackingRegressor"] = fn() { return ens.StackingRegressor(); };
    r["BlendingClassifier"] = fn() { return ens.BlendingClassifier(); };
    r["BlendingRegressor"] = fn() { return ens.BlendingRegressor(); };
    r["RandomSubspaceClassifier"] = fn() { return ens.RandomSubspaceClassifier(); };
    r["RandomSubspaceRegressor"] = fn() { return ens.RandomSubspaceRegressor(); };

    r["PCA"] = fn() { return dc.PCA(); };
    r["IncrementalPCA"] = fn() { return dc.IncrementalPCA(); };
    r["KernelPCA"] = fn() { return dc.KernelPCA(); };
    r["SparsePCA"] = fn() { return dc.SparsePCA(); };
    r["TruncatedSVD"] = fn() { return dc.TruncatedSVD(); };
    r["FastICA"] = fn() { return dc.FastICA(); };
    r["FactorAnalysis"] = fn() { return dc.FactorAnalysis(); };
    r["NMF"] = fn() { return dc.NMF(); };
    r["RandomProjection"] = fn() { return dc.RandomProjection(); };
    r["FeatureAgglomeration"] = fn() { return dc.FeatureAgglomeration(); };

    r["InteractionFeatures"] = fn() { return feat.InteractionFeatures(); };
    r["FeatureCrosses"] = fn() { return feat.FeatureCrosses(); };
    r["FeatureExtractor"] = fn() { return feat.FeatureExtractor(); };
    r["CategoricalTransformer"] = fn() { return feat.CategoricalTransformer(); };
    r["VarianceThreshold"] = fn() { return feat.VarianceThreshold(); };
    r["SelectKBest"] = fn() { return feat.SelectKBest(); };
    r["SelectPercentile"] = fn() { return feat.SelectPercentile(); };
    r["SelectFromModel"] = fn() { return feat.SelectFromModel(); };
    r["RFE"] = fn() { return feat.RFE(); };
    r["RFECV"] = fn() { return feat.RFECV(); };
    r["SequentialFeatureSelector"] = fn() { return feat.SequentialFeatureSelector(); };

    r["IsolationForest"] = fn() { return anom.IsolationForest(); };
    r["LocalOutlierFactor"] = fn() { return anom.LocalOutlierFactor(); };
    r["OneClassSVM"] = fn() { return anom.OneClassSVM(); };
    r["EllipticEnvelope"] = fn() { return anom.EllipticEnvelope(); };
    r["HBOS"] = fn() { return anom.HBOS(); };
    r["COPOD"] = fn() { return anom.COPOD(); };
    r["ZScoreDetector"] = fn() { return anom.ZScoreDetector(); };
    r["MLPClassifier"] = fn() { return clf.MLPClassifier(); };
    r["ECOD"] = fn() { return anom.ECOD(); };
    r["MahalanobisDetector"] = fn() { return anom.MahalanobisDetector(); };
    r["KNNOutlierDetector"] = fn() { return anom.KNNOutlierDetector(); };

    return r;
}

// ---------------------------------------------------------------------------
// public API
// ---------------------------------------------------------------------------

/// Serialise an estimator to the text format.
public fn model_to_text(est, meta = null) -> string {
    if not est.is_fitted() {
        throw "persistence.model_to_text: '" + est.kind() + "' is not fitted — nothing to save";
    }
    let payload = list();
    let root = map("est", est);
    if meta != null {
        root["__meta__"] = meta;
    }
    encode_value(root, payload);
    let sum = hash_lines(payload);
    let head = list();
    head.push(MODEL_MAGIC);
    head.push("format_version " + string(FORMAT_VERSION));
    head.push("ml_version " + u.ML_VERSION);
    head.push("created_ms " + string(now_ms()));
    head.push("checksum " + string(sum));
    head.push("kind " + est.kind());
    let out = "";
    let i = 0;
    while i < len(head) {
        out += head[i] + "\n";
        i += 1;
    }
    i = 0;
    while i < len(payload) {
        out += payload[i] + "\n";
        i += 1;
    }
    return out;
}

/// Rebuild an estimator from the text format.
public fn model_from_text(text: string, registry = null) -> any {
    let lines = text.split("\n");
    if len(lines) < 6 {
        throw "persistence.model_from_text: file is too short to be a model";
    }
    if lines[0] != MODEL_MAGIC {
        throw "persistence.model_from_text: not a " + MODEL_MAGIC + " file (first line was '" +
              lines[0] + "')";
    }
    let header = map();
    let i = 1;
    while i < 6 {
        let ln = lines[i];
        let sp = ln.index_of(" ");
        if sp < 0 {
            throw "persistence.model_from_text: malformed header line '" + ln + "'";
        }
        header[ln.slice(0, sp)] = ln.slice(sp + 1, len(ln));
        i += 1;
    }
    let fv = int(header["format_version"]);
    if fv > FORMAT_VERSION {
        throw "persistence.model_from_text: file uses format_version " + string(fv) +
              " but this build understands at most " + string(FORMAT_VERSION) +
              " — upgrade the `ml` package";
    }
    // payload runs to the last non-empty line
    let payload = list();
    let end = len(lines);
    while end > 6 and len(lines[end - 1]) == 0 {
        end -= 1;
    }
    i = 6;
    while i < end {
        payload.push(lines[i]);
        i += 1;
    }
    let expected = int(header["checksum"]);
    let actual = hash_lines(payload);
    if expected != actual {
        throw "persistence.model_from_text: checksum mismatch (expected " + string(expected) +
              ", computed " + string(actual) + ") — the file is corrupted or was edited";
    }
    let reg = registry;
    if reg == null {
        reg = default_registry();
    }
    let st = map("lines", payload, "i", 0);
    let root = decode_value(st, reg);
    if type_of(root) != "map" {
        throw "persistence.model_from_text: payload root is not a map";
    }
    if not root.has("est") {
        throw "persistence.model_from_text: payload has no estimator";
    }
    let est = root["est"];
    let kind = header["kind"];
    if est.kind() != kind {
        throw "persistence.model_from_text: header says '" + kind + "' but the payload holds '" +
              est.kind() + "'";
    }
    if root.has("__meta__") {
        let md = root["__meta__"];
        if type_of(md) == "map" {
            let ks = md.keys();
            let mi = 0;
            while mi < len(ks) {
                est.set_metadata(ks[mi], md[ks[mi]]);
                mi += 1;
            }
        }
    }
    return est;
}

/// Write an estimator to `path`.
///
/// Returns `map("path", ..., "bytes", ..., "checksum", ..., "kind", ...)`.
public fn save_model(est, path: string, meta = null) -> map {
    // A file is only useful if it can be read back. `save_model` uses the
    // built-in registry, so refuse up front when the class is not in it —
    // otherwise the user discovers the problem at load time. Use
    // `model_to_text` + `load_model(path, registry)` for a custom class.
    let reg = default_registry();
    if not reg.has(est.kind()) {
        throw "persistence.save_model: '" + est.kind() + "' is not a persistable class " +
              "(the built-in registry cannot reconstruct it). Save its fitted " +
              "sub-estimator instead — e.g. `save_model(search.best_estimator_, path)` — " +
              "or use model_to_text() with your own registry.";
    }
    let text = model_to_text(est, meta);
    let res = write_file(path, text);
    if res.is_err() {
        throw "persistence.save_model: could not write '" + path + "' (" + string(res) + ")";
    }
    return map("path", path, "bytes", len(text), "checksum", hash_lines(text.split("\n")),
               "kind", est.kind());
}

/// Read an estimator back from `path`.
public fn load_model(path: string, registry = null) -> any {
    let res = read_file(path);
    if res.is_err() {
        throw "persistence.load_model: could not read '" + path + "'";
    }
    return model_from_text(res.unwrap(), registry);
}

/// Alias of [`save_model`] that returns only the path.
public fn export_model(est, path: string, meta = null) -> string {
    let info = save_model(est, path, meta);
    return info["path"];
}

/// Alias of [`load_model`].
public fn import_model(path: string, registry = null) -> any {
    return load_model(path, registry);
}

/// Header of a model file, without decoding the payload.
public fn model_metadata(path: string) -> map {
    let res = read_file(path);
    if res.is_err() {
        throw "persistence.model_metadata: could not read '" + path + "'";
    }
    let lines = res.unwrap().split("\n");
    if len(lines) < 6 or lines[0] != MODEL_MAGIC {
        throw "persistence.model_metadata: '" + path + "' is not a model file";
    }
    let out = map("path", path);
    let i = 1;
    while i < 6 {
        let ln = lines[i];
        let sp = ln.index_of(" ");
        if sp > 0 {
            out[ln.slice(0, sp)] = ln.slice(sp + 1, len(ln));
        }
        i += 1;
    }
    return out;
}

/// Verify that a file can be read by this build, without building the model.
///
/// Returns `map("ok", <bool>, "reason", <string>, "format_version", ...)`.
public fn check_compatibility(path: string) -> map {
    let out = map("path", path, "ok", false, "reason", "");
    let res = read_file(path);
    if res.is_err() {
        out["reason"] = "file could not be read";
        return out;
    }
    let lines = res.unwrap().split("\n");
    if len(lines) == 0 or lines[0] != MODEL_MAGIC {
        out["reason"] = "not a " + MODEL_MAGIC + " file";
        return out;
    }
    let header = map();
    let i = 1;
    while i < 6 and i < len(lines) {
        let ln = lines[i];
        let sp = ln.index_of(" ");
        if sp > 0 {
            header[ln.slice(0, sp)] = ln.slice(sp + 1, len(ln));
        }
        i += 1;
    }
    out["format_version"] = header["format_version"];
    out["ml_version"] = header["ml_version"];
    out["kind"] = header["kind"];
    out["checksum"] = header["checksum"];
    if not header.has("format_version") {
        out["reason"] = "missing format_version";
        return out;
    }
    let fv = int(header["format_version"]);
    if fv > FORMAT_VERSION {
        out["reason"] = "file format " + string(fv) + " is newer than supported " + string(FORMAT_VERSION);
        return out;
    }
    let end = len(lines);
    while end > 6 and len(lines[end - 1]) == 0 {
        end -= 1;
    }
    let payload = list();
    i = 6;
    while i < end {
        payload.push(lines[i]);
        i += 1;
    }
    let actual = hash_lines(payload);
    if string(actual) != header["checksum"] {
        out["reason"] = "checksum mismatch (expected " + header["checksum"] + ", computed " +
                        string(actual) + ")";
        return out;
    }
    out["ok"] = true;
    out["reason"] = "compatible";
    return out;
}

/// Inspect a saved model's class, parameters and metadata without rebuilding it.
public fn inspect_model_file(path: string) -> map {
    let meta = model_metadata(path);
    let res = read_file(path);
    let lines = res.unwrap().split("\n");
    let end = len(lines);
    while end > 6 and len(lines[end - 1]) == 0 {
        end -= 1;
    }
    let payload = list();
    let i = 6;
    while i < end {
        payload.push(lines[i]);
        i += 1;
    }
    let st = map("lines", payload, "i", 0);
    let root = decode_value(st, default_registry());
    let out = map("header", meta);
    if type_of(root) == "map" {
        if root.has("est") {
            out["params"] = root["est"].get_params();
            out["kind"] = root["est"].kind();
            out["fitted"] = root["est"].is_fitted();
        }
        if root.has("__meta__") {
            out["meta"] = root["__meta__"];
        }
        out["state_keys"] = root.keys();
    }
    return out;
}

/// Round-trip an estimator through the serialiser and compare predictions.
///
/// A convenient self-test: it proves the saved state is sufficient to reproduce
/// the model's output.
public fn verify_roundtrip(est, X, path = "model_roundtrip.tmp") -> map {
    let before = null;
    let kind = est.kind();
    try {
        before = est.predict(X).data;
    } catch (e) {
        before = est.transform(X).data;
    }
    save_model(est, path);
    let back = load_model(path);
    let after = null;
    try {
        after = back.predict(X).data;
    } catch (e) {
        after = back.transform(X).data;
    }
    let worst = 0.0;
    let n = len(before);
    if len(after) < n {
        n = len(after);
    }
    let i = 0;
    while i < n {
        let dv = abs(before[i] - after[i]);
        if dv > worst {
            worst = dv;
        }
        i += 1;
    }
    return map("kind", kind, "path", path, "n", n, "max_abs_diff", worst,
               "identical", worst == 0.0);
}
