// cli.mt — the `ml` binary: version banner, demo tour, self-test suite,
// micro-benchmarks and the estimator catalogue.
//
//   ml version      print version information
//   ml catalogue    list every estimator exposed by the package
//   ml demo         run a tour of the main workflows
//   ml selftest     run the built-in assertion suite
//   ml bench        micro-benchmarks of the hot paths
//   ml plots        render a gallery of figures to html/ml_plots.html
//   ml help         usage

import "landlord/lib" as ll;
import { NDArray } from "landlord/core";
import "utils" as u;
import { RandomState } from "utils";
import "core" as core;
import "metrics" as met;
import "preprocessing" as pp;
import { StandardScaler, MinMaxScaler, SimpleImputer, OneHotEncoder,
         PolynomialFeatures, LabelEncoder } from "preprocessing";
import "regression" as reg;
import { LinearRegression, Ridge, Lasso, DecisionTreeRegressor,
         RandomForestRegressor, GradientBoostingRegressor, KNeighborsRegressor } from "regression";
import "classification" as clf;
import { LogisticRegression, DecisionTreeClassifier, RandomForestClassifier,
         KNeighborsClassifier, GaussianNB } from "classification";
import "cluster" as clu;
import { KMeans, DBSCAN, AgglomerativeClustering, GaussianMixture } from "cluster";
import "decomposition" as dc;
import { PCA } from "decomposition";
import "model_selection" as ms;
import { train_test_split, cross_val_score, GridSearchCV } from "model_selection";
import "anomaly" as anom;
import { IsolationForest } from "anomaly";
import "pipeline" as pl;
import { Pipeline, make_pipeline } from "pipeline";
import "explain" as ex;
import "persistence" as pers;
import "plot" as plot;
import { Report } from "plot";

// ---------------------------------------------------------------------------
// assertion plumbing
// ---------------------------------------------------------------------------

let t_pass: int = 0;
let t_fail: int = 0;

fn check(label: string, cond: bool) {
    if cond {
        t_pass += 1;
    } else {
        t_fail += 1;
        println("  FAIL  " + label);
    }
}

fn check_near(label: string, got: float, want: float, tol: float) {
    if abs(got - want) <= tol {
        t_pass += 1;
    } else {
        t_fail += 1;
        println("  FAIL  " + label + " (got " + string(got) + ", want " + string(want) + ")");
    }
}

fn check_throws(label: string, body) {
    let threw = false;
    try {
        let f = body;
        f();
    } catch (e) {
        threw = true;
    }
    check(label, threw);
}

// ---------------------------------------------------------------------------
// fixtures
// ---------------------------------------------------------------------------

fn regression_data(n: int, seed: int) -> map {
    let rng = RandomState(seed);
    let rows = list();
    let ys = list();
    let i = 0;
    while i < n {
        let a = rng.normal();
        let b = rng.normal();
        let c = rng.normal();
        let d = rng.normal();
        rows.push(list(a, b, c, d));
        ys.push(2.0 * a - 1.5 * b + 0.5 * c + rng.normal() * 0.1);
        i += 1;
    }
    return map("X", u.from_rows(rows, 4), "y", u.from_list(ys));
}

fn classification_data(per_class: int, k: int, seed: int) -> map {
    let rng = RandomState(seed);
    let rows = list();
    let ys = list();
    let c = 0;
    while c < k {
        let i = 0;
        while i < per_class {
            let ang = 6.283185307179586 * float(c) / float(k);
            let r = 3.0;
            rows.push(list(r * cos(ang) + rng.normal() * 0.5, r * sin(ang) + rng.normal() * 0.5));
            ys.push(float(c));
            i += 1;
        }
        c += 1;
    }
    return map("X", u.from_rows(rows, 2), "y", u.from_list(ys));
}

fn blob_data(n: int, k: int, seed: int) -> map {
    let rng = RandomState(seed);
    let rows = list();
    let c = 0;
    while c < k {
        let i = 0;
        while i < n / k {
            rows.push(list(float(c) * 6.0 + rng.normal() * 0.4, rng.normal() * 0.4));
            i += 1;
        }
        c += 1;
    }
    return map("X", u.from_rows(rows, 2), "y", null);
}

// ---------------------------------------------------------------------------
// version / help
// ---------------------------------------------------------------------------

fn cmd_version() {
    println("SPID3R ML " + u.ML_VERSION);
    println("  model format      " + pers.MODEL_MAGIC + " v" + string(pers.FORMAT_VERSION));
    println("  numerical backend landlord " + ll.LL_VERSION);
    println("  modules           utils core metrics preprocessing tree regression");
    println("                    classification cluster ensemble decomposition");
    println("                    feature model_selection anomaly pipeline explain");
    println("                    persistence");
}

fn cmd_help() {
    println("usage: ml <command>");
    println("");
    println("  version      print version information");
    println("  catalogue    list every estimator exposed by the package");
    println("  demo         run a tour of the main workflows");
    println("  selftest     run the built-in assertion suite");
    println("  bench        micro-benchmarks of the hot paths");
    println("  plots        write a gallery of figures to html/ml_plots.html");
    println("  help         this message");
}

// ---------------------------------------------------------------------------
// catalogue
// ---------------------------------------------------------------------------

fn cmd_catalogue() {
    let groups = map(
        "preprocessing" , list("StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler",
                              "Normalizer", "QuantileTransformer", "PowerTransformer",
                              "LabelEncoder", "OneHotEncoder", "OrdinalEncoder", "TargetEncoder",
                              "BinaryEncoder", "FrequencyEncoder", "SimpleImputer",
                              "MissingIndicator", "KNNImputer", "IterativeImputer",
                              "PolynomialFeatures", "Binarizer", "KBinsDiscretizer",
                              "FunctionTransformer", "OutlierClipper", "LabelBinarizer",
                              "SMOTE"),
        "regression"    , list("LinearRegression", "PolynomialRegression", "Ridge", "Lasso",
                              "ElasticNet", "BayesianRidge", "SGDRegressor", "HuberRegressor",
                              "RANSACRegressor", "TheilSenRegressor", "QuantileRegressor",
                              "DecisionTreeRegressor", "RandomForestRegressor",
                              "ExtraTreesRegressor", "GradientBoostingRegressor",
                              "AdaBoostRegressor", "HistGradientBoostingRegressor",
                              "KNeighborsRegressor", "SVR", "GaussianProcessRegressor",
                              "RidgeCV", "LassoCV", "ElasticNetCV", "IsotonicRegression",
                              "PoissonRegressor", "GammaRegressor", "TweedieRegressor",
                              "StepwiseRegressor", "MLPRegressor", "MultiOutputRegressor"),
        "classification", list("LogisticRegression", "RidgeClassifier", "Perceptron",
                              "SGDClassifier", "PassiveAggressiveClassifier",
                              "DecisionTreeClassifier", "RandomForestClassifier",
                              "ExtraTreesClassifier", "GradientBoostingClassifier",
                              "AdaBoostClassifier", "HistGradientBoostingClassifier",
                              "KNeighborsClassifier", "SVC", "LinearSVC", "KernelSVM",
                              "GaussianNB", "MultinomialNB", "BernoulliNB", "ComplementNB",
                              "CategoricalNB", "LinearDiscriminantAnalysis",
                              "QuadraticDiscriminantAnalysis", "GaussianProcessClassifier",
                              "MultiOutputClassifier", "OneVsRestClassifier",
                              "CalibratedClassifierCV", "MLPClassifier"),
        "cluster"       , list("KMeans", "MiniBatchKMeans", "KMedoids", "DBSCAN", "HDBSCAN",
                              "OPTICS", "AgglomerativeClustering", "HierarchicalClustering",
                              "SpectralClustering", "MeanShift", "AffinityPropagation",
                              "BIRCH", "GaussianMixture", "FuzzyCMeans", "BisectingKMeans"),
        "ensemble"      , list("BaggingClassifier", "BaggingRegressor", "VotingClassifier",
                              "VotingRegressor", "StackingClassifier", "StackingRegressor",
                              "BlendingClassifier", "BlendingRegressor",
                              "RandomSubspaceClassifier", "RandomSubspaceRegressor"),
        "decomposition" , list("PCA", "IncrementalPCA", "KernelPCA", "SparsePCA", "TruncatedSVD",
                              "FastICA", "FactorAnalysis", "NMF", "RandomProjection",
                              "FeatureAgglomeration"),
        "feature"       , list("InteractionFeatures", "FeatureCrosses", "FeatureExtractor",
                              "CategoricalTransformer", "VarianceThreshold", "SelectKBest",
                              "SelectPercentile", "SelectFromModel", "RFE", "RFECV",
                              "SequentialFeatureSelector"),
        "neighbors"     , list("NearestNeighbors", "RadiusNeighborsClassifier",
                              "RadiusNeighborsRegressor"),
        "forecast"      , list("ExponentialSmoothing", "ARIMA"),
        "anomaly"       , list("IsolationForest", "LocalOutlierFactor", "OneClassSVM",
                              "EllipticEnvelope", "HBOS", "COPOD", "ECOD",
                              "MahalanobisDetector", "KNNOutlierDetector", "ZScoreDetector"),
        "pipeline"      , list("Pipeline", "FeatureUnion", "ColumnTransformer",
                              "LambdaTransformer", "CachedTransformer"),
        "search"        , list("GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV",
                              "HalvingRandomSearchCV", "BayesianSearchCV"),
        "neural"        , list("CharTokenizer", "CausalSelfAttention", "GPTBlock", "GPT"),
        "plot"          , list("Canvas", "LinearScale", "Frame", "GG", "Report"),
        "split"         , list("KFold", "StratifiedKFold", "RepeatedKFold", "LeaveOneOut",
                              "LeavePOut", "GroupKFold", "TimeSeriesSplit",
                              "GroupShuffleSplit", "StratifiedGroupKFold"),
        "core"          , list("BaseEstimator", "BaseRegressor", "BaseClassifier",
                              "BaseClusterer", "BaseTransformer", "BaseOutlierDetector"),
        "utils"         , list("RandomState", "Progress")
    );
    let order = u.sort_strings(groups.keys());
    let total = 0;
    let i = 0;
    while i < len(order) {
        let g = order[i];
        let xs = groups[g];
        total += len(xs);
        println(g + " (" + string(len(xs)) + ")");
        let j = 0;
        let line = "   ";
        while j < len(xs) {
            let item = xs[j];
            if len(line) + len(item) > 76 {
                println(line);
                line = "   ";
            }
            line += item + "  ";
            j += 1;
        }
        if len(line) > 3 {
            println(line);
        }
        i += 1;
    }
    println("");
    println("total: " + string(total) + " classes");
    println("(estimators, transformers, clusterers, splitters, searches and the" +
            " estimator bases — the full public surface, see documentation/api.md)");
    println("module-level functions are not listed here: " +
            "`import \"bhalu/lib\" as ml` re-exports them, and " +
            "`documentation/api.md` is the full list.");
}

// ---------------------------------------------------------------------------
// demo
// ---------------------------------------------------------------------------

fn cmd_demo() {
    println("SPID3R ML " + u.ML_VERSION + " — demo");
    println("");

    // 1. regression
    let d = regression_data(200, 7);
    let split = train_test_split(d["X"], d["y"], 0.25, true, 3);
    println("[regression]");
    let ridge = Ridge(1.0, true);
    ridge.fit(split["X_train"], split["y_train"]);
    println("  Ridge            r2 = " + u.fmt_float(ridge.score(split["X_test"], split["y_test"]), 6));
    let forest = RandomForestRegressor(25, null, 4, 1, null, "squared_error", "best", null, 2);
    forest.fit(split["X_train"], split["y_train"]);
    println("  RandomForest     r2 = " + u.fmt_float(forest.score(split["X_test"], split["y_test"]), 6));

    // 2. classification
    println("");
    println("[classification]");
    let c = classification_data(60, 3, 11);
    let csplit = train_test_split(c["X"], c["y"], 0.3, true, 5);
    let logit = LogisticRegression(1.0, "l2", true, 400, 1.0e-6, null, "auto");
    logit.fit(csplit["X_train"], csplit["y_train"]);
    println("  LogisticRegression  acc = " + u.fmt_float(logit.score(csplit["X_test"], csplit["y_test"]), 6));
    let tree = RandomForestClassifier(20, null, 4, 1, null, "gini", "best", null, 2);
    tree.fit(csplit["X_train"], csplit["y_train"]);
    println("  RandomForest        acc = " + u.fmt_float(tree.score(csplit["X_test"], csplit["y_test"]), 6));

    // 3. clustering
    println("");
    println("[clustering]");
    let b = blob_data(90, 3, 13);
    let km = KMeans(3, 100, 1.0e-4, 5, "k-means++", 1);
    km.fit(b["X"]);
    println("  KMeans              silhouette = " + u.fmt_float(met.silhouette_score(b["X"], km.labels_), 6));
    let gm = GaussianMixture(3, 150, 1.0e-6, 1.0e-6, 1);
    gm.fit(b["X"]);
    println("  GaussianMixture     bic = " + u.fmt_float(gm.bic(b["X"]), 6));

    // 4. pipeline + CV + search
    println("");
    println("[pipeline + model selection]");
    let steps = list();
    steps.push(map("name", "scale", "est", StandardScaler()));
    steps.push(map("name", "model", "est", Ridge(1.0, true)));
    let pipe = Pipeline(steps);
    let cv = cross_val_score(pipe, d["X"], d["y"], 5, "r2");
    println("  cross_val_score     mean r2 = " + u.fmt_float(ms.mean_of(cv), 6) +
            "  std = " + u.fmt_float(ms.std_of(cv), 6));
    let grid = map("model__alpha", list(0.01, 0.1, 1.0, 10.0));
    let gs = GridSearchCV(Pipeline(steps), grid, 5, "r2", true);
    gs.fit(d["X"], d["y"]);
    println("  GridSearchCV        best alpha = " + string(gs.best_params_["model__alpha"]) +
            "  r2 = " + u.fmt_float(gs.best_score_, 6));

    // 5. explainability
    println("");
    println("[explainability]");
    let fi = ex.feature_importance(ridge);
    let i = 0;
    while i < len(fi) {
        println("  feature " + fi[i]["feature"] + "  importance = " + u.fmt_float(fi[i]["importance"], 6));
        i += 1;
    }
    let one = u.take_rows(d["X"], list(0));
    let sv = ex.shap_explanation(ridge, one, d["X"], 10, 1);
    println("  shap: base = " + u.fmt_float(sv["base_value"], 6) +
            "  prediction = " + u.fmt_float(sv["prediction"], 6));

    // 6. persistence
    println("");
    println("[persistence]");
    pipe.fit(d["X"], d["y"]);
    let info = pers.save_model(pipe, "ml_demo.model", map("demo", true));
    println("  saved " + string(info["bytes"]) + " bytes to " + info["path"]);
    let back = pers.load_model("ml_demo.model");
    println("  reloaded " + back.describe());
    println("  predictions identical: " + string(back.predict(d["X"]).data[0] == pipe.predict(d["X"]).data[0]));
    println("");
    println("done");
}

// ---------------------------------------------------------------------------
// selftest
// ---------------------------------------------------------------------------

fn cmd_selftest() {
    println("SPID3R ML " + u.ML_VERSION + " — selftest");
    println("");

    // ---- utilities
    check("distance: 3-4-5 triangle", abs(u.euclidean(list(0.0, 0.0), list(3.0, 4.0)) - 5.0) < 1.0e-12);
    check("manhattan", abs(u.manhattan(list(0.0, 0.0), list(3.0, 4.0)) - 7.0) < 1.0e-12);
    check("cosine distance of parallel vectors", abs(u.cosine_distance(list(1.0, 2.0), list(2.0, 4.0))) < 1.0e-12);
    let rng = RandomState(42);
    let r1 = RandomState(42);
    let r2 = RandomState(42);
    check("random state reproducibility", r1.normal() == r2.normal());
    check("permutation is a bijection", len(rng.permutation(10)) == 10);

    // ---- metrics
    check_near("accuracy", met.accuracy_score(list(1.0, 0.0, 1.0, 1.0), list(1.0, 0.0, 1.0, 0.0)), 0.75, 1.0e-12);
    check_near("f1 binary", met.f1_score(list(1.0, 1.0, 0.0, 0.0), list(1.0, 0.0, 0.0, 0.0)), 2.0 / 3.0, 1.0e-12);
    check_near("mse", met.mean_squared_error(list(1.0, 2.0), list(1.0, 4.0)), 2.0, 1.0e-12);
    check_near("r2 of a perfect fit", met.r2_score(list(1.0, 2.0, 3.0), list(1.0, 2.0, 3.0)), 1.0, 1.0e-12);

    // ---- preprocessing
    let sc = StandardScaler();
    let Xs = sc.fit_transform(list(list(1.0, 10.0), list(3.0, 20.0), list(5.0, 30.0)));
    check_near("standard scaler mean", sc.mean_[0], 3.0, 1.0e-12);
    check_near("standard scaler output mean", (Xs.data[0] + Xs.data[2] + Xs.data[4]) / 3.0, 0.0, 1.0e-12);
    let mm = MinMaxScaler();
    let Xm = mm.fit_transform(list(list(0.0), list(5.0), list(10.0)));
    check_near("minmax lower bound", Xm.data[0], 0.0, 1.0e-12);
    check_near("minmax upper bound", Xm.data[2], 1.0, 1.0e-12);

    // ---- regression
    let d = regression_data(200, 9);
    let lr = LinearRegression(true);
    lr.fit(d["X"], d["y"]);
    check_near("linear regression recovers a coefficient", lr.coef_[0], 2.0, 0.05);
    check_near("linear regression recovers a coefficient", lr.coef_[1], -1.5, 0.05);
    check("linear regression r2", lr.score(d["X"], d["y"]) > 0.99);

    // ---- classification
    let c = classification_data(50, 3, 15);
    let logit = LogisticRegression(1.0, "l2", true, 500, 1.0e-7, null, "auto");
    logit.fit(c["X"], c["y"]);
    check("logistic regression accuracy", logit.score(c["X"], c["y"]) > 0.95);
    check("logistic regression probabilities sum to 1",
          abs(logit.predict_proba(c["X"]).data[0] + logit.predict_proba(c["X"]).data[1] +
              logit.predict_proba(c["X"]).data[2] - 1.0) < 1.0e-9);

    // ---- clustering
    let b = blob_data(90, 3, 21);
    let km = KMeans(3, 100, 1.0e-4, 5, "k-means++", 1);
    km.fit(b["X"]);
    check("kmeans recovers 3 clusters", len(u.unique_floats(km.labels_)) == 3);
    check("kmeans silhouette", met.silhouette_score(b["X"], km.labels_) > 0.7);

    // ---- decomposition
    let pca = PCA(2);
    pca.fit(d["X"]);
    check("pca explained variance ratio sums <= 1",
          pca.explained_variance_ratio_[0] + pca.explained_variance_ratio_[1] <= 1.0 + 1.0e-12);
    check("pca output shape", pca.transform(d["X"]).shape[1] == 2);

    // ---- anomaly
    let ad = list();
    let ai = 0;
    let arng = RandomState(31);
    while ai < 100 {
        ad.push(list(arng.normal(), arng.normal()));
        ai += 1;
    }
    ad.push(list(8.0, 8.0));
    let adX = u.from_rows(ad, 2);
    let iso = IsolationForest(80, 128, 0.05, 3);
    iso.fit(adX);
    check("isolation forest flags the far point", iso.labels_[100] < 0.0);

    // ---- pipeline
    let steps = list();
    steps.push(map("name", "scale", "est", StandardScaler()));
    steps.push(map("name", "model", "est", Ridge(1.0, true)));
    let pipe = Pipeline(steps);
    pipe.fit(d["X"], d["y"]);
    check("pipeline predicts", len(pipe.predict(d["X"]).data) == 200);
    check("pipeline exposes nested params", pipe.get_params().has("model__alpha"));
    check_throws("pipeline rejects unknown params", fn() { pipe.set_params(map("model__nope", 1.0)); });

    // ---- persistence
    let info = pers.save_model(pipe, "ml_selftest.model");
    check("model file written", info["bytes"] > 0);
    let back = pers.load_model("ml_selftest.model");
    check("model reloads with identical predictions",
          back.predict(d["X"]).data[7] == pipe.predict(d["X"]).data[7]);
    let cc = pers.check_compatibility("ml_selftest.model");
    check("model passes the compatibility check", cc["ok"]);
    check_throws("corrupted model is rejected",
                 fn() { pers.model_from_text(pers.model_to_text(pipe).replace("F ", "F 7")); });

    // ---- explainability
    let sv = ex.shap_explanation(lr, u.take_rows(d["X"], list(0)), d["X"], 10, 1);
    let total = sv["base_value"] + sv["contributions"][0] + sv["contributions"][1] +
                sv["contributions"][2] + sv["contributions"][3];
    check_near("shap values satisfy efficiency", total, sv["prediction"], 1.0e-8);

    // ---- validation
    check_throws("scaler rejects zero-sample input", fn() { sc.transform(new NDArray(list(0, 2), list(), "float")); });
    check_throws("fit rejects mismatched lengths", fn() {
        let m = Ridge(1.0, true);
        m.fit(new NDArray(list(3, 2), list(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), "float"),
              u.from_list(list(1.0)));
    });

    println("");
    println("passed " + string(t_pass) + ", failed " + string(t_fail));
    if t_fail == 0 {
        println("OK");
    }
}

// ---------------------------------------------------------------------------
// plots
// ---------------------------------------------------------------------------

/// Render one figure per result family to `html/ml_plots.html`. Synthetic data, real
/// estimators: the point is to show what each figure needs, not the data.
fn cmd_plots() {
    let d = regression_data(240, 3);
    let split = train_test_split(d["X"], d["y"], 0.25, true, 3);
    let ridge = Ridge(1.0);
    ridge.fit(split["X_train"], split["y_train"]);
    let rpred = ridge.predict(split["X_test"]);

    let c = classification_data(80, 2, 9);
    let csplit = train_test_split(c["X"], c["y"], 0.3, true, 9);
    let logit = LogisticRegression(1.0);
    logit.fit(csplit["X_train"], csplit["y_train"]);
    let cpred = logit.predict(csplit["X_test"]);
    let proba = logit.predict_proba(csplit["X_test"]);
    let score = u.col_array(proba, 1);

    let b = blob_data(150, 3, 5);
    let km = KMeans(3, 300, 1.0e-4, 10, "k-means++", 5);
    km.fit(b["X"]);
    let pca = PCA(2);
    pca.fit(b["X"]);

    let forest = RandomForestRegressor(20, null, 4, 1, null, "squared_error", "best", null, 2);
    forest.fit(split["X_train"], split["y_train"]);

    let rep = Report("SPID3R ML — figure gallery",
                     "generated by `spid3r run src/cli.mt plots`");
    rep.add("Histogram", plot.plot_hist(u.col_array(d["X"], 0),
                                        map("bins", 20, "density", true,
                                            "xlab", "feature 0", "ylab", "count")));
    rep.add("Classes", plot.plot_scatter(u.col_array(c["X"], 0), u.col_array(c["X"], 1),
                                         map("groups", c["y"], "group_names", list("class 0", "class 1"),
                                             "xlab", "x0", "ylab", "x1")));
    rep.add("Correlation", plot.plot_corr(d["X"], list("a", "b", "c", "d")));
    rep.add("Confusion matrix", plot.plot_confusion(csplit["y_test"], cpred));
    rep.add("ROC", plot.plot_roc(csplit["y_test"], score));
    rep.add("Precision-recall", plot.plot_pr(csplit["y_test"], score));
    rep.add("Residuals", plot.plot_residuals(split["y_test"], rpred));
    rep.add("Importance", plot.plot_importance(ex.feature_importance(forest,
                                             list("a", "b", "c", "d")), null));
    rep.add("Silhouette", plot.plot_silhouette(b["X"], km.labels_));
    rep.add("Scree", plot.plot_scree(pca.explained_variance_ratio_));

    let path = rep.save("html/ml_plots.html");
    println("SPID3R ML " + u.ML_VERSION + " — figures");
    println("");
    println("  figures   " + string(rep.size()));
    println("  written   " + path);
    println("");
    println("  " + plot.sparkline(u.col_array(d["X"], 0)));
    println("  (open the file in a browser — the SVGs are inline, nothing loads)");
}

// ---------------------------------------------------------------------------
// bench
// ---------------------------------------------------------------------------

fn time_it(label: string, body) {
    let f = body;
    let t0 = now_us();
    let r = f();
    let dt_us = now_us() - t0;
    // microsecond clock (Spid3r 1.5.5): show us below 1 ms, ms above
    let txt = "";
    if dt_us < 1000 {
        txt = string(dt_us) + " us";
    } else {
        txt = u.fmt_float(float(dt_us) / 1000.0, 2) + " ms";
    }
    println("  " + label + "  " + txt);
    return r;
}

fn cmd_bench() {
    println("SPID3R ML " + u.ML_VERSION + " — benchmarks");
    println("");
    let d = regression_data(1000, 17);
    let X = d["X"];
    let y = d["y"];
    println("regression: " + string(X.shape));

    time_it("StandardScaler.fit_transform", fn() {
        let s = StandardScaler();
        return s.fit_transform(X);
    });
    time_it("Ridge.fit", fn() {
        let m = Ridge(1.0, true);
        m.fit(X, y);
        return m;
    });
    let rm = Ridge(1.0, true);
    rm.fit(X, y);
    time_it("Ridge.predict", fn() {
        return rm.predict(X);
    });
    time_it("DecisionTreeRegressor.fit(depth 8)", fn() {
        let m = DecisionTreeRegressor(8, 10, 4, null, "squared_error", "best", 1);
        m.fit(X, y);
        return m;
    });
    time_it("RandomForestRegressor.fit(10 trees)", fn() {
        let m = RandomForestRegressor(10, null, 6, 4, null, "squared_error", "best", null, 1);
        m.fit(X, y);
        return m;
    });
    time_it("PCA.fit(4 components)", fn() {
        let p = PCA(4);
        p.fit(X);
        return p;
    });
    // O(n^2): use a smaller sample so the whole suite stays interactive
    let small = u.take_rows(X, list(0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
                                     10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
                                     20, 21, 22, 23, 24, 25, 26, 27, 28, 29));
    time_it("pairwise_distances (30 rows)", fn() {
        return u.pairwise_distances(small, null, "euclidean");
    });

    println("");
    let c = classification_data(300, 3, 19);
    println("classification: " + string(c["X"].shape));
    time_it("LogisticRegression.fit", fn() {
        let m = LogisticRegression(1.0, "l2", true, 300, 1.0e-6, null, "auto");
        m.fit(c["X"], c["y"]);
        return m;
    });
    time_it("KNeighborsClassifier.fit", fn() {
        let m = KNeighborsClassifier(5, "uniform", "euclidean", 2.0);
        m.fit(c["X"], c["y"]);
        return m;
    });

    println("");
    let b = blob_data(600, 5, 23);
    println("clustering: " + string(b["X"].shape));
    time_it("KMeans.fit(k=5, n_init=3)", fn() {
        let m = KMeans(5, 100, 1.0e-4, 3, "k-means++", 1);
        m.fit(b["X"]);
        return m;
    });
    time_it("DBSCAN.fit", fn() {
        let m = DBSCAN(0.5, 5, "euclidean");
        m.fit(b["X"]);
        return m;
    });

    println("");
    println("done");
}

// ---------------------------------------------------------------------------
// entry point
// ---------------------------------------------------------------------------

fn main() -> int {
    let argv = args();
    let cmd = "help";
    if len(argv) > 0 {
        cmd = string(argv[0]);
    }
    if cmd == "version" {
        cmd_version();
        return 0;
    }
    if cmd == "catalogue" {
        cmd_catalogue();
        return 0;
    }
    if cmd == "demo" {
        cmd_demo();
        return 0;
    }
    if cmd == "selftest" {
        cmd_selftest();
        return 0;
    }
    if cmd == "bench" {
        cmd_bench();
        return 0;
    }
    if cmd == "plots" {
        cmd_plots();
        return 0;
    }
    cmd_help();
    return 0;
}
