# SPID3R ML

**A Scikit-learn-inspired machine learning framework for the Spid3r language** — 178 classes (151 estimators and transformers, plus the bases, splitters, search objects, a from-scratch character-level transformer and an SVG plotting layer), 341 exported functions, a real estimator protocol, and a code-free model format. Built on [`landlord`](../landlord) for the numerics.

```spid3r
import "bhalu/lib" as ml;
import { Ridge } from "bhalu/regression";
import { StandardScaler } from "bhalu/preprocessing";

let sc = StandardScaler();
let model = Ridge(0.5);
model.fit(sc.fit_transform(Xtr), ytr);
println(model.score(sc.transform(Xte), yte));
```

Everything is written in Spid3r, on flat float arrays, and runs on the Spid3r VM with no other dependency than `landlord`.

---

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [What is in the box](#what-is-in-the-box)
- [The estimator protocol](#the-estimator-protocol)
- [Pipelines and model selection](#pipelines-and-model-selection)
- [Plotting](#plotting)
- [Saving and loading](#saving-and-loading)
- [The `bhalu` binary](#the-bhalu-binary)
- [Examples](#examples)
- [Tests and benchmarks](#tests-and-benchmarks)
- [Documentation](#documentation)
- [Project layout](#project-layout)
- [Scope](#scope)
- [License](#license)

## Install

```bash
spkg install ml
```

`ml` depends on `landlord ^0.4.1` (declared in `spider.toml`), which `spkg` resolves for you.

### Working from a checkout

The repository vendors `landlord` under `vendor/landlord/` so that the package runs with no install step at all. From the package root:

```bash
spid3r run examples/01_regression.mt
spid3r run src/cli.mt selftest
```

Imports inside the package are file-relative and carry no directory prefix (`import "utils" as u;`), so the same sources resolve whether they sit in `src/` during development or flattened into `vendor/bhalu/` after `spkg install`. User code imports the package by name (`import "bhalu/lib" as ml;`, `import { Ridge } from "bhalu/regression";`).

**Requires** Spid3r `>= 1.5.5` (the package uses `now_us()` for benchmark timing and relies on 1.5.5's cross-module inheritance checking).

## Quick start

### Regression

```spid3r
import "landlord/lib" as ll;
import "bhalu/lib" as ml;
import { Ridge, RandomForestRegressor } from "bhalu/regression";
import { StandardScaler } from "bhalu/preprocessing";
import { train_test_split } from "bhalu/model_selection";
import "bhalu/metrics" as met;

fn main() {
    // X: an NDArray of shape (n, d); y: an NDArray of shape (n,)
    let split = train_test_split(X, y, 0.25, true, 42);

    let sc = StandardScaler();
    let Xtr = sc.fit_transform(split["X_train"]);
    let Xte = sc.transform(split["X_test"]);

    let model = Ridge(1.0);
    model.fit(Xtr, split["y_train"]);

    println("r2   = " + string(model.score(Xte, split["y_test"])));
    println("rmse = " + string(met.root_mean_squared_error(
        split["y_test"], model.predict(Xte))));
}
```

### Classification

```spid3r
import { LogisticRegression, RandomForestClassifier } from "bhalu/classification";
import { StratifiedKFold } from "bhalu/model_selection";

let model = LogisticRegression(1.0);
model.fit(Xtr, ytr);

let proba = model.predict_proba(Xte);   // (n, k), rows sum to 1
let labels = model.predict(Xte);
println(string(model.classes_));        // [0.0, 1.0, 2.0]
```

### Clustering

```spid3r
import { KMeans } from "bhalu/cluster";
import { k_sweep } from "bhalu/cluster";

let km = KMeans(4, 300, 1.0e-4, 10, "k-means++", 42);
km.fit(X);
println(string(km.labels_));
println("inertia = " + string(-km.score(X)));        // clusterers score by -inertia
println("silhouette = " + string(ml.silhouette_score(X, km.labels_)));

// choose k from an elbow + silhouette sweep
let sweep = k_sweep(X, 2, 8, 42);
```

## What is in the box

| module | classes | contents |
|---|---:|---|
| `preprocessing` | 24 | 7 scalers, 7 encoders (incl. infrequent grouping and label binariser), 4 imputers, polynomial/binning/binariser/function wrappers |
| `regression` | 29 | linear, ridge, ridge-CV, lasso, lasso-CV, elastic net, elastic-net-CV, isotonic, Bayesian ridge, SGD, Huber, RANSAC, Theil-Sen, quantile, Poisson/Gamma/Tweedie GLMs, tree, forest, extra trees, GBM, AdaBoost, hist-GBM, k-NN, SVR, Gaussian process, multi-output |
| `classification` | 26 | logistic, ridge, perceptron, SGD, passive-aggressive, tree, forest, extra trees, GBM, AdaBoost, hist-GBM, k-NN, SVC, linear SVC, kernel SVM, 5 naive Bayes, LDA, QDA, GP classifier, multi-output, one-vs-rest, calibration |
| `cluster` | 15 | k-means, mini-batch k-means, k-medoids, DBSCAN, HDBSCAN, OPTICS, agglomerative, hierarchical, spectral, mean shift, affinity propagation, BIRCH, Gaussian mixture, fuzzy c-means, bisecting k-means |
| `neighbors` | 3 | `NearestNeighbors` queries (kneighbors, kneighbors_graph), radius-based classifier and regressor |
| `forecast` | 2 | `ExponentialSmoothing` (simple/Holt/Holt-Winters additive), `ARIMA(p,d,q)` by Hannan-Rissanen, `select_order` grid search |
| `ensemble` | 10 | bagging, voting, stacking, blending, random subspace — classifier and regressor variants |
| `decomposition` | 10 | PCA, incremental PCA, kernel PCA, sparse PCA, truncated SVD, FastICA, factor analysis, NMF, random projection, feature agglomeration |
| `feature` | 11 | interaction features, crosses, extractor, categorical transformer, variance threshold, select-k-best, select-percentile, select-from-model, RFE, RFECV, sequential selection |
| `model_selection` | 14 | 9 splitters (incl. time-series and grouped-stratified), grid / random / halving / halving-random / Bayesian search, permutation testing |
| `anomaly` | 10 | isolation forest, LOF, one-class SVM, elliptic envelope, HBOS, COPOD, ECOD, Mahalanobis, k-NN distance |
| `pipeline` | 5 | `Pipeline`, `FeatureUnion`, `ColumnTransformer`, `LambdaTransformer`, `CachedTransformer` |
| `metrics` | — | 50+ classification, regression and clustering scores |
| `explain` | — | importance, permutation, SHAP, LIME, partial dependence, decision boundaries |
| `persistence` | — | versioned, checksummed, code-free text model format |
| `neural` | 4 | `CharTokenizer`, causal self-attention with a hand-written backward pass, a pre-norm transformer block, `GPT` |
| `plot` | 5 | `Canvas`, `LinearScale`, `Frame`, `GG` (a ggplot-shaped layer grammar), `Report` — 21 ready-made statistical figures, output as SVG |
| `core` | 6 | validation and the estimator hierarchy |
| `utils` | 2 | `RandomState`, array helpers, distances, kernels, sampling, CV indices |

178 classes and 395 module-level functions in total; 341 of those functions are re-exported by `ml/lib`. `spid3r run src/cli.mt catalogue` prints the estimator list.

## The estimator protocol

Every fitted object answers the same calls, so generic code works with any of them:

```spid3r
model.fit(X, y);              // y is optional for transformers and clusterers
model.predict(X);
model.predict_proba(X);       // classifiers
model.transform(X);           // transformers
model.fit_transform(X, y);
model.score(X, y);            // R2 (regressor), accuracy (classifier), -inertia (k-means)
model.get_params();           // the constructor arguments, as a map
model.describe();             // "Ridge(alpha=1.0, fit_intercept=true)"
model.set_params(map("alpha", 2.0));
model.clone();                // unfitted copy with the same parameters
model.is_fitted();
model.kind();                 // class name, e.g. "Ridge"
model.family();               // "regressor" | "classifier" | "clusterer" | …
```

`set_params` validates every key before writing any of them, so a typo throws and leaves the estimator untouched:

```
Ridge.set_params: unknown parameter 'alph' (valid: alpha, fit_intercept)
```

## Pipelines and model selection

A pipeline is a list of `map("name", …, "est", …)` steps; the last step is the estimator.

```spid3r
import { Pipeline } from "bhalu/pipeline";
import { StandardScaler, SimpleImputer, PolynomialFeatures } from "bhalu/preprocessing";
import { cross_validate, GridSearchCV } from "bhalu/model_selection";

let pipe = Pipeline(list(
    map("name", "impute", "est", SimpleImputer("mean")),
    map("name", "scale",  "est", StandardScaler()),
    map("name", "poly",   "est", PolynomialFeatures(2, false, true)),
    map("name", "model",  "est", Ridge(1.0))
));

// leak-safe: every step is re-fitted inside each fold
let cv = cross_validate(pipe, X, y, 5, "r2", 42);
println(string(cv["mean"]) + " +/- " + string(cv["std"]));

// step__param nesting reaches into a step
let search = GridSearchCV(pipe, map("model__alpha", list(0.01, 0.1, 1.0)), 5, "r2");
search.fit(X, y);
println(string(search.best_params_));   // map{model__alpha: 0.01}
```

`Pipeline` caches step outputs when you pass a shared `map()` as `memory`, so `GridSearchCV` does not re-scale the data for every candidate:

```spid3r
let pipe = Pipeline(steps, map());   // memory enabled
```

## Plotting

`ml/plot` draws the results: 21 statistical figures plus a ggplot-shaped grammar,
emitted as SVG (vector, script-free, diff-able) and collectable into one
self-contained HTML page.

```spid3r
import "bhalu/plot" as P;
import { Report } from "bhalu/plot";

let rep = Report("Iris — EDA", "generated by analysis.mt");
rep.add("Distribution", P.plot_hist(sepal_length, map("density", true)));
rep.add("Correlations", P.plot_corr(X, list("sepal", "petal", "width")));
rep.add("Classes",      P.plot_scatter(petal_length, petal_width,
                                       map("groups", species, "smooth", true)));
rep.save("report.html");
```

Or compose layers directly, the way `ggplot2` composes with `+`:

```spid3r
let g = GG(x, y);
g.point().smooth().title("fit").xlab("x").ylab("y").save("fit.svg");
```

The catalogue covers EDA (`plot_scatter`, `plot_hist`, `plot_box`, `plot_violin`,
`plot_ecdf`, `plot_qq`, `plot_pairplot`, `plot_corr`), model diagnostics
(`plot_confusion`, `plot_roc`, `plot_pr`, `plot_residuals`,
`plot_learning_curve`, `plot_validation_curve`), importance and explanation
(`plot_importance`, `plot_waterfall`), and structure (`plot_heatmap`,
`plot_scree`, `plot_silhouette`, `plot_bar`, `plot_line`). For a quick look in a
terminal: `sparkline(values)` and `ascii_hist(values)`.

[`documentation/plotting.md`](documentation/plotting.md) is the guide; the runnable
tour is [`examples/06_plots.mt`](examples/06_plots.mt).

## Saving and loading

`save_model` writes a plain-text file: a six-line header, a checksum, and a tagged payload. **No code is ever executed when loading** — an unknown class name is a hard error.

```spid3r
import "bhalu/persistence" as pers;

pipe.fit(X, y);                                  // only a fitted model can be saved
pers.save_model(pipe, "model.mlmodel");
println(string(pers.model_metadata("model.mlmodel")));

let back = pers.load_model("model.mlmodel");
println(string(back.predict(Xte).data[0]));      // identical to the original
```

Round-trips are bit-identical for every registered estimator, including a multi-step pipeline whose steps come back fitted. Search objects are not persistable — save `search.best_estimator_` instead, and `save_model` tells you so if you try.

## The `bhalu` binary

```bash
spid3r run src/cli.mt version      # version and build information
spid3r run src/cli.mt catalogue    # every registered class, grouped by module
spid3r run src/cli.mt demo         # a tour: regression, classification, clustering, pipeline, explainability, persistence
spid3r run src/cli.mt selftest     # built-in assertion suite (33 checks)
spid3r run src/cli.mt bench        # micro-benchmarks of the hot paths
spid3r run src/cli.mt plots        # write html/ml_plots.html: ten figures, inline SVG
spid3r run src/cli.mt help         # usage
```

Current state: `selftest` reports **33 passed, 0 failed**.

## Examples

Six runnable scripts, in order of difficulty:

| file | shows |
|---|---|
| [`examples/01_regression.mt`](examples/01_regression.mt) | OLS / ridge / random forest on a known generating process; coefficient recovery, R², RMSE, impurity importance |
| [`examples/02_classification.mt`](examples/02_classification.mt) | 4 classifiers, confusion matrix, balanced accuracy, MCC, Cohen's kappa, one-vs-rest ROC-AUC, SVC |
| [`examples/03_clustering.mt`](examples/03_clustering.mt) | 5 clustering algorithms compared on silhouette / Davies-Bouldin / Calinski-Harabasz, an elbow sweep, `predict` on probe points, PCA projection |
| [`examples/04_full_workflow.mt`](examples/04_full_workflow.mt) | the whole framework end to end: leak-safe pipeline, cross-validation, grid search, nested CV, learning curve, permutation importance, exact SHAP, partial dependence, save/reload, anomaly screening |
| [`examples/05_gpt.mt`](examples/05_gpt.mt) | a character-level transformer trained from scratch — loss curve, `score`, perplexity, temperature and top-k sampling |
| [`examples/06_plots.mt`](examples/06_plots.mt) | 18 figures from real models — EDA, confusion matrix, ROC/PR, learning curve, residuals, importance, SHAP waterfall, silhouette, scree — written to `html/plots_report.html` |

```bash
spid3r run examples/04_full_workflow.mt
spid3r run examples/05_gpt.mt          # about a minute: 12-d model, 160 Adam steps
spid3r run examples/06_plots.mt        # writes html/plots_report.html (18 figures)
```

`neural.mt` is deliberately outside the estimator catalogue: Spid3r has no autograd, so
the forward *and* backward pass of causal self-attention are derived by hand, and
`tests/test_neural.mt` checks every parameter of a tiny model against finite
differences. At roughly 1.1M multiply-adds per second this is a teaching-scale
model — see [limitations](documentation/limitations.md#the-transformer-is-toy-scale).

## Tests and benchmarks

```bash
python tools/run_tests.py           # all 22 suites
python tools/run_tests.py reg pipe  # name filters
python tools/run_tests.py -v        # verbose
```

22 suites, ~110 seconds, all green. They cover the estimator protocol, validation error paths, mathematical identities (SHAP additivity, PCA inverse-transform), bit-identical persistence round-trips for nine model families, a finite-difference gradient check of every parameter in a tiny transformer, 255 structural checks on the generated SVG, and reproducible seeding.

```bash
spid3r run benchmarks/run_benchmarks.mt   # Markdown table of fit/predict times
```

The committed output is [`benchmarks/results.md`](benchmarks/results.md). Read it before choosing an algorithm: the interpreter makes `O(n²)` methods (k-NN, DBSCAN, spectral, agglomerative, silhouette) slow past a few thousand rows. [Limitations](documentation/limitations.md) explains the numbers.

## Documentation

| document | contents |
|---|---|
| [`documentation/api.md`](documentation/api.md) | every class, constructor, method, function and constant, generated from the sources |
| [`documentation/architecture.md`](documentation/architecture.md) | layering, the estimator hierarchy, lifecycle, fitted-state and serialisation design, language constraints |
| [`documentation/algorithms.md`](documentation/algorithms.md) | what each estimator solves, and every documented approximation |
| [`documentation/limitations.md`](documentation/limitations.md) | performance envelope, statistical caveats, what is not implemented, maintenance hazards |
| [`documentation/plotting.md`](documentation/plotting.md) | the plotting API: the layer grammar, the 21 figures, reports, and the limits of text-only SVG |
| [`documentation/quickstart.md`](documentation/quickstart.md) | a guided tour with real outputs |
| [`documentation/`](documentation/README.md) | the index — which document to read when |
| [`html/doc.html`](html/doc.html) | all of the above as one browsable, self-contained page with search — the entry point |

## Project layout

```
bhalu/
├── README.md                 this file
├── spider.toml               package manifest (name = "bhalu", bin = src/cli.mt)
├── html/                     generated pages — doc.html is the entry point
│   ├── doc.html              single-file documentation page (generated)
│   ├── ml_plots.html         figure gallery from `bhalu plots` (generated)
│   └── plots_report.html     18 figures from examples/06_plots.mt (generated)
├── src/                      one module per concern — index in src/README.md
│   ├── utils.mt              RandomState, arrays, distances, kernels, CV indices
│   ├── core.mt               validation + the estimator hierarchy
│   ├── tree.mt               shared CART arena
│   ├── preprocessing.mt      scalers, encoders, imputers, feature construction
│   ├── regression.mt         20 regressors
│   ├── classification.mt     26 classifiers
│   ├── cluster.mt            15 clusterers
│   ├── neighbors.mt          NearestNeighbors, radius estimators
│   ├── forecast.mt           ExponentialSmoothing, ARIMA, select_order
│   ├── ensemble.mt           10 combiners
│   ├── decomposition.mt      10 transformers
│   ├── feature.mt            scorers, selectors, importance
│   ├── model_selection.mt    splitters, CV, search
│   ├── metrics.mt            50+ scores
│   ├── anomaly.mt            9 detectors
│   ├── pipeline.mt           Pipeline, FeatureUnion, ColumnTransformer
│   ├── explain.mt            importance, SHAP, LIME, PDP
│   ├── persistence.mt        the model file format
│   ├── neural.mt             tokeniser, causal self-attention, transformer block, GPT
│   ├── plot.mt               Canvas, scales, GG grammar, 21 figures, HTML report
│   ├── lib.mt                public facade (generated)
│   ├── cli.mt                the `bhalu` binary
│   └── README.md             layer map, module index, conventions
├── tests/                    22 suites — index in tests/README.md
├── examples/                 6 runnable scripts — index in examples/README.md
├── benchmarks/               runner + committed results — index in benchmarks/README.md
├── documentation/
│   ├── README.md             which document to read when
│   ├── api.md                generated reference
│   ├── architecture.md       layering, protocol, serialisation design
│   ├── algorithms.md         what each estimator solves
│   ├── limitations.md        performance envelope and caveats
│   ├── plotting.md           the plotting API and its limits
│   ├── quickstart.md         guided tour with real output
│   └── spec/task.txt         the brief this package implements
├── tools/                    gen_facade.py, gen_docs.py, gen_doc_html.py, run_tests.py
│                             (each described in tools/README.md)
└── vendor/
    ├── README.md             provenance, upgrade procedure, the never-edit rule
    └── landlord/             vendored numerical foundation, unmodified
```

Every directory carries a `README.md` that explains what belongs in it and how to
work with it, so the tree is readable without this file.

`src/lib.mt`, `documentation/api.md` and `html/doc.html` are **generated**. Edit the
modules, then:

```bash
python tools/gen_facade.py
python tools/gen_docs.py
python tools/gen_doc_html.py
```

## Scope

Deliberately not here:

| not implemented | why |
|---|---|
| sparse matrices | dense only; high-cardinality one-hot encoding becomes a large dense array |
| dataframes | everything is an `NDArray`; use `landlord`'s `DataFrame` for labelled tabular work |
| `n_jobs` / parallelism | single-threaded throughout |
| GPU | none |
| ONNX / PMML | only the native text format |
| autograd | every gradient is written by hand |

See [limitations](documentation/limitations.md) for the full list, including the statistical caveats of `TargetEncoder`, permutation importance and LIME.

## License

MIT.
