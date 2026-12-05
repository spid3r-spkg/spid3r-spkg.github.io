# `src/` — the `ml` package sources

One Spid3r module per concern. Modules import each other with the package-relative
form (`import "utils" as u;`) so the package works from any working directory once
`spider.toml` names `src/lib.mt` as the entry point.

## Layers, bottom to top

Nothing may import upwards. `utils` and `core` are the only two modules that
everything else is allowed to depend on.

| layer | modules | depends on |
|---|---|---|
| 0 · foundation | `utils.mt` | `landlord` only |
| 1 · protocol | `core.mt` | `utils` |
| 2 · shared machinery | `tree.mt`, `metrics.mt` | `utils`, `core` |
| 3 · estimators | `preprocessing.mt`, `regression.mt`, `classification.mt`, `cluster.mt`, `neighbors.mt`, `decomposition.mt`, `anomaly.mt` | layers 0–2 |
| 4 · composites | `ensemble.mt`, `feature.mt`, `model_selection.mt`, `pipeline.mt` | layers 0–3 |
| 5 · applied | `explain.mt`, `persistence.mt`, `neural.mt`, `plot.mt` | layers 0–4 |
| 6 · surface | `lib.mt` (generated), `cli.mt` | all of the above |

`decomposition.mt` imports `cluster.mt` (for `NMF`'s initialisation), and
`ensemble.mt` imports both `regression.mt` and `classification.mt`; those are the
only two upward edges inside a layer.

## What each module contains

| file | contents |
|---|---|
| `utils.mt` | `RandomState`, array construction and checks, distance and kernel functions, CV index generators, number formatting |
| `core.mt` | `NotFittedError`, validation helpers, `BaseEstimator` and the five family bases |
| `tree.mt` | the CART arena shared by every tree-based estimator |
| `preprocessing.mt` | scalers, encoders, imputers, discretisers, kernel approximation, `FunctionTransformer` |
| `regression.mt` | 20 regressors, from `LinearRegression` to `GaussianProcessRegressor` |
| `classification.mt` | 26 classifiers, including `SVC`, `GaussianNB`, `MLPClassifier` |
| `cluster.mt` | 15 clusterers, from `KMeans` to `SpectralClustering` |
| `neighbors.mt` | `NearestNeighbors` queries, `RadiusNeighborsClassifier` / `RadiusNeighborsRegressor` |
| `ensemble.mt` | 10 combiners: forests, boosting, bagging, voting, stacking |
| `decomposition.mt` | 10 transformers: PCA family, ICA, NMF, factor analysis, LDA |
| `feature.mt` | scorers, selectors, `RFE`, `permutation_importance` |
| `model_selection.mt` | splitters, `cross_val_score`, `cross_validate`, `learning_curve`, the four search classes |
| `metrics.mt` | 40+ regression, classification and clustering scores |
| `anomaly.mt` | 9 outlier detectors, from `IsolationForest` to `LocalOutlierFactor` |
| `pipeline.mt` | `Pipeline`, `FeatureUnion`, `ColumnTransformer` |
| `explain.mt` | tree importance, `shap_values`, `lime_explain`, partial dependence |
| `persistence.mt` | the checksummed text model format, `save_model`, `load_model`, the registry |
| `neural.mt` | `CharTokenizer`, `CausalSelfAttention`, `GPTBlock`, `GPT` — a character-level transformer whose attention backward pass is written by hand (no autograd) |
| `plot.mt` | `Canvas` (SVG buffer), `LinearScale`, `Frame`, `GG` (layer grammar), `Report` — 21 statistical figures emitted as SVG text |
| `lib.mt` | **generated** public facade — one flat namespace of functions |
| `cli.mt` | the `ml` binary (`version`, `catalogue`, `demo`, `selftest`, `bench`, `help`) |

## Generated files

`lib.mt` is written by `tools/gen_facade.py` and must not be edited by hand. Every
`public fn` re-export is an exact-argument wrapper, so the facade's signatures can
never drift from the module they forward to. To add a public function: write it in
its module with a `///` doc comment, add it to the `OWNERS` table in
`tools/gen_facade.py`, then regenerate. Names in the `EXCLUDE` set stay
module-private — `plot.mt` keeps its colour arithmetic and geometry helpers there.

```bash
python tools/gen_facade.py    # src/lib.mt
python tools/gen_docs.py      # documentation/api.md
python tools/gen_doc_html.py  # html/doc.html
```

## Conventions

- Construct with `ClassName(...)`. Since Spid3r 1.5.5 `new ClassName(...)` also
  works (constructor args and inherited members both resolve), but the bare form
  is the convention — every doc snippet, example and test uses it, and it is the
  only spelling that also compiles on 1.5.4.
- Never mutate `_params` outside `fit`/`set_params`; `clone` relies on it.
- Declare every fitted attribute on `BaseEstimator` before using it — there is no
  reflection, so an undeclared field is invisible to `get_state`/`set_state`.
