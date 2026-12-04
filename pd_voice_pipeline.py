#!/usr/bin/env python3
"""
Parkinson's detection from voice recordings, done carefully.

The dataset (Sakar et al.) has 756 recordings from 252 people, three recordings
each, with ~750 acoustic features. That shape causes three problems, and most
of this file exists to deal with them:

1. The three recordings of one person are almost identical. If one lands in
   training and another in testing, the model learns to recognise the speaker
   instead of the disease and the scores look far better than they are.
   So every split here is made by person, and I check that no person ever
   ends up on both sides of a split (inner tuning folds included).

2. There are far more features than people (~750 vs 252). Everything that
   learns from the data (imputation, filtering, scaling, feature selection,
   the classifier itself) sits in one sklearn Pipeline that is refitted on
   each training fold. Hyperparameters are tuned with nested CV, and the
   decision threshold is picked on the training fold too, never on test data.

3. A diagnosis is made for a person, not for a recording. Recording scores
   are combined per person (mean, median, mean of log-odds, majority vote) and
   the main metrics are reported per person, with bootstrap CIs that resample
   people. I also try "early fusion": average each person's three recordings
   first, then model 252 rows.

Usage:
    python pd_voice_pipeline.py --data parkinsons_speech.xlsx --out results
    python pd_voice_pipeline.py --data pd.csv --models enet_logreg xgboost --repeats 5
    python pd_voice_pipeline.py --data pd.xlsx --cv logo --no-tune

Using the saved model later (keep this file importable, e.g. in the same folder):
    import joblib, pandas as pd
    from pd_voice_pipeline import predictSubjects
    bundle = joblib.load("results/final_model.joblib")
    print(predictSubjects(bundle, pd.read_csv("new_recordings.csv")))

Needs python>=3.9, numpy, pandas, scipy, scikit-learn>=1.3, joblib, matplotlib,
openpyxl for .xlsx files, and optionally xgboost and lightgbm.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    LeaveOneGroupOut,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted

try:
    from xgboost import XGBClassifier

    hasXgb = True
except ImportError:  # pragma: no cover
    hasXgb = False

try:
    from lightgbm import LGBMClassifier

    hasLgbm = True
except ImportError:  # pragma: no cover
    hasLgbm = False

logger = logging.getLogger("pd_pipeline")
sklearnVersion = tuple(int(part) for part in sklearn.__version__.split(".")[:2])
positiveLabel = "PD"
negativeLabel = "Healthy"


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
@dataclass
class Config:
    data: str
    out: str = "results"
    idCol: str = "id"
    targetCol: str = "class"
    recordingsPerSubject: int = 3
    models: Tuple[str, ...] = ("enet_logreg", "svm_rbf", "random_forest", "xgboost", "lightgbm")
    cv: str = "sgkf"  # sgkf, gkf or logo
    nSplits: int = 5
    repeats: int = 3
    innerSplits: int = 3
    tune: bool = True
    threshold: str = "youden_inner"  # youden_inner or fixed
    corrThreshold: float = 0.95
    corrMethod: str = "spearman"
    earlyFusion: bool = True
    leakageAudit: bool = True
    finalModel: bool = True
    finalAggregator: str = "mean"
    bootstrap: int = 2000
    seed: int = 42
    nJobs: int = -1


aggregators = ("mean", "median", "logit_mean", "majority")


# ---------------------------------------------------------------------------
# Loading the data and working out who is who
# ---------------------------------------------------------------------------
def loadDataset(cfg: Config) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    """Read the file and figure out which recordings belong to which person.

    Returns X (numeric features only), y (1 = PD, 0 = healthy), groups (a
    person number from 1 to the number of people, one per row) and a table
    mapping each row to its original id and person number.
    """
    path = Path(cfg.data)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
        # The UCI CSV has an extra first row with feature-group names.
        if cfg.targetCol not in df.columns:
            df = pd.read_csv(path, header=1)
    if cfg.targetCol not in df.columns:
        raise KeyError(f"Target column '{cfg.targetCol}' not found.")

    if cfg.idCol in df.columns:
        # Whatever the ids look like (0..251, strings, ...), number them 1..K.
        codes, _ = pd.factorize(df[cfg.idCol], sort=True)
        groups = codes.astype(int) + 1
        originalId = df[cfg.idCol].to_numpy()
    else:
        logger.warning(
            "No '%s' column: assuming rows are ordered in consecutive blocks of %d "
            "recordings per subject.", cfg.idCol, cfg.recordingsPerSubject,
        )
        groups = np.arange(len(df)) // cfg.recordingsPerSubject + 1
        originalId = groups.copy()

    y = df[cfg.targetCol].astype(int).to_numpy()
    if set(np.unique(y)) - {0, 1}:
        raise ValueError("Target must be binary 0/1 (1 = PD).")

    # Sanity checks: one label per person, and the expected number of recordings.
    perSubject = pd.DataFrame({"g": groups, "y": y}).groupby("g")
    labelCounts = perSubject["y"].nunique()
    if (labelCounts > 1).any():
        mixed = labelCounts[labelCounts > 1].index.tolist()
        raise ValueError(f"Subjects with inconsistent labels across recordings: {mixed[:10]}")
    recordingCounts = perSubject.size()
    if (recordingCounts != cfg.recordingsPerSubject).any():
        logger.warning("Recording counts per subject vary: %s",
                       recordingCounts.value_counts().to_dict())

    dropCols = [c for c in (cfg.idCol, cfg.targetCol) if c in df.columns]
    X = df.drop(columns=dropCols).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)  # doesn't learn anything, so no leakage

    subjectLabels = perSubject["y"].first()
    logger.info(
        "Loaded %d recordings x %d features | %d subjects (%d PD, %d healthy) | "
        "recordings/subject: %s | missing cells: %d",
        X.shape[0], X.shape[1], len(subjectLabels), int(subjectLabels.sum()),
        int((subjectLabels == 0).sum()), recordingCounts.value_counts().to_dict(),
        int(X.isna().sum().sum()),
    )
    subjectMap = pd.DataFrame(
        {"row": np.arange(len(df)), "original_id": originalId, "subject_id": groups, "label": y}
    )
    return X, y, groups, subjectMap


# ---------------------------------------------------------------------------
# Feature filters (only ever fitted on training folds)
# ---------------------------------------------------------------------------
class MaskSelectorMixin:
    """transform / get_support / get_feature_names_out for filters that keep a boolean mask."""

    def transform(self, X):
        check_is_fitted(self, "support_")
        X = np.asarray(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}.")
        return X[:, self.support_]

    def get_support(self, indices: bool = False):
        check_is_fitted(self, "support_")
        return np.flatnonzero(self.support_) if indices else self.support_

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "support_")
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)[self.support_]


class NearZeroVarianceFilter(MaskSelectorMixin, TransformerMixin, BaseEstimator):
    """Drop features that are constant or almost constant (same rule as caret::nearZeroVar).

    sklearn's VarianceThreshold depends on scale, which is useless here: the raw
    features range from ~1e-5 (jitter) to ~1e+6 (wavelet energies). A feature is
    dropped if it is constant, or if its most common value is more than
    freq_cut times as common as the second one AND fewer than unique_cut % of
    its values are distinct.
    """

    def __init__(self, freq_cut: float = 95 / 5, unique_cut: float = 10.0):
        self.freq_cut = freq_cut
        self.unique_cut = unique_cut

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        keep = np.ones(X.shape[1], dtype=bool)
        for col in range(X.shape[1]):
            values = X[:, col]
            values = values[~np.isnan(values)]
            distinct, counts = np.unique(values, return_counts=True)
            if distinct.size <= 1:
                keep[col] = False
                continue
            secondMost, most = np.sort(counts)[-2:]
            freqRatio = most / secondMost
            pctUnique = 100.0 * distinct.size / values.size
            if freqRatio > self.freq_cut and pctUnique < self.unique_cut:
                keep[col] = False
        self.support_ = keep
        return self


class CorrelationFilter(MaskSelectorMixin, TransformerMixin, BaseEstimator):
    """Drop features that are too correlated (|r| > threshold) with one we keep.

    Same greedy idea as caret::findCorrelation: go through features starting
    with the most redundant one (highest average |r|), and drop it if it is
    still strongly correlated with something we kept. One feature from each
    correlated cluster survives. Spearman is the default because the acoustic
    features are heavy-tailed and tend to be related monotonically rather than
    linearly.
    """

    def __init__(self, threshold: float = 0.95, method: str = "spearman"):
        self.threshold = threshold
        self.method = method

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        values = rankdata(X, axis=0) if self.method == "spearman" else X
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.abs(np.corrcoef(values, rowvar=False))
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 0.0)
        order = np.argsort(-corr.mean(axis=0), kind="stable")
        keep = np.ones(X.shape[1], dtype=bool)
        for col in order:
            if keep[col] and np.any(corr[col, keep] > self.threshold):
                keep[col] = False
        self.support_ = keep
        return self


# ---------------------------------------------------------------------------
# Models: how to build each one, plus a small grid to tune
# ---------------------------------------------------------------------------
def makeEnetLogreg(C: float = 0.05, l1Ratio: float = 0.5, seed: int = 0) -> LogisticRegression:
    """Elastic-net logistic regression that works on both old and new sklearn."""
    options = dict(
        C=C, l1_ratio=l1Ratio, solver="saga", class_weight="balanced",
        max_iter=5000, tol=1e-3, random_state=seed,
    )
    if sklearnVersion < (1, 8):  # sklearn 1.8 deprecated `penalty`
        options["penalty"] = "elasticnet"
    return LogisticRegression(**options)


def preprocessingSteps(cfg: Config, seed: int) -> List[Tuple[str, object]]:
    return [
        ("impute", SimpleImputer(strategy="median")),
        ("nzv", NearZeroVarianceFilter()),
        ("corr", CorrelationFilter(threshold=cfg.corrThreshold, method=cfg.corrMethod)),
        # Map every feature onto a normal distribution by rank. This tames the
        # huge outliers in the wavelet/TQWT features, and trees don't care.
        ("scale", QuantileTransformer(output_distribution="normal", n_quantiles=200,
                                      random_state=seed)),
    ]


def enetSelector(k: int, seed: int) -> SelectFromModel:
    # threshold=-inf with max_features=k keeps the k largest coefficients, so we
    # always get k features even if the penalty zeroes most of them.
    return SelectFromModel(makeEnetLogreg(C=0.1, l1Ratio=0.5, seed=seed),
                           threshold=-np.inf, max_features=k)


def treeSelector(k: int, seed: int) -> SelectFromModel:
    trees = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                 max_features="sqrt", n_jobs=1, random_state=seed)
    return SelectFromModel(trees, threshold=-np.inf, max_features=k)


@dataclass
class ModelSpec:
    build: Callable[[Config, np.ndarray, int], Pipeline]
    grid: Dict[str, list]


def buildEnet(cfg, yTrain, seed):
    # No separate selector: the L1 part of the penalty does the selecting.
    return Pipeline(preprocessingSteps(cfg, seed) + [("clf", makeEnetLogreg(seed=seed))])


def buildSvm(cfg, yTrain, seed):
    # probability=False on purpose. SVC's built-in Platt scaling runs its own
    # ungrouped 5-fold CV, which would leak speakers. A sigmoid of the decision
    # function is enough, since the threshold is learned separately anyway.
    return Pipeline(preprocessingSteps(cfg, seed) + [
        ("select", enetSelector(50, seed)),
        ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")),
    ])


def buildForest(cfg, yTrain, seed):
    return Pipeline(preprocessingSteps(cfg, seed) + [
        ("select", treeSelector(100, seed)),
        ("clf", RandomForestClassifier(n_estimators=400, max_features="sqrt", min_samples_leaf=1,
                                       class_weight="balanced_subsample", n_jobs=1,
                                       random_state=seed)),
    ])


def buildXgb(cfg, yTrain, seed):
    # Class weight from the training fold only (PD is the majority class here).
    posWeight = float((yTrain == 0).sum()) / max(float((yTrain == 1).sum()), 1.0)
    return Pipeline(preprocessingSteps(cfg, seed) + [
        ("select", treeSelector(100, seed)),
        ("clf", XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
                              colsample_bytree=0.5, min_child_weight=2, reg_lambda=1.0,
                              scale_pos_weight=posWeight, eval_metric="logloss",
                              tree_method="hist", n_jobs=1, random_state=seed, verbosity=0)),
    ])


def buildLgbm(cfg, yTrain, seed):
    return Pipeline(preprocessingSteps(cfg, seed) + [
        ("select", treeSelector(100, seed)),
        ("clf", LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                               min_child_samples=10, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.5, reg_lambda=1.0, class_weight="balanced",
                               n_jobs=1, random_state=seed, verbose=-1)),
    ])


modelZoo: Dict[str, ModelSpec] = {
    "enet_logreg": ModelSpec(buildEnet, {"clf__C": [0.02, 0.1, 0.5],
                                         "clf__l1_ratio": [0.2, 0.5, 0.9]}),
    "svm_rbf": ModelSpec(buildSvm, {"select__max_features": [30, 60],
                                    "clf__C": [0.5, 2.0, 8.0], "clf__gamma": ["scale"]}),
    "random_forest": ModelSpec(buildForest, {"select__max_features": [50, 150],
                                             "clf__min_samples_leaf": [1, 3]}),
}
if hasXgb:
    modelZoo["xgboost"] = ModelSpec(buildXgb, {"select__max_features": [50, 150],
                                               "clf__max_depth": [2, 4]})
if hasLgbm:
    modelZoo["lightgbm"] = ModelSpec(buildLgbm, {"select__max_features": [50, 150],
                                                 "clf__num_leaves": [7, 15]})


# ---------------------------------------------------------------------------
# Splitting by person
# ---------------------------------------------------------------------------
def makeOuterCv(cfg: Config, repeat: int):
    seed = cfg.seed + 1000 * repeat
    if cfg.cv == "sgkf":
        return StratifiedGroupKFold(n_splits=cfg.nSplits, shuffle=True, random_state=seed)
    if cfg.cv == "gkf":
        return GroupKFold(n_splits=cfg.nSplits)
    if cfg.cv == "logo":
        return LeaveOneGroupOut()
    raise ValueError(f"Unknown cv '{cfg.cv}'")


def makeInnerCv(cfg: Config, seed: int) -> StratifiedGroupKFold:
    return StratifiedGroupKFold(n_splits=cfg.innerSplits, shuffle=True, random_state=seed)


def assertDisjoint(groups: np.ndarray, trainIdx: np.ndarray, testIdx: np.ndarray) -> None:
    overlap = np.intersect1d(groups[trainIdx], groups[testIdx])
    if overlap.size:
        raise RuntimeError(f"LEAKAGE: subjects {overlap[:10]} appear in both train and test.")


def iterGroupSplits(cv, X, y, groups):
    """Yield (trainIdx, testIdx) and make sure no person is on both sides."""
    for trainIdx, testIdx in cv.split(X, y, groups):
        assertDisjoint(groups, trainIdx, testIdx)
        yield trainIdx, testIdx


# ---------------------------------------------------------------------------
# Scores, per-person aggregation, thresholds and metrics
# ---------------------------------------------------------------------------
def positiveScores(model, X) -> np.ndarray:
    """P(PD) for each recording. For margin models, a sigmoid of the decision function."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return 1.0 / (1.0 + np.exp(-model.decision_function(X)))


def aggregateBySubject(scores, groups, y=None, method="mean", recThreshold=0.5) -> pd.DataFrame:
    """Turn recording scores into one score per person.

    mean        average P(PD) over the person's recordings (soft voting)
    median      less affected by one bad recording
    logit_mean  average in log-odds space
    majority    share of recordings called PD at recThreshold
                (the person is PD if at least half of them are)
    """
    clipped = np.clip(np.asarray(scores, dtype=float), 1e-6, 1 - 1e-6)
    frame = pd.DataFrame({"subject_id": groups, "s": clipped})
    if y is not None:
        frame["y"] = y
    bySubject = frame.groupby("subject_id", sort=True)
    if method == "mean":
        combined = bySubject["s"].mean()
    elif method == "median":
        combined = bySubject["s"].median()
    elif method == "logit_mean":
        combined = bySubject["s"].apply(lambda v: 1 / (1 + np.exp(-np.mean(np.log(v / (1 - v))))))
    elif method == "majority":
        combined = bySubject["s"].apply(lambda v: float(np.mean(v >= recThreshold)))
    else:
        raise ValueError(method)
    result = pd.DataFrame({"subject_id": combined.index, "score": combined.to_numpy()})
    if y is not None:
        result["y"] = bySubject["y"].first().to_numpy()
    return result


def youdenThreshold(y, scores) -> float:
    """The threshold that maximises sensitivity + specificity - 1."""
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y, scores)
    finite = np.isfinite(thresholds)
    youden = (tpr - fpr)[finite]
    return float(thresholds[finite][int(np.argmax(youden))])


def binaryMetrics(y, scores, pred) -> Dict[str, float]:
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    bothClasses = len(np.unique(y)) == 2
    return {
        "roc_auc": roc_auc_score(y, scores) if bothClasses else np.nan,
        "pr_auc": average_precision_score(y, scores) if bothClasses else np.nan,
        "sensitivity": tp / (tp + fn) if (tp + fn) else np.nan,
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "precision": tp / (tp + fp) if (tp + fp) else np.nan,
        "f1": f1_score(y, pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
        "accuracy": (tp + tn) / len(y),
    }


def subjectBootstrapCi(subjectDf: pd.DataFrame, nBoot: int, seed: int) -> pd.DataFrame:
    """95% percentile CIs from resampling people (one row per person)."""
    rng = np.random.default_rng(seed)
    y = subjectDf["y"].to_numpy()
    scores = subjectDf["score"].to_numpy()
    preds = subjectDf["pred"].to_numpy()
    rows = []
    for _ in range(nBoot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        rows.append(binaryMetrics(y[idx], scores[idx], preds[idx]))
    boot = pd.DataFrame(rows)
    return boot.quantile([0.025, 0.975]).T.rename(columns={0.025: "ci_low", 0.975: "ci_high"})


# ---------------------------------------------------------------------------
# One outer fold: tune, choose thresholds, predict the held-out people
# ---------------------------------------------------------------------------
def selectedFeatureNames(model: Pipeline) -> List[str]:
    """The features the final classifier actually uses."""
    names = np.asarray(model[:-1].get_feature_names_out(), dtype=object)
    clf = model[-1]
    if hasattr(clf, "coef_"):  # elastic net: only the non-zero coefficients count
        names = names[np.ravel(clf.coef_) != 0]
    return names.tolist()


def innerOofScores(model, X, y, groups, cv) -> np.ndarray:
    """Out-of-fold scores on the training people, used to pick thresholds."""
    oof = np.full(len(y), np.nan)
    for trainIdx, testIdx in iterGroupSplits(cv, X, y, groups):
        fitted = clone(model).fit(X.iloc[trainIdx], y[trainIdx])
        oof[testIdx] = positiveScores(fitted, X.iloc[testIdx])
    return oof


def runFold(cfg: Config, name: str, X: pd.DataFrame, y, groups, trainIdx, testIdx,
            repeat: int, fold: int):
    warnings.filterwarnings("ignore", category=UserWarning)  # LightGBM/XGBoost noise in workers
    seed = cfg.seed + 1000 * repeat + fold
    spec = modelZoo[name]
    xTrain, yTrain, gTrain = X.iloc[trainIdx], y[trainIdx], groups[trainIdx]
    xTest, yTest, gTest = X.iloc[testIdx], y[testIdx], groups[testIdx]
    innerCv = makeInnerCv(cfg, seed)
    pipe = spec.build(cfg, yTrain, seed)

    # Tune with CV that is also split by person.
    bestParams = {}
    if cfg.tune and spec.grid:
        search = GridSearchCV(pipe, spec.grid, scoring="roc_auc", cv=innerCv, n_jobs=1,
                              refit=True, error_score="raise")
        search.fit(xTrain, yTrain, groups=gTrain)
        model, bestParams = search.best_estimator_, search.best_params_
    else:
        model = pipe.fit(xTrain, yTrain)

    # Thresholds come from the training people only.
    thresholds = {"recording": 0.5, **{agg: 0.5 for agg in aggregators}}
    if cfg.threshold == "youden_inner":
        oof = innerOofScores(model, xTrain, yTrain, gTrain, innerCv)
        thresholds["recording"] = youdenThreshold(yTrain, oof)
        for agg in ("mean", "median", "logit_mean"):
            perSubject = aggregateBySubject(oof, gTrain, yTrain, agg)
            thresholds[agg] = youdenThreshold(perSubject["y"], perSubject["score"])
    thresholds["majority"] = 0.5  # at least half the recordings voted PD

    # Now score the people we held out.
    testScores = positiveScores(model, xTest)
    recordingPreds = pd.DataFrame({
        "row": testIdx, "subject_id": gTest, "y": yTest, "score": testScores,
        "pred": (testScores >= thresholds["recording"]).astype(int),
    })
    subjectFrames = []
    for agg in aggregators:
        perSubject = aggregateBySubject(testScores, gTest, yTest, agg,
                                        recThreshold=thresholds["recording"])
        perSubject["pred"] = (perSubject["score"] >= thresholds[agg]).astype(int)
        perSubject["aggregator"] = agg
        subjectFrames.append(perSubject)
    for frame in [recordingPreds] + subjectFrames:
        frame["model"], frame["repeat"], frame["fold"] = name, repeat, fold

    usedFeatures = selectedFeatureNames(model)
    return {
        "recording": recordingPreds,
        "subject": pd.concat(subjectFrames, ignore_index=True),
        "features": usedFeatures,
        "params": {"model": name, "repeat": repeat, "fold": fold, **bestParams,
                   **{f"thr_{key}": value for key, value in thresholds.items()},
                   "n_features_used": len(usedFeatures)},
    }


# ---------------------------------------------------------------------------
# Repeated outer CV for one model
# ---------------------------------------------------------------------------
def crossValidateModel(cfg: Config, name: str, X, y, groups, label: Optional[str] = None):
    label = label or name
    repeats = 1 if cfg.cv in ("logo", "gkf") else cfg.repeats  # those splitters aren't random
    jobs = []
    for repeat in range(repeats):
        splits = iterGroupSplits(makeOuterCv(cfg, repeat), X, y, groups)
        for fold, (trainIdx, testIdx) in enumerate(splits):
            jobs.append((repeat, fold, trainIdx, testIdx))
    started = time.time()
    results = Parallel(n_jobs=cfg.nJobs)(
        delayed(runFold)(cfg, name, X, y, groups, trainIdx, testIdx, repeat, fold)
        for repeat, fold, trainIdx, testIdx in jobs
    )
    recordingPreds = pd.concat([res["recording"] for res in results], ignore_index=True)
    subjectPreds = pd.concat([res["subject"] for res in results], ignore_index=True)
    recordingPreds["model"] = label
    subjectPreds["model"] = label
    params = pd.DataFrame([res["params"] for res in results]).assign(model=label)
    featureCounts = pd.Series([f for res in results for f in res["features"]]).value_counts()
    stability = (featureCounts / len(results)).rename("selection_frequency").to_frame()
    stability["model"] = label
    logger.info("  %-28s %d outer folds in %.0fs", label, len(results), time.time() - started)
    return recordingPreds, subjectPreds, params, stability


def summarise(recordingPreds: pd.DataFrame, subjectPreds: pd.DataFrame) -> pd.DataFrame:
    """Metrics on the pooled out-of-fold predictions of each repeat, then mean/sd over repeats."""
    rows = []
    for (model, repeat), d in recordingPreds.groupby(["model", "repeat"]):
        rows.append({"model": model, "level": "recording", "repeat": repeat,
                     **binaryMetrics(d["y"], d["score"], d["pred"])})
    for (model, agg, repeat), d in subjectPreds.groupby(["model", "aggregator", "repeat"]):
        rows.append({"model": model, "level": f"subject_{agg}", "repeat": repeat,
                     **binaryMetrics(d["y"], d["score"], d["pred"])})
    perRepeat = pd.DataFrame(rows)
    metricCols = [c for c in perRepeat.columns if c not in ("model", "level", "repeat")]
    grouped = perRepeat.groupby(["model", "level"])[metricCols]
    summary = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=0).add_suffix("_sd"))
    return summary.reset_index()


# ---------------------------------------------------------------------------
# Leakage audit: how much the usual shortcuts inflate the numbers
# ---------------------------------------------------------------------------
def leakageAudit(cfg: Config, X, y, groups, modelName: str = "svm_rbf") -> pd.DataFrame:
    """Compare proper grouped CV with two common mistakes (no tuning)."""
    logger.info("Leakage audit with %s ...", modelName)
    spec = modelZoo[modelName]
    rows = []

    def evaluate(splits, preselectedX=None, label=""):
        scores = np.full(len(y), np.nan)
        for trainIdx, testIdx in splits:
            if preselectedX is None:
                fitted = spec.build(cfg, y[trainIdx], cfg.seed).fit(X.iloc[trainIdx], y[trainIdx])
                scores[testIdx] = positiveScores(fitted, X.iloc[testIdx])
            else:
                clf = clone(spec.build(cfg, y[trainIdx], cfg.seed)[-1])
                clf.fit(preselectedX[trainIdx], y[trainIdx])
                scores[testIdx] = positiveScores(clf, preselectedX[testIdx])
        perSubject = aggregateBySubject(scores, groups, y, "mean")
        rows.append({"scenario": label,
                     "recording_auc": roc_auc_score(y, scores),
                     "subject_auc_mean": roc_auc_score(perSubject["y"], perSubject["score"])})

    groupedCv = StratifiedGroupKFold(cfg.nSplits, shuffle=True, random_state=cfg.seed)
    plainCv = StratifiedKFold(cfg.nSplits, shuffle=True, random_state=cfg.seed)

    evaluate(list(iterGroupSplits(groupedCv, X, y, groups)),
             label="CORRECT: grouped CV, selection inside folds")
    evaluate(list(plainCv.split(X, y)),
             label="LEAKY: recordings split independently (StratifiedKFold)")
    # Feature selection fitted on everything first, then grouped CV of the classifier alone.
    fullPipe = spec.build(cfg, y, cfg.seed)
    selectedX = fullPipe[:-1].fit_transform(X, y)
    evaluate(list(iterGroupSplits(groupedCv, X, y, groups)), preselectedX=selectedX,
             label="LEAKY: feature selection on full data before grouped CV")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Final model and predicting for new people
# ---------------------------------------------------------------------------
def fitFinalModel(cfg: Config, name: str, X, y, groups, aggregator: str) -> dict:
    """Refit on everyone, still tuning and picking thresholds with person-grouped CV."""
    spec = modelZoo[name]
    cv = StratifiedGroupKFold(n_splits=cfg.nSplits, shuffle=True, random_state=cfg.seed)
    pipe = spec.build(cfg, y, cfg.seed)
    bestParams = {}
    if cfg.tune and spec.grid:
        search = GridSearchCV(pipe, spec.grid, scoring="roc_auc", cv=cv, n_jobs=cfg.nJobs)
        search.fit(X, y, groups=groups)
        model, bestParams = search.best_estimator_, search.best_params_
    else:
        model = pipe.fit(X, y)
    oof = innerOofScores(model, X, y, groups, cv)
    recThreshold = youdenThreshold(y, oof)
    perSubject = aggregateBySubject(oof, groups, y, aggregator, recThreshold=recThreshold)
    if aggregator == "majority":
        subjectThreshold = 0.5
    else:
        subjectThreshold = youdenThreshold(perSubject["y"], perSubject["score"])
    return {
        "pipeline": model,
        "model_name": name,
        "feature_names": list(X.columns),
        "aggregator": aggregator,
        "recording_threshold": recThreshold,
        "subject_threshold": subjectThreshold,
        "best_params": bestParams,
        "selected_features": selectedFeatureNames(model),
        "positive_label": positiveLabel,
        "sklearn_version": sklearn.__version__,
        "trained_on": {"n_recordings": int(len(y)), "n_subjects": int(len(np.unique(groups)))},
    }


def predictSubjects(bundle: dict, df: pd.DataFrame, idCol: str = "id") -> pd.DataFrame:
    """One prediction per person for new data (any number of recordings each)."""
    missing = set(bundle["feature_names"]) - set(df.columns)
    if missing:
        raise KeyError(f"{len(missing)} expected feature columns missing, "
                       f"e.g. {sorted(missing)[:5]}")
    X = (df[bundle["feature_names"]].apply(pd.to_numeric, errors="coerce")
         .replace([np.inf, -np.inf], np.nan))
    subject = df[idCol].to_numpy() if idCol in df.columns else np.arange(len(df))
    scores = positiveScores(bundle["pipeline"], X)
    result = aggregateBySubject(scores, subject, method=bundle["aggregator"],
                                recThreshold=bundle["recording_threshold"])
    result["n_recordings"] = (pd.Series(subject).value_counts()
                              .reindex(result["subject_id"]).to_numpy())
    result["prediction"] = np.where(result["score"] >= bundle["subject_threshold"],
                                    positiveLabel, negativeLabel)
    return result.rename(columns={"score": "pd_score"})


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plotResults(subjectPreds: pd.DataFrame, stability: pd.DataFrame, best: str, outDir: Path,
                modelOrder: List[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Colours follow the model order, so a model keeps its colour whatever its rank.
    palette = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6",
               "#e34948"]
    colorOf = {model: palette[i] for i, model in enumerate(modelOrder[: len(palette)])}
    ink, ink2, muted, gridColor, axisColor, surface = (
        "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb")
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": axisColor, "axes.labelcolor": ink2,
                         "xtick.color": muted, "ytick.color": muted, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": surface,
                         "axes.facecolor": surface, "legend.labelcolor": ink2})

    fig, ax = plt.subplots(figsize=(6.2, 5.6), dpi=150)
    firstRepeat = subjectPreds[(subjectPreds["aggregator"] == "mean")
                               & (subjectPreds["repeat"] == 0)
                               & subjectPreds["model"].isin(colorOf)]
    curves = []
    for model, d in firstRepeat.groupby("model"):
        fpr, tpr, _ = roc_curve(d["y"], d["score"])
        curves.append((roc_auc_score(d["y"], d["score"]), model, fpr, tpr))
    for auc, model, fpr, tpr in sorted(curves, reverse=True):  # legend sorted by AUC
        ax.plot(fpr, tpr, lw=2.4 if model == best else 1.6, color=colorOf[model],
                label=f"{model}  (AUC {auc:.3f})", solid_capstyle="round")
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=axisColor)
    ax.set(xlabel="1 − specificity (healthy flagged as PD)", ylabel="Sensitivity (PD detected)",
           xlim=(0, 1), ylim=(0, 1.01))
    ax.set_title("Subject-level ROC, out-of-fold (soft voting, repeat 1)", loc="left",
                 color=ink, fontsize=11)
    ax.grid(color=gridColor, lw=0.8)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(outDir / "roc_subject_level.png")
    plt.close(fig)

    top = stability[stability["model"] == best].head(20).iloc[::-1]
    if len(top):
        fig, ax = plt.subplots(figsize=(6.8, 5.8), dpi=150)
        ax.barh(top.index, top["selection_frequency"], color=colorOf.get(best, palette[0]),
                height=0.65)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Share of outer folds in which the feature was selected")
        ax.set_title(f"Most stable features, {best}", loc="left", color=ink, fontsize=11)
        ax.grid(axis="x", color=gridColor, lw=0.8)
        ax.tick_params(axis="y", labelsize=8)
        fig.tight_layout()
        fig.savefig(outDir / "feature_stability.png")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Command line and the main run
# ---------------------------------------------------------------------------
def parseArgs(argv=None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    defaults = Config(data="")
    parser.add_argument("--data", required=True, help=".xlsx or .csv file")
    parser.add_argument("--out", default=defaults.out)
    parser.add_argument("--id-col", default=defaults.idCol)
    parser.add_argument("--target-col", default=defaults.targetCol)
    parser.add_argument("--models", nargs="+",
                        default=[m for m in defaults.models if m in modelZoo],
                        choices=list(modelZoo))
    parser.add_argument("--cv", default=defaults.cv, choices=["sgkf", "gkf", "logo"],
                        help="sgkf=StratifiedGroupKFold, gkf=GroupKFold, "
                             "logo=Leave-One-Subject-Out")
    parser.add_argument("--n-splits", type=int, default=defaults.nSplits)
    parser.add_argument("--repeats", type=int, default=defaults.repeats)
    parser.add_argument("--inner-splits", type=int, default=defaults.innerSplits)
    parser.add_argument("--no-tune", action="store_true")
    parser.add_argument("--threshold", default=defaults.threshold,
                        choices=["youden_inner", "fixed"])
    parser.add_argument("--corr-threshold", type=float, default=defaults.corrThreshold)
    parser.add_argument("--corr-method", default=defaults.corrMethod,
                        choices=["spearman", "pearson"])
    parser.add_argument("--no-early-fusion", action="store_true")
    parser.add_argument("--no-leakage-audit", action="store_true")
    parser.add_argument("--no-final-model", action="store_true")
    parser.add_argument("--final-aggregator", default=defaults.finalAggregator,
                        choices=aggregators)
    parser.add_argument("--bootstrap", type=int, default=defaults.bootstrap)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--n-jobs", type=int, default=defaults.nJobs)
    args = parser.parse_args(argv)
    return Config(
        data=args.data, out=args.out, idCol=args.id_col, targetCol=args.target_col,
        models=tuple(args.models), cv=args.cv, nSplits=args.n_splits, repeats=args.repeats,
        innerSplits=args.inner_splits, tune=not args.no_tune, threshold=args.threshold,
        corrThreshold=args.corr_threshold, corrMethod=args.corr_method,
        earlyFusion=not args.no_early_fusion, leakageAudit=not args.no_leakage_audit,
        finalModel=not args.no_final_model, finalAggregator=args.final_aggregator,
        bootstrap=args.bootstrap, seed=args.seed, nJobs=args.n_jobs,
    )


def main(argv=None) -> int:
    cfg = parseArgs(argv)
    outDir = Path(cfg.out)
    outDir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
                        datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(outDir / "run.log", mode="w")])
    warnings.filterwarnings("ignore", category=UserWarning)
    np.random.seed(cfg.seed)
    logger.info("Config: %s", json.dumps(asdict(cfg)))

    X, y, groups, subjectMap = loadDataset(cfg)
    subjectMap.to_csv(outDir / "subject_id_mapping.csv", index=False)

    # Show what the outer folds look like (first repeat).
    foldRows = []
    outerSplits = iterGroupSplits(makeOuterCv(cfg, 0), X, y, groups)
    for fold, (trainIdx, testIdx) in enumerate(outerSplits):
        testLabels = pd.Series(y[testIdx]).groupby(groups[testIdx]).first()
        foldRows.append({"fold": fold, "test_subjects": len(testLabels),
                         "test_PD": int(testLabels.sum()),
                         "test_HC": int((testLabels == 0).sum()),
                         "test_recordings": len(testIdx),
                         "train_subjects": len(np.unique(groups[trainIdx])),
                         "subject_overlap": 0})
        if cfg.cv == "logo" and fold >= 4:
            break
    logger.info("Outer folds (repeat 1), all verified subject-disjoint:\n%s",
                pd.DataFrame(foldRows).to_string(index=False))

    # Late fusion: model each recording, then combine predictions per person.
    logger.info("Nested, subject-grouped CV (late fusion: 1 row per recording)")
    allRecording, allSubject, allParams, allStability = [], [], [], []
    for name in cfg.models:
        recordingPreds, subjectPreds, params, stability = crossValidateModel(cfg, name, X, y, groups)
        allRecording.append(recordingPreds)
        allSubject.append(subjectPreds)
        allParams.append(params)
        allStability.append(stability)

    # Early fusion: average each person's recordings, then model one row per person.
    if cfg.earlyFusion:
        logger.info("Nested CV (early fusion: features averaged per subject, 1 row per subject)")
        xSubjects = X.groupby(groups).mean()
        ySubjects = pd.Series(y).groupby(groups).first().to_numpy()
        gSubjects = xSubjects.index.to_numpy()
        for name in cfg.models:
            recordingPreds, subjectPreds, params, stability = crossValidateModel(
                cfg, name, xSubjects.reset_index(drop=True), ySubjects, gSubjects,
                label=f"{name} [early fusion]")
            # One row per person, so every aggregator gives the same answer; keep one.
            subjectPreds = subjectPreds[subjectPreds["aggregator"] == "mean"]
            allRecording.append(recordingPreds.iloc[0:0])
            allSubject.append(subjectPreds)
            allParams.append(params)
            allStability.append(stability)

    recordingPreds = pd.concat(allRecording, ignore_index=True)
    subjectPreds = pd.concat(allSubject, ignore_index=True)
    params = pd.concat(allParams, ignore_index=True)
    stability = pd.concat(allStability)
    summary = summarise(recordingPreds, subjectPreds)

    recordingPreds.to_csv(outDir / "oof_recording_predictions.csv", index=False)
    subjectPreds.to_csv(outDir / "oof_subject_predictions.csv", index=False)
    params.to_csv(outDir / "fold_params_and_thresholds.csv", index=False)
    stability.rename_axis("feature").to_csv(outDir / "feature_selection_stability.csv")
    summary.to_csv(outDir / "cv_summary.csv", index=False)

    # Print the results.
    shownMetrics = ["roc_auc", "sensitivity", "specificity", "f1", "balanced_accuracy", "mcc"]
    table = summary.copy()
    for metric in shownMetrics:
        table[metric] = (table[f"{metric}_mean"].map("{:.3f}".format) + " ± "
                         + table[f"{metric}_sd"].map("{:.3f}".format))
    logger.info("Pooled out-of-fold metrics (mean ± sd over %d repeat(s)):\n%s",
                1 if cfg.cv != "sgkf" else cfg.repeats,
                table[["model", "level"] + shownMetrics].to_string(index=False))

    ranked = (summary[summary["level"] == "subject_mean"]
              .sort_values("roc_auc_mean", ascending=False))
    logger.info("Ranking by subject-level AUC (soft voting):\n%s",
                ranked[["model", "roc_auc_mean", "roc_auc_sd"]].round(3).to_string(index=False))

    # Bootstrap CIs (resampling people) for the best late-fusion model.
    lateFusion = summary[(summary["level"] == "subject_mean")
                         & ~summary["model"].str.contains("early")]
    bestModel = lateFusion.sort_values("roc_auc_mean", ascending=False).iloc[0]["model"]
    bestFirstRepeat = subjectPreds[(subjectPreds["model"] == bestModel)
                                   & (subjectPreds["aggregator"] == "mean")
                                   & (subjectPreds["repeat"] == 0)]
    ci = subjectBootstrapCi(bestFirstRepeat, cfg.bootstrap, cfg.seed)
    ci.insert(0, "point", pd.Series(binaryMetrics(bestFirstRepeat["y"], bestFirstRepeat["score"],
                                                  bestFirstRepeat["pred"])))
    ci.to_csv(outDir / f"bootstrap_ci_{bestModel}.csv")
    logger.info("Subject-level 95%% bootstrap CIs, %s (soft voting, repeat 1, %d resamples):\n%s",
                bestModel, cfg.bootstrap, ci.round(3).to_string())

    if cfg.leakageAudit:
        # Showing the "selection outside CV" mistake needs a model with a separate
        # selector step; use the best model if it has one.
        withSelector = [m for m in [bestModel, *cfg.models]
                        if "select" in modelZoo[m].build(cfg, y, 0).named_steps]
        audit = leakageAudit(cfg, X, y, groups, modelName=(withSelector or [bestModel])[0])
        audit.to_csv(outDir / "leakage_audit.csv", index=False)
        logger.info("Leakage audit (same model, no tuning):\n%s",
                    audit.round(3).to_string(index=False))

    try:
        plotResults(subjectPreds, stability, bestModel, outDir, modelOrder=list(cfg.models))
    except Exception as exc:  # a broken plot shouldn't kill the whole run
        logger.warning("Plotting skipped: %s", exc)

    if cfg.finalModel:
        logger.info("Refitting %s on all %d subjects ...", bestModel, len(np.unique(groups)))
        bundle = fitFinalModel(cfg, bestModel, X, y, groups, cfg.finalAggregator)
        bundle["cv_summary"] = summary[summary["model"] == bestModel].to_dict("records")
        joblib.dump(bundle, outDir / "final_model.joblib")
        logger.info("Saved final_model.joblib | params=%s | %d features used | thresholds: "
                    "recording=%.3f, subject(%s)=%.3f", bundle["best_params"],
                    len(bundle["selected_features"]), bundle["recording_threshold"],
                    bundle["aggregator"], bundle["subject_threshold"])
        demoInput = pd.concat([X, pd.Series(groups, name=cfg.idCol)], axis=1).iloc[:9]
        demo = predictSubjects(bundle, demoInput, idCol=cfg.idCol)
        logger.info("predictSubjects() demo on the first 3 subjects "
                    "(training data, so optimistic):\n%s", demo.round(3).to_string(index=False))

    logger.info("All outputs written to %s", outDir.resolve())
    return 0


if __name__ == "__main__":
    # Import the file under its real module name, so the pickled model refers to
    # pd_voice_pipeline.CorrelationFilter (loadable anywhere), not __main__.
    import importlib

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(importlib.import_module(Path(__file__).stem).main())
