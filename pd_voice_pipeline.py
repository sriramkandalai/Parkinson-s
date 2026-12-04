#!/usr/bin/env python3
"""
pd_voice_pipeline.py
====================

Subject-aware machine-learning pipeline for Parkinson's disease (PD) detection
from sustained-phonation voice features (Sakar et al. layout: 756 recordings =
252 subjects x 3 repetitions, ~753 acoustic predictors).

Design rules, and the problem each one fixes
--------------------------------------------
1. LEAKAGE ACROSS RECORDINGS. The 3 recordings of one person are near-duplicates.
   If one sits in training and another in validation, the model can "recognise
   the speaker" rather than the disease, and every metric is inflated.
   -> Every split is made by SUBJECT (StratifiedGroupKFold / GroupKFold /
      Leave-One-Subject-Out). Disjointness is asserted on every fold, including
      the inner folds used for tuning and threshold selection.

2. p >> n (753 features vs 252 independent subjects).
   -> All data-driven steps live inside an sklearn Pipeline that is re-fitted on
      each training fold only: imputation -> near-zero-variance filter ->
      correlation filter -> quantile scaling -> embedded selection
      (ElasticNet coefficients or tree importances) -> classifier.
   -> Hyper-parameters are chosen by NESTED group-aware CV.
   -> The decision threshold is also chosen inside the training fold (Youden's J
      on inner out-of-fold predictions), never on the test fold.

3. THE PATIENT IS THE CLINICAL UNIT, NOT THE RECORDING.
   -> Recording scores are aggregated per subject (soft voting = mean
      probability, median, mean-logit, majority vote) and metrics are reported
      at subject level, with subject-level (cluster) bootstrap 95% CIs.
   -> An "early fusion" alternative (average the 3 recordings' features first,
      then model 252 rows) is included for comparison.

Usage
-----
    python pd_voice_pipeline.py --data parkinsons_speech.xlsx --out results
    python pd_voice_pipeline.py --data pd.csv --models enet_logreg xgboost --repeats 5
    python pd_voice_pipeline.py --data pd.xlsx --cv logo --no-tune   # leave-one-subject-out

Load the saved model later (keep this file importable, e.g. same folder):
    import joblib, pandas as pd
    from pd_voice_pipeline import predict_subjects
    bundle = joblib.load("results/final_model.joblib")
    print(predict_subjects(bundle, pd.read_csv("new_recordings.csv")))

Requirements: python>=3.9, numpy, pandas, scipy, scikit-learn>=1.3, joblib,
matplotlib, openpyxl (for .xlsx); optional: xgboost, lightgbm.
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

    HAS_XGB = True
except ImportError:  # pragma: no cover
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier

    HAS_LGBM = True
except ImportError:  # pragma: no cover
    HAS_LGBM = False

LOG = logging.getLogger("pd_pipeline")
SKLEARN_VERSION = tuple(int(p) for p in sklearn.__version__.split(".")[:2])
POSITIVE_LABEL_NAME = "PD"
NEGATIVE_LABEL_NAME = "Healthy"


# =============================================================================
# Configuration
# =============================================================================
@dataclass
class Config:
    data: str
    out: str = "results"
    id_col: str = "id"
    target_col: str = "class"
    recordings_per_subject: int = 3
    models: Tuple[str, ...] = ("enet_logreg", "svm_rbf", "random_forest", "xgboost", "lightgbm")
    cv: str = "sgkf"  # sgkf | gkf | logo
    n_splits: int = 5
    repeats: int = 3
    inner_splits: int = 3
    tune: bool = True
    threshold: str = "youden_inner"  # youden_inner | fixed
    corr_threshold: float = 0.95
    corr_method: str = "spearman"
    early_fusion: bool = True
    leakage_audit: bool = True
    final_model: bool = True
    final_aggregator: str = "mean"
    bootstrap: int = 2000
    seed: int = 42
    n_jobs: int = -1


AGGREGATORS = ("mean", "median", "logit_mean", "majority")


# =============================================================================
# 1. Data loading and the subject-ID mapping
# =============================================================================
def load_dataset(cfg: Config) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    """Load data and build the row -> subject mapping.

    Returns
    -------
    X : DataFrame (n_recordings, n_features)   numeric predictors only
    y : ndarray (n_recordings,)                1 = PD, 0 = healthy control
    groups : ndarray (n_recordings,)           subject ID in 1..n_subjects
    subject_map : DataFrame                    row, original id, subject_id, label
    """
    path = Path(cfg.data)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
        # The UCI CSV ships with an extra first row of feature-group names.
        if cfg.target_col not in df.columns:
            df = pd.read_csv(path, header=1)
    if cfg.target_col not in df.columns:
        raise KeyError(f"Target column '{cfg.target_col}' not found.")

    # --- Subject ID mapping -------------------------------------------------
    if cfg.id_col in df.columns:
        # factorize(sort=True) maps whatever IDs exist (0..251, strings, ...) to 0..K-1
        codes, uniques = pd.factorize(df[cfg.id_col], sort=True)
        groups = codes.astype(int) + 1  # -> 1..K
        original_id = df[cfg.id_col].to_numpy()
    else:
        LOG.warning(
            "No '%s' column: assuming rows are ordered in consecutive blocks of %d "
            "recordings per subject.", cfg.id_col, cfg.recordings_per_subject,
        )
        groups = np.arange(len(df)) // cfg.recordings_per_subject + 1
        original_id = groups.copy()

    y = df[cfg.target_col].astype(int).to_numpy()
    if set(np.unique(y)) - {0, 1}:
        raise ValueError("Target must be binary 0/1 (1 = PD).")

    # --- Integrity checks ----------------------------------------------------
    per_subject = pd.DataFrame({"g": groups, "y": y}).groupby("g")
    n_labels = per_subject["y"].nunique()
    if (n_labels > 1).any():
        bad = n_labels[n_labels > 1].index.tolist()
        raise ValueError(f"Subjects with inconsistent labels across recordings: {bad[:10]}")
    sizes = per_subject.size()
    if (sizes != cfg.recordings_per_subject).any():
        LOG.warning("Recording counts per subject vary: %s", sizes.value_counts().to_dict())

    drop = [c for c in (cfg.id_col, cfg.target_col) if c in df.columns]
    X = df.drop(columns=drop).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)  # stateless cleaning: no leakage

    subj_y = per_subject["y"].first()
    LOG.info(
        "Loaded %d recordings x %d features | %d subjects (%d PD, %d healthy) | "
        "recordings/subject: %s | missing cells: %d",
        X.shape[0], X.shape[1], len(subj_y), int(subj_y.sum()), int((subj_y == 0).sum()),
        sizes.value_counts().to_dict(), int(X.isna().sum().sum()),
    )
    subject_map = pd.DataFrame(
        {"row": np.arange(len(df)), "original_id": original_id, "subject_id": groups, "label": y}
    )
    return X, y, groups, subject_map


# =============================================================================
# 2. Leakage-safe feature filters (fitted on training folds only)
# =============================================================================
class _SupportMixin:
    """Shared transform/get_feature_names_out for boolean-mask selectors."""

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


class NearZeroVarianceFilter(_SupportMixin, TransformerMixin, BaseEstimator):
    """Drop constant and near-constant features (caret::nearZeroVar rule).

    Unlike sklearn's VarianceThreshold this is scale-free, which matters here
    because raw feature scales span >10 orders of magnitude (jitter ~1e-5,
    wavelet energies ~1e+6). A feature is removed if it is constant, or if
    (most-common / second-most-common frequency) > freq_cut AND the share of
    distinct values < unique_cut %.
    """

    def __init__(self, freq_cut: float = 95 / 5, unique_cut: float = 10.0):
        self.freq_cut = freq_cut
        self.unique_cut = unique_cut

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        keep = np.ones(X.shape[1], dtype=bool)
        for j in range(X.shape[1]):
            col = X[:, j]
            col = col[~np.isnan(col)]
            vals, counts = np.unique(col, return_counts=True)
            if vals.size <= 1:
                keep[j] = False
                continue
            top2 = np.sort(counts)[-2:]
            freq_ratio = top2[1] / top2[0]
            pct_unique = 100.0 * vals.size / col.size
            if freq_ratio > self.freq_cut and pct_unique < self.unique_cut:
                keep[j] = False
        self.support_ = keep
        return self


class CorrelationFilter(_SupportMixin, TransformerMixin, BaseEstimator):
    """Remove redundant features with |correlation| > threshold.

    Greedy rule (as in caret::findCorrelation): visit features from the most
    globally redundant (highest mean |r|) to the least, and drop a feature if
    it still has a retained partner above the threshold. Exactly one member of
    each highly correlated cluster survives. Spearman (rank) correlation is the
    default because acoustic features are heavy-tailed and often monotone but
    non-linearly related.
    """

    def __init__(self, threshold: float = 0.95, method: str = "spearman"):
        self.threshold = threshold
        self.method = method

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        Z = rankdata(X, axis=0) if self.method == "spearman" else X
        with np.errstate(invalid="ignore", divide="ignore"):
            C = np.abs(np.corrcoef(Z, rowvar=False))
        C = np.nan_to_num(C, nan=0.0)
        np.fill_diagonal(C, 0.0)
        order = np.argsort(-C.mean(axis=0), kind="stable")
        keep = np.ones(X.shape[1], dtype=bool)
        for j in order:
            if keep[j] and np.any(C[j, keep] > self.threshold):
                keep[j] = False
        self.support_ = keep
        return self


# =============================================================================
# 3. Model zoo: each entry = pipeline builder + small tuning grid
# =============================================================================
def make_enet_logreg(C: float = 0.05, l1_ratio: float = 0.5, seed: int = 0) -> LogisticRegression:
    """Elastic-net logistic regression, compatible with old and new sklearn APIs."""
    kw = dict(
        C=C, l1_ratio=l1_ratio, solver="saga", class_weight="balanced",
        max_iter=5000, tol=1e-3, random_state=seed,
    )
    if SKLEARN_VERSION < (1, 8):  # `penalty` was deprecated in 1.8
        kw["penalty"] = "elasticnet"
    return LogisticRegression(**kw)


def preprocessing_steps(cfg: Config, seed: int) -> List[Tuple[str, object]]:
    return [
        ("impute", SimpleImputer(strategy="median")),
        ("nzv", NearZeroVarianceFilter()),
        ("corr", CorrelationFilter(threshold=cfg.corr_threshold, method=cfg.corr_method)),
        # Rank-based Gaussianisation: robust to the extreme outliers and skew in
        # wavelet/TQWT features; harmless (monotone) for tree models.
        ("scale", QuantileTransformer(output_distribution="normal", n_quantiles=200,
                                      random_state=seed)),
    ]


def enet_selector(k: int, seed: int) -> SelectFromModel:
    # threshold=-inf + max_features=k => keep the k largest |coef|. Always
    # returns k features, even when strong regularisation zeroes most out.
    return SelectFromModel(make_enet_logreg(C=0.1, l1_ratio=0.5, seed=seed),
                           threshold=-np.inf, max_features=k)


def tree_selector(k: int, seed: int) -> SelectFromModel:
    est = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                               max_features="sqrt", n_jobs=1, random_state=seed)
    return SelectFromModel(est, threshold=-np.inf, max_features=k)


@dataclass
class ModelSpec:
    build: Callable[[Config, np.ndarray, int], Pipeline]
    grid: Dict[str, list]


def _enet(cfg, y_tr, seed):
    # The elastic-net model IS the feature selector (L1 part zeroes coefficients).
    return Pipeline(preprocessing_steps(cfg, seed) + [("clf", make_enet_logreg(seed=seed))])


def _svm(cfg, y_tr, seed):
    # probability=False on purpose: SVC's internal Platt scaling uses a plain
    # (non-grouped) 5-fold CV. We use decision_function -> sigmoid instead; the
    # threshold is learned separately, so calibration is not needed.
    return Pipeline(preprocessing_steps(cfg, seed) + [
        ("select", enet_selector(50, seed)),
        ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")),
    ])


def _rf(cfg, y_tr, seed):
    return Pipeline(preprocessing_steps(cfg, seed) + [
        ("select", tree_selector(100, seed)),
        ("clf", RandomForestClassifier(n_estimators=400, max_features="sqrt", min_samples_leaf=1,
                                       class_weight="balanced_subsample", n_jobs=1,
                                       random_state=seed)),
    ])


def _xgb(cfg, y_tr, seed):
    # Class weight from the TRAINING fold only (PD is the majority class here).
    spw = float((y_tr == 0).sum()) / max(float((y_tr == 1).sum()), 1.0)
    return Pipeline(preprocessing_steps(cfg, seed) + [
        ("select", tree_selector(100, seed)),
        ("clf", XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
                              colsample_bytree=0.5, min_child_weight=2, reg_lambda=1.0,
                              scale_pos_weight=spw, eval_metric="logloss", tree_method="hist",
                              n_jobs=1, random_state=seed, verbosity=0)),
    ])


def _lgbm(cfg, y_tr, seed):
    return Pipeline(preprocessing_steps(cfg, seed) + [
        ("select", tree_selector(100, seed)),
        ("clf", LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                               min_child_samples=10, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.5, reg_lambda=1.0, class_weight="balanced",
                               n_jobs=1, random_state=seed, verbose=-1)),
    ])


MODEL_ZOO: Dict[str, ModelSpec] = {
    "enet_logreg": ModelSpec(_enet, {"clf__C": [0.02, 0.1, 0.5], "clf__l1_ratio": [0.2, 0.5, 0.9]}),
    "svm_rbf": ModelSpec(_svm, {"select__max_features": [30, 60],
                                "clf__C": [0.5, 2.0, 8.0], "clf__gamma": ["scale"]}),
    "random_forest": ModelSpec(_rf, {"select__max_features": [50, 150],
                                     "clf__min_samples_leaf": [1, 3]}),
}
if HAS_XGB:
    MODEL_ZOO["xgboost"] = ModelSpec(_xgb, {"select__max_features": [50, 150],
                                            "clf__max_depth": [2, 4]})
if HAS_LGBM:
    MODEL_ZOO["lightgbm"] = ModelSpec(_lgbm, {"select__max_features": [50, 150],
                                              "clf__num_leaves": [7, 15]})


# =============================================================================
# 4. Group-aware cross-validation
# =============================================================================
def make_outer_cv(cfg: Config, repeat: int):
    seed = cfg.seed + 1000 * repeat
    if cfg.cv == "sgkf":
        return StratifiedGroupKFold(n_splits=cfg.n_splits, shuffle=True, random_state=seed)
    if cfg.cv == "gkf":
        return GroupKFold(n_splits=cfg.n_splits)
    if cfg.cv == "logo":
        return LeaveOneGroupOut()
    raise ValueError(f"Unknown cv '{cfg.cv}'")


def make_inner_cv(cfg: Config, seed: int) -> StratifiedGroupKFold:
    return StratifiedGroupKFold(n_splits=cfg.inner_splits, shuffle=True, random_state=seed)


def assert_disjoint(groups: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray) -> None:
    overlap = np.intersect1d(groups[train_idx], groups[test_idx])
    if overlap.size:
        raise RuntimeError(f"LEAKAGE: subjects {overlap[:10]} appear in both train and test.")


def iter_group_splits(cv, X, y, groups):
    """Yield (train_idx, test_idx), checking subject disjointness on every fold."""
    for tr, te in cv.split(X, y, groups):
        assert_disjoint(groups, tr, te)
        yield tr, te


# =============================================================================
# 5. Scoring, aggregation, thresholds, metrics
# =============================================================================
def positive_scores(model, X) -> np.ndarray:
    """P(PD) per recording; sigmoid(decision_function) for margin-based models."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return 1.0 / (1.0 + np.exp(-model.decision_function(X)))


def aggregate_by_subject(scores, groups, y=None, method="mean", rec_threshold=0.5) -> pd.DataFrame:
    """Collapse recording-level scores into one score per subject.

    mean       soft voting: average P(PD) of the subject's recordings
    median     robust to one bad recording
    logit_mean average in log-odds space (equivalent to a geometric-mean odds)
    majority   share of recordings classified PD at `rec_threshold`
               (subject is PD if >= half of the recordings are)
    """
    s = np.clip(np.asarray(scores, dtype=float), 1e-6, 1 - 1e-6)
    frame = pd.DataFrame({"subject_id": groups, "s": s})
    if y is not None:
        frame["y"] = y
    g = frame.groupby("subject_id", sort=True)
    if method == "mean":
        agg = g["s"].mean()
    elif method == "median":
        agg = g["s"].median()
    elif method == "logit_mean":
        agg = g["s"].apply(lambda v: 1 / (1 + np.exp(-np.mean(np.log(v / (1 - v))))))
    elif method == "majority":
        agg = g["s"].apply(lambda v: float(np.mean(v >= rec_threshold)))
    else:
        raise ValueError(method)
    out = pd.DataFrame({"subject_id": agg.index, "score": agg.to_numpy()})
    if y is not None:
        out["y"] = g["y"].first().to_numpy()
    return out


def youden_threshold(y, scores) -> float:
    """Threshold maximising sensitivity + specificity - 1."""
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, scores)
    finite = np.isfinite(thr)
    j = (tpr - fpr)[finite]
    return float(thr[finite][int(np.argmax(j))])


def binary_metrics(y, scores, pred) -> Dict[str, float]:
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    two_classes = len(np.unique(y)) == 2
    return {
        "roc_auc": roc_auc_score(y, scores) if two_classes else np.nan,
        "pr_auc": average_precision_score(y, scores) if two_classes else np.nan,
        "sensitivity": tp / (tp + fn) if (tp + fn) else np.nan,
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "precision": tp / (tp + fp) if (tp + fp) else np.nan,
        "f1": f1_score(y, pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
        "accuracy": (tp + tn) / len(y),
    }


def subject_bootstrap_ci(subj_df: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """95% percentile CIs by resampling SUBJECTS (each row = one subject)."""
    rng = np.random.default_rng(seed)
    y, s, p = subj_df["y"].to_numpy(), subj_df["score"].to_numpy(), subj_df["pred"].to_numpy()
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        rows.append(binary_metrics(y[idx], s[idx], p[idx]))
    boot = pd.DataFrame(rows)
    return boot.quantile([0.025, 0.975]).T.rename(columns={0.025: "ci_low", 0.975: "ci_high"})


# =============================================================================
# 6. One outer fold: tune -> pick thresholds -> predict held-out subjects
# =============================================================================
def selected_feature_names(model: Pipeline) -> List[str]:
    """Names of features the final classifier actually uses."""
    names = np.asarray(model[:-1].get_feature_names_out(), dtype=object)
    clf = model[-1]
    if hasattr(clf, "coef_"):  # elastic net: non-zero coefficients only
        names = names[np.ravel(clf.coef_) != 0]
    return names.tolist()


def inner_oof_scores(model, X, y, groups, cv) -> np.ndarray:
    """Out-of-fold scores on the TRAINING subjects (for threshold selection)."""
    oof = np.full(len(y), np.nan)
    for tr, te in iter_group_splits(cv, X, y, groups):
        m = clone(model).fit(X.iloc[tr], y[tr])
        oof[te] = positive_scores(m, X.iloc[te])
    return oof


def run_fold(cfg: Config, name: str, X: pd.DataFrame, y, groups, tr, te, repeat: int, fold: int):
    warnings.filterwarnings("ignore", category=UserWarning)  # LightGBM/XGB chatter in workers
    seed = cfg.seed + 1000 * repeat + fold
    spec = MODEL_ZOO[name]
    X_tr, y_tr, g_tr = X.iloc[tr], y[tr], groups[tr]
    X_te, y_te, g_te = X.iloc[te], y[te], groups[te]
    inner = make_inner_cv(cfg, seed)
    pipe = spec.build(cfg, y_tr, seed)

    # (a) Nested hyper-parameter search, grouped by subject
    best_params = {}
    if cfg.tune and spec.grid:
        search = GridSearchCV(pipe, spec.grid, scoring="roc_auc", cv=inner, n_jobs=1,
                              refit=True, error_score="raise")
        search.fit(X_tr, y_tr, groups=g_tr)
        model, best_params = search.best_estimator_, search.best_params_
    else:
        model = pipe.fit(X_tr, y_tr)

    # (b) Thresholds learned from TRAINING subjects only
    thresholds = {"recording": 0.5, **{a: 0.5 for a in AGGREGATORS}}
    if cfg.threshold == "youden_inner":
        oof = inner_oof_scores(model, X_tr, y_tr, g_tr, inner)
        thresholds["recording"] = youden_threshold(y_tr, oof)
        for agg in ("mean", "median", "logit_mean"):
            sub = aggregate_by_subject(oof, g_tr, y_tr, agg)
            thresholds[agg] = youden_threshold(sub["y"], sub["score"])
    thresholds["majority"] = 0.5  # >= half of the recordings voted PD

    # (c) Predict the held-out subjects
    s_te = positive_scores(model, X_te)
    rec = pd.DataFrame({"row": te, "subject_id": g_te, "y": y_te, "score": s_te,
                        "pred": (s_te >= thresholds["recording"]).astype(int)})
    subj_frames = []
    for agg in AGGREGATORS:
        sub = aggregate_by_subject(s_te, g_te, y_te, agg, rec_threshold=thresholds["recording"])
        sub["pred"] = (sub["score"] >= thresholds[agg]).astype(int)
        sub["aggregator"] = agg
        subj_frames.append(sub)
    for f in [rec] + subj_frames:
        f["model"], f["repeat"], f["fold"] = name, repeat, fold

    used = selected_feature_names(model)
    return {
        "recording": rec,
        "subject": pd.concat(subj_frames, ignore_index=True),
        "features": used,
        "params": {"model": name, "repeat": repeat, "fold": fold, **best_params,
                   **{f"thr_{k}": v for k, v in thresholds.items()},
                   "n_features_used": len(used)},
    }


# =============================================================================
# 7. Repeated outer CV for one model
# =============================================================================
def cross_validate_model(cfg: Config, name: str, X, y, groups, label: Optional[str] = None):
    label = label or name
    repeats = 1 if cfg.cv in ("logo", "gkf") else cfg.repeats  # deterministic splitters
    jobs = []
    for r in range(repeats):
        for k, (tr, te) in enumerate(iter_group_splits(make_outer_cv(cfg, r), X, y, groups)):
            jobs.append((r, k, tr, te))
    t0 = time.time()
    results = Parallel(n_jobs=cfg.n_jobs)(
        delayed(run_fold)(cfg, name, X, y, groups, tr, te, r, k) for r, k, tr, te in jobs
    )
    rec = pd.concat([res["recording"] for res in results], ignore_index=True)
    subj = pd.concat([res["subject"] for res in results], ignore_index=True)
    rec["model"] = label
    subj["model"] = label
    params = pd.DataFrame([res["params"] for res in results]).assign(model=label)
    feats = pd.Series([f for res in results for f in res["features"]]).value_counts()
    stability = (feats / len(results)).rename("selection_frequency").to_frame()
    stability["model"] = label
    LOG.info("  %-28s %d outer folds in %.0fs", label, len(results), time.time() - t0)
    return rec, subj, params, stability


def summarise(rec: pd.DataFrame, subj: pd.DataFrame) -> pd.DataFrame:
    """Metrics on pooled out-of-fold predictions, per repeat -> mean/sd over repeats."""
    rows = []
    for (model, r), d in rec.groupby(["model", "repeat"]):
        rows.append({"model": model, "level": "recording", "repeat": r,
                     **binary_metrics(d["y"], d["score"], d["pred"])})
    for (model, agg, r), d in subj.groupby(["model", "aggregator", "repeat"]):
        rows.append({"model": model, "level": f"subject_{agg}", "repeat": r,
                     **binary_metrics(d["y"], d["score"], d["pred"])})
    per_repeat = pd.DataFrame(rows)
    metric_cols = [c for c in per_repeat.columns if c not in ("model", "level", "repeat")]
    g = per_repeat.groupby(["model", "level"])[metric_cols]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=0).add_suffix("_sd"))
    return out.reset_index()


# =============================================================================
# 8. Leakage audit: what happens if you do it the naive way
# =============================================================================
def leakage_audit(cfg: Config, X, y, groups, model_name: str = "svm_rbf") -> pd.DataFrame:
    """Compare correct grouped CV against two common mistakes (no tuning)."""
    LOG.info("Leakage audit with %s ...", model_name)
    spec = MODEL_ZOO[model_name]
    rows = []

    def _evaluate(splits, prefit_X=None, label=""):
        s = np.full(len(y), np.nan)
        for tr, te in splits:
            if prefit_X is None:
                m = spec.build(cfg, y[tr], cfg.seed).fit(X.iloc[tr], y[tr])
                s[te] = positive_scores(m, X.iloc[te])
            else:
                clf = clone(spec.build(cfg, y[tr], cfg.seed)[-1]).fit(prefit_X[tr], y[tr])
                s[te] = positive_scores(clf, prefit_X[te])
        sub = aggregate_by_subject(s, groups, y, "mean")
        rows.append({"scenario": label,
                     "recording_auc": roc_auc_score(y, s),
                     "subject_auc_mean": roc_auc_score(sub["y"], sub["score"])})

    sgkf = StratifiedGroupKFold(cfg.n_splits, shuffle=True, random_state=cfg.seed)
    skf = StratifiedKFold(cfg.n_splits, shuffle=True, random_state=cfg.seed)

    _evaluate(list(iter_group_splits(sgkf, X, y, groups)),
              label="CORRECT: grouped CV, selection inside folds")
    _evaluate(list(skf.split(X, y)),
              label="LEAKY: recordings split independently (StratifiedKFold)")
    # Supervised selection fitted on ALL data, then grouped CV of the classifier only
    full = spec.build(cfg, y, cfg.seed)
    X_sel = full[:-1].fit_transform(X, y)
    _evaluate(list(iter_group_splits(sgkf, X, y, groups)), prefit_X=X_sel,
              label="LEAKY: feature selection on full data before grouped CV")
    return pd.DataFrame(rows)


# =============================================================================
# 9. Final model + inference helper
# =============================================================================
def fit_final_model(cfg: Config, name: str, X, y, groups, aggregator: str) -> dict:
    """Refit on all subjects: grouped tuning + grouped OOF threshold selection."""
    spec = MODEL_ZOO[name]
    cv = StratifiedGroupKFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.seed)
    pipe = spec.build(cfg, y, cfg.seed)
    best_params = {}
    if cfg.tune and spec.grid:
        search = GridSearchCV(pipe, spec.grid, scoring="roc_auc", cv=cv, n_jobs=cfg.n_jobs)
        search.fit(X, y, groups=groups)
        model, best_params = search.best_estimator_, search.best_params_
    else:
        model = pipe.fit(X, y)
    oof = inner_oof_scores(model, X, y, groups, cv)
    rec_thr = youden_threshold(y, oof)
    sub = aggregate_by_subject(oof, groups, y, aggregator, rec_threshold=rec_thr)
    subj_thr = 0.5 if aggregator == "majority" else youden_threshold(sub["y"], sub["score"])
    return {
        "pipeline": model,
        "model_name": name,
        "feature_names": list(X.columns),
        "aggregator": aggregator,
        "recording_threshold": rec_thr,
        "subject_threshold": subj_thr,
        "best_params": best_params,
        "selected_features": selected_feature_names(model),
        "positive_label": POSITIVE_LABEL_NAME,
        "sklearn_version": sklearn.__version__,
        "trained_on": {"n_recordings": int(len(y)), "n_subjects": int(len(np.unique(groups)))},
    }


def predict_subjects(bundle: dict, df: pd.DataFrame, id_col: str = "id") -> pd.DataFrame:
    """Per-patient diagnosis for new data (any number of recordings per subject)."""
    missing = set(bundle["feature_names"]) - set(df.columns)
    if missing:
        raise KeyError(f"{len(missing)} expected feature columns missing, e.g. {sorted(missing)[:5]}")
    X = (df[bundle["feature_names"]].apply(pd.to_numeric, errors="coerce")
         .replace([np.inf, -np.inf], np.nan))
    subject = df[id_col].to_numpy() if id_col in df.columns else np.arange(len(df))
    s = positive_scores(bundle["pipeline"], X)
    out = aggregate_by_subject(s, subject, method=bundle["aggregator"],
                               rec_threshold=bundle["recording_threshold"])
    out["n_recordings"] = pd.Series(subject).value_counts().reindex(out["subject_id"]).to_numpy()
    out["prediction"] = np.where(out["score"] >= bundle["subject_threshold"],
                                 POSITIVE_LABEL_NAME, NEGATIVE_LABEL_NAME)
    return out.rename(columns={"score": "pd_score"})


# =============================================================================
# 10. Plots
# =============================================================================
def plot_results(subj: pd.DataFrame, stability: pd.DataFrame, best: str, out: Path,
                 model_order: List[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Fixed categorical order: a model keeps its colour regardless of its rank.
    palette = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6",
               "#e34948"]
    color_of = {m: palette[i] for i, m in enumerate(model_order[: len(palette)])}
    ink, ink2, muted, grid, axis, surface = ("#0b0b0b", "#52514e", "#898781", "#e1e0d9",
                                             "#c3c2b7", "#fcfcfb")
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": axis, "axes.labelcolor": ink2,
                         "xtick.color": muted, "ytick.color": muted, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": surface,
                         "axes.facecolor": surface, "legend.labelcolor": ink2})

    fig, ax = plt.subplots(figsize=(6.2, 5.6), dpi=150)
    d = subj[(subj["aggregator"] == "mean") & (subj["repeat"] == 0)
             & subj["model"].isin(color_of)]
    curves = []
    for model, dm in d.groupby("model"):
        fpr, tpr, _ = roc_curve(dm["y"], dm["score"])
        curves.append((roc_auc_score(dm["y"], dm["score"]), model, fpr, tpr))
    for auc, model, fpr, tpr in sorted(curves, reverse=True):  # legend ordered by AUC
        ax.plot(fpr, tpr, lw=2.4 if model == best else 1.6, color=color_of[model],
                label=f"{model}  (AUC {auc:.3f})", solid_capstyle="round")
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=axis)
    ax.set(xlabel="1 − specificity (healthy flagged as PD)", ylabel="Sensitivity (PD detected)",
           xlim=(0, 1), ylim=(0, 1.01))
    ax.set_title("Subject-level ROC, out-of-fold (soft voting, repeat 1)", loc="left",
                 color=ink, fontsize=11)
    ax.grid(color=grid, lw=0.8)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "roc_subject_level.png")
    plt.close(fig)

    top = stability[stability["model"] == best].head(20).iloc[::-1]
    if len(top):
        fig, ax = plt.subplots(figsize=(6.8, 5.8), dpi=150)
        ax.barh(top.index, top["selection_frequency"], color=color_of.get(best, palette[0]),
                height=0.65)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Share of outer folds in which the feature was selected")
        ax.set_title(f"Most stable features, {best}", loc="left", color=ink, fontsize=11)
        ax.grid(axis="x", color=grid, lw=0.8)
        ax.tick_params(axis="y", labelsize=8)
        fig.tight_layout()
        fig.savefig(out / "feature_stability.png")
        plt.close(fig)


# =============================================================================
# 11. Orchestration
# =============================================================================
def parse_args(argv=None) -> Config:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    d = Config(data="")
    p.add_argument("--data", required=True, help=".xlsx or .csv file")
    p.add_argument("--out", default=d.out)
    p.add_argument("--id-col", default=d.id_col)
    p.add_argument("--target-col", default=d.target_col)
    p.add_argument("--models", nargs="+", default=[m for m in d.models if m in MODEL_ZOO],
                   choices=list(MODEL_ZOO))
    p.add_argument("--cv", default=d.cv, choices=["sgkf", "gkf", "logo"],
                   help="sgkf=StratifiedGroupKFold, gkf=GroupKFold, logo=Leave-One-Subject-Out")
    p.add_argument("--n-splits", type=int, default=d.n_splits)
    p.add_argument("--repeats", type=int, default=d.repeats)
    p.add_argument("--inner-splits", type=int, default=d.inner_splits)
    p.add_argument("--no-tune", action="store_true")
    p.add_argument("--threshold", default=d.threshold, choices=["youden_inner", "fixed"])
    p.add_argument("--corr-threshold", type=float, default=d.corr_threshold)
    p.add_argument("--corr-method", default=d.corr_method, choices=["spearman", "pearson"])
    p.add_argument("--no-early-fusion", action="store_true")
    p.add_argument("--no-leakage-audit", action="store_true")
    p.add_argument("--no-final-model", action="store_true")
    p.add_argument("--final-aggregator", default=d.final_aggregator, choices=AGGREGATORS)
    p.add_argument("--bootstrap", type=int, default=d.bootstrap)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--n-jobs", type=int, default=d.n_jobs)
    a = p.parse_args(argv)
    return Config(
        data=a.data, out=a.out, id_col=a.id_col, target_col=a.target_col, models=tuple(a.models),
        cv=a.cv, n_splits=a.n_splits, repeats=a.repeats, inner_splits=a.inner_splits,
        tune=not a.no_tune, threshold=a.threshold, corr_threshold=a.corr_threshold,
        corr_method=a.corr_method, early_fusion=not a.no_early_fusion,
        leakage_audit=not a.no_leakage_audit, final_model=not a.no_final_model,
        final_aggregator=a.final_aggregator, bootstrap=a.bootstrap, seed=a.seed, n_jobs=a.n_jobs,
    )


def main(argv=None) -> int:
    cfg = parse_args(argv)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(out / "run.log", mode="w")])
    warnings.filterwarnings("ignore", category=UserWarning)
    np.random.seed(cfg.seed)
    LOG.info("Config: %s", json.dumps(asdict(cfg)))

    X, y, groups, subject_map = load_dataset(cfg)
    subject_map.to_csv(out / "subject_id_mapping.csv", index=False)

    # Fold composition report (repeat 0)
    comp = []
    for k, (tr, te) in enumerate(iter_group_splits(make_outer_cv(cfg, 0), X, y, groups)):
        ts = pd.Series(y[te]).groupby(groups[te]).first()
        comp.append({"fold": k, "test_subjects": len(ts), "test_PD": int(ts.sum()),
                     "test_HC": int((ts == 0).sum()), "test_recordings": len(te),
                     "train_subjects": len(np.unique(groups[tr])), "subject_overlap": 0})
        if cfg.cv == "logo" and k >= 4:
            break
    LOG.info("Outer folds (repeat 1), all verified subject-disjoint:\n%s",
             pd.DataFrame(comp).to_string(index=False))

    # --- Late fusion: model recordings, aggregate predictions per subject -----
    LOG.info("Nested, subject-grouped CV (late fusion: 1 row per recording)")
    all_rec, all_subj, all_params, all_stab = [], [], [], []
    for name in cfg.models:
        r, s, p, st = cross_validate_model(cfg, name, X, y, groups)
        all_rec.append(r); all_subj.append(s); all_params.append(p); all_stab.append(st)

    # --- Early fusion: average each subject's recordings, model 1 row/subject --
    if cfg.early_fusion:
        LOG.info("Nested CV (early fusion: features averaged per subject, 1 row per subject)")
        Xs = X.groupby(groups).mean()
        ys = pd.Series(y).groupby(groups).first().to_numpy()
        gs = Xs.index.to_numpy()
        for name in cfg.models:
            r, s, p, st = cross_validate_model(cfg, name, Xs.reset_index(drop=True), ys, gs,
                                               label=f"{name} [early fusion]")
            s = s[s["aggregator"] == "mean"]  # one row per subject: all aggregators identical
            all_rec.append(r.iloc[0:0]); all_subj.append(s); all_params.append(p)
            all_stab.append(st)

    rec = pd.concat(all_rec, ignore_index=True)
    subj = pd.concat(all_subj, ignore_index=True)
    params = pd.concat(all_params, ignore_index=True)
    stability = pd.concat(all_stab)
    summary = summarise(rec, subj)

    rec.to_csv(out / "oof_recording_predictions.csv", index=False)
    subj.to_csv(out / "oof_subject_predictions.csv", index=False)
    params.to_csv(out / "fold_params_and_thresholds.csv", index=False)
    stability.rename_axis("feature").to_csv(out / "feature_selection_stability.csv")
    summary.to_csv(out / "cv_summary.csv", index=False)

    # --- Report ----------------------------------------------------------------
    show = ["roc_auc", "sensitivity", "specificity", "f1", "balanced_accuracy", "mcc"]
    table = summary.copy()
    for m in show:
        table[m] = table[f"{m}_mean"].map("{:.3f}".format) + " ± " + table[f"{m}_sd"].map("{:.3f}".format)
    LOG.info("Pooled out-of-fold metrics (mean ± sd over %d repeat(s)):\n%s",
             1 if cfg.cv != "sgkf" else cfg.repeats,
             table[["model", "level"] + show].to_string(index=False))

    ranked = summary[summary["level"] == "subject_mean"].sort_values("roc_auc_mean", ascending=False)
    LOG.info("Ranking by subject-level AUC (soft voting):\n%s",
             ranked[["model", "roc_auc_mean", "roc_auc_sd"]].round(3).to_string(index=False))

    # Subject-level bootstrap CIs for the best late-fusion model
    late = summary[(summary["level"] == "subject_mean") & ~summary["model"].str.contains("early")]
    best_late = late.sort_values("roc_auc_mean", ascending=False).iloc[0]["model"]
    d0 = subj[(subj["model"] == best_late) & (subj["aggregator"] == "mean") & (subj["repeat"] == 0)]
    ci = subject_bootstrap_ci(d0, cfg.bootstrap, cfg.seed)
    ci.insert(0, "point", pd.Series(binary_metrics(d0["y"], d0["score"], d0["pred"])))
    ci.to_csv(out / f"bootstrap_ci_{best_late}.csv")
    LOG.info("Subject-level 95%% bootstrap CIs, %s (soft voting, repeat 1, %d resamples):\n%s",
             best_late, cfg.bootstrap, ci.round(3).to_string())

    if cfg.leakage_audit:
        # Needs a pipeline with an explicit supervised selector step to show the
        # "selection outside CV" mistake; prefer the best model if it has one.
        has_sel = [m for m in [best_late, *cfg.models]
                   if "select" in MODEL_ZOO[m].build(cfg, y, 0).named_steps]
        audit = leakage_audit(cfg, X, y, groups, model_name=(has_sel or [best_late])[0])
        audit.to_csv(out / "leakage_audit.csv", index=False)
        LOG.info("Leakage audit (same model, no tuning):\n%s", audit.round(3).to_string(index=False))

    try:
        plot_results(subj, stability, best_late, out, model_order=list(cfg.models))
    except Exception as exc:  # plotting must never break a run
        LOG.warning("Plotting skipped: %s", exc)

    if cfg.final_model:
        LOG.info("Refitting %s on all %d subjects ...", best_late, len(np.unique(groups)))
        bundle = fit_final_model(cfg, best_late, X, y, groups, cfg.final_aggregator)
        bundle["cv_summary"] = summary[summary["model"] == best_late].to_dict("records")
        joblib.dump(bundle, out / "final_model.joblib")
        LOG.info("Saved final_model.joblib | params=%s | %d features used | thresholds: "
                 "recording=%.3f, subject(%s)=%.3f", bundle["best_params"],
                 len(bundle["selected_features"]), bundle["recording_threshold"],
                 bundle["aggregator"], bundle["subject_threshold"])
        demo = predict_subjects(bundle, pd.concat([X, pd.Series(groups, name=cfg.id_col)], axis=1)
                                .iloc[:9], id_col=cfg.id_col)
        LOG.info("predict_subjects() demo on the first 3 subjects (training data, so optimistic):\n%s",
                 demo.round(3).to_string(index=False))

    LOG.info("All outputs written to %s", out.resolve())
    return 0


if __name__ == "__main__":
    # Re-import under the file's real module name so pickled models reference
    # `pd_voice_pipeline.CorrelationFilter` (loadable elsewhere), not `__main__.…`.
    import importlib

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(importlib.import_module(Path(__file__).stem).main())
