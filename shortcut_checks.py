#!/usr/bin/env python3
"""
Is the model hearing Parkinson's, or just the person?

Runs on the outputs of pd_voice_pipeline.py and looks at five things:
  1. Sex shortcut: does the model still tell PD from healthy among men only,
     and among women only? If it falls apart inside each sex, it was mostly
     guessing sex.
  2. Can the voice features alone reveal a speaker's sex? If so, deleting the
     'gender' column doesn't remove sex information from the model.
  3. Does the model still work with the 'gender' column removed?
  4. One recording vs three: how much does averaging a person's recordings help?
  5. What a positive result would mean in practice (PPV) at screening prevalence.

Usage:
    python shortcut_checks.py --data parkinsons_speech.xlsx --results results
"""
import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
pvp = importlib.import_module("pd_voice_pipeline")


def bootstrapAucCi(y, scores, nBoot=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, scores = np.asarray(y), np.asarray(scores)
    aucs = []
    for _ in range(nBoot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            aucs.append(roc_auc_score(y[idx], scores[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def groupedOof(build, X, y, groups, seed=42, splits=5):
    """Out-of-fold scores with folds split by person."""
    scores = np.full(len(y), np.nan)
    cv = StratifiedGroupKFold(splits, shuffle=True, random_state=seed)
    for trainIdx, testIdx in pvp.iterGroupSplits(cv, X, y, groups):
        model = build(y[trainIdx]).fit(X.iloc[trainIdx], y[trainIdx])
        scores[testIdx] = pvp.positiveScores(model, X.iloc[testIdx])
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--results", default="results")
    parser.add_argument("--model", default=None,
                        help="model to analyse (default: best late-fusion)")
    args = parser.parse_args()
    resultsDir = Path(args.results)

    cfg = pvp.Config(data=args.data)
    X, y, groups, _ = pvp.loadDataset(cfg)
    sexBySubject = (pd.Series(X["gender"].to_numpy(), index=groups)
                    .groupby(level=0).first())  # 1 = male

    summary = pd.read_csv(resultsDir / "cv_summary.csv")
    lateFusion = summary[(summary.level == "subject_mean") & ~summary.model.str.contains("early")]
    model = args.model or lateFusion.sort_values("roc_auc_mean", ascending=False).iloc[0]["model"]
    subjectPreds = pd.read_csv(resultsDir / "oof_subject_predictions.csv")
    recordingPreds = pd.read_csv(resultsDir / "oof_recording_predictions.csv")
    findings = {}

    # 1. How well does it do inside each sex? (soft voting, all repeats)
    rows = []
    softVote = subjectPreds[(subjectPreds.model == model)
                            & (subjectPreds.aggregator == "mean")].copy()
    softVote["sex"] = softVote["subject_id"].map(sexBySubject)
    for repeat, d in softVote.groupby("repeat"):
        for group, mask in [("all", np.ones(len(d), bool)), ("men", d.sex == 1),
                            ("women", d.sex == 0)]:
            part = d[mask]
            metrics = pvp.binaryMetrics(part.y, part.score, part.pred)
            rows.append({"group": group, "repeat": repeat, "n_PD": int(part.y.sum()),
                         "n_HC": int((part.y == 0).sum()), **metrics})
    withinSex = pd.DataFrame(rows).groupby("group").agg(
        n_PD=("n_PD", "first"), n_HC=("n_HC", "first"),
        auc=("roc_auc", "mean"), auc_sd=("roc_auc", "std"),
        sensitivity=("sensitivity", "mean"), specificity=("specificity", "mean"))
    firstRepeat = softVote[softVote.repeat == 0]
    for group, mask in [("men", firstRepeat.sex == 1), ("women", firstRepeat.sex == 0),
                        ("all", firstRepeat.sex >= 0)]:
        low, high = bootstrapAucCi(firstRepeat[mask].y, firstRepeat[mask].score)
        withinSex.loc[group, "auc_ci95_repeat1"] = f"{low:.2f}-{high:.2f}"
    subjectLabels = pd.Series(y, index=groups).groupby(level=0).first()
    sexOnlyAuc = roc_auc_score(subjectLabels, sexBySubject)
    print(f"\n[1] {model}: PD-vs-healthy AUC inside each sex (sex-only baseline AUC = "
          f"{sexOnlyAuc:.3f})\n", withinSex.round(3).to_string())
    findings["within_sex"] = withinSex
    findings["sex_only_auc"] = sexOnlyAuc

    # 2. Can the voice alone predict sex?
    voiceOnly = X.drop(columns=["gender"])
    sexPerRecording = X["gender"].to_numpy().astype(int)

    def buildSexModel(_y):
        return Pipeline(pvp.preprocessingSteps(cfg, 0) + [("clf", pvp.makeEnetLogreg(C=0.1))])

    sexScores = groupedOof(buildSexModel, voiceOnly, sexPerRecording, groups)
    sexPerSubject = pvp.aggregateBySubject(sexScores, groups, sexPerRecording, "mean")
    voiceSexAuc = roc_auc_score(sexPerSubject.y, sexPerSubject.score)
    voiceSexAcc = float(((sexPerSubject.score >= 0.5) == sexPerSubject.y).mean())
    print(f"\n[2] Voice features (gender column removed) predict speaker sex: "
          f"subject AUC = {voiceSexAuc:.3f}, accuracy = {voiceSexAcc:.3f}")
    findings["voice_predicts_sex_auc"] = voiceSexAuc
    findings["voice_predicts_sex_acc"] = voiceSexAcc

    # 3. The PD model with and without the gender column
    spec = pvp.modelZoo[model]
    scoresWithout = groupedOof(lambda yTrain: spec.build(cfg, yTrain, 0), voiceOnly, y, groups)
    scoresWith = groupedOof(lambda yTrain: spec.build(cfg, yTrain, 0), X, y, groups)
    perSubjectWithout = pvp.aggregateBySubject(scoresWithout, groups, y, "mean")
    perSubjectWith = pvp.aggregateBySubject(scoresWith, groups, y, "mean")
    aucWithout = roc_auc_score(perSubjectWithout.y, perSubjectWithout.score)
    aucWith = roc_auc_score(perSubjectWith.y, perSubjectWith.score)
    print(f"\n[3] {model} default params, same folds: subject AUC with gender column = "
          f"{aucWith:.3f}, without = {aucWithout:.3f}")
    findings["auc_with_gender_col"] = aucWith
    findings["auc_without_gender_col"] = aucWithout

    # 4. One recording vs three
    modelRecordings = recordingPreds[recordingPreds.model == model]
    aucOne = (modelRecordings.groupby("repeat")
              .apply(lambda g: roc_auc_score(g.y, g.score)).mean())
    aucFirstOnly = (modelRecordings.sort_values("row")
                    .groupby(["repeat", "subject_id"]).head(1)
                    .groupby("repeat").apply(lambda g: roc_auc_score(g.y, g.score)).mean())
    aucThree = lateFusion.set_index("model").loc[model, "roc_auc_mean"]
    print(f"\n[4] AUC from one recording (all recordings scored separately) = {aucOne:.3f}; "
          f"first recording only = {aucFirstOnly:.3f}; "
          f"three recordings, soft voting = {aucThree:.3f}")
    findings["auc_one_recording"] = aucOne
    findings["auc_first_recording"] = aucFirstOnly
    findings["auc_three_soft_vote"] = aucThree

    # 5. PPV / NPV at realistic prevalence
    best = summary[(summary.model == model) & (summary.level == "subject_mean")].iloc[0]
    sens, spec = best.sensitivity_mean, best.specificity_mean
    rows = []
    for prevalence in [0.01, 0.05, 0.20, 188 / 252]:
        ppv = sens * prevalence / (sens * prevalence + (1 - spec) * (1 - prevalence))
        npv = spec * (1 - prevalence) / (spec * (1 - prevalence) + (1 - sens) * prevalence)
        rows.append({"prevalence": prevalence, "PPV": ppv, "NPV": npv,
                     "false_alarms_per_true_case":
                         (1 - spec) * (1 - prevalence) / (sens * prevalence)})
    ppvTable = pd.DataFrame(rows)
    print(f"\n[5] Using sensitivity={sens:.3f}, specificity={spec:.3f}:\n",
          ppvTable.round(3).to_string(index=False))
    findings["ppv_table"] = ppvTable

    scalars = {key: value for key, value in findings.items() if np.isscalar(value)}
    pd.Series(scalars).to_csv(resultsDir / "shortcut_checks.csv")
    withinSex.to_csv(resultsDir / "within_sex_performance.csv")
    ppvTable.to_csv(resultsDir / "ppv_by_prevalence.csv", index=False)


if __name__ == "__main__":
    main()
