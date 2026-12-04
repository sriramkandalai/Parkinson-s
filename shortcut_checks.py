#!/usr/bin/env python3
"""
shortcut_checks.py - "Is the model hearing Parkinson's, or the person?"

Runs on the outputs of pd_voice_pipeline.py and answers four questions:
  1. Sex shortcut: does the model still separate PD from healthy WITHIN men and
     WITHIN women? (If accuracy collapses inside each sex, it was mostly guessing sex.)
  2. Can the voice features reveal a speaker's sex? (If yes, deleting the
     'gender' column does not remove sex information from the model.)
  3. Does the model still work with the 'gender' column removed?
  4. One recording vs three: how much does soft voting over a person's
     recordings help?
  5. Real-world translation: positive predictive value at screening prevalence.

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


def bootstrap_auc_ci(y, s, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(roc_auc_score(y[i], s[i]))
    return np.percentile(vals, [2.5, 97.5])


def grouped_oof(build, X, y, groups, seed=42, splits=5):
    s = np.full(len(y), np.nan)
    cv = StratifiedGroupKFold(splits, shuffle=True, random_state=seed)
    for tr, te in pvp.iter_group_splits(cv, X, y, groups):
        m = build(y[tr]).fit(X.iloc[tr], y[tr])
        s[te] = pvp.positive_scores(m, X.iloc[te])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--model", default=None, help="model to analyse (default: best late-fusion)")
    a = ap.parse_args()
    res = Path(a.results)

    cfg = pvp.Config(data=a.data)
    X, y, groups, _ = pvp.load_dataset(cfg)
    sex = pd.Series(X["gender"].to_numpy(), index=groups).groupby(level=0).first()  # 1 = male

    summary = pd.read_csv(res / "cv_summary.csv")
    late = summary[(summary.level == "subject_mean") & ~summary.model.str.contains("early")]
    model = a.model or late.sort_values("roc_auc_mean", ascending=False).iloc[0]["model"]
    subj = pd.read_csv(res / "oof_subject_predictions.csv")
    rec = pd.read_csv(res / "oof_recording_predictions.csv")
    out = {}

    # ---- 1. Within-sex performance (soft voting, all repeats) -----------------
    rows = []
    d = subj[(subj.model == model) & (subj.aggregator == "mean")].copy()
    d["sex"] = d["subject_id"].map(sex)
    for r, dr in d.groupby("repeat"):
        for lab, mask in [("all", np.ones(len(dr), bool)), ("men", dr.sex == 1),
                          ("women", dr.sex == 0)]:
            ds = dr[mask]
            m = pvp.binary_metrics(ds.y, ds.score, ds.pred)
            rows.append({"group": lab, "repeat": r, "n_PD": int(ds.y.sum()),
                         "n_HC": int((ds.y == 0).sum()), **m})
    ws = pd.DataFrame(rows).groupby("group").agg(
        n_PD=("n_PD", "first"), n_HC=("n_HC", "first"),
        auc=("roc_auc", "mean"), auc_sd=("roc_auc", "std"),
        sensitivity=("sensitivity", "mean"), specificity=("specificity", "mean"))
    d0 = d[d.repeat == 0]
    for lab, mask in [("men", d0.sex == 1), ("women", d0.sex == 0), ("all", d0.sex >= 0)]:
        lo, hi = bootstrap_auc_ci(d0[mask].y, d0[mask].score)
        ws.loc[lab, "auc_ci95_repeat1"] = f"{lo:.2f}-{hi:.2f}"
    sex_only_auc = roc_auc_score(pd.Series(y, index=groups).groupby(level=0).first(), sex)
    print(f"\n[1] {model}: PD-vs-healthy AUC inside each sex (sex-only baseline AUC = "
          f"{sex_only_auc:.3f})\n", ws.round(3).to_string())
    out["within_sex"] = ws
    out["sex_only_auc"] = sex_only_auc

    # ---- 2. Can the voice predict sex? -----------------------------------------
    Xv = X.drop(columns=["gender"])
    sex_rec = X["gender"].to_numpy().astype(int)

    def build_sex(_y):
        return Pipeline(pvp.preprocessing_steps(cfg, 0) + [("clf", pvp.make_enet_logreg(C=0.1))])

    s_sex = grouped_oof(build_sex, Xv, sex_rec, groups)
    agg = pvp.aggregate_by_subject(s_sex, groups, sex_rec, "mean")
    voice_sex_auc = roc_auc_score(agg.y, agg.score)
    voice_sex_acc = float(((agg.score >= 0.5) == agg.y).mean())
    print(f"\n[2] Voice features (gender column removed) predict speaker sex: "
          f"subject AUC = {voice_sex_auc:.3f}, accuracy = {voice_sex_acc:.3f}")
    out["voice_predicts_sex_auc"], out["voice_predicts_sex_acc"] = voice_sex_auc, voice_sex_acc

    # ---- 3. PD model without the gender column ----------------------------------
    spec = pvp.MODEL_ZOO[model]
    s_nog = grouped_oof(lambda yy: spec.build(cfg, yy, 0), Xv, y, groups)
    s_wg = grouped_oof(lambda yy: spec.build(cfg, yy, 0), X, y, groups)
    a_nog = pvp.aggregate_by_subject(s_nog, groups, y, "mean")
    a_wg = pvp.aggregate_by_subject(s_wg, groups, y, "mean")
    auc_nog, auc_wg = roc_auc_score(a_nog.y, a_nog.score), roc_auc_score(a_wg.y, a_wg.score)
    print(f"\n[3] {model} default params, same folds: subject AUC with gender column = "
          f"{auc_wg:.3f}, without = {auc_nog:.3f}")
    out["auc_with_gender_col"], out["auc_without_gender_col"] = auc_wg, auc_nog

    # ---- 4. One recording vs three -----------------------------------------------
    r0 = rec[(rec.model == model)]
    one = r0.groupby("repeat").apply(lambda g: roc_auc_score(g.y, g.score)).mean()
    first_only = (r0.sort_values("row").groupby(["repeat", "subject_id"]).head(1)
                  .groupby("repeat").apply(lambda g: roc_auc_score(g.y, g.score)).mean())
    three = late.set_index("model").loc[model, "roc_auc_mean"]
    print(f"\n[4] AUC from one recording (all recordings scored separately) = {one:.3f}; "
          f"first recording only = {first_only:.3f}; three recordings, soft voting = {three:.3f}")
    out["auc_one_recording"], out["auc_first_recording"], out["auc_three_soft_vote"] = one, first_only, three

    # ---- 5. PPV / NPV at realistic prevalence ----------------------------------------
    sm = summary[(summary.model == model) & (summary.level == "subject_mean")].iloc[0]
    se, sp = sm.sensitivity_mean, sm.specificity_mean
    rows = []
    for prev in [0.01, 0.05, 0.20, 188 / 252]:
        ppv = se * prev / (se * prev + (1 - sp) * (1 - prev))
        npv = sp * (1 - prev) / (sp * (1 - prev) + (1 - se) * prev)
        rows.append({"prevalence": prev, "PPV": ppv, "NPV": npv,
                     "false_alarms_per_true_case": (1 - sp) * (1 - prev) / (se * prev)})
    ppv = pd.DataFrame(rows)
    print(f"\n[5] Using sensitivity={se:.3f}, specificity={sp:.3f}:\n", ppv.round(3).to_string(index=False))
    out["ppv_table"] = ppv

    pd.Series({k: v for k, v in out.items() if np.isscalar(v)}).to_csv(res / "shortcut_checks.csv")
    ws.to_csv(res / "within_sex_performance.csv")
    ppv.to_csv(res / "ppv_by_prevalence.csv", index=False)


if __name__ == "__main__":
    main()
