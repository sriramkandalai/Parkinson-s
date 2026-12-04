# Hearing Parkinson's, Not the Person

**Can an AI detect Parkinson's disease from a sustained "aaah" when it isn't allowed to cheat?**

Close to 90% of people with Parkinson's disease (PD) develop voice problems, so a short voice recording is an attractive, cheap screening signal. But voice datasets usually contain several recordings per person, and models evaluated the usual way can score highly by *recognizing the speaker* instead of the disease. This project builds a PD voice classifier that is always graded on people it has never heard, then deliberately tests three shortcuts a model could take:

1. **Who you are:** the same person's recordings appear in both training and testing.
2. **Your sex:** in this dataset the healthy group is 64% women and the PD group is 57% men.
3. **What it peeked at:** features are chosen using the people the model is later tested on.

## Key results

All numbers are **subject-level** (one decision per person, averaging their 3 recordings) and come from nested, person-grouped 5-fold cross-validation repeated 3 times.

| Model | ROC-AUC (mean ± sd) | Sensitivity | Specificity | F1 |
| --- | --- | --- | --- | --- |
| **LightGBM** | **0.871 ± 0.021** | 0.810 | 0.771 | 0.858 |
| XGBoost | 0.860 ± 0.015 | 0.775 | 0.755 | 0.834 |
| Random forest | 0.856 ± 0.010 | 0.789 | 0.729 | 0.839 |
| Elastic-net logistic regression | 0.855 ± 0.012 | 0.810 | 0.698 | 0.847 |
| SVM (RBF kernel) | 0.841 ± 0.015 | 0.780 | 0.750 | 0.837 |

Best model: LightGBM, 95% bootstrap CI for AUC 0.84–0.93 (resampling people, repeat 1). All five model families land within 0.84–0.87, so the ceiling is the data, not the algorithm.

**What cheating does to the score** (`results/leakage_audit.csv`, LightGBM with default settings):

| Evaluation | Subject-level AUC |
| --- | --- |
| Honest: each person's recordings kept on one side of every split | 0.88 |
| Leaky: recordings split independently, so the same person is in train and test | **0.99** |
| Leaky: features selected on the full dataset before cross-validation | 0.90 |

**Is the model just guessing sex?** (`results/shortcut_checks.txt`)

- Sex alone predicts PD only weakly: AUC 0.60.
- The voice features reveal sex almost perfectly (AUC 0.95 with the `gender` column removed), so deleting that column does not hide sex from the model.
- Tested within each sex, the model still works: AUC 0.85 for men and 0.88 for women.
- Errors are not equal: it wrongly flags 35% of healthy men vs 16% of healthy women (only 23 healthy men in the data).

**Other findings**

- Averaging a person's 3 recordings beats using 1: AUC 0.85 → 0.87.
- Averaging features per person before training (early fusion) gives the same result as averaging predictions (LightGBM AUC 0.870).
- **Real-world reality check:** about 1% of people over 60 have PD. At that prevalence, with 81% sensitivity and 77% specificity, only about 1 positive flag in 30 would be a true case (PPV 3.4%). If 1 in 5 people tested had PD, about half the flags would be real. The model is a "get checked" signal, never a diagnosis.

## How the pipeline works

`pd_voice_pipeline.py` implements every step inside a scikit-learn `Pipeline` that is refitted on each training fold, so nothing about the test people leaks in.

1. **Subject ID mapping.** Each of the 756 rows is mapped to its person (IDs 1–252); every split is made by person and checked automatically (the run stops if anyone appears in both train and test).
2. **Group-aware cross-validation.** `StratifiedGroupKFold` (5 folds × 3 repeats) outside, a second grouped 3-fold loop inside for hyper-parameter tuning and threshold selection. `GroupKFold` and leave-one-subject-out are available via `--cv`.
3. **Dimensionality reduction, inside the folds.** Near-zero-variance filter → Spearman correlation filter (|r| > 0.95; 753 → about 410 features) → quantile scaling → embedded selection (elastic-net coefficients or tree importances).
4. **Models.** Elastic-net logistic regression, RBF SVM, random forest, XGBoost and LightGBM, with class weights for the 3:1 imbalance.
5. **Thresholds.** Chosen by Youden's J on inner out-of-fold predictions from training people only.
6. **Subject-level aggregation.** Soft voting (mean probability), median, mean log-odds and majority vote.
7. **Evaluation.** ROC-AUC, PR-AUC, sensitivity, specificity, F1, balanced accuracy and MCC, with subject-level bootstrap confidence intervals.
8. **Final model.** The best model is retrained on all 252 people and saved with its thresholds.

`shortcut_checks.py` runs the sex-shortcut tests, the 1-vs-3 recording comparison and the prevalence (PPV) analysis on the pipeline's outputs.

## Repository layout

```
pd_voice_pipeline.py      full pipeline: CV, feature selection, models, metrics, final model
shortcut_checks.py        sex-shortcut tests, 1 vs 3 recordings, real-world PPV
requirements.txt          exact library versions used
data/
  parkinsons_speech.xlsx  UCI dataset 470 (756 recordings x 755 columns)
results/
  final_model.joblib      trained LightGBM pipeline + thresholds
  cv_summary.csv          all models, all aggregation levels, mean and sd over repeats
  leakage_audit.csv       honest vs leaky evaluation
  shortcut_checks.txt     sex-shortcut, 1-vs-3 recordings and PPV results
  roc_subject_level.png   subject-level ROC curves
  feature_stability.png   features selected most often across folds
  ...                     out-of-fold predictions, fold parameters, run log
```

## Quick start

```bash
pip install -r requirements.txt

# Rebuild everything (about 20 minutes on 2 CPU cores)
python pd_voice_pipeline.py --data data/parkinsons_speech.xlsx --out results
python shortcut_checks.py --data data/parkinsons_speech.xlsx --results results

# Faster runs
python pd_voice_pipeline.py --data data/parkinsons_speech.xlsx --models lightgbm --repeats 1 --no-early-fusion
```

Use the saved model on new recordings (same 753 feature columns plus an `id` column; any number of recordings per person):

```python
import joblib
import pandas as pd
from pd_voice_pipeline import predict_subjects

bundle = joblib.load("results/final_model.joblib")
new = pd.read_excel("data/parkinsons_speech.xlsx").drop(columns="class").head(9)
print(predict_subjects(bundle, new))   # one row per person: pd_score, prediction
```

## Data

[Parkinson's Disease Classification](https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification), UCI Machine Learning Repository, dataset 470. Collected at the Department of Neurology, Cerrahpaşa Faculty of Medicine, Istanbul University: 188 people with PD (107 men, 81 women, ages 33–87) and 64 healthy controls (23 men, 41 women, ages 41–82), each recording the sustained vowel /a/ three times. Released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

> Sakar, C., Serbes, G., Gunduz, A., Nizam, H., & Sakar, B. (2018). Parkinson's Disease Classification [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MS4X

## Limitations

- One hospital, one language and one recording setup; results may not carry over to phone recordings or other populations.
- Participants were already diagnosed, so this shows detection of known PD, not early detection.
- Age is not in the file (the PD group is about 4 years older on average), so age cannot be checked as a shortcut.
- Only 64 healthy controls (23 men), so estimates, especially for men, are uncertain.
- This is a research project, not a medical device, and must not be used to diagnose anyone.

## References

- Moya-Galé, G., & Levy, E. S. (2019). [Parkinson's disease-associated dysarthria: prevalence, impact and management strategies](https://www.dovepress.com/parkinsons-disease-associated-dysarthria-prevalence-impact-and-managem-peer-reviewed-article-JPRLS). *Research and Reviews in Parkinsonism*, 9.
- Saeb, S., et al. (2017). [The need to approximate the use-case in clinical machine learning](https://www.biorxiv.org/content/10.1101/059774v1). *GigaScience*.
- Tysnes, O.-B., & Storstein, A. (2017). [Epidemiology of Parkinson's disease](https://link.springer.com/10.1007/s00702-017-1686-y). *Journal of Neural Transmission*.
