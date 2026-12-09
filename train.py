"""Train, compare and select the fraud model; write submission files + metrics.

Run:  python train.py
Outputs:
  models/fraud_model.joblib   – {"pipeline", "threshold", "model_name", ...}
  reports/metrics.json        – CV + hold-out metrics of every candidate
  submission_track2.csv / predictions.csv – Transaction_ID, Is_Fraud
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, average_precision_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from fraud_core import (CATEGORICAL, ID_COL, NUMERIC, TARGET, build_preprocessor, clean)  # noqa: E402

SEED = 42
FEATURES = NUMERIC + CATEGORICAL


def candidates(pos_weight: float):
    pre = build_preprocessor
    return {
        "LogReg (class_weight=balanced)": ImbPipeline([
            ("pre", pre()), ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0))]),
        "LogReg + SMOTE": ImbPipeline([
            ("pre", pre()), ("smote", SMOTE(random_state=SEED)),
            ("clf", LogisticRegression(max_iter=2000))]),
        "RandomForest (balanced)": ImbPipeline([
            ("pre", pre()), ("clf", RandomForestClassifier(
                n_estimators=400, min_samples_leaf=2, class_weight="balanced_subsample",
                random_state=SEED, n_jobs=-1))]),
        "RandomForest + SMOTE": ImbPipeline([
            ("pre", pre()), ("smote", SMOTE(random_state=SEED)),
            ("clf", RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                           random_state=SEED, n_jobs=-1))]),
        "XGBoost (scale_pos_weight)": ImbPipeline([
            ("pre", pre()), ("clf", XGBClassifier(
                n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9,
                colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss",
                random_state=SEED, n_jobs=-1))]),
        "LightGBM (balanced)": ImbPipeline([
            ("pre", pre()), ("clf", LGBMClassifier(
                n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                class_weight="balanced", random_state=SEED, verbose=-1))]),
    }


def metrics(y, proba, thr):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": round(float(thr), 3),
            "f1": f1_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "accuracy": accuracy_score(y, pred),
            "roc_auc": roc_auc_score(y, proba), "pr_auc": average_precision_score(y, proba),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


def best_threshold(y, proba):
    grid = np.arange(0.10, 0.91, 0.01)
    f1s = np.array([f1_score(y, (proba >= t).astype(int)) for t in grid])
    # middle of the plateau of best F1 -> most robust cut-off (not the grid edge)
    best = grid[np.isclose(f1s, f1s.max())]
    return float(np.round(np.median(best), 2))


def main():
    raw = pd.read_csv(ROOT / "data/iraq_fraud_train.csv")
    test_raw = pd.read_csv(ROOT / "data/iraq_fraud_test.csv")
    train = clean(raw, drop_duplicates=True)
    test = clean(test_raw)
    print(f"train rows: {len(raw)} -> {len(train)} after de-dup | fraud rate {train[TARGET].mean():.3f}")

    X, y = train[FEATURES], train[TARGET].astype(int).values
    # Hold-out split (stratified) to report honest metrics; CV on the training part for model/threshold selection
    X_tr, X_ho, y_tr, y_ho = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    results = {}
    for name, pipe in candidates(pos_weight).items():
        oof = cross_val_predict(pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        thr = best_threshold(y_tr, oof)
        cv_m = metrics(y_tr, oof, thr)
        pipe.fit(X_tr, y_tr)
        ho_m = metrics(y_ho, pipe.predict_proba(X_ho)[:, 1], thr)
        results[name] = {"cv": cv_m, "holdout": ho_m}
        print(f"{name:32s} CV F1={cv_m['f1']:.3f} (thr {thr:.2f}) | hold-out F1={ho_m['f1']:.3f} "
              f"P={ho_m['precision']:.3f} R={ho_m['recall']:.3f} AUC={ho_m['roc_auc']:.3f}")

    # select by mean of CV F1 and hold-out F1, tie-break on hold-out precision then CV PR-AUC
    best = max(results, key=lambda k: (round((results[k]["cv"]["f1"] + results[k]["holdout"]["f1"]) / 2, 3),
                                       results[k]["holdout"]["precision"], results[k]["cv"]["pr_auc"]))
    thr = results[best]["cv"]["threshold"]
    print(f"\nBest model: {best} (threshold {thr})")

    # Refit the chosen model on ALL cleaned training data
    final = candidates((y == 0).sum() / (y == 1).sum())[best]
    final.fit(X, y)

    # Feature importance (for the UI)
    pre = final.named_steps["pre"]
    names = list(pre.get_feature_names_out())
    clf = final.named_steps["clf"]
    imp = getattr(clf, "feature_importances_", None)
    if imp is None:
        imp = np.abs(clf.coef_[0])
    importance = sorted(zip(names, map(float, imp)), key=lambda t: -t[1])

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"pipeline": final, "threshold": thr, "model_name": best,
                 "features": FEATURES, "feature_importance": importance},
                ROOT / "models/fraud_model.joblib")

    proba = final.predict_proba(test[FEATURES])[:, 1]
    sub = pd.DataFrame({ID_COL: test_raw[ID_COL], TARGET: (proba >= thr).astype(int)})
    sub.to_csv(ROOT / "submission_track2.csv", index=False)
    sub.to_csv(ROOT / "predictions.csv", index=False)
    print(f"test predictions: {len(sub)} rows, {sub[TARGET].sum()} flagged as fraud")

    (ROOT / "reports").mkdir(exist_ok=True)
    json.dump({"best_model": best, "threshold": thr, "n_train_raw": len(raw),
               "n_train_clean": len(train), "fraud_rate": float(train[TARGET].mean()),
               "n_test": len(sub), "n_test_flagged": int(sub[TARGET].sum()),
               "results": results, "feature_importance": importance[:20]},
              open(ROOT / "reports/metrics.json", "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
