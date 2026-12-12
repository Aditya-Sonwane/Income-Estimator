import json
import warnings

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split

from src.model import (FEATURES, HIGH_CUT, LOW_CUT, METRICS_PATH, MODEL_PATH, MODEL_VERSION, NUMERIC,
                       TARGET, build_model, load_data, risk_band)

SEED = 42
GRID = {"tree__max_depth": [4, 6, 8, 10, 12, None], "tree__min_samples_leaf": [1, 10, 30, 60],
        "tree__ccp_alpha": [0.0, 0.0002, 0.0005, 0.001]}
TOLERANCE = 0.002   # among settings this close to the best CV AUC, take the least-fitted tree


def main():
    warnings.filterwarnings("ignore")
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scoring = {"acc": "accuracy", "auc": "roc_auc"}

    reference = {"Always answer 'under $50K'": None, "Unrestricted tree": build_model()}
    comparison = {}
    for name, m in reference.items():
        est = DummyClassifier(strategy="most_frequent") if m is None else m
        r = cross_validate(est, X_tr if m is not None else X_tr[NUMERIC], y_tr, cv=cv, scoring=scoring,
                           return_train_score=True, n_jobs=-1)
        comparison[name] = {"cv_accuracy": float(r["test_acc"].mean()), "cv_auc": float(r["test_auc"].mean()),
                            "train_accuracy": float(r["train_acc"].mean())}
        print(name, {k: round(v, 3) for k, v in comparison[name].items()})

    gs = GridSearchCV(build_model(), GRID, cv=cv, scoring=scoring, refit=False,
                      return_train_score=True, n_jobs=-1).fit(X_tr, y_tr)
    res = gs.cv_results_
    best_auc = res["mean_test_auc"].max()
    ok = [i for i in range(len(res["params"])) if res["mean_test_auc"][i] >= best_auc - TOLERANCE]
    i = min(ok, key=lambda j: res["mean_train_auc"][j])
    params = {k.split("__")[1]: v for k, v in res["params"][i].items()}
    print("selected", params, "CV AUC", round(res["mean_test_auc"][i], 4),
          "train AUC", round(res["mean_train_auc"][i], 4))

    best = build_model(**params).fit(X_tr, y_tr)
    p_te, p_tr = best.predict_proba(X_te)[:, 1], best.predict_proba(X_tr)[:, 1]
    bands = np.array([risk_band(v) for v in p_te])
    band_table = {b: {"share_of_people": float((bands == b).mean()),
                      "actual_rate": float(y_te[bands == b].mean())} for b in ("lower", "moderate", "higher")}
    test = {"accuracy": float(accuracy_score(y_te, p_te >= 0.5)), "auc": float(roc_auc_score(y_te, p_te)),
            "majority_accuracy": float(1 - y_te.mean()),
            "train_accuracy": float(accuracy_score(y_tr, p_tr >= 0.5)), "train_auc": float(roc_auc_score(y_tr, p_tr)),
            "leaves": int(best.named_steps["tree"].get_n_leaves()), "depth": int(best.named_steps["tree"].get_depth())}
    print(test, band_table)

    final = build_model(**params).fit(X, y)   # refit on all rows for the app
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({
        "version": MODEL_VERSION, "params": params, "comparison": comparison,
        "cv_auc": float(res["mean_test_auc"][i]), "cv_accuracy": float(res["mean_test_acc"][i]),
        "cv_train_accuracy": float(res["mean_train_acc"][i]), "test": test, "bands": band_table,
        "rows": len(df), "test_rows": len(X_te), "rate": float(y.mean()),
        "thresholds": {"low": LOW_CUT, "high": HIGH_CUT},
        "feature_stats": {c: {"min": float(X[c].min()), "max": float(X[c].max()), "median": float(X[c].median())}
                          for c in NUMERIC}}, indent=2))


if __name__ == "__main__":
    main()
