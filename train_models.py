"""Train all models. Run once:  python train_models.py"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_utils import CAT, MODEL_DIR, NUM, RACE, TARGETS, load_clean

SEED = 42
MODEL_DIR.mkdir(exist_ok=True)


def prep(use_race: bool, scale: bool):
    cats = CAT + (RACE if use_race else [])
    return ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cats)])


def candidates(kind, use_race):
    if kind == "reg":
        return {"Ridge": Pipeline([("p", prep(use_race, True)), ("m", Ridge(alpha=1.0))])}
    return {"LogisticRegression": Pipeline([("p", prep(use_race, True)), ("m", LogisticRegression(max_iter=2000))])}


def main():
    df = load_clean()
    print("rows:", len(df), "| 2y recid rate:", round(df.recid_2y.mean(), 3), "| violent rate:", round(df.violent_2y.mean(), 3))
    train_idx, test_idx = train_test_split(df.index, test_size=0.25, random_state=SEED, stratify=df["recid_2y"])
    tr, te = df.loc[train_idx], df.loc[test_idx].copy()
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    report, importances = {}, {}

    # (target, use_race) combos: all 4 without race (used by the app); recid & violent also with race (for fairness comparison)
    jobs = [(t, False) for t in TARGETS] + [("recid", True), ("violent", True)]
    for name, use_race in jobs:
        col, kind = TARGETS[name]
        key = f"{name}{'_race' if use_race else ''}"
        feats = NUM + CAT + (RACE if use_race else [])
        scoring = {"clf": "roc_auc", "multi": "f1_macro", "reg": "r2"}[kind]
        best, best_score, scores = None, -9, {}
        for mname, pipe in candidates("reg" if kind == "reg" else "clf", use_race).items():
            s = cross_val_score(pipe, tr[feats], tr[col], cv=cv if kind != "reg" else 5, scoring=scoring).mean()
            scores[mname] = round(float(s), 4)
            if s > best_score:
                best, best_score, best_name = pipe, s, mname
        best.fit(tr[feats], tr[col])
        r = {"best_model": best_name, "cv_scores": scores, "metric": scoring}
        if kind == "clf":
            oof = cross_val_predict(best, tr[feats], tr[col], cv=cv, method="predict_proba")[:, 1]
            ths = np.linspace(0.05, 0.95, 91)
            bal = [(((oof >= t) & (tr[col] == 1)).sum() / (tr[col] == 1).sum() + ((oof < t) & (tr[col] == 0)).sum() / (tr[col] == 0).sum()) / 2 for t in ths]
            thr = float(ths[int(np.argmax(bal))])          # threshold chosen on training data only
            p = best.predict_proba(te[feats])[:, 1]
            r.update(threshold=thr, auc=float(roc_auc_score(te[col], p)),
                     accuracy=float(accuracy_score(te[col], p >= thr)), f1=float(f1_score(te[col], p >= thr)),
                     base_rate=float(te[col].mean()))
            te[f"{key}_prob"] = p
            te[f"{key}_pred"] = (p >= thr).astype(int)
        elif kind == "multi":
            pred = best.predict(te[feats])
            r.update(accuracy=float(accuracy_score(te[col], pred)), f1_macro=float(f1_score(te[col], pred, average="macro")))
            te[f"{key}_pred"] = pred
        else:
            pred = best.predict(te[feats])
            r.update(r2=float(r2_score(te[col], pred)), mae=float(mean_absolute_error(te[col], pred)))
            te[f"{key}_pred"] = pred
        imp = permutation_importance(best, te[feats], te[col], n_repeats=5, random_state=SEED,
                                     scoring={"clf": "roc_auc", "multi": "f1_macro", "reg": "r2"}[kind] if kind != "multi" else "accuracy")
        importances[key] = dict(sorted(zip(feats, map(float, imp.importances_mean)), key=lambda x: -x[1]))
        joblib.dump({"model": best, "features": feats, "kind": kind, "threshold": r.get("threshold", 0.5)}, MODEL_DIR / f"{key}.joblib")
        report[key] = r
        print(key, best_name, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)})

    # Baseline: how well does COMPAS itself predict the same outcomes? (decile >= 5 = Medium/High)
    te["compas_pred"] = (te["decile_score"] >= 5).astype(int)
    te["compas_violent_pred"] = (te["v_decile_score"] >= 5).astype(int)
    report["compas_baseline"] = {
        "recid_auc": float(roc_auc_score(te.recid_2y, te.decile_score)),
        "recid_accuracy": float(accuracy_score(te.recid_2y, te.compas_pred)),
        "violent_auc": float(roc_auc_score(te.violent_2y, te.v_decile_score)),
        "violent_accuracy": float(accuracy_score(te.violent_2y, te.compas_violent_pred))}
    print("COMPAS baseline", report["compas_baseline"])
    te.to_csv(MODEL_DIR / "test_predictions.csv", index=False)
    json.dump({"report": report, "importances": importances, "n_train": len(tr), "n_test": len(te)},
              open(MODEL_DIR / "report.json", "w"), indent=2)
    print("Saved models to", MODEL_DIR)


if __name__ == "__main__":
    main()
