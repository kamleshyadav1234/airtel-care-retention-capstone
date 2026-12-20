import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def main():
    os.makedirs("outputs", exist_ok=True)

    # Read in file order (by subscriber_id) and do not sort or shuffle
    df = pd.read_csv("outputs/subscriber_features.csv", keep_default_na=False)

    # Fill empty tickets_90d and high_priority_tickets with 0 before anything else
    df["tickets_90d"] = pd.to_numeric(df["tickets_90d"], errors="coerce").fillna(0.0)
    df["high_priority_tickets"] = pd.to_numeric(df["high_priority_tickets"], errors="coerce").fillna(0.0)

    numeric_candidates = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "tickets_90d",
        "avg_resolution_hours",
        "high_priority_tickets",
        "usage_change_pct",
        "usage_3m_avg_gb",
    ]
    for col in numeric_candidates:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    y = pd.to_numeric(df["churned"], errors="raise").astype(int).to_numpy()
    candidates = numeric_candidates + ["line", "contract"]

    # Encoding happens before the split
    X = pd.get_dummies(df[candidates], columns=["line", "contract"], drop_first=True).astype(float)

    # 1. Split and baseline
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    lazy_preds = np.zeros_like(y_test)
    split_baseline = {
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "train_churners": int(np.sum(y_train)),
        "test_churners": int(np.sum(y_test)),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_preds)), 4),
        "lazy_recall": round(float(recall_score(y_test, lazy_preds, zero_division=0)), 4),
    }

    # 2. Hunt for leakage (11 columns on all 2,388 rows)
    scan_df = df[numeric_candidates].copy()
    scan_df["avg_resolution_hours"] = scan_df["avg_resolution_hours"].fillna(
        scan_df["avg_resolution_hours"].median()
    )
    scan_df["retention_offer_declined"] = pd.to_numeric(df["retention_offer_declined"], errors="raise").astype(float)
    scan_df["cancellation_reason"] = (df["cancellation_reason"].str.strip() != "").astype(float)

    leak_rows = []
    for col in scan_df.columns:
        auc = float(roc_auc_score(y, scan_df[col].to_numpy()))
        dir_free_auc = max(auc, 1.0 - auc)
        leak_rows.append({
            "feature": col,
            "single_feature_auc": round(dir_free_auc, 4),
            "flagged": bool(dir_free_auc >= 0.90),
        })
    pd.DataFrame(leak_rows).to_csv("outputs/leakage_scan.csv", index=False)

    # Leakage model comparison (clean vs with_leaks)
    leak_cols_df = pd.DataFrame({
        "retention_offer_declined": scan_df["retention_offer_declined"],
        "cancellation_reason": scan_df["cancellation_reason"],
    }, index=X.index)
    X_with_leaks = pd.concat([X, leak_cols_df], axis=1)
    X_train_leak, X_test_leak, _, _ = train_test_split(
        X_with_leaks, y, test_size=0.2, random_state=42, stratify=y
    )

    leak_comp_rows = []
    for variant, Xtr, Xte in [("clean", X_train, X_test), ("with_leaks", X_train_leak, X_test_leak)]:
        pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(random_state=42, max_iter=1000),
        )
        pipe.fit(Xtr, y_train)
        probs = pipe.predict_proba(Xte)[:, 1]
        test_auc = float(roc_auc_score(y_test, probs))
        coefs = np.abs(pipe.named_steps["logisticregression"].coef_[0])
        largest = float(np.max(coefs))
        others = np.delete(coefs, np.argmax(coefs))
        med_other = float(np.median(others))
        leak_comp_rows.append({
            "variant": variant,
            "test_auc": round(test_auc, 4),
            "largest_abs_coefficient": round(largest, 4),
            "median_abs_other_coefficients": round(med_other, 4),
        })
    pd.DataFrame(leak_comp_rows).to_csv("outputs/leakage_model_comparison.csv", index=False)

    # 3. Compare 16 model families with 5-fold StratifiedKFold CV
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    models = [
        ("lr", LogisticRegression(random_state=42, max_iter=1000)),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=42)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=42)),
        ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=42)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=42)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=42)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("gb_lr0.1", GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42)),
        ("gb_lr0.5", GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=42)),
    ]

    comp_rows = []
    for name, clf in models:
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)
        res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        f1_mean = float(np.mean(res["test_f1"]))
        f1_std = float(np.std(res["test_f1"], ddof=1))
        auc_mean = float(np.mean(res["test_roc_auc"]))
        auc_std = float(np.std(res["test_roc_auc"], ddof=1))
        acc_mean = float(np.mean(res["test_accuracy"]))
        tr_acc_mean = float(np.mean(res["train_accuracy"]))
        fit_sec_mean = float(np.mean(res["fit_time"]))

        comp_rows.append({
            "model": name,
            "cv_f1_mean": round(f1_mean, 4),
            "cv_f1_std": round(f1_std, 4),
            "cv_auc_mean": round(auc_mean, 4),
            "cv_auc_std": round(auc_std, 4),
            "cv_auc_low": round(auc_mean - 2 * auc_std, 4),
            "cv_auc_high": round(auc_mean + 2 * auc_std, 4),
            "cv_accuracy_mean": round(acc_mean, 4),
            "train_accuracy_mean": round(tr_acc_mean, 4),
            "fit_seconds_mean": round(fit_sec_mean, 4),
        })
    pd.DataFrame(comp_rows).to_csv("outputs/model_comparison.csv", index=False)

    # 4. Handle imbalance three ways
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(imputer.fit_transform(X_train))
    X_test_scaled = scaler.transform(imputer.transform(X_test))

    imbalance_rows = []

    # (a) none
    lr_none = LogisticRegression(random_state=42, max_iter=1000)
    lr_none.fit(X_train_scaled, y_train)
    probs_none = lr_none.predict_proba(X_test_scaled)[:, 1]
    preds_none = (probs_none >= 0.5).astype(int)
    imbalance_rows.append({
        "strategy": "none",
        "accuracy": round(float(accuracy_score(y_test, preds_none)), 4),
        "precision": round(float(precision_score(y_test, preds_none, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds_none, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, preds_none, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs_none)), 4),
    })

    # (b) class_weight_balanced
    lr_bal = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)
    lr_bal.fit(X_train_scaled, y_train)
    probs_bal = lr_bal.predict_proba(X_test_scaled)[:, 1]
    preds_bal = (probs_bal >= 0.5).astype(int)
    imbalance_rows.append({
        "strategy": "class_weight_balanced",
        "accuracy": round(float(accuracy_score(y_test, preds_bal)), 4),
        "precision": round(float(precision_score(y_test, preds_bal, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds_bal, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, preds_bal, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs_bal)), 4),
    })

    # (c) SMOTE on scaled training rows only
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train_scaled, y_train)
    split_baseline["smote_train_rows"] = int(len(y_train_sm))
    split_baseline["smote_train_churners"] = int(np.sum(y_train_sm))

    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split_baseline, f, indent=2)

    lr_sm = LogisticRegression(random_state=42, max_iter=1000)
    lr_sm.fit(X_train_sm, y_train_sm)
    probs_sm = lr_sm.predict_proba(X_test_scaled)[:, 1]
    preds_sm = (probs_sm >= 0.5).astype(int)
    imbalance_rows.append({
        "strategy": "smote",
        "accuracy": round(float(accuracy_score(y_test, preds_sm)), 4),
        "precision": round(float(precision_score(y_test, preds_sm, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds_sm, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, preds_sm, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs_sm)), 4),
    })
    pd.DataFrame(imbalance_rows).to_csv("outputs/imbalance_comparison.csv", index=False)

    # 5. Choose threshold by money (0.10 to 0.70, step 0.05)
    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(13)]
    thresh_rows = []
    for t in thresholds:
        preds = (probs_none >= t).astype(int)
        tp = int(np.sum((preds == 1) & (y_test == 1)))
        fp = int(np.sum((preds == 1) & (y_test == 0)))
        fn = int(np.sum((preds == 0) & (y_test == 1)))
        prec = float(precision_score(y_test, preds, zero_division=0))
        rec = float(recall_score(y_test, preds, zero_division=0))
        f1 = float(f1_score(y_test, preds, zero_division=0))
        net_val = round(tp * 0.35 * 4800.0 - (tp + fp) * 500.0, 2)
        thresh_rows.append({
            "threshold": t,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "net_value_inr": net_val,
        })
    thresh_df = pd.DataFrame(thresh_rows)
    thresh_df.to_csv("outputs/threshold_table.csv", index=False)

    best_val_idx = int(thresh_df["net_value_inr"].idxmax())
    chosen_t = float(thresh_df.loc[best_val_idx, "threshold"])
    chosen_val = float(thresh_df.loc[best_val_idx, "net_value_inr"])

    max_f1 = float(thresh_df["f1"].max())
    f1_opt_row = thresh_df[np.isclose(thresh_df["f1"], max_f1, atol=1e-9)].iloc[0]
    f1_opt_t = float(f1_opt_row["threshold"])
    f1_opt_val = float(f1_opt_row["net_value_inr"])

    chosen_out = {
        "threshold": chosen_t,
        "net_value_inr": chosen_val,
        "f1_optimal_threshold": f1_opt_t,
        "net_value_at_f1_optimal_inr": f1_opt_val,
    }
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen_out, f, indent=2)

    # 6. Read model coefficients and score everyone out-of-fold
    coef_df = pd.DataFrame({
        "feature": list(X.columns),
        "coefficient": [round(float(c), 4) for c in lr_none.coef_[0]],
    })
    coef_df.to_csv("outputs/lr_coefficients.csv", index=False)

    full_pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(random_state=42, max_iter=1000),
    )
    oof_probs = cross_val_predict(full_pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    oof_probs_rounded = np.round(oof_probs, 4)

    def get_band(p):
        if p >= chosen_t:
            return "High"
        if p >= chosen_t / 2.0:
            return "Medium"
        return "Low"

    bands = [get_band(p) for p in oof_probs_rounded]
    scores_df = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": oof_probs_rounded,
        "risk_band": bands,
    })
    scores_df.to_csv("outputs/churn_scores.csv", index=False)

    rows_per_band = {}
    churn_rate_per_band = {}
    for b in ["High", "Medium", "Low"]:
        mask = scores_df["risk_band"] == b
        rows_per_band[b] = int(mask.sum())
        churn_rate_per_band[b] = round(float(y[mask].mean()), 4) if mask.sum() > 0 else 0.0

    summary_out = {
        "oof_roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
        "threshold": chosen_t,
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)

    print("Part D modeling complete.")


if __name__ == "__main__":
    main()
