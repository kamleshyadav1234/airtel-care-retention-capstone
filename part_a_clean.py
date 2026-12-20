import csv
import hashlib
import json
import os
import random
import re
from collections import Counter

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import MISSING_TOKENS, SCHEMA, safe_float, safe_int, validate_record


def is_missing_str(s):
    return str(s).strip() in MISSING_TOKENS


def audit_subscribers(raw_df, valid_plans):
    rows = len(raw_df)
    exact_dups = int(raw_df.duplicated(keep="first").sum())
    after_exact = raw_df.drop_duplicates(keep="first")
    key_dups = int(after_exact.duplicated(subset=["subscriber_id"], keep="last").sum())

    missing_tenure = int(raw_df["tenure_months"].apply(is_missing_str).sum())
    missing_charges = int(raw_df["monthly_charges_inr"].apply(is_missing_str).sum())
    missing_calls = int(raw_df["support_calls_30d"].apply(is_missing_str).sum())
    missing_plan = int(raw_df["plan_id"].apply(is_missing_str).sum())

    contract_distinct = int(raw_df["contract"].nunique())
    city_distinct = int(raw_df["city"].nunique())

    tenure_oor = 0
    charges_nonpos = 0
    billing_mismatch = 0

    for _, r in raw_df.iterrows():
        t_str = r["tenure_months"].strip()
        c_str = r["monthly_charges_inr"].strip()
        b_str = r["total_billed_inr"].strip()

        t_val = safe_int(t_str) if t_str not in MISSING_TOKENS else None
        c_val = safe_float(c_str) if c_str not in MISSING_TOKENS else None
        b_val = safe_float(b_str) if b_str not in MISSING_TOKENS else None

        if t_val is not None and (t_val < 1 or t_val > 72):
            tenure_oor += 1
        if c_val is not None and c_val <= 0:
            charges_nonpos += 1

        if (
            t_val is not None
            and 1 <= t_val <= 72
            and c_val is not None
            and c_val > 0
            and b_val is not None
        ):
            if abs(b_val - (t_val * c_val)) > 1e-6:
                billing_mismatch += 1

    parsed_dates = pd.to_datetime(raw_df["signup_date"].str.strip(), format="%Y-%m-%d", errors="coerce")
    unparseable_dates = int(parsed_dates.isna().sum())

    unknown_plan = int(
        raw_df["plan_id"]
        .apply(lambda x: x.strip() not in MISSING_TOKENS and x.strip() not in valid_plans)
        .sum()
    )

    checks = [
        ("rows", rows),
        ("exact_duplicate_rows", exact_dups),
        ("key_duplicate_rows_after_exact", key_dups),
        ("missing_tenure_months", missing_tenure),
        ("missing_monthly_charges_inr", missing_charges),
        ("missing_support_calls_30d", missing_calls),
        ("missing_plan_id", missing_plan),
        ("contract_distinct_raw", contract_distinct),
        ("city_distinct_raw", city_distinct),
        ("tenure_out_of_range", tenure_oor),
        ("monthly_charges_not_positive", charges_nonpos),
        ("billing_total_mismatch", billing_mismatch),
        ("unparseable_signup_date", unparseable_dates),
        ("unknown_plan_id", unknown_plan),
    ]
    pd.DataFrame(checks, columns=["check", "value"]).to_csv("outputs/audit_report.csv", index=False)


def run_validation(records, stage):
    pair_counts = Counter()
    rows_with_violation = 0
    for rec in records:
        v = validate_record(rec, SCHEMA)
        if v:
            rows_with_violation += 1
            for field, rule in v:
                pair_counts[(field, rule)] += 1

    out_rows = []
    for (field, rule), count in sorted(pair_counts.items()):
        out_rows.append({"stage": stage, "field": field, "rule": rule, "violations": count})
    out_rows.append(
        {"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": rows_with_violation}
    )
    return out_rows


def clean_subscribers(raw_df, valid_plans):
    df = raw_df.copy()
    rejected = []

    # 1. Trim every column and collapse repeated inner spaces
    for col in df.columns:
        df[col] = df[col].apply(lambda x: re.sub(r"\s+", " ", str(x).strip()))

    # 2. Turn "", NA, null, None into missing in every column except cancellation_reason
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].apply(lambda x: np.nan if x in MISSING_TOKENS else x)

    # 3. Normalize name, phone, contract, city
    df["name"] = df["name"].apply(lambda x: x.title() if pd.notna(x) else x)
    df["phone"] = df["phone"].apply(lambda x: re.sub(r"\D", "", x)[-10:] if pd.notna(x) else x)

    def norm_contract(c):
        if pd.isna(c):
            return c
        c_low = c.lower().replace(" ", "-")
        if c_low == "mnth-to-month":
            return "month-to-month"
        return c_low

    df["contract"] = df["contract"].apply(norm_contract)
    df["city"] = df["city"].apply(lambda x: x.title() if pd.notna(x) else x)

    # 4. Drop exact duplicate rows (keep first), then keep latest last_updated (tie -> later in file)
    before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_dropped = before_exact - len(df)

    df["_orig_order"] = range(len(df))
    df = df.sort_values(by=["subscriber_id", "last_updated", "_orig_order"], ascending=[True, True, True])
    before_stale = len(df)
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").copy()
    stale_dropped = before_stale - len(df)
    df = df.drop(columns=["_orig_order"])

    # 5. Reject rows whose plan_id is missing or not in plans.csv
    keep_mask = []
    for _, row in df.iterrows():
        pid = row["plan_id"]
        if pd.isna(pid):
            rejected.append({"entity": "subscriber", "record_id": row["subscriber_id"], "reason": "missing_plan_id"})
            keep_mask.append(False)
        elif pid not in valid_plans:
            rejected.append({"entity": "subscriber", "record_id": row["subscriber_id"], "reason": "unknown_plan_id"})
            keep_mask.append(False)
        else:
            keep_mask.append(True)

    rejected_subs_count = sum(1 for k in keep_mask if not k)
    df = df[keep_mask].copy()

    # 6. Convert numeric columns; out-of-range tenure and <=0 charges become missing
    df["tenure_months"] = pd.to_numeric(df["tenure_months"], errors="coerce")
    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = np.nan

    df["monthly_charges_inr"] = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan

    df["support_calls_30d"] = pd.to_numeric(df["support_calls_30d"], errors="coerce")
    df["total_billed_inr"] = pd.to_numeric(df["total_billed_inr"], errors="coerce")
    df["retention_offer_declined"] = pd.to_numeric(df["retention_offer_declined"], errors="coerce").astype(int)
    df["churned"] = pd.to_numeric(df["churned"], errors="coerce").astype(int)

    # 7. Impute medians and record *_imputed flags
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(
        df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    )

    # 8. Parse signup_date
    parsed_dt = pd.to_datetime(df["signup_date"], format="%Y-%m-%d", errors="coerce")
    df["signup_date_invalid"] = parsed_dt.isna()
    df["signup_date"] = parsed_dt.dt.strftime("%Y-%m-%d").fillna("")

    # 9. billing_mismatch evaluated only where neither tenure nor charges were imputed
    neither_imputed = (~df["tenure_months_imputed"]) & (~df["monthly_charges_inr_imputed"])
    expected_total = df["tenure_months"] * df["monthly_charges_inr"]
    df["billing_mismatch"] = neither_imputed & (np.abs(df["total_billed_inr"] - expected_total) > 1e-6)

    # 10. Sort, cast integers, and select exact columns
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    df["tenure_months"] = df["tenure_months"].astype(int)
    df["support_calls_30d"] = df["support_calls_30d"].astype(int)

    # Format monthly_charges_inr cleanly (integer if whole, else float)
    df["monthly_charges_inr"] = df["monthly_charges_inr"].apply(
        lambda x: int(x) if float(x).is_integer() else round(float(x), 2)
    )

    out_cols = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid",
    ]
    df = df[out_cols]

    metrics = {
        "exact_duplicates_dropped": int(exact_dropped),
        "stale_key_duplicates_dropped": int(stale_dropped),
        "rejected_subscribers": int(rejected_subs_count),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
        "subscribers_out": int(len(df)),
    }
    return df, rejected, metrics


def clean_all_sources(raw_df, valid_plans):
    clean_subs, rejected_records, metrics = clean_subscribers(raw_df, valid_plans)
    clean_subs.to_csv("data/clean/subscribers.csv", index=False)
    valid_sub_ids = set(clean_subs["subscriber_id"])

    # Clean tickets
    api = MockTicketAPI()
    tickets_raw, _ = fetch_all(api, per_page=50, sleep=lambda s: None)
    clean_tickets = []
    rejected_tickets_count = 0

    for t in sorted(tickets_raw, key=lambda x: x["ticket_id"]):
        if t["subscriber_id"] not in valid_sub_ids:
            rejected_records.append(
                {"entity": "ticket", "record_id": t["ticket_id"], "reason": "orphan_subscriber"}
            )
            rejected_tickets_count += 1
            continue
        row = dict(t)
        row["created_at"] = pd.to_datetime(row["created_at"]).strftime("%Y-%m-%dT%H:%M:%S")
        row["resolution_hours"] = "" if row["resolution_hours"] is None else row["resolution_hours"]
        clean_tickets.append(row)

    ticket_cols = [
        "ticket_id",
        "subscriber_id",
        "created_at",
        "category",
        "channel",
        "priority",
        "city",
        "agent_id",
        "resolution_hours",
        "text",
    ]
    pd.DataFrame(clean_tickets, columns=ticket_cols).to_csv("data/clean/tickets.csv", index=False)

    # Clean monthly_usage
    usage_df = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)
    keep_usage = []
    rejected_usage_count = 0
    for _, row in usage_df.iterrows():
        if row["subscriber_id"] not in valid_sub_ids:
            rejected_records.append(
                {
                    "entity": "monthly_usage",
                    "record_id": f"{row['subscriber_id']}|{row['month']}",
                    "reason": "orphan_subscriber",
                }
            )
            rejected_usage_count += 1
            continue
        keep_usage.append(row)

    clean_usage_df = pd.DataFrame(keep_usage, columns=["subscriber_id", "month", "data_gb"])
    clean_usage_df.to_csv("data/clean/monthly_usage.csv", index=False)

    pd.DataFrame(rejected_records, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False
    )

    metrics["tickets_out"] = len(clean_tickets)
    metrics["usage_rows_out"] = len(clean_usage_df)
    metrics["rejected_tickets"] = rejected_tickets_count
    metrics["rejected_usage_rows"] = rejected_usage_count

    with open("data/clean/subscribers.csv", "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()

    return clean_subs, metrics, sha256


def run_imputation_experiment(clean_subs):
    unimputed = clean_subs[~clean_subs["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    rng = random.Random(7)
    sample_idx = set(rng.sample(range(len(unimputed)), 200))

    train_df = unimputed.loc[~unimputed.index.isin(sample_idx)]
    test_df = unimputed.loc[unimputed.index.isin(sample_idx)].copy()

    g_mean = train_df["monthly_charges_inr"].mean()
    g_median = train_df["monthly_charges_inr"].median()
    p_medians = train_df.groupby("plan_id")["monthly_charges_inr"].median().to_dict()

    actual = test_df["monthly_charges_inr"].astype(float)
    mae_mean = float(np.mean(np.abs(actual - g_mean)))
    mae_median = float(np.mean(np.abs(actual - g_median)))
    pred_plan = test_df["plan_id"].map(p_medians).astype(float)
    mae_plan = float(np.mean(np.abs(actual - pred_plan)))

    exp_rows = [
        {"strategy": "global_mean", "mae_inr": round(mae_mean, 2)},
        {"strategy": "global_median", "mae_inr": round(mae_median, 2)},
        {"strategy": "plan_median", "mae_inr": round(mae_plan, 2)},
    ]
    pd.DataFrame(exp_rows).to_csv("outputs/imputation_experiment.csv", index=False)


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)

    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans_df = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    valid_plans = set(plans_df["plan_id"].str.strip())

    # Task 3: Audit
    audit_subscribers(raw_df, valid_plans)

    # Task 4 (Raw): Validate raw records
    val_raw = run_validation(raw_df.to_dict(orient="records"), "raw")

    # Task 5: Run cleaning twice to verify identical SHA-256 hashes
    _, _, sha1 = clean_all_sources(raw_df, valid_plans)
    clean_subs, metrics, sha2 = clean_all_sources(raw_df, valid_plans)

    metrics["sha256_run1"] = sha1
    metrics["sha256_run2"] = sha2
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Task 4 (Clean): Validate cleaned records as strings
    clean_as_str = clean_subs.astype(str).to_dict(orient="records")
    val_clean = run_validation(clean_as_str, "clean")
    pd.DataFrame(val_raw + val_clean).to_csv("outputs/validation_report.csv", index=False)

    # Task 6: Imputation experiment
    run_imputation_experiment(clean_subs)
    print("Part A cleaning complete. SHA-256 match:", sha1 == sha2)


if __name__ == "__main__":
    main()
