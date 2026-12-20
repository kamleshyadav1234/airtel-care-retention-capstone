# SQLite rounds half away from zero while pandas rounds half to the even digit,
# so the two engines can differ by 0.01 on an exact half (e.g., S1861: -15.63 vs -15.62).
# Therefore numeric comparisons use a tolerance of 0.01 + 1e-9.

import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd


def dataframes_match(df_sql, df_other, tol=0.01 + 1e-9):
    if len(df_sql) != len(df_other) or list(df_sql.columns) != list(df_other.columns):
        return False
    for col in df_sql.columns:
        s1 = df_sql[col]
        s2 = df_other[col]
        if pd.api.types.is_numeric_dtype(s1) and pd.api.types.is_numeric_dtype(s2):
            if not np.allclose(s1.fillna(0).to_numpy(), s2.fillna(0).to_numpy(), atol=tol, rtol=0):
                return False
        else:
            if not (s1.fillna("").astype(str).to_numpy() == s2.fillna("").astype(str).to_numpy()).all():
                return False
    return True


def main():
    # Copy q09 output to outputs/subscriber_features.csv
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")

    plans = pd.read_sql_query("SELECT * FROM plans", con)
    subs = pd.read_sql_query("SELECT * FROM subscribers", con)
    tickets = pd.read_sql_query("SELECT * FROM tickets", con)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)

    # Unpaged q01 row count
    unpaged_q01 = subs[
        subs["city"].isin(["Delhi", "Pune"])
        & subs["monthly_charges_inr"].between(600, 900)
        & subs["name"].str.startswith("A")
    ]
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(f"{len(unpaged_q01)}\n")

    reconcile_rows = []

    # 1. q02_plan_summary (pandas)
    sql_q02 = pd.read_csv("outputs/sql_q02_plan_summary.csv")
    m02 = pd.merge(plans, subs, on="plan_id", how="inner")
    pd_q02 = (
        m02.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_sum=("churned", "sum"),
        )
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    pd_q02["avg_charges_inr"] = pd_q02["avg_charges_inr"].round(2)
    pd_q02["churn_rate_pct"] = (100.0 * pd_q02["churn_sum"] / pd_q02["subscribers"]).round(2)
    pd_q02 = pd_q02[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]]
    reconcile_rows.append({
        "query": "q02_plan_summary",
        "engine": "pandas",
        "rows_sql": len(sql_q02),
        "rows_other": len(pd_q02),
        "match": dataframes_match(sql_q02, pd_q02),
    })

    # 2. q03_plan_leftjoin (pandas)
    sql_q03 = pd.read_csv("outputs/sql_q03_plan_leftjoin.csv")
    m03 = pd.merge(plans, subs, on="plan_id", how="left")
    pd_q03 = (
        m03.groupby(["plan_id", "plan_name"], as_index=False)
        .agg(subscribers=("subscriber_id", "count"))
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    reconcile_rows.append({
        "query": "q03_plan_leftjoin",
        "engine": "pandas",
        "rows_sql": len(sql_q03),
        "rows_other": len(pd_q03),
        "match": dataframes_match(sql_q03, pd_q03),
    })

    # 3. q05_set_operations (pandas / Python sets)
    sql_q05 = pd.read_csv("outputs/sql_q05_set_operations.csv")
    billing_subs = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router_subs = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    pd_q05 = pd.DataFrame([{
        "n_union_all": len(billing_subs) + len(router_subs),
        "n_union": len(billing_subs | router_subs),
        "n_intersect": len(billing_subs & router_subs),
        "n_billing_only": len(billing_subs - router_subs),
    }])
    reconcile_rows.append({
        "query": "q05_set_operations",
        "engine": "pandas",
        "rows_sql": len(sql_q05),
        "rows_other": len(pd_q05),
        "match": dataframes_match(sql_q05, pd_q05),
    })

    # 4. q07_top_per_city (pandas + timing)
    sql_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")

    t0 = time.perf_counter()
    pd.read_sql_query(
        """
        WITH ranked AS (
            SELECT city, subscriber_id, monthly_charges_inr,
                ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
                RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
            FROM subscribers
        )
        SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
        FROM ranked WHERE row_num <= 3 ORDER BY city ASC, row_num ASC
        """,
        con,
    )
    t_sqlite_q07 = time.perf_counter() - t0

    t0 = time.perf_counter()
    s_sorted = subs.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).copy()
    s_sorted["row_num"] = s_sorted.groupby("city").cumcount() + 1
    s_sorted["rnk"] = s_sorted.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    s_sorted["dense_rnk"] = s_sorted.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    s_sorted["city_avg_charges_inr"] = s_sorted.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    pd_q07 = (
        s_sorted[s_sorted["row_num"] <= 3][
            ["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]
        ]
        .reset_index(drop=True)
    )
    t_pandas_q07 = time.perf_counter() - t0

    reconcile_rows.append({
        "query": "q07_top_per_city",
        "engine": "pandas",
        "rows_sql": len(sql_q07),
        "rows_other": len(pd_q07),
        "match": dataframes_match(sql_q07, pd_q07),
    })

    # 5. q07_top_per_city (DuckDB + timing)
    t0 = time.perf_counter()
    duck_q07 = duckdb.sql(
        """
        WITH ranked AS (
            SELECT city, subscriber_id, monthly_charges_inr,
                ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
                RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
            FROM subs
        )
        SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
        FROM ranked WHERE row_num <= 3 ORDER BY city ASC, row_num ASC
        """
    ).df()
    t_duck_q07 = time.perf_counter() - t0

    reconcile_rows.append({
        "query": "q07_top_per_city",
        "engine": "duckdb",
        "rows_sql": len(sql_q07),
        "rows_other": len(duck_q07),
        "match": dataframes_match(sql_q07, duck_q07),
    })

    # 6. q08_usage_trend (pandas + timings across all 3 engines)
    sql_q08 = pd.read_csv("outputs/sql_q08_usage_trend.csv")

    t0 = time.perf_counter()
    pd.read_sql_query(
        """
        WITH usage_windowed AS (
            SELECT subscriber_id, month, data_gb AS usage_oct_gb,
                LAG(data_gb, 1) OVER (PARTITION BY subscriber_id ORDER BY month) AS usage_sep_gb,
                ROUND(100.0 * (data_gb - LAG(data_gb, 1) OVER (PARTITION BY subscriber_id ORDER BY month))
                    / LAG(data_gb, 1) OVER (PARTITION BY subscriber_id ORDER BY month), 2) AS usage_change_pct,
                ROUND(AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS usage_3m_avg_gb
            FROM monthly_usage
        )
        SELECT subscriber_id, usage_oct_gb, usage_sep_gb, usage_change_pct, usage_3m_avg_gb
        FROM usage_windowed WHERE month = '2026-10' ORDER BY subscriber_id ASC
        """,
        con,
    )
    t_sqlite_q08 = time.perf_counter() - t0

    t0 = time.perf_counter()
    u_sorted = usage.sort_values(["subscriber_id", "month"]).copy()
    u_sorted["usage_oct_gb"] = u_sorted["data_gb"]
    u_sorted["usage_sep_gb"] = u_sorted.groupby("subscriber_id")["data_gb"].shift(1)
    u_sorted["usage_change_pct"] = (
        100.0 * (u_sorted["usage_oct_gb"] - u_sorted["usage_sep_gb"]) / u_sorted["usage_sep_gb"]
    ).round(2)
    u_sorted["usage_3m_avg_gb"] = (
        u_sorted.groupby("subscriber_id")["data_gb"].rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    ).round(2)
    pd_q08 = (
        u_sorted[u_sorted["month"] == "2026-10"][
            ["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]
        ]
        .sort_values("subscriber_id")
        .reset_index(drop=True)
    )
    t_pandas_q08 = time.perf_counter() - t0

    t0 = time.perf_counter()
    duckdb.sql(
        """
        WITH usage_windowed AS (
            SELECT subscriber_id, month, data_gb AS usage_oct_gb,
                LAG(data_gb, 1) OVER (PARTITION BY subscriber_id ORDER BY month) AS usage_sep_gb,
                ROUND(100.0 * (data_gb - LAG(data_gb, 1) OVER (PARTITION BY subscriber_id ORDER BY month))
                    / LAG(data_gb, 1) OVER (PARTITION BY subscriber_id ORDER BY month), 2) AS usage_change_pct,
                ROUND(AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS usage_3m_avg_gb
            FROM usage
        )
        SELECT subscriber_id, usage_oct_gb, usage_sep_gb, usage_change_pct, usage_3m_avg_gb
        FROM usage_windowed WHERE month = '2026-10' ORDER BY subscriber_id ASC
        """
    ).df()
    t_duck_q08 = time.perf_counter() - t0

    reconcile_rows.append({
        "query": "q08_usage_trend",
        "engine": "pandas",
        "rows_sql": len(sql_q08),
        "rows_other": len(pd_q08),
        "match": dataframes_match(sql_q08, pd_q08),
    })

    pd.DataFrame(reconcile_rows).to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

    comp_rows = [
        {"engine": "sqlite", "query": "q07_top_per_city", "seconds": round(t_sqlite_q07, 6)},
        {"engine": "pandas", "query": "q07_top_per_city", "seconds": round(t_pandas_q07, 6)},
        {"engine": "duckdb", "query": "q07_top_per_city", "seconds": round(t_duck_q07, 6)},
        {"engine": "sqlite", "query": "q08_usage_trend", "seconds": round(t_sqlite_q08, 6)},
        {"engine": "pandas", "query": "q08_usage_trend", "seconds": round(t_pandas_q08, 6)},
        {"engine": "duckdb", "query": "q08_usage_trend", "seconds": round(t_duck_q08, 6)},
    ]
    pd.DataFrame(comp_rows).to_csv("outputs/engine_comparison.csv", index=False)
    con.close()
    print("Part B reconciliation complete.")


if __name__ == "__main__":
    main()
