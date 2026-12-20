import json
import os

import numpy as np
import pandas as pd
from scipy import stats


def main():
    os.makedirs("outputs", exist_ok=True)

    tickets = pd.read_csv("data/clean/tickets.csv")
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = closed["resolution_hours"].astype(float)
    vals = closed["resolution_hours"].to_numpy()
    n = len(vals)

    # 1. Descriptives & Outliers
    mean_val = float(np.mean(vals))
    median_val = float(np.median(vals))
    std_sample = float(np.std(vals, ddof=1))
    std_pop = float(np.std(vals, ddof=0))
    skew_val = float(closed["resolution_hours"].skew())
    q1 = float(np.percentile(vals, 25))
    q3 = float(np.percentile(vals, 75))
    iqr = q3 - q1

    desc_rows = [
        {"metric": "n", "value": n},
        {"metric": "mean", "value": round(mean_val, 4)},
        {"metric": "median", "value": round(median_val, 4)},
        {"metric": "std_sample", "value": round(std_sample, 4)},
        {"metric": "std_population", "value": round(std_pop, 4)},
        {"metric": "skew", "value": round(skew_val, 4)},
        {"metric": "q1", "value": round(q1, 4)},
        {"metric": "q3", "value": round(q3, 4)},
    ]
    pd.DataFrame(desc_rows).to_csv("outputs/descriptives.csv", index=False)

    z_scores = np.abs((vals - mean_val) / std_pop)
    outlier_rows = [
        {"method": "IQR", "parameter": 1.0, "count": int(np.sum(vals > q3 + 1.0 * iqr))},
        {"method": "IQR", "parameter": 1.5, "count": int(np.sum(vals > q3 + 1.5 * iqr))},
        {"method": "IQR", "parameter": 3.0, "count": int(np.sum(vals > q3 + 3.0 * iqr))},
        {"method": "z_score", "parameter": 3, "count": int(np.sum(z_scores > 3))},
    ]
    pd.DataFrame(outlier_rows).to_csv("outputs/outliers.csv", index=False)

    # 2. Sampling & Central Limit Theorem
    pop_shares = closed["city"].value_counts(normalize=True)

    def eval_sample(sample_df, method_name):
        s_mean = sample_df["resolution_hours"].mean()
        mean_err = abs(s_mean - mean_val)
        s_shares = sample_df["city"].value_counts(normalize=True).reindex(pop_shares.index, fill_value=0.0)
        tvd = 0.5 * float(np.abs(s_shares - pop_shares).sum())
        return {
            "method": method_name,
            "n": len(sample_df),
            "mean_error": round(float(mean_err), 6),
            "city_tvd": round(float(tvd), 6),
        }

    srs = closed.sample(400, random_state=7)
    stratified = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
    convenience = closed.sort_values(["city", "ticket_id"]).head(400)

    sampling_rows = [
        eval_sample(srs, "srs"),
        eval_sample(stratified, "stratified"),
        eval_sample(convenience, "convenience"),
    ]
    pd.DataFrame(sampling_rows).to_csv("outputs/sampling.csv", index=False)

    rng_clt = np.random.default_rng(42)
    sample_means = np.array([rng_clt.choice(vals, size=50, replace=True).mean() for _ in range(500)])
    emp_sd = float(np.std(sample_means, ddof=1))
    theo_se = float(std_pop / np.sqrt(50))
    clt_out = {
        "empirical_sd_of_means": round(emp_sd, 4),
        "theoretical_se": round(theo_se, 4),
        "ratio": round(emp_sd / theo_se, 4),
        "skew_of_means": round(float(pd.Series(sample_means).skew()), 4),
        "skew_of_population": round(skew_val, 4),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt_out, f, indent=2)

    # 3. Five Hypothesis Tests at alpha = 0.05
    alpha = 0.05
    ht_rows = []

    # T1: one-sample mean = 24
    t1_stat = (mean_val - 24.0) / (std_sample / np.sqrt(n))
    t1_df = n - 1
    t1_p = float(2 * stats.t.sf(abs(t1_stat), df=t1_df))
    ht_rows.append({
        "test_id": "T1",
        "description": "One-sample t-test: H0 mean resolution time = 24 hours",
        "statistic": round(float(t1_stat), 4),
        "df": t1_df,
        "p_value": t1_p,
        "decision": "reject_H0" if t1_p < alpha else "fail_to_reject_H0",
    })

    # T2: weekday vs weekend (Welch SE with n1 + n2 - 2 df)
    dt = pd.to_datetime(closed["created_at"])
    wkday = closed[dt.dt.dayofweek < 5]["resolution_hours"].to_numpy()
    wkend = closed[dt.dt.dayofweek >= 5]["resolution_hours"].to_numpy()
    n1, n2 = len(wkday), len(wkend)
    s1_sq = np.var(wkday, ddof=1)
    s2_sq = np.var(wkend, ddof=1)
    t2_stat = (np.mean(wkday) - np.mean(wkend)) / np.sqrt(s1_sq / n1 + s2_sq / n2)
    t2_df = n1 + n2 - 2
    t2_p = float(2 * stats.t.sf(abs(t2_stat), df=t2_df))
    ht_rows.append({
        "test_id": "T2",
        "description": "Two-sample t-test: weekday vs weekend resolution time",
        "statistic": round(float(t2_stat), 4),
        "df": t2_df,
        "p_value": t2_p,
        "decision": "reject_H0" if t2_p < alpha else "fail_to_reject_H0",
    })

    # T3: paired agents hours_before - hours_after
    agents = pd.read_csv("data/agents.csv")
    diffs = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    n_ag = len(diffs)
    t3_stat = np.mean(diffs) / (np.std(diffs, ddof=1) / np.sqrt(n_ag))
    t3_df = n_ag - 1
    t3_p = float(2 * stats.t.sf(abs(t3_stat), df=t3_df))
    ht_rows.append({
        "test_id": "T3",
        "description": "Paired t-test: agent hours_before minus hours_after",
        "statistic": round(float(t3_stat), 4),
        "df": t3_df,
        "p_value": t3_p,
        "decision": "reject_H0" if t3_p < alpha else "fail_to_reject_H0",
    })

    # T4: one-way ANOVA across 4 metro cities
    metros = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    metro_groups = [closed[closed["city"] == c]["resolution_hours"].to_numpy() for c in metros]
    f_stat, f_p = stats.f_oneway(*metro_groups)
    ht_rows.append({
        "test_id": "T4",
        "description": "One-way ANOVA: equal mean resolution time across 4 metro cities",
        "statistic": round(float(f_stat), 4),
        "df": len(metros) - 1,
        "p_value": float(f_p),
        "decision": "reject_H0" if f_p < alpha else "fail_to_reject_H0",
    })

    # T5: chi-square test of independence (4 metro cities vs channel)
    metro_df = closed[closed["city"].isin(metros)]
    ct = pd.crosstab(metro_df["city"], metro_df["channel"])
    chi2_stat, chi2_p, chi2_df, _ = stats.chi2_contingency(ct)
    ht_rows.append({
        "test_id": "T5",
        "description": "Chi-square test: channel mix independence across 4 metro cities",
        "statistic": round(float(chi2_stat), 4),
        "df": int(chi2_df),
        "p_value": float(chi2_p),
        "decision": "reject_H0" if chi2_p < alpha else "fail_to_reject_H0",
    })

    pd.DataFrame(ht_rows).to_csv("outputs/hypothesis_tests.csv", index=False)

    # 4. 95% Confidence Intervals & Simulated Error Rates
    ci_rows = []
    for c in metros:
        g = closed[closed["city"] == c]["resolution_hours"].to_numpy()
        cn = len(g)
        cmean = float(np.mean(g))
        cs = float(np.std(g, ddof=1))
        t_crit = float(stats.t.ppf(0.975, df=cn - 1))
        margin = t_crit * cs / np.sqrt(cn)
        ci_rows.append({
            "city": c,
            "n": cn,
            "mean": round(cmean, 4),
            "ci_low": round(cmean - margin, 4),
            "ci_high": round(cmean + margin, 4),
        })
    pd.DataFrame(ci_rows).to_csv("outputs/confidence_intervals.csv", index=False)

    scenarios = [(24, 40), (28, 40), (24, 160), (28, 160)]
    err_rows = []
    for true_mean, sample_size in scenarios:
        shifted_pop = vals - mean_val + true_mean
        rng_sim = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, df=sample_size - 1))
        rejects = 0
        for _ in range(2000):
            draw = rng_sim.choice(shifted_pop, size=sample_size, replace=True)
            d_mean = np.mean(draw)
            d_std = np.std(draw, ddof=1)
            t_val = abs((d_mean - 24.0) / (d_std / np.sqrt(sample_size)))
            if t_val > t_crit:
                rejects += 1
        err_rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": round(rejects / 2000.0, 4),
        })
    pd.DataFrame(err_rows).to_csv("outputs/error_rates.csv", index=False)
    print("Part C statistics complete.")


if __name__ == "__main__":
    main()
