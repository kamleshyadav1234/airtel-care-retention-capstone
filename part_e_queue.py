import json
import os
import pandas as pd


def main():
    os.makedirs("outputs", exist_ok=True)

    ext = pd.read_csv("outputs/extraction_results.csv")
    acc = ext[ext["status"] == "accepted"].copy()

    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv")[["subscriber_id", "churned"]]

    df = acc.merge(tickets, on="ticket_id").merge(scores, on="subscriber_id")

    urg_rank = {"urgent": 0, "normal": 1, "low": 2}
    band_rank = {"High": 0, "Medium": 1, "Low": 2}
    df["_urg_rank"] = df["urgency"].map(urg_rank)
    df["_band_rank"] = df["risk_band"].map(band_rank)

    # Queue 1: urgency_only (25 tickets)
    q_urg = df.sort_values(by=["_urg_rank", "created_at", "ticket_id"]).head(25).copy()

    # Queue 2: risk_aware (25 tickets)
    q_risk = df.sort_values(by=["_urg_rank", "_band_rank", "created_at", "ticket_id"]).head(25).copy()

    out_cols = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]
    q_risk[out_cols].to_csv("outputs/priority_queue.csv", index=False)

    # Evaluate churn rates and lift
    churn_map = dict(zip(features["subscriber_id"], features["churned"]))
    base_churn_rate = float(features["churned"].mean())

    urg_subs = q_urg["subscriber_id"].unique()
    urg_churn_rate = float(sum(churn_map[s] for s in urg_subs) / len(urg_subs))

    risk_subs = q_risk["subscriber_id"].unique()
    risk_churn_rate = float(sum(churn_map[s] for s in risk_subs) / len(risk_subs))

    risk_lift = risk_churn_rate / base_churn_rate
    low_band_tickets = int((q_urg["risk_band"] == "Low").sum())

    eval_out = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": int(len(urg_subs)),
        "urgency_only_churn_rate": round(urg_churn_rate, 4),
        "risk_aware_distinct_subscribers": int(len(risk_subs)),
        "risk_aware_churn_rate": round(risk_churn_rate, 4),
        "risk_aware_lift": round(risk_lift, 2),
        "urgency_only_low_band_tickets": low_band_tickets,
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(eval_out, f, indent=2)

    print("Part E5 priority queue complete.")


if __name__ == "__main__":
    main()
