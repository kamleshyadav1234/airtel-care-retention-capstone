import os
import sqlite3
import pandas as pd


def get_connection(db_path="data/care.db"):
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def main():
    os.makedirs("outputs", exist_ok=True)
    db_path = "data/care.db"
    if os.path.exists(db_path):
        os.remove(db_path)

    con = get_connection(db_path)
    with open("schema.sql", "r", encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")

    # 1. Load plans
    plans = pd.read_csv("data/plans.csv")
    plans.to_sql("plans", con, if_exists="append", index=False)

    # 2. Load subscribers (exclude bookkeeping columns, convert autopay Yes/No -> 1/0, empty signup_date -> None)
    subs = pd.read_csv("data/clean/subscribers.csv", keep_default_na=False)
    subs_db = pd.DataFrame({
        "subscriber_id": subs["subscriber_id"],
        "name": subs["name"],
        "phone": subs["phone"],
        "city": subs["city"],
        "plan_id": subs["plan_id"],
        "contract": subs["contract"],
        "tenure_months": subs["tenure_months"].astype(int),
        "monthly_charges_inr": subs["monthly_charges_inr"].astype(float),
        "support_calls_30d": subs["support_calls_30d"].astype(int),
        "autopay": subs["autopay"].map({"Yes": 1, "No": 0}).astype(int),
        "signup_date": subs["signup_date"].replace({"": None}),
        "cancellation_reason": subs["cancellation_reason"],
        "retention_offer_declined": subs["retention_offer_declined"].astype(int),
        "churned": subs["churned"].astype(int),
    })
    subs_db.to_sql("subscribers", con, if_exists="append", index=False)

    # 3. Load agents
    agents = pd.read_csv("data/agents.csv")
    agents.to_sql("agents", con, if_exists="append", index=False)

    # 4. Load tickets (empty resolution_hours -> None)
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    tickets["resolution_hours"] = tickets["resolution_hours"].replace({"": None})
    tickets["resolution_hours"] = pd.to_numeric(tickets["resolution_hours"], errors="coerce")
    tickets.to_sql("tickets", con, if_exists="append", index=False)

    # 5. Load monthly_usage
    usage = pd.read_csv("data/clean/monthly_usage.csv")
    usage.to_sql("monthly_usage", con, if_exists="append", index=False)
    con.commit()

    # Write db_counts.csv
    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    counts = []
    for t in tables:
        n = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        counts.append({"table": t, "rows": n})
    pd.DataFrame(counts).to_csv("outputs/db_counts.csv", index=False)

    # Prove constraints work and roll back each test
    existing_phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]
    tests = [
        (
            "fk_unknown_plan",
            "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, autopay, cancellation_reason, retention_offer_declined, churned) VALUES ('S9991', 'Test User', '9111111111', 'Delhi', 'P99', 'month-to-month', 12, 500, 1, '', 0, 0)",
        ),
        (
            "pk_duplicate",
            "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, autopay, cancellation_reason, retention_offer_declined, churned) VALUES ('S0001', 'Test User', '9111111112', 'Delhi', 'P01', 'month-to-month', 12, 500, 1, '', 0, 0)",
        ),
        (
            "unique_phone",
            f"INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, autopay, cancellation_reason, retention_offer_declined, churned) VALUES ('S9992', 'Test User', '{existing_phone}', 'Delhi', 'P01', 'month-to-month', 12, 500, 1, '', 0, 0)",
        ),
        (
            "not_null_name",
            "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, autopay, cancellation_reason, retention_offer_declined, churned) VALUES ('S9993', NULL, '9111111113', 'Delhi', 'P01', 'month-to-month', 12, 500, 1, '', 0, 0)",
        ),
        (
            "fk_unknown_subscriber",
            "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, agent_id, resolution_hours, text) VALUES ('T9999', 'S9999', '2026-08-05T10:00:00', 'billing', 'app', 'Low', 'Delhi', 'A01', 5.0, 'Test')",
        ),
    ]

    constraint_results = []
    for test_name, sql in tests:
        con.execute("BEGIN")
        try:
            con.execute(sql)
            constraint_results.append({"test": test_name, "raised": False, "message": "No error raised"})
        except sqlite3.IntegrityError as e:
            constraint_results.append({"test": test_name, "raised": True, "message": str(e)})
        finally:
            con.execute("ROLLBACK")

    # Sixth test: defaults
    con.execute("BEGIN")
    try:
        con.execute(
            "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, autopay, cancellation_reason, retention_offer_declined, churned) VALUES ('S9994', 'Default User', '9111111114', 'Delhi', 'P01', 'month-to-month', 12, 500, 1, '', 0, 0)"
        )
        row = con.execute(
            "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9994'"
        ).fetchone()
        msg = f"country={row[0]}; support_calls_30d={row[1]}"
        constraint_results.append({"test": "defaults", "raised": False, "message": msg})
    finally:
        con.execute("ROLLBACK")

    pd.DataFrame(constraint_results).to_csv("outputs/constraint_tests.csv", index=False)
    con.close()
    print("Database built and constraint tests complete.")


if __name__ == "__main__":
    main()
