import json
import os
import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract


def extract(ticket_id, text, max_attempts):
    feedback = ""
    total_chars = 0
    last_reason = ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback=feedback)
        total_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            parsed = parse(raw)
        except ValueError as e:
            last_reason = "parse"
            feedback = f"Your previous response was invalid: {e}"
            continue

        problems = check(parsed)
        if problems:
            last_reason = "validation"
            feedback = f"Your previous response was invalid: {'; '.join(problems)}"
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": parsed["issue_type"],
            "urgency": parsed["urgency"],
            "prompt_chars": total_chars,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_reason,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": total_chars,
    }


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300).copy()

    chars_before = int(tickets["text"].str.len().sum())
    tickets["clean_text"] = tickets["text"].apply(clean_for_prompt)
    chars_after = int(tickets["clean_text"].str.len().sum())
    reduction_pct = round(100.0 * (chars_before - chars_after) / chars_before, 2)

    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "chars_before": chars_before,
                "chars_after": chars_after,
                "reduction_pct": reduction_pct,
            },
            f,
            indent=2,
        )

    tradeoff_rows = []
    results_m2 = None

    for m in [1, 2, 3]:
        res = [extract(r["ticket_id"], r["clean_text"], m) for _, r in tickets.iterrows()]
        res_df = pd.DataFrame(res)
        accepted = int((res_df["status"] == "accepted").sum())
        rejected = int((res_df["status"] == "rejected").sum())
        mean_att = round(float(res_df["attempts"].sum()) / len(tickets), 4)
        p_chars = int(res_df["prompt_chars"].sum())
        tradeoff_rows.append({
            "max_attempts": m,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": mean_att,
            "prompt_chars": p_chars,
        })
        if m == 2:
            results_m2 = res_df

    pd.DataFrame(tradeoff_rows).to_csv("outputs/extraction_tradeoff.csv", index=False)

    out_cols = ["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]
    results_m2[out_cols].to_csv("outputs/extraction_results.csv", index=False)

    # Quality agreement on accepted rows (max_attempts=2)
    merged = pd.merge(
        results_m2[results_m2["status"] == "accepted"],
        tickets[["ticket_id", "category"]],
        on="ticket_id",
    )
    cat_map = {
        "billing": "billing",
        "router": "technical",
        "roaming": "technical",
        "sim": "technical",
        "cancellation": "cancellation",
        "other": "other",
    }
    expected_issue = merged["category"].map(cat_map)
    agreement = round(float((merged["issue_type"] == expected_issue).mean()), 4)

    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(
            {"accepted": int(len(merged)), "issue_type_agreement": agreement},
            f,
            indent=2,
        )

    print("Part E1 extraction complete.")


if __name__ == "__main__":
    main()
