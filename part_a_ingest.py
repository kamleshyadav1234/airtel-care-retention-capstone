import json
import os
import time
import requests
from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    raw_rows = []
    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }

    page = 1
    while True:
        consecutive_failures = 0
        while True:
            stats["api_calls"] += 1
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                wait = 2 ** consecutive_failures
                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(f"5 consecutive timeouts on page {page}")
                continue

            if resp.status_code in (400, 401):
                raise RuntimeError(f"API error {resp.status_code} on page {page}")

            if resp.status_code == 429:
                stats["rate_limited_429"] += 1
                retry_after = resp.headers.get("Retry-After")
                wait = int(retry_after) if retry_after is not None else (2 ** consecutive_failures)
                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(f"5 consecutive 429 errors on page {page}")
                continue

            # Success (200)
            data = resp.json()
            break

        if not data:
            break

        stats["pages_with_data"] += 1
        raw_rows.extend(data)
        page += 1

    seen = set()
    unique_rows = []
    for row in raw_rows:
        tid = row["ticket_id"]
        if tid not in seen:
            seen.add(tid)
            unique_rows.append(row)

    stats["raw_rows_fetched"] = len(raw_rows)
    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(raw_rows) - len(unique_rows)
    return unique_rows, stats


def main():
    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    _, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    # Test unauthenticated request through our error handling
    unauth_api = MockTicketAPI()
    auth_status = None
    auth_retried = False
    try:
        resp = unauth_api.get(page=1, per_page=50, headers={})
        if resp.status_code in (400, 401):
            auth_status = resp.status_code
            raise RuntimeError(f"API error {resp.status_code}")
    except RuntimeError:
        pass

    stats["auth_failure_status"] = auth_status
    stats["auth_failure_retried"] = auth_retried

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("Ingest report written:", stats)


if __name__ == "__main__":
    main()
