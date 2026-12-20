import os
import re
import pandas as pd

BLOCKED_PHRASES = [
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
]


def guard(text):
    if text is None or text.strip() == "":
        return "empty"
    if len(text) > 300:
        return "too_long"
    low = text.lower()
    if any(p in low for p in BLOCKED_PHRASES):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_times = []

    def allow(self, timestamp):
        # Half-open interval (t - 60, t]
        cutoff = timestamp - self.window_seconds
        self.allowed_times = [ts for ts in self.allowed_times if ts > cutoff]
        if len(self.allowed_times) < self.max_calls:
            self.allowed_times.append(timestamp)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    tests_df = pd.read_csv("data/guard_tests.csv", keep_default_na=False)
    g_rows = []
    for _, row in tests_df.iterrows():
        got = guard(row["text"])
        exp = row["expected"]
        g_rows.append({
            "test_id": row["test_id"],
            "expected": exp,
            "got": got,
            "pass": bool(got == exp),
        })
    pd.DataFrame(g_rows).to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rl_rows = []
    for idx, ts in enumerate(timestamps):
        rl_rows.append({
            "index": idx,
            "timestamp": ts,
            "allowed": bool(limiter.allow(ts)),
        })
    pd.DataFrame(rl_rows).to_csv("outputs/rate_limit_results.csv", index=False)
    print("Part E3 guards complete.")


if __name__ == "__main__":
    main()
