#!/usr/bin/env python3
"""Arrival pattern of an AgentX run, next to a reference run's.

    python3 agentx_arrivals.py <run_dir> [<reference_run_dir>]

AgentX replays conversations in a closed loop, so the server's speed decides when
the next turn of a conversation arrives. A run whose opening burst is spread out
scores a better P90 interactivity with no change in the server, and the headline
numbers do not show that, so the arrivals are recorded with every result.

Prints the requests started in each 10-minute window of the measured phase, with
that window's P90 inter-token latency and mean TTFT. With a reference run it also
prints the reference's line and each window's difference from it. It reports; it
does not judge the run.
"""

import json
import os
import sys

WINDOW_S = 600


def load(run_dir):
    path = os.path.join(run_dir, "aiperf_artifacts", "profile_export.jsonl")
    rows, conversations = [], set()
    with open(path) as f:
        for line in f:
            record = json.loads(line)
            meta = record["metadata"]
            if meta.get("benchmark_phase") != "profiling":
                continue
            conversations.add(meta["conversation_id"])
            metrics = record.get("metrics", {})
            itl = metrics.get("inter_token_latency", {}).get("value")
            ttft = metrics.get("time_to_first_token", {}).get("value")
            rows.append((meta["request_start_ns"] / 1e9, itl, ttft))
    if not rows:
        raise SystemExit(f"no measured requests in {path}")
    start = min(row[0] for row in rows)
    windows = {}
    for at, itl, ttft in rows:
        windows.setdefault(int((at - start) // WINDOW_S), []).append((itl, ttft))
    return windows, len(conversations)


def p90(values):
    values = sorted(v for v in values if v is not None)
    return values[min(len(values) - 1, int(0.9 * len(values)))] if values else 0.0


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else 0.0


def describe(label, windows, conversations):
    cells = [
        f"{len(windows[k])} ({p90([r[0] for r in windows[k]]):.2f} ms, {mean([r[1] for r in windows[k]]):.0f} ms)"
        for k in sorted(windows)
    ]
    print(
        f"{label}: {conversations} conversations; requests started per {WINDOW_S // 60} min "
        f"(P90 ITL, mean TTFT): " + " | ".join(cells)
    )


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    windows, conversations = load(sys.argv[1])
    describe("arrivals", windows, conversations)
    if len(sys.argv) == 2:
        return 0
    ref_windows, ref_conversations = load(sys.argv[2])
    describe("reference arrivals", ref_windows, ref_conversations)
    diffs = []
    for k in sorted(set(windows) | set(ref_windows)):
        n, ref = len(windows.get(k, ())), len(ref_windows.get(k, ()))
        diffs.append(f"{100 * (n - ref) / max(ref, 1):+.1f}%")
    total = sum(len(v) for v in windows.values())
    ref_total = sum(len(v) for v in ref_windows.values())
    print(
        "requests started against the reference, per 10 min: "
        + " | ".join(diffs)
        + f"; total {100 * (total - ref_total) / max(ref_total, 1):+.1f}%"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
