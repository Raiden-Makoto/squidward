#!/usr/bin/env python3
"""Arrival pattern of an AgentX run, and whether two runs can be compared.

    python3 agentx_arrivals.py <run_dir> [<reference_run_dir>]

AgentX replays conversations in a closed loop, so the server's speed decides when
the next turn of a conversation arrives. Two runs are comparable only if they put
the same load on the server at the same time: a run whose opening burst is spread
out scores a better P90 interactivity with no change in the server. The headline
numbers do not show that, and neither does a comparison of the requests both runs
have in common.

Prints the requests started in each 10-minute window of the measured phase, with
that window's P90 inter-token latency and mean TTFT. With a reference run it also
prints the reference's line and a verdict; the exit code is 4 when a window's
request count differs from the reference by more than WINDOW_TOLERANCE.
"""

import json
import os
import sys

WINDOW_S = 600
WINDOW_TOLERANCE = 0.05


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
    off = []
    # The last window is cut by the end of the measured phase.
    for k in sorted(set(windows) | set(ref_windows))[:-1]:
        n, ref = len(windows.get(k, ())), len(ref_windows.get(k, ()))
        if abs(n - ref) > WINDOW_TOLERANCE * max(ref, 1):
            off.append(f"window {k + 1}: {n} against {ref}")
    if off:
        print("comparable: NO, the load arrived differently (" + "; ".join(off) + ")")
        return 4
    print(
        f"comparable: yes, every window within {WINDOW_TOLERANCE:.0%} of the reference"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
