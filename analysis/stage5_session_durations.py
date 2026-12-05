#!/usr/bin/env python3
"""Stage 5 x86-CPU session wall-clock duration, computed from the harness's own timestamps.

Definition: first condition start to last condition end.
  - "first condition" / "last condition": session_log.json's "order" list for that session.
  - "start" of a condition: its own environment.json "timestamp_utc" field, written by
    pilot.py right before that condition's measurement begins.
  - "end" of the session: the last condition's own "timestamp_utc" plus that condition's
    full run length, computed as the sum of "duration_s" across every phase entry in its
    raw.jsonl (idle_before/a1/a2/idle_after, including the cold repeat -- the cold repeat is
    statistically discarded from the energy analysis but it is real wall-clock time).

No energy numbers are read or used; this is a timing check only.

Usage: python3 analysis/stage5_session_durations.py <repo_root>
"""
import sys
import json
from pathlib import Path
from datetime import datetime, timezone
import statistics as st

R = Path(sys.argv[1])

out_lines = []


def emit(line=""):
    print(line)
    out_lines.append(line)


emit("DESCRIPTIVE - computed from harness timestamps")
emit('Definition: "first condition start to last condition end" -- see this script\'s docstring')
emit("for the exact fields used (session_log.json order; environment.json timestamp_utc;")
emit("raw.jsonl duration_s summed for the last condition).")
emit()

spans = []
for i in range(1, 7):
    sdir = R / f"results_stage5/cpu/session_{i:02d}"
    log = json.loads((sdir / "session_log.json").read_text())
    order = log["order"]
    first_cond, last_cond = order[0], order[-1]

    first_env = json.loads((sdir / first_cond / "environment.json").read_text())
    last_env = json.loads((sdir / last_cond / "environment.json").read_text())

    t_start = datetime.strptime(first_env["timestamp_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    t_last_start = datetime.strptime(last_env["timestamp_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)

    last_total_dur = 0.0
    for line in open(sdir / last_cond / "raw.jsonl"):
        line = line.strip()
        if not line:
            continue
        last_total_dur += json.loads(line)["duration_s"]

    t_end = t_last_start.timestamp() + last_total_dur
    span_s = t_end - t_start.timestamp()
    spans.append(span_s)

    emit(
        f"session {i}: first={first_cond} start={first_env['timestamp_utc']}  "
        f"last={last_cond} start={last_env['timestamp_utc']}  "
        f"last_cond_duration_s={last_total_dur:.1f}  span_s={span_s:.1f}  span_min={span_s/60:.2f}"
    )

mean_s = st.mean(spans)
emit()
emit(f"mean span (s): {mean_s:.1f}  mean span (min): {mean_s/60:.2f}")

out_path = R / "analysis/results/stage5_session_durations.txt"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text("\n".join(out_lines) + "\n")
