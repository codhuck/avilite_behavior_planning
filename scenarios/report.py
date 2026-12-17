"""Offline scenario reports and paired comparisons, without a web service."""

import csv
import json
import statistics
from collections import defaultdict
from html import escape
from pathlib import Path

from .runner import write_json

METRICS = (
    "elapsed_seconds",
    "stopped_seconds",
    "minimum_clearance_m",
    "minimum_closing_ttc_s",
    "max_deceleration_mps2",
    "max_abs_jerk_mps3",
    "collisions",
    "red_light_entries",
    "occupied_crossing_entries",
    "stop_sign_passages",
    "stop_sign_violations",
    "offroad_seconds",
)


def comparison(runs):
    groups, cases = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for run in runs:
        groups[run["strategy"]].append(run)
        cases[run["case_id"]][run["strategy"]].append(run)
    summary = {}
    for strategy, records in sorted(groups.items()):
        metrics = {}
        for key in METRICS:
            values = [r.get("metrics", {}).get(key) for r in records]
            values = [v for v in values if isinstance(v, (int, float))]
            metrics[key] = dict(n=len(values), median=statistics.median(values) if values else None)
        summary[strategy] = dict(
            runs=len(records),
            passed=sum(r["passed"] for r in records),
            errors=sum(r["status"] == "error" for r in records),
            metrics=metrics,
        )
    paired = []
    strategies = sorted(groups)
    if strategies:
        baseline = strategies[0]
        for strategy in strategies[1:]:
            pairs = [
                (items[baseline][0], items[strategy][0])
                for items in cases.values()
                if len(items[baseline]) == len(items[strategy]) == 1
            ]
            deltas = {}
            for key in METRICS:
                values = [
                    b.get("metrics", {}).get(key) - a.get("metrics", {}).get(key)
                    for a, b in pairs
                    if isinstance(a.get("metrics", {}).get(key), (int, float))
                    and isinstance(b.get("metrics", {}).get(key), (int, float))
                ]
                deltas[key] = dict(
                    n=len(values), median=statistics.median(values) if values else None
                )
            paired.append(
                dict(
                    baseline=baseline,
                    strategy=strategy,
                    pairs=len(pairs),
                    unpaired_or_ambiguous_cases=len(cases) - len(pairs),
                    improved=sum(not a["passed"] and b["passed"] for a, b in pairs),
                    regressed=sum(a["passed"] and not b["passed"] for a, b in pairs),
                    deltas=deltas,
                )
            )
    return dict(by_strategy=summary, paired=paired)


def child(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Report input points outside its run directory")
    return path


def write_report(directory):
    root = Path(directory).resolve()
    summary_file = root / "summary.json"
    if summary_file.is_file():
        entries = json.loads(summary_file.read_text())["runs"]
        directories = [entry["directory"] for entry in entries]
    else:
        directories = ["."]
    runs, visual = [], []
    for relative in directories:
        run_dir = child(root, relative)
        result = json.loads((run_dir / "result.json").read_text())
        runs.append(result)
        manifest = json.loads((run_dir / "manifest.json").read_text())
        route_path = child(run_dir, manifest["scenario"]["route"])
        route = json.loads(route_path.read_text()).get("ReferenceLine", [])
        trace_path = run_dir / "trace.jsonl"
        frames = []
        if trace_path.is_file():
            for line in trace_path.read_text().splitlines():
                frame = json.loads(line)
                if "ego" in frame and "time" in frame:
                    frames.append(frame)
        # Metrics use all frames. Only the browser preview is sampled.
        stride = max(1, (len(frames) + 349) // 350)
        preview = frames[::stride]
        if frames and (not preview or preview[-1] != frames[-1]):
            preview.append(frames[-1])
        visual.append(
            dict(
                # The local replay command contains absolute paths. Keep it in result.json only.
                result={key: value for key, value in result.items() if key != "replay_command"},
                route=route,
                frames=preview,
                frame_count=len(frames),
                parameters=manifest.get("parameters", {}),
                directory=relative,
            )
        )
    stats = comparison(runs)
    write_json(root / "comparison.json", stats)
    with (root / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scenario", "seed", "strategy", "status", *METRICS])
        for run in runs:
            writer.writerow(
                [run.get(k) for k in ("scenario", "seed", "strategy", "status")]
                + [run.get("metrics", {}).get(k) for k in METRICS]
            )
    table = []
    for item in visual:
        r = item["result"]
        cells = [
            r["scenario"],
            r["seed"],
            r["strategy"],
            r["status"],
            r.get("metrics", {}).get("collisions", "—"),
            r.get("metrics", {}).get("stop_sign_violations", "—"),
            round(r.get("metrics", {}).get("stopped_seconds", 0), 2),
        ]
        table.append("<tr>" + "".join("<td>" + escape(str(v)) + "</td>" for v in cells) + "</tr>")
    payload = json.dumps(dict(runs=visual, comparison=stats), allow_nan=False)
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = (Path(__file__).with_name("report.html")).read_text()
    html = template.replace("@@ROWS@@", "".join(table)).replace("@@DATA@@", payload)
    (root / "report.html").write_text(html)
    return root / "report.html"
