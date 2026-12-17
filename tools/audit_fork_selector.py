"""Replay online rankings from the current frame and check the original AVLite motion limits."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    from dataclasses import asdict
    from pathlib import Path
    from statistics import mean, median

    from audit_traffic_fork import evaluate, verify
    from check_fork_selector import api, protocol, read, save, scene
    from train_fork_selector import request

    class Replay:
        def __init__(self, selector):
            self.selector = selector
            self.submitted = self.requested = None
            self.picked = False
            self.mode = None
            self.computations = []
            self.without_wait = []

        def select_mode(self, sim, row):
            verify(self.mode is not None, "Missing ranking")
            return self.mode

        def __call__(self, sim, r, eligible):
            case = sim.spec
            t = r["time"]
            self.mode = None
            if not self.picked and case.build_mode == "early" and self.submitted is None:
                from check_async_fork import suite

                if suite.may_prepare(r["tracks"], case.side, r["streak"]):
                    self.submitted = t
            wants = False
            verify(eligible == ("selection" in r), "Unexpected selector invocation")
            if eligible:
                entry = r["selection"]
                job = entry["job"]
                verify(
                    job in ("idle", "pending", "ready")
                    and (job == "idle") == (self.submitted is None),
                    "Unexpected preparation state",
                )
                if job == "ready":
                    verify(r["job_state"] in ("ready", "consumed"), "Ready result lost")
                args = request(sim, r)
                current = api.view(*args)
                result = self.selector.select(current, job)
                self.without_wait.append(
                    self.selector.rank(current, wait_s=0).road if current else None
                )
                verify(
                    entry["score"] == (asdict(result) if result else None),
                    "Inconsistent live score",
                )
                verify(0 < entry["inference_ns"] <= r["choice_ns"], "Invalid inference clock")
                self.computations.append(entry)
                self.mode = (
                    "adaptive" if case.policy == "rules" else result.road if result else "main"
                )
                tracks, side, streak, matches, now, dist, duration, deadline = args
                decision = api.choose_road(
                    tracks,
                    side,
                    streak >= 6,
                    matches >= 6,
                    now,
                    dist,
                    duration,
                    deadline,
                    self.mode,
                )
                wants = decision.road == "branch"
                if wants and self.requested is None:
                    self.requested = t
                    if self.submitted is None:
                        self.submitted = t
            verify(
                self.submitted == r["submitted"] and self.requested == r["requested"],
                "Wrong build trigger",
            )
            deferred = wants and r["job_state"] == "pending" and t - self.requested < 1
            verify(deferred == r["deferred"], "Incorrect pending hold")
            if r["branch"]:
                verify(r["job_state"] == "consumed", "Missing ready route")
            self.picked = r["pick"] is not None
            return deferred

    def audit(root, case, selector):
        replay = Replay(selector)
        result = evaluate(root, case, defer=replay, select_mode=replay.select_mode)
        data = read(root / case.name / "drive.json")
        rows = data["telemetry"]
        timing = data["timing"]
        if result["finish"]:
            verify(max(abs(r["speed"]) for r in rows[-3:]) <= 0.02, "Unsettled stop")
        if replay.submitted is None:
            verify(not timing, "Phantom job")
        else:
            verify(
                timing["owner"] != timing["worker"]
                and timing["submitted_ns"]
                <= timing["started_ns"]
                <= timing["finished_ns"]
                <= timing["observed_ns"],
                "Bad worker timing",
            )
            verify(
                ("requested_ns" in timing) == (replay.requested is not None), "Bad request clock"
            )
        calls = replay.computations
        first = calls[0] if calls else {}
        score = first.get("score")
        delay = (
            None if replay.requested is None else round(result["choice_s"] - replay.requested, 4)
        )
        return dict(
            name=case.name,
            policy=case.policy,
            mode=case.build_mode,
            initial_state=first.get("job"),
            ranked=score["road"] if score else None,
            no_wait_road=replay.without_wait[0] if calls else None,
            changed_by_wait=sum(
                (call["score"]["road"] if call["score"] else None) != road
                for call, road in zip(calls, replay.without_wait)
            ),
            main_estimate_s=score["main_s"] if score else None,
            branch_estimate_s=score["branch_s"] if score else None,
            deadline_s=case.deadline,
            predicted_wait_s=score["wait_s"] if score else None,
            observed_wait_s=delay,
            polls=len(calls),
            inference_ms=median(c["inference_ns"] / 1e6 for c in calls) if calls else None,
            **{
                k: result[k]
                for k in (
                    "road",
                    "elapsed",
                    "safe",
                    "contact",
                    "gap_m",
                    "peak",
                    "finish",
                    "success",
                    "samples",
                )
            },
        )

    def run(validation, model, output):
        verify(
            read(output / "manifest.json") == protocol(validation, model),
            "Changed source, model or schedule",
        )
        cases = list(scene.cases())
        verify(
            {p.parent.name for p in output.glob("*/drive.json")} == {c.name for c in cases},
            "Incomplete set of runs",
        )
        selector = api.ForkSelector(**read(model))
        rows = [audit(output, c, selector) for c in cases]
        with (output / "results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary = {}
        for policy in ("rules", "learned"):
            group = [r for r in rows if r["policy"] == policy]
            summary[policy] = dict(
                runs=len(group),
                within_limits=sum(x["safe"] for x in group),
                on_time=sum(x["success"] for x in group),
                finished=sum(x["finish"] for x in group),
                capped_time_s=mean(x["elapsed"] if x["finish"] else 45 for x in group),
            )
        pairs = []
        for a, b in zip(rows[::2], rows[1::2]):
            rule, learned = (a, b) if a["policy"] == "rules" else (b, a)
            verify(
                rule["name"].rsplit("-", 1)[0] == learned["name"].rsplit("-", 1)[0],
                "Unmatched pair",
            )
            pairs.append(
                dict(
                    scene=rule["name"].rsplit("-", 1)[0],
                    different=rule["road"] != learned["road"],
                    seconds_saved=round(rule["elapsed"] - learned["elapsed"], 3)
                    if rule["finish"] and learned["finish"]
                    else None,
                    extra_on_time=int(learned["success"]) - int(rule["success"]),
                )
            )
        save(output / "audit.json", dict(summary=summary, pairs=pairs, rows=rows))
        print(summary, pairs)

    if __name__ == "__main__":
        parser = argparse.ArgumentParser(description=__doc__)
        for flag in ("validation", "model", "output"):
            parser.add_argument("--" + flag, type=Path, required=True)
        run(**vars(parser.parse_args()))
