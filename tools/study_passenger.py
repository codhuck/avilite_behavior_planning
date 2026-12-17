"""Paired AVLite passenger trials, run from a new output directory."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    import gzip
    import hashlib
    import json
    from pathlib import Path

    from check_passenger import sim

    def cases():
        for kind in ("parallel", "perpendicular_forward", "perpendicular_reverse"):
            for pct in (10, 30, 60, 90):
                for blocked in (False, True):
                    yield (
                        f"{kind}-{pct}-{int(blocked)}",
                        dict(parking=kind, change=pct / 100, blocked_return=blocked),
                    )
        for policy in ("rules", "hold", "replan", "preserve"):
            for shift in (0, 7):
                for delay in (0, 2, 5, 10, None):
                    for reply in ("второй вход", "третий вход"):
                        yield (
                            f"{policy}-{shift}-{delay}-{reply[:2]}",
                            dict(mode=policy, shift=shift, delay=delay, reply=reply),
                        )
            for reply in ("второй вход", "третий вход"):
                yield (
                    f"annex-{policy}-{reply[:2]}",
                    dict(test_map=True, mode=policy, delay=10, reply=reply),
                )
        yield "after-turn", dict(after_turn=True)
        yield "traffic", dict(traffic=True, crossing=True)
        yield "recovery", dict(parking="parallel", change=0.6, outage=True)
        yield "visibility", dict(restricted=True)
        yield "clear", dict(block=False)
        yield "reopen", dict(reopen=5, delay=5)
        yield "occupied", dict(block=False, occupied=["north"])
        yield "full", dict(occupied=["north", "south"])
        yield "expired", dict(delay=11.0)
        yield "lost", dict(late_block=True, delay=5)
        yield "wait", dict(reply="жди", reopen=7)
        yield "crossing", dict(crossing=True)
        yield (
            "auto",
            dict(
                command="Высади у главного входа, если занято найди другое место. Потом припаркуйся"
            ),
        )
        yield "inline", dict(background=False)
        yield "fresh-search", dict(parking="perpendicular_forward", change=0.6, reuse=False)
        yield "no-park", dict(block=False, command="Высади меня у главного входа")

    def perform(out, shard, total):
        out.mkdir(exist_ok=True, parents=True)
        job = list(cases())
        signature = hashlib.sha256()
        root = Path(__file__).resolve().parents[1]
        for module in sorted(root.glob("*/*passenger*.py")):
            if module.parent.name != "tests":
                signature.update(module.read_bytes())
        record = dict(files=signature.hexdigest(), jobs=job)
        data = json.dumps(record, ensure_ascii=False, indent=2)
        lock = out / "protocol.json"
        if lock.exists() and lock.read_text() != data:
            raise ValueError("Study inputs changed")
        import os
        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", dir=out, delete=False) as f:
            f.write(data)
        try:
            os.link(f.name, lock)
        except FileExistsError:
            if lock.read_text() != data:
                raise ValueError("Study inputs changed")
        finally:
            Path(f.name).unlink()
        rows = []
        for key, params in job[shard::total]:
            file = out / (key + ".json.gz")
            if file.exists():
                with gzip.open(file, "rt") as f:
                    r = json.load(f)
            else:
                r = sim.run(**params)
                with gzip.open(file, "xt") as f:
                    json.dump(r, f, ensure_ascii=False)
            row = dict(case=key, **{k: v for k, v in r.items() if k not in ("events", "trace")})
            events = r["events"]

            abort = next((e for e in events if e["reason"] == "new_goal"), None)
            rollback = next((e for e in events if e["action"] == "ROLLBACK"), None)
            row.update(
                outcome_ok=r["state"] == "COMPLETE" and not (r["contacts"] or r["outside"]),
                window_min_s=min(
                    (
                        min(e["facts"]["last_reply_in"].values(), default=0)
                        for e in events
                        if e["action"] == "WINDOW"
                    ),
                    default=None,
                ),
                reused_fraction=rollback["facts"]["metres"] / abort["facts"]["total_m"]
                if rollback and abort
                else 0,
                handover_s=rollback["time"] - abort["time"] if rollback and abort else None,
                seconds=r["trace"][-1][0],
                offered=any(e["action"] == "NEGOTIATE" for e in events),
                reason=next((e["reason"] for e in reversed(events) if e["action"] != "PHASE"), ""),
                wait_s=sum(t[4] < 0.02 for t in r["trace"]) * 0.05,
                reused_m=sum(e["facts"]["metres"] for e in events if e["action"] == "ROLLBACK"),
            )
            print(key, r["state"], row["reason"], row["contacts"], row["outside"], flush=True)
            rows.append(row)
        with (out / f"results-{shard}.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)

    if __name__ == "__main__":
        p = argparse.ArgumentParser()
        p.add_argument("output", type=Path)
        p.add_argument("--shard", type=int, default=0)
        p.add_argument("--total", type=int, default=1)
        args = p.parse_args()
        perform(args.output, args.shard, args.total)
