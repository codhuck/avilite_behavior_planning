"""Audit paired outcomes, message evidence and Russian command recognition."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    import gzip
    import importlib
    import json
    import statistics as stats
    from collections import Counter
    from pathlib import Path

    from check_passenger import plugin, sim

    language = importlib.import_module(plugin.__name__ + ".missions.passenger_language")

    def intent_suite():
        examples = {
            "drop": (
                "Высади меня у второго входа",
                "Я хочу выйти у ворот",
                "Подвези меня к корпусу",
                "Довези до главного входа",
            ),
            "park": (
                "Припаркуйся передним ходом",
                "Оставь машину на стоянке",
                "Нужно место для парковки",
                "Поставь автомобиль у здания",
            ),
            "wait": ("Жди", "Давай еще подождем", "Ждать", "Подожди пока"),
            "why": (
                "Почему мы остановились?",
                "Чем вызвана остановка?",
                "Объясни причину",
                "Какие есть варианты сейчас?",
            ),
            "stop": ("Стой!", "Остановись", "Срочно тормози", "Прерви этот маневр"),
        }
        site = sim.campus()
        model = language.IntentModel()
        rows = []
        for label, phrases in examples.items():
            for text in phrases:
                cmd = language.parse(text, site.entrances, site.bays)
                grammar = cmd.kind if not cmd.trip else ("drop" if cmd.trip.entrance else "park")
                proposed = model.suggest(text, site.entrances, site.bays)
                assert proposed == cmd or (proposed.kind == cmd.kind == "ask" and not proposed.trip)
                rows.append(
                    dict(target=label, text=text, grammar=grammar, trigram=model.predict(text))
                )
        return rows

    def explanations(events, trip):
        log = sim.Journal(events[0]["map"])
        log.events = events.copy()
        questions = [
            (
                "почему остановились?",
                {
                    "WAIT",
                    "YIELD",
                    "REQUEST_ASSISTANCE",
                    "ABORT_MANEUVER",
                    "DEFER_DECISION",
                    "CANCELLED",
                },
            ),
            ("почему нельзя объехать?", {"YIELD"}),
            ("какие есть варианты?", {"WINDOW", "NEGOTIATE", "PRESERVE_OPTIONS", "DEFER_DECISION"}),
            ("почему изменился ответ?", {"WITHDRAW", "EXPIRED", "COMMIT", "ABORT_MANEUVER"}),
        ]
        counts = Counter()
        # Query the original record after the run, at each distinct transition.
        for event in events:
            if event["action"] == "WINDOW":
                continue
            for q, allowed in questions:
                i = event["index"]
                response = log.explain(events[-1]["time"], trip, q, index=i)["facts"]
                j = response["source"]
                if j is None:
                    counts["unknown"] += 1
                    continue
                source = events[j]
                f = source["facts"]
                if "вариант" in q:
                    msg = (
                        "; ".join(f"{k} — прогноз {v:.1f} с" for k, v in f["options"].items())
                        or "Нет подтверждённых вариантов."
                    )
                elif "объех" in q:
                    msg = f["bypass_reason"]
                else:
                    msg = f["message"]
                ok = (
                    0 <= j <= i
                    and source["action"] in allowed
                    and response["answer"] == f"На {source['time']:.1f} с: {msg}"
                )
                counts["cited" if ok else "unsupported"] += 1
        sim.Journal.replay(log.events)
        return counts

    def audit(folder):
        jobs = dict(json.loads((folder / "protocol.json").read_text())["jobs"])
        data = {}
        for file in folder.glob("results-*.csv"):
            with file.open() as stream:
                for row in csv.DictReader(stream):
                    assert row["case"] not in data
                    data[row["case"]] = row
        assert data.keys() == jobs.keys()
        outcomes = Counter()
        evidence = Counter()
        actions = set()
        pairs = {}
        result = {}
        for case, kw in jobs.items():
            with gzip.open(folder / (case + ".json.gz")) as f:
                run = json.load(f)
            row = data[case]
            events = run["events"]
            trip = sim.Journal.replay(events)
            evidence.update(explanations(events, trip))
            actions.update(e["action"] for e in events)
            ok = (
                run["state"] == "COMPLETE"
                and not run["contacts"]
                and not run["outside"]
                and (not trip.park or run["bay"] == trip.bay)
                and (
                    not trip.entrance
                    or (run["entrance"] == trip.entrance and run["drop_time"] is not None)
                )
                and (trip.drop_by is None or run["drop_time"] <= trip.drop_by)
                and (trip.park_by is None or run["trace"][-1][0] <= trip.park_by)
            )
            assert ok == (row["outcome_ok"] == "True")
            outcomes[run["state"]] += 1
            if "mode" in kw:
                key = (kw["mode"], kw.get("shift", "annex"), kw["delay"])
                reply = next((e for e in events if e["action"] == "REPLY"), None)
                prefix = [t[:5] for t in run["trace"] if reply and t[0] <= reply["time"]]
                expected = "east" if kw["reply"] == "второй вход" else "central"
                pairs.setdefault(key, []).append(
                    (
                        prefix,
                        ok and run["entrance"] == expected,
                        float(row["seconds"]),
                        row["offered"] == "True",
                    )
                )
        for policy in ("rules", "hold", "replan", "preserve"):
            matched = [v for k, v in pairs.items() if k[0] == policy and k[-1] is not None]
            assert all(len(v) == 2 for v in matched)
            durations = [r[2] for v in matched for r in v if r[1]]
            result[policy] = dict(
                pairs=len(matched),
                offered=sum(all(r[3] for r in v) for v in matched),
                identical_until_reply=sum(bool(v[0][0]) and v[0][0] == v[1][0] for v in matched),
                both=sum(
                    bool(v[0][0]) and v[0][0] == v[1][0] and all(r[1] for r in v) for v in matched
                ),
                mean_s=round(stats.mean(durations), 2) if durations else None,
                successes=len(durations),
            )
        language_rows = intent_suite()
        summary = dict(
            states=outcomes,
            contacts=sum(int(r["contacts"]) for r in data.values()),
            outside=sum(int(r["outside"]) for r in data.values()),
            policies=result,
            explanations=evidence,
            intent={
                k: sum(r[k] == r["target"] for r in language_rows) for k in ("grammar", "trigram")
            },
            actions=sorted(actions),
        )
        for name, rows in [("rides", list(data.values())), ("intent", language_rows)]:
            with (folder / (name + ".csv")).open("w") as out:
                writer = csv.DictWriter(out, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
        (folder / "audit.json").write_text(json.dumps(summary, indent=2))
        print(summary)

    if __name__ == "__main__":
        parser = argparse.ArgumentParser()
        parser.add_argument("folder", type=Path)
        audit(parser.parse_args().folder)
