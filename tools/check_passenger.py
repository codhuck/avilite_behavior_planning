"""Drive a passenger request using the current AVLite checkout."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import json
    import select
    import sys
    import time
    from pathlib import Path

    from _bootstrap import load_plugin

    plugin = load_plugin()
    sim = importlib.import_module(plugin.__name__ + ".scenarios.passenger_campus")

    def report(r):
        print(
            r["state"],
            r["entrance"],
            r["bay"],
            r["changed"],
            r["contacts"],
            r["outside"],
            r["trace"][-1],
            [(e["action"], e["reason"]) for e in r["events"] if e["action"] != "WINDOW"][-9:],
            flush=True,
        )

    class Console:
        def __init__(self):
            self.line = self.cursor = 0
            self.start = None
            print("Диалог включён. Введите ответ, вопрос или «Стой».", flush=True)

        def __call__(self, p, scene):
            if self.start is None:
                self.start = time.monotonic()
            time.sleep(max(0, self.start + scene.stamp - time.monotonic()))
            for event in p.log.events[self.cursor :]:
                facts = event["facts"]
                message = facts.get("answer") or facts.get("message")
                if message:
                    print(f"{event['time']:.2f}  {message}", flush=True)
            self.cursor = len(p.log.events)
            if select.select([sys.stdin], [], [], 0)[0]:
                text = sys.stdin.readline()
                self.line += 1
                p.submit(
                    text.strip() if text else "Стой",
                    message_id=f"stdin-{self.line}",
                    version=p.trip.version if p.trip else None,
                    offer_id=p.offer["id"] if p.offer else None,
                )

    if __name__ == "__main__":
        a = argparse.ArgumentParser()
        a.add_argument("--command")
        a.add_argument("--parking")
        a.add_argument("--change", type=float)
        a.add_argument("--output", type=Path)
        a.add_argument("--interactive", action="store_true")
        a.add_argument("--delay", type=float, default=2.0)
        a.add_argument("--reply", default="второй вход")
        args = a.parse_args()
        if args.interactive and args.change is not None:
            a.error("Interactive mode uses live changes only")
        r = sim.run(
            parking=args.parking,
            change=args.change,
            command=args.command,
            delay=args.delay,
            reply=args.reply,
            live=Console() if args.interactive else None,
        )
        report(r)
        if args.output:
            with args.output.open("x") as f:
                json.dump(r, f, ensure_ascii=False)
