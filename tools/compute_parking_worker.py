"""Private subprocess entry point for measured, isolated parking searches."""

if not __name__.startswith("avlite.plugins."):
    import importlib
    import json
    import sys
    import time
    from pathlib import Path

    from _bootstrap import load_plugin

    def main():
        root = Path(sys.argv[1])
        data = json.loads((root / "request.json").read_text())
        output = {
            k: data[k] for k in ("request_id", "generation", "world_token", "option", "effort")
        }
        try:
            plugin = load_plugin()
            module = importlib.import_module(plugin.__name__ + ".execution.compute_worker")
            solution = module.solve_snapshot(data)
            # Explicit stress-injection only. Never reported as measured solver work.
            delay = float(data.get("injected_delay_seconds", 0.0))
            if not 0 <= delay <= 30:
                raise ValueError("Invalid stress delay")
            time.sleep(delay)
            output.update(
                status="ready" if solution else "infeasible",
                segments=solution.segments if solution else [],
                rear_offset=solution.rear_offset if solution else 0.0,
                reason="",
            )
        except Exception as error:
            output.update(status="error", reason=type(error).__name__ + ": " + str(error))
        (root / "result.json").write_text(json.dumps(output, allow_nan=False))

    if __name__ == "__main__":
        main()
