"""Private JSON worker; never executed by plugin discovery."""

if not __name__.startswith("avlite.plugins."):
    import importlib
    import json
    import sys
    import time
    from pathlib import Path

    from _bootstrap import load_plugin

    def main():
        root = Path(sys.argv[1])
        request = json.loads((root / "request.json").read_text())
        plugin = load_plugin()
        api = importlib.import_module(plugin.__name__ + ".planning.moving_handover")
        started = time.perf_counter()
        plan, search = api.solve_lane_request(request)
        search["solver_seconds"] = time.perf_counter() - started
        response = {
            key: request[key] for key in ("request_id", "generation", "world", "frame", "task")
        }
        response.update(
            status="ready" if plan is not None else "infeasible",
            plan=plan.to_dict() if plan is not None else None,
            search=search,
        )
        temporary = root / "result.partial"
        temporary.write_text(json.dumps(response, allow_nan=False))
        temporary.replace(root / "result.json")

    if __name__ == "__main__":
        main()
