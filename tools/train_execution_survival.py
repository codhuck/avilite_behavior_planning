"""Fit censor-aware landmark forecasts; split entire layouts, not trajectory frames."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import sys
    from pathlib import Path

    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import log_ndtr

    ROOT = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(ROOT.parent), str(ROOT)]
    from _bootstrap import load_plugin

    def objective(theta, z, y, event, weight, ridge):
        mu, sigma = z @ theta[:-1], np.exp(theta[-1])
        residual = (np.log(y) - mu) / sigma
        log_tail = log_ndtr(-residual)
        loss = np.where(
            event,
            np.log(y) + np.log(sigma) + 0.5 * residual**2 + 0.5 * np.log(2 * np.pi),
            -log_tail,
        )
        ratio = np.exp(-0.5 * residual**2 - 0.5 * np.log(2 * np.pi) - log_tail)
        dmu = np.where(event, -residual / sigma, -ratio / sigma)
        ds = np.where(event, 1 - residual**2, -ratio * residual)
        regularizer = theta[1:-1]
        value = weight @ loss + ridge * (regularizer @ regularizer)
        gradient = np.r_[z.T @ (weight * dmu), weight @ ds]
        gradient[1:-1] += 2 * ridge * regularizer
        return value, gradient

    def fit(module, rows, ridge, progress):
        x = np.array([r["features"] for r in rows])
        center, scale = x.mean(0), np.maximum(x.std(0), 0.05)
        active = list(range(x.shape[1])) if progress else [0, 1, 2, 3, 4]
        z = np.c_[np.ones(len(x)), ((x - center) / scale)[:, active]]
        y = np.array([r["remaining"] for r in rows])
        event = np.array([r["event"] for r in rows])
        weights = np.array([r["weight"] for r in rows])
        weights /= weights.sum()
        initial = np.zeros(z.shape[1] + 1)
        initial[0] = np.log(np.median(y))
        initial[-1] = np.log(0.5)
        result = minimize(
            objective,
            initial,
            args=(z, y, event, weights, ridge),
            jac=True,
            method="L-BFGS-B",
            bounds=[(None, None)] * z.shape[1] + [(-3, 1.5)],
            options=dict(maxiter=1000, ftol=1e-10),
        )
        if not result.success:
            raise RuntimeError(result.message)
        coef = np.zeros(x.shape[1] + 1)
        coef[0] = result.x[0]
        coef[np.array(active) + 1] = result.x[1:-1]
        return module.ExecutionSurvivalModel(
            dict(
                schema=1,
                features=module.FEATURES,
                backend="CARLA",
                label="remaining time to parked; mission_deadline is right-censored",
                progress=progress,
                ridge=ridge,
                active_features=active,
            ),
            center,
            scale,
            coef,
            np.exp(result.x[-1]),
        )

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--input", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        p = load_plugin()
        module = importlib.import_module(p.__name__ + ".planning.execution_survival")
        data = importlib.import_module(p.__name__ + ".scenarios.execution_survival")
        summary = json.loads((args.input / "summary.json").read_text())
        protocol = json.loads((args.input / "protocol.json").read_text())
        if not summary.get("complete") or protocol["simulator"] != "carla":
            raise ValueError("Complete CARLA cohort required")
        splits = {"train": [101, 102, 103], "validation": [104], "retrospective_test": [105]}
        trials = {(t["layout_seed"], t["case"]): t for t in protocol["trials"]}
        rows = {s: [] for s in splits}
        trace_hashes = {}
        skipped = []
        for report in summary["reports"]:
            split = next((s for s, ids in splits.items() if report["layout_seed"] in ids), None)
            if split is None:
                raise ValueError("Unexpected development layout")
            path = args.input / report["file"]
            raw = json.loads(path.read_text())
            trace_hashes[report["file"]] = hashlib.sha256(path.read_bytes()).hexdigest()
            landmarks = data.extract_landmarks(raw, trials[(report["layout_seed"], report["case"])])
            if not landmarks:
                skipped.append(report["file"])
            for r in landmarks:
                r.update(episode=report["file"], layout=report["layout_seed"], split=split)
            rows[split].extend(landmarks)
        args.output.mkdir(parents=True, exist_ok=False)
        result = dict(
            schema=1,
            splits=splits,
            source_protocol_sha256=hashlib.sha256(
                (args.input / "protocol.json").read_bytes()
            ).hexdigest(),
            trace_sha256=trace_hashes,
            excluded_competing_failures=skipped,
            models={},
            selection="validation trajectory-weighted censored log likelihood; no test selection",
            caveat="Prior cohort already inspected; retrospective results are development diagnostics",
        )
        for progress in (False, True):
            name = "progress" if progress else "age_only"
            candidates = []
            for ridge in (0.001, 0.01, 0.1, 1.0):
                model = fit(module, rows["train"], ridge, progress)
                score = data.survival_scores(model, rows["validation"])
                candidates.append((score["trajectory_weighted_nll"], model, score))
            _, model, _ = min(candidates, key=lambda item: item[0])
            model.metadata.update(
                training_layouts=splits["train"],
                validation_layouts=splits["validation"],
                source_protocol_sha256=result["source_protocol_sha256"],
                domain="Audi A2, forward parking, generated CARLA pad; simulator localization",
            )
            model.save(args.output / (name + ".json"))
            result["models"][name] = dict(
                selected_ridge=model.metadata["ridge"],
                sigma=model.sigma,
                checkpoint_sha256=hashlib.sha256(
                    (args.output / (name + ".json")).read_bytes()
                ).hexdigest(),
                scores={s: data.survival_scores(model, r) for s, r in rows.items()},
                validation_candidates=[
                    dict(ridge=m.metadata["ridge"], nll=score) for score, m, _ in candidates
                ],
            )
        (args.output / "training.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        (args.output / "landmarks.json").write_text(json.dumps(rows, allow_nan=False) + "\n")
        print(json.dumps(result["models"], indent=2))

    if __name__ == "__main__":
        main()
