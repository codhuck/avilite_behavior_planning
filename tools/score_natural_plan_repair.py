"""Score every prepared repair, including absent and malformed model outputs."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import json
    from pathlib import Path

    from prepare_natural_plan_repair import official_validator

    def indexed(rows: list[dict]) -> dict:
        """Reject duplicate identities rather than silently replacing a prediction."""
        result = {}
        for row in rows:
            identity = row["identity"]
            if identity in result:
                raise ValueError(f"Duplicate identity: {identity}")
            result[identity] = row
        return result

    def evaluate(inputs: list[dict], references: list[dict], predictions: list[dict], parse, score):
        """Apply untouched official scoring and a stricter parsed-length check."""
        examples, targets, outputs = map(indexed, (inputs, references, predictions))
        if not examples or examples.keys() != targets.keys():
            raise ValueError("Inputs and references must contain the same nonempty cohort")
        if outputs.keys() - examples.keys():
            raise ValueError("Predictions contain unknown identities")
        results = []
        for identity, row in examples.items():
            target = targets[identity]
            prefix, suffix = row["prefix"], row["suffix"]
            gold = parse(prefix + target["target"] + suffix)
            if not score(target["cities"], target["durations"], gold):
                raise ValueError(f"Reference rejected: {identity}")
            prediction = outputs.get(identity, {})
            replacement = prediction.get("replacement")
            status = "ok"
            official = strict = False
            if identity not in outputs:
                status = "missing"
            elif not isinstance(replacement, str):
                status = "malformed"
            elif not replacement.strip():
                status = "empty"
            elif prediction.get("error"):
                status = "inference_error"
            else:
                try:
                    parsed = parse(prefix + replacement + suffix)
                    official = bool(score(target["cities"], target["durations"], parsed))
                    strict = official and len(parsed) == len(gold)
                except (ValueError, IndexError, TypeError):
                    status = "parse_error"
            empty = bool(score(target["cities"], target["durations"], parse(prefix + suffix)))
            results.append(
                dict(
                    identity=identity,
                    status=status,
                    official_passed=official,
                    strict_parsed_length_passed=strict,
                    reference_passed=True,
                    empty_control_passed=empty,
                )
            )
        return dict(
            total=len(results),
            received=len(outputs),
            official_passed=sum(row["official_passed"] for row in results),
            strict_parsed_length_passed=sum(row["strict_parsed_length_passed"] for row in results),
            empty_control_passed=sum(row["empty_control_passed"] for row in results),
            reference_passed=len(results),
            results=results,
        )

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--cohort", type=Path, required=True)
        parser.add_argument("--upstream", type=Path, required=True)
        parser.add_argument("--predictions", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        files = {
            "inputs": args.cohort / "inputs.json",
            "references": args.cohort / "references.json",
            "validator": args.upstream / "evaluate_trip_planning.py",
            "predictions": args.predictions,
        }
        inputs = json.loads(files["inputs"].read_text())
        references = json.loads(files["references"].read_text())
        predictions = [
            json.loads(line) for line in args.predictions.read_text().splitlines() if line
        ]
        parse, score = official_validator(files["validator"])
        result = evaluate(inputs, references, predictions, parse, score)
        result["source_sha256"] = {
            key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in files.items()
        }
        result["exact_paper_reproduction"] = False
        # A truncated JSONL is an explicit input error; no damaged row is dropped.
        with args.output.open("x") as output:
            output.write(json.dumps(result, indent=2) + "\n")
        print(json.dumps({key: value for key, value in result.items() if key != "results"}))

    if __name__ == "__main__":
        main()
