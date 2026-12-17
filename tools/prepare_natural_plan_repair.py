"""Build a small supplied-span cohort from the official Natural Plan data.

This is an independently constructed trip-planning subset, not the unreleased
2,661-example Plan-and-Patch repair split. Inputs and references are separate.
"""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import ast
    import hashlib
    import json
    from pathlib import Path
    from typing import Any

    def official_validator(path):
        """Load the two reviewed pure functions without the absl CLI dependency."""
        tree = ast.parse(path.read_text())
        nodes = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name in {"parse_response", "compute_example_score"}
        ]
        if len(nodes) != 2:
            raise ValueError("Unexpected official validator API")
        namespace = {"Any": Any, "re": __import__("re")}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
        return namespace["parse_response"], namespace["compute_example_score"]

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--upstream", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--per-city-count", type=int, default=3)
        args = parser.parse_args()
        if not 1 <= args.per_city_count <= 20:
            parser.error("Unsupported cohort size")
        parse, score = official_validator(args.upstream / "evaluate_trip_planning.py")
        data = json.loads((args.upstream / "data/trip_planning.json").read_text())
        counts, inputs, references, excluded = {}, [], [], {}
        for key in sorted(data, key=lambda k: int(k.rsplit("_", 1)[-1])):
            item = data[key]
            size = int(item["num_cities"])
            if counts.get(size, 0) >= args.per_city_count:
                continue
            gold, prompt = item["golden_plan"], item["prompt_5shot"]
            if not score(item["cities"], item["durations"], parse(gold)):
                excluded[key] = "reference rejected"
                continue
            start = 0
            selected = None
            for line in gold.splitlines(keepends=True):
                if "Fly from" in line:
                    target = line.rstrip("\n")
                    end = start + len(target)
                    prefix, suffix = gold[:start], gold[end:]
                    if target in prompt or target in prefix + suffix:
                        start += len(line)
                        continue
                    corrupted = prefix + "INVALID_REPAIR" + suffix
                    if not score(item["cities"], item["durations"], parse(corrupted)):
                        selected = start, end, target, prefix, suffix
                        break
                start += len(line)
            if selected is None:
                excluded[key] = "no eligible nonleaking flight line"
                continue
            start, end, target, prefix, suffix = selected
            inputs.append(
                dict(
                    identity=key,
                    num_cities=size,
                    task_prompt=prompt,
                    prefix=prefix,
                    suffix=suffix,
                    feedback="One flight step is missing. All retained text is correct. Restore only the missing step.",
                    approximate_characters=len(target),
                )
            )
            references.append(
                dict(
                    identity=key,
                    target=target,
                    cities=item["cities"],
                    durations=item["durations"],
                    source_span=[start, end],
                    empty_accepted=bool(
                        score(item["cities"], item["durations"], parse(prefix + suffix))
                    ),
                )
            )
            counts[size] = counts.get(size, 0) + 1
        args.output.mkdir(parents=True, exist_ok=False)
        for name, values in (("inputs.json", inputs), ("references.json", references)):
            (args.output / name).write_text(json.dumps(values, indent=2) + "\n")
        manifest = dict(
            official_source=json.loads((args.upstream / "manifest.json").read_text()),
            selection="first eligible examples per city count, before model inference",
            counts=counts,
            excluded=excluded,
            exact_paper_split=False,
            scope="one supplied flight-line span; no region-selection evaluation",
            input_sha256=hashlib.sha256((args.output / "inputs.json").read_bytes()).hexdigest(),
        )
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(dict(examples=len(inputs), by_city_count=counts)))

    if __name__ == "__main__":
        main()
