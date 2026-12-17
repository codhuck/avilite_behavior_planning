"""Run released 8B checkpoints on independently constructed Natural Plan repairs.

Dream decoding here uses fixed-canvas confidence unmasking, NOT the unavailable
Plan-and-Patch RelaxedConfidence/deletion-token implementation. Results must be
reported as a checkpoint-level pilot, never as reproduced paper numbers.
"""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import json
    import time
    from pathlib import Path

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--model", type=Path, required=True)
        parser.add_argument("--inputs", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--kind", choices=("dream", "ar"), required=True)
        parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        parser.add_argument("--code-manifest", type=Path)
        parser.add_argument("--limit", type=int, default=24)
        parser.add_argument("--seed", type=int, default=71)
        args = parser.parse_args()
        if not 1 <= args.limit <= 1000:
            parser.error("Invalid evaluation size")
        if args.kind == "dream":
            if args.code_manifest is None:
                parser.error("Dream custom code requires a reviewed hash manifest")
            expected = json.loads(args.code_manifest.read_text())
            actual = {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.model.glob("*.py")
            }
            if actual != expected:
                parser.error("Custom code differs from the reviewed source")
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(8)
        if args.device == "cuda":
            free, _ = torch.cuda.mem_get_info()
            if free < 24 * 1024**3:
                parser.error("At least 24 GiB free GPU memory required; other jobs are not stopped")
        examples = json.loads(args.inputs.read_text())[: args.limit]
        args.output.mkdir(parents=True, exist_ok=False)
        config_hash = hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest()
        protocol = dict(
            kind=args.kind,
            device=args.device,
            torch=torch.__version__,
            transformers=transformers.__version__,
            input_sha256=hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
            config_sha256=config_hash,
            seed=args.seed,
            examples=len(examples),
            decoder="confidence>=0.95, otherwise one best token; fixed canvas; EOS trim"
            if args.kind == "dream"
            else "greedy FIM response",
            exact_paper_reproduction=False,
            limitations=[
                "independent one-span cohort",
                "no task-specific training",
                "no RelaxedConfidence",
                "EOS instead of deletion token",
                "character-based approximate length",
            ],
        )
        (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        torch.manual_seed(args.seed)
        tokenizer = AutoTokenizer.from_pretrained(
            args.model, trust_remote_code=args.kind == "dream", local_files_only=True
        )
        model = (
            AutoModelForCausalLM.from_pretrained(
                args.model,
                trust_remote_code=args.kind == "dream",
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .to(args.device)
            .eval()
        )
        print("Model loaded", flush=True)
        stop_ids = {
            i
            for i in (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"))
            if isinstance(i, int)
        }
        with (args.output / "predictions.jsonl").open("w") as output:
            for row in examples:
                prompt = (
                    row["task_prompt"]
                    + "\n\nRepair the following plan. "
                    + row["feedback"]
                    + "\nPRESERVED PREFIX:\n"
                    + row["prefix"]
                    + "\n[MISSING FLIGHT STEP]\nPRESERVED SUFFIX:\n"
                    + row["suffix"]
                    + "\nReturn ONLY the missing flight step, with no explanation or surrounding steps."
                )
                text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False)[
                    "input_ids"
                ].to(args.device)
                capacity = max(16, min(128, row["approximate_characters"] // 2 + 16))
                if args.device == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                forwards = 0
                with torch.inference_mode():
                    if args.kind == "ar":
                        generated = model.generate(
                            encoded,
                            max_new_tokens=capacity,
                            do_sample=False,
                            pad_token_id=tokenizer.eos_token_id,
                        )
                        tokens = generated[0, encoded.shape[1] :].tolist()
                        forwards = len(tokens)
                    else:
                        mask_id = model.config.mask_token_id
                        canvas = torch.full(
                            (1, capacity), mask_id, dtype=torch.long, device=args.device
                        )
                        x = torch.cat((encoded, canvas), dim=1)
                        prefix_length = encoded.shape[1]
                        # Context cannot attend to unknown answer positions. Answer
                        # positions attend to all context and all answer positions.
                        attention = torch.ones(
                            (1, x.shape[1], x.shape[1]), dtype=torch.bool, device=args.device
                        )
                        attention[:, :prefix_length, prefix_length:] = False
                        for _ in range(capacity):
                            indices = (x[0] == mask_id).nonzero().flatten()
                            indices = indices[indices >= prefix_length]
                            if not len(indices):
                                break
                            logits = (
                                model(
                                    x,
                                    attention_mask=attention,
                                    use_cache=False,
                                    logits_to_keep=indices,
                                )
                                .logits[0]
                                .float()
                            )
                            logits[:, mask_id] = -torch.inf
                            probabilities = logits.softmax(dim=-1)
                            confidence, proposals = probabilities.max(dim=-1)
                            selected = confidence >= 0.95
                            if not selected.any():
                                selected[confidence.argmax()] = True
                            x[0, indices[selected]] = proposals[selected]
                            forwards += 1
                        tokens = x[0, prefix_length:].tolist()
                if args.device == "cuda":
                    torch.cuda.synchronize()
                duration = time.perf_counter() - start
                first_stop = next(
                    (i for i, token in enumerate(tokens) if token in stop_ids), len(tokens)
                )
                replacement = tokenizer.decode(tokens[:first_stop], skip_special_tokens=True)
                result = dict(
                    identity=row["identity"],
                    replacement=replacement,
                    wall_seconds=duration,
                    forward_passes=forwards,
                    capacity=capacity,
                    output_tokens=first_stop,
                )
                output.write(json.dumps(result) + "\n")
                output.flush()
                print(row["identity"], round(duration, 3), forwards, repr(replacement), flush=True)

    if __name__ == "__main__":
        main()
