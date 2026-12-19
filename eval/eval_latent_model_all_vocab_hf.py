"""Full-vocabulary Latent-SFT inference and evaluation script (single- or multi-GPU).

Supports:
- Hugging Face Hub repo IDs (e.g. DJCheng/LLaMA3.2-1B-Instruct-Latent-SFT-AllVocab)
- Local merged HF checkpoint directories (containing model.safetensors)
- Local unmerged directories containing decoder_hf/ + lora_adapter/
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def resolve_model_source(model_path: str):
    """Return (mode, base_path_or_id, lora_path_or_none, local_only)."""
    p = Path(model_path)
    if p.exists():
        if (p / "model.safetensors").is_file() or (p / "model.safetensors.index.json").is_file():
            return "merged", str(p), None, True
        base = p / "decoder_hf"
        lora = p / "lora_adapter"
        if (base / "model.safetensors").is_file() and (lora / "adapter_model.safetensors").is_file():
            return "lora", str(base), str(lora), True
        raise FileNotFoundError(
            f"Missing weights in {p}: expected either model.safetensors directly "
            f"or decoder_hf/model.safetensors + lora_adapter/adapter_model.safetensors."
        )
    # Treat as Hugging Face Hub model ID
    return "merged", model_path, None, False


def load_model_and_tokenizer(mode: str, base: str, lora: str | None, local_only: bool, device, flash_attn: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=local_only)
    decoder = AutoModelForCausalLM.from_pretrained(
        base,
        local_files_only=local_only,
        use_safetensors=True,
        use_cache=False,
        attn_implementation="flash_attention_2" if flash_attn else "sdpa",
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    )
    if mode == "lora":
        from peft import PeftModel
        model = PeftModel.from_pretrained(decoder, lora, local_files_only=local_only)
    else:
        model = decoder
    return model.to(device).eval(), tokenizer


def build_prompt(problem: str) -> str:
    return (
        "<|start_header_id|>user<|end_header_id|>\n\n"
        "Please reason step by step, and put your final answer within \\boxed{}.\n"
        f"{problem}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def predict(model, tokenizer, problem: str, max_new_tokens: int, temperature: float, top_p: float):
    """Full-vocabulary latent superposition followed by discrete answer decoding."""
    import torch

    embed = model.get_input_embeddings()
    device = embed.weight.device
    start_ids, end_ids = tokenizer(["<think>", "</think>"], add_special_tokens=False)["input_ids"]
    ids = tokenizer.encode(build_prompt(problem), add_special_tokens=False) + start_ids
    prefix = embed(torch.tensor([ids], device=device))

    x = prefix
    mask = torch.ones(prefix.shape[:2], dtype=torch.long, device=device)
    past_key_values, states, latent_ids = None, [], []
    for _ in range(max_new_tokens):
        out = model(inputs_embeds=x, attention_mask=mask, past_key_values=past_key_values, use_cache=True)
        past_key_values = out.past_key_values
        logits = out.logits[:, -1, :]
        best = logits.argmax(dim=-1).item()
        if best == end_ids[0]:
            break
        probs = logits.float().softmax(dim=-1).to(embed.weight.dtype)
        x = (probs @ embed.weight).unsqueeze(1)
        states.append(x)
        latent_ids.append(best)
        mask = torch.cat([mask, mask.new_ones((1, 1))], dim=1)

    suffix = embed(torch.tensor([end_ids], device=device))
    context = torch.cat([prefix, *states, suffix], dim=1)
    gen_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    output = gen_model.generate(
        inputs_embeds=context,
        attention_mask=torch.ones(context.shape[:2], dtype=torch.long, device=device),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id,
    )
    text = tokenizer.decode(latent_ids, skip_special_tokens=False) + tokenizer.decode(
        output[0], skip_special_tokens=False
    )
    return text, len(latent_ids)


def _gpu_worker(
    rank, mode, base, lora, local_only, flash_attn, max_new_tokens, temperature, top_p, seed, items, out_queue
):
    import torch

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    if seed is not None:
        torch.manual_seed(seed + rank)
        torch.cuda.manual_seed_all(seed + rank)
    try:
        model, tokenizer = load_model_and_tokenizer(mode, base, lora, local_only, device, flash_attn)
        with torch.inference_mode():
            for idx, problem in items:
                pred, n = predict(model, tokenizer, problem, max_new_tokens, temperature, top_p)
                out_queue.put(("ok", idx, pred, n))
        out_queue.put(("done", rank, None, None))
    except Exception as exc:
        out_queue.put(("err", rank, f"{type(exc).__name__}: {exc}", None))


def _format_eta(seconds: float) -> str:
    if seconds < 0 or seconds == float("inf"):
        return "--"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:d}h{m:02d}m{s:02d}s" if h else (f"{m:d}m{s:02d}s" if m else f"{s:d}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model_path",
        type=str,
        default="DJCheng/LLaMA3.2-1B-Instruct-Latent-SFT-AllVocab",
        help="HF Hub model ID or local checkpoint directory.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--question", type=str, help="Single problem to solve.")
    source.add_argument("--data_path", type=Path, help="Evaluation JSONL file containing a 'problem' field.")
    parser.add_argument("--output_path", type=Path, help="Optional JSONL path to save predictions (defaults to stdout).")
    parser.add_argument("--score", action="store_true", help="Compute accuracy using eval_utils grader (requires 'answer').")
    parser.add_argument("--limit", type=int, help="Optional cap on number of examples.")
    parser.add_argument("--mp_size", type=int, default=1, help="Number of CUDA worker processes (uses cuda:0..mp_size-1).")
    parser.add_argument("--device", type=str, help="Device when mp_size=1 (default: cuda:0 if available else cpu).")
    parser.add_argument("--flash_attn", action="store_true", help="Use Flash Attention 2 on CUDA.")
    parser.add_argument("--max_new_tokens", type=int, default=128, help="Max tokens for both latent and answer phases.")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, help="Optional random seed.")
    args = parser.parse_args()

    if args.max_new_tokens <= 0 or (args.limit is not None and args.limit <= 0) or args.mp_size <= 0:
        parser.error("--max_new_tokens, --limit, and --mp_size must be positive.")

    if args.question is not None:
        rows = [{"problem": args.question}]
    else:
        with args.data_path.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    rows = rows[: args.limit]
    if not rows or any(not isinstance(r.get("problem"), str) for r in rows):
        parser.error("Expected at least one example with a string 'problem' field.")

    if args.score:
        if any("answer" not in r for r in rows):
            parser.error("--score requires an 'answer' field in every example.")
        from eval_utils.grader import check_is_correct
        from eval_utils.parser import extract_answer

    try:
        mode, base, lora, local_only = resolve_model_source(args.model_path)
    except FileNotFoundError as exc:
        parser.error(str(exc))

    import torch

    if args.mp_size > 1:
        if not torch.cuda.is_available():
            parser.error("--mp_size > 1 requires CUDA.")
        if args.mp_size > torch.cuda.device_count():
            parser.error(f"--mp_size {args.mp_size} exceeds visible CUDA devices ({torch.cuda.device_count()}).")
        # Pre-download remote HF repo once on the main process before spawning workers.
        if not local_only:
            from huggingface_hub import snapshot_download
            base = snapshot_download(repo_id=base)
            local_only = True

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if args.flash_attn and device.type != "cuda" and args.mp_size == 1:
        parser.error("--flash_attn requires CUDA.")

    out_fh = None
    if args.output_path is not None:
        args.output_path.parent.mkdir(parents=True, exist_ok=True)
        out_fh = args.output_path.open("w", encoding="utf-8")

    total = len(rows)
    results = [None] * total
    correct = tokens = completed = 0
    t_start = last_hb = time.time()

    def _emit_heartbeat(force=False):
        nonlocal last_hb
        now = time.time()
        if not force and (now - last_hb) < 1.5:
            return
        last_hb = now
        elapsed = max(now - t_start, 1e-6)
        rate = completed / elapsed
        eta = (total - completed) / rate if rate > 0 else float("inf")
        acc_str = f" | acc={correct / completed:.4f}" if (args.score and completed > 0) else ""
        tok_str = f" | avg_latent={tokens / completed:.2f}" if completed > 0 else ""
        print(
            f"[progress] {completed}/{total} ({100.0 * completed / total:.1f}%)"
            f"{acc_str}{tok_str} | {rate:.2f} ex/s | elapsed={_format_eta(elapsed)} | ETA={_format_eta(eta)}",
            file=sys.stderr,
            flush=True,
        )

    try:
        if args.mp_size == 1:
            print(f"[load] mode={mode} model={args.model_path} device={device}", file=sys.stderr, flush=True)
            model, tokenizer = load_model_and_tokenizer(mode, base, lora, local_only, device, args.flash_attn)
            if args.seed is not None:
                torch.manual_seed(args.seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(args.seed)
            t_start = last_hb = time.time()
            with torch.inference_mode():
                for row in rows:
                    pred, n = predict(model, tokenizer, row["problem"], args.max_new_tokens, args.temperature, args.top_p)
                    line = json.dumps(dict(row, prediction=pred, latent_tokens=n), ensure_ascii=False)
                    if out_fh is not None:
                        out_fh.write(line + "\n")
                        out_fh.flush()
                    else:
                        print(line, flush=True)
                    tokens += n
                    completed += 1
                    if args.score:
                        correct += int(check_is_correct(extract_answer(pred), str(row["answer"])))
                    if total > 1:
                        _emit_heartbeat(force=(completed == total))
        else:
            import torch.multiprocessing as mp

            print(f"[load] mode={mode} model={args.model_path} mp_size={args.mp_size} (CUDA)", file=sys.stderr, flush=True)
            ctx = mp.get_context("spawn")
            out_queue = ctx.Queue()
            shards = [[] for _ in range(args.mp_size)]
            for idx, row in enumerate(rows):
                shards[idx % args.mp_size].append((idx, row["problem"]))
            procs = []
            for rank in range(args.mp_size):
                p = ctx.Process(
                    target=_gpu_worker,
                    args=(
                        rank,
                        mode,
                        base,
                        lora,
                        local_only,
                        args.flash_attn,
                        args.max_new_tokens,
                        args.temperature,
                        args.top_p,
                        args.seed,
                        shards[rank],
                        out_queue,
                    ),
                )
                p.start()
                procs.append(p)

            finished_workers = 0
            try:
                while finished_workers < args.mp_size:
                    try:
                        kind, a, b, c = out_queue.get(timeout=1.5)
                    except Exception:
                        _emit_heartbeat(force=True)
                        for p in procs:
                            if not p.is_alive() and p.exitcode not in (0, None):
                                raise RuntimeError(f"Worker exited unexpectedly with code {p.exitcode}")
                        continue
                    if kind == "ok":
                        idx, pred, n = a, b, c
                        results[idx] = (pred, n)
                        tokens += n
                        completed += 1
                        if args.score:
                            correct += int(check_is_correct(extract_answer(pred), str(rows[idx]["answer"])))
                        _emit_heartbeat(force=(completed == total))
                    elif kind == "done":
                        finished_workers += 1
                    elif kind == "err":
                        raise RuntimeError(f"Worker rank {a} failed: {b}")
            finally:
                for p in procs:
                    if p.is_alive():
                        p.terminate()
                for p in procs:
                    p.join(timeout=5)

            for row, (pred, n) in zip(rows, results):
                line = json.dumps(dict(row, prediction=pred, latent_tokens=n), ensure_ascii=False)
                if out_fh is not None:
                    out_fh.write(line + "\n")
                else:
                    print(line, flush=True)
            if out_fh is not None:
                out_fh.flush()
    finally:
        if out_fh is not None:
            out_fh.close()

    if args.score:
        print(f"Scores: {correct / total}  AVG Tokens: {tokens / total}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
