"""Batched greedy en->et translation with HF transformers (CUDA or ROCm).

Usage:
  .venv/bin/python src/translate.py --model qwen --dataset wmt25                     # baseline
  .venv/bin/python src/translate.py --model qwen --dataset wmt25 --limit 5 --out /tmp/x.jsonl   # smoke test
  .venv/bin/python src/translate.py --model qwen --adapter checkpoints/qwen.all15k --dataset wmt25   # fine-tuned

Writes outputs/<dataset>/<system>.jsonl, where <system> is the model's short name (baseline) or the adapter
directory name (fine-tuned run). Resumable: ids already in the output file are skipped.
Settings (fixed for everyone, see PROTOCOL.md): official WMT25 instruction for the segment's domain, the
model's chat template with common.CHAT_KWARGS, greedy decoding, bf16.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from common import DATA, MODELS, ROOT, chat_prompt, load_tokenizer, read_jsonl, resolve_model, user_message


def load_model(repo, revision, adapter=None):
    # AutoModelForCausalLM loads only the text decoder for Gemma 4 (skips audio/vision towers).
    # use_kernels=False: never swap in HF Hub kernels (they need network and differ between machines).
    model = AutoModelForCausalLM.from_pretrained(
        repo, revision=revision, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    if adapter:
        # LoRA adapter from finetune.py, merged into the base weights so generation is as fast as the baseline.
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=f"{' | '.join(MODELS)} (or any HF id, exploration only)")
    ap.add_argument("--dataset", required=True, choices=["wmt25", "wmt24pp"])
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir from finetune.py (checkpoints/<run>)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=None, help="only the first N segments (smoke test)")
    ap.add_argument("--out", default=None, help="output file (default: outputs/<dataset>/<system>.jsonl)")
    args = ap.parse_args()

    name, repo, revision = resolve_model(args.model)
    if args.adapter:
        name = Path(args.adapter).name
    rows = read_jsonl(DATA / "eval" / f"{args.dataset}.en-et.jsonl")[: args.limit]

    out = Path(args.out) if args.out else ROOT / "outputs" / args.dataset / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"{repo}@{revision} | adapter={args.adapter} | {args.dataset} | {len(todo)} to do, {len(done)} done -> {out}")
    if not todo:
        return

    tok = load_tokenizer(repo, revision, padding_side="left")
    model = load_model(repo, revision, args.adapter)
    texts = {r["id"]: chat_prompt(tok, user_message(r["domain"], r["src"])) for r in todo}
    lens = {i: len(tok(t, add_special_tokens=False).input_ids) for i, t in texts.items()}
    # Longest first: worst-case memory shows up immediately, and batches have similar lengths.
    todo.sort(key=lambda r: -lens[r["id"]])
    print("example input:\n" + texts[todo[-1]["id"]])

    gen_kwargs = dict(do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
    with open(out, "a", encoding="utf-8") as f, tqdm(total=len(todo)) as bar:
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b : b + args.batch_size]
            # The chat template already contains the BOS token, hence add_special_tokens=False.
            enc = tok([texts[r["id"]] for r in batch], return_tensors="pt", padding=True, add_special_tokens=False)
            enc = enc.to("cuda")
            src_len = max(len(tok(r["src"], add_special_tokens=False).input_ids) for r in batch)
            max_new = min(args.max_new_tokens, int(src_len * 3) + 64)
            t0 = time.time()
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=max_new, **gen_kwargs)
            dt = time.time() - t0
            for r, ids in zip(batch, gen[:, enc.input_ids.shape[1] :]):
                ids = ids[ids != tok.pad_token_id]
                rec = dict(
                    id=r["id"],
                    model=repo,
                    revision=revision,
                    adapter=args.adapter,
                    hyp=tok.decode(ids, skip_special_tokens=True).strip(),
                    n_tokens=len(ids),
                    hit_max=len(ids) >= max_new,  # True = output was cut off (e.g. a repetition loop)
                    batch_seconds=round(dt, 2),
                )
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            bar.update(len(batch))


if __name__ == "__main__":
    main()
