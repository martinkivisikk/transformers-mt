"""Batched greedy en->et translation with HF transformers (works on ROCm).

Usage:
  uv run python src/translate.py --model tower --dataset wmt24pp
  uv run python src/translate.py --model gemma --dataset wmt25 --prompt wmt25

Writes outputs/<dataset>/<model>.<prompt>.jsonl (resumable: already translated ids are skipped).
"""

import argparse
import json
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent

MODELS = {
    "tower": "Unbabel/Tower-Plus-2B",
    "gemma": "google/gemma-4-E2B-it",
}


def build_prompt(row, kind):
    if kind == "simple":
        # Tower-Plus card format + an explicit "translation only" instruction (without it,
        # Gemma-4 answers chat-style: "Here is the Estonian translation:", bold, multiple options).
        # Used identically for both models.
        return (
            "Translate the following English source text to Estonian. "
            "Output only the Estonian translation, without any explanations, notes or alternatives.\n"
            f"English: {row['src']}\nEstonian: "
        )
    if kind == "towercard":
        # Exact Tower-Plus model-card prompt.
        return (
            "Translate the following English source text to Estonian:\n"
            f"English: {row['src']}\nEstonian: "
        )
    if kind == "wmt25":
        # Official WMT25 per-document instruction (what WMT25 participants were given).
        return f"{row['wmt_prompt']}\n\n{row['src']}"
    raise ValueError(kind)


def load_model(model_id):
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    # AutoModelForCausalLM loads only the text decoder for Gemma 4 (skips audio/vision towers).
    # use_kernels=False: never swap in HF Hub kernels (they need network and would differ between machines).
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    model.eval()
    return tok, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="tower | gemma | any HF model id")
    ap.add_argument("--dataset", required=True, choices=["wmt24pp", "wmt25"])
    ap.add_argument("--prompt", default="simple", choices=["simple", "towercard", "wmt25"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=None, help="only first N segments (smoke test)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.prompt == "wmt25" and args.dataset != "wmt25":
        ap.error("--prompt wmt25 only exists for the wmt25 dataset")

    model_id = MODELS.get(args.model, args.model)
    name = args.model if args.model in MODELS else model_id.split("/")[-1]
    rows = [json.loads(l) for l in open(ROOT / f"data/processed/{args.dataset}.en-et.jsonl", encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]

    out = Path(args.out) if args.out else ROOT / f"outputs/{args.dataset}/{name}.{args.prompt}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")}
    todo = [r for r in rows if r["id"] not in done]
    print(f"{model_id} | {args.dataset} | prompt={args.prompt} | {len(todo)} to do, {len(done)} done -> {out}")
    if not todo:
        return

    tok, model = load_model(model_id)
    texts = {
        r["id"]: tok.apply_chat_template(
            [{"role": "user", "content": build_prompt(r, args.prompt)}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in todo
    }
    lens = {i: len(tok(t, add_special_tokens=False).input_ids) for i, t in texts.items()}
    # Longest first: worst-case memory shows up immediately, and batches have similar lengths.
    todo.sort(key=lambda r: -lens[r["id"]])

    gen_kwargs = dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    with open(out, "a", encoding="utf-8") as f, tqdm(total=len(todo)) as bar:
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b : b + args.batch_size]
            enc = tok([texts[r["id"]] for r in batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            src_len = max(len(tok(r["src"], add_special_tokens=False).input_ids) for r in batch)
            max_new = min(args.max_new_tokens, int(src_len * 3) + 64)
            t0 = time.time()
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=max_new, **gen_kwargs)
            dt = time.time() - t0
            new = gen[:, enc.input_ids.shape[1] :]
            for r, ids in zip(batch, new):
                ids = ids[ids != tok.pad_token_id]
                hyp = tok.decode(ids, skip_special_tokens=True).strip()
                f.write(
                    json.dumps(
                        dict(
                            id=r["id"],
                            model=model_id,
                            prompt=args.prompt,
                            hyp=hyp,
                            n_tokens=len(ids),
                            hit_max=len(ids) >= max_new,
                            batch_seconds=round(dt, 2),
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            f.flush()
            bar.update(len(batch))


if __name__ == "__main__":
    main()
