"""LoRA fine-tuning on English->Estonian sentence pairs, with one shared configuration for all models.

Usage (repo root):
  .venv/bin/python src/finetune.py --model qwen --run smoke.qwen --limit 400 --max-steps 20 --micro-batch 2   # smoke test
  sbatch scripts/hpc/finetune.sbatch --model qwen --run qwen.all15k                                        # real run

Writes checkpoints/<run>/: LoRA adapter, tokenizer, run_config.json, log_history.json.
Run names: <model>.<training-data>, e.g. qwen.all15k, qwen.clean1 (the name becomes the system name in outputs/).

The defaults ARE the team protocol (PROTOCOL.md): do not change them for a single model. --micro-batch only
splits the fixed effective batch (--batch-size 16) into smaller steps for GPUs with less memory, so it does
not change the training itself (apart from floating-point noise).

Training format = evaluation format: each pair is wrapped in the WMT25 instruction for its domain
(OpenSubtitles -> subtitles; SynEst Fiction -> literary, Feeds -> news, other subsets -> general), passed
through the model's chat template exactly as translate.py does, and the loss is computed only on the
Estonian target plus the end-of-turn token (so the model also learns to stop).
"""

import argparse
import json
import random
import subprocess

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

from common import MODELS, ROOT, chat_full, chat_prompt, load_tokenizer, read_jsonl, resolve_model, user_message

SUBSET_DOMAIN = {"Fiction": "literary", "Feeds": "news"}  # other SynEst subsets -> general

# LoRA on attention + MLP projections of the text decoder. Gemma 4's vision/audio towers use the same
# q_proj/.../down_proj names, so they are excluded explicitly. Architectures without a gate_proj (Apertus)
# simply get fewer modules; finetune.py prints the count.
LORA_TARGETS = r"^(?!.*(vision_tower|audio_tower)).*\blayers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"


def domain_of(row):
    if row["corpus"] == "opensubtitles":
        return "subtitles"
    return SUBSET_DOMAIN.get(row.get("subset"), "general")


def encode(tok, row, max_len):
    """-> dict(input_ids, labels) with the prompt masked, or None if longer than max_len."""
    user = user_message(domain_of(row), row["en"])
    prompt = chat_prompt(tok, user)
    full = chat_full(tok, user, row["et"])
    assert full.startswith(prompt), "chat template: generation prompt is not a prefix of the full sequence"
    p_ids = tok(prompt, add_special_tokens=False).input_ids  # identical to translate.py's inference input
    t_ids = tok(full[len(prompt) :], add_special_tokens=False).input_ids  # target + end-of-turn
    ids = p_ids + t_ids
    if len(ids) > max_len:
        return None
    return dict(input_ids=ids, labels=[-100] * len(p_ids) + t_ids)


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, feats):
        n = max(len(f["input_ids"]) for f in feats)
        pad = lambda xs, v: [x + [v] * (n - len(x)) for x in xs]  # noqa: E731 (right padding for training)
        ids = [f["input_ids"] for f in feats]
        return dict(
            input_ids=torch.tensor(pad(ids, self.pad_id)),
            labels=torch.tensor(pad([f["labels"] for f in feats], -100)),
            attention_mask=torch.tensor(pad([[1] * len(x) for x in ids], 0)),
        )


def git_state():
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "src"], cwd=ROOT, capture_output=True, text=True).stdout)
        return dict(git_commit=commit, src_modified=dirty)
    except OSError:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=f"{' | '.join(MODELS)}")
    ap.add_argument("--run", required=True, help="run name -> checkpoints/<run>, e.g. qwen.all15k")
    ap.add_argument("--train", default="data/train/en-et.train15k.jsonl")
    ap.add_argument("--dev-size", type=int, default=300, help="pairs held out from --train for eval loss")
    ap.add_argument("--limit", type=int, default=None, help="use only N training pairs (smoke test)")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max-steps", type=int, default=-1, help="overrides --epochs if > 0 (smoke test)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=16, help="effective batch size (pairs per optimizer step)")
    ap.add_argument("--micro-batch", type=int, default=8, help="pairs per forward pass; gradient accumulation fills up to --batch-size")
    ap.add_argument("--max-len", type=int, default=512, help="tokens incl. prompt; longer pairs are dropped")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing: less VRAM, slower, same result")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.batch_size % args.micro_batch:
        ap.error("--batch-size must be a multiple of --micro-batch")
    grad_accum = args.batch_size // args.micro_batch

    _, repo, revision = resolve_model(args.model)
    out = ROOT / "checkpoints" / args.run
    tok = load_tokenizer(repo, revision)

    rows = read_jsonl(ROOT / args.train)
    random.Random(args.seed).shuffle(rows)
    dev_rows, train_rows = rows[: args.dev_size], rows[args.dev_size :]
    if args.limit:
        train_rows = train_rows[: args.limit]
    train = [e for r in train_rows if (e := encode(tok, r, args.max_len))]
    dev = [e for r in dev_rows if (e := encode(tok, r, args.max_len))]
    print(f"{repo}@{revision} | train {len(train)}/{len(train_rows)} pairs, dev {len(dev)}/{len(dev_rows)} "
          f"(>{args.max_len} tokens dropped)")
    print("example:\n" + tok.decode(train[0]["input_ids"]))

    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=torch.bfloat16, use_kernels=False)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=LORA_TARGETS,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    n_modules = sum(1 for n, _ in model.named_modules() if n.endswith(".lora_A"))
    print(f"LoRA modules: {n_modules}")
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=str(out / "trainer"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.micro_batch,
        per_device_eval_batch_size=args.micro_batch,
        gradient_accumulation_steps=grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # < 1 = fraction of total steps (transformers 5)
        weight_decay=0.0,
        bf16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=100 if args.max_steps < 0 else max(1, args.max_steps // 2),
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
        dataloader_num_workers=2,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=dev, data_collator=Collator(tok.pad_token_id))
    trainer.train()

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    config = dict(vars(args), grad_accum=grad_accum, repo=repo, revision=revision, n_train=len(train), n_dev=len(dev),
                  lora_modules=n_modules, gpu=torch.cuda.get_device_name(0), **git_state())
    (out / "run_config.json").write_text(json.dumps(config, indent=2))
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    print(f"saved adapter -> {out}")


if __name__ == "__main__":
    main()
