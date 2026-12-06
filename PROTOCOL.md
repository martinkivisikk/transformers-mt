# Experimental protocol

The rules that make our results comparable. Every number in the report must come from this repository,
run with these settings. Change a setting only by team agreement, then for **all** models, and re-run what it affects.

## Models

| short name | Hugging Face model | revision (pinned in `src/common.py`) |
|---|---|---|
| `tower` | Unbabel/Tower-Plus-2B | `4d779ca` |
| `gemma` | google/gemma-4-E2B-it | `4adf157` |
| `eurollm` | utter-project/EuroLLM-1.7B-Instruct | `a25c7fa` |
| `apertus` | swiss-ai/Apertus-v1.1-1.5B-Instruct | `9e9d011` |
| `llama` | meta-llama/Llama-3.2-3B-Instruct | `0cb88a4` |
| `qwen` | Qwen/Qwen3-1.7B | `70d244c` |

## Data

| role | set | size | file |
|---|---|---|---|
| **test** (reported) | WMT25 General MT en→et, human reference `refA` | 190 paragraph chunks / 52 docs | `data/eval/wmt25.en-et.jsonl` |
| dev (choices, never reported as the result) | WMT24++ en-et_EE | 960 segments | `data/eval/wmt24pp.en-et.jsonl` |
| training | 7,500 OpenSubtitles + 7,500 SynEstParallel (`et_en.ENC_*`), unfiltered | 15,000 pairs, 168,761 Estonian words | `data/train/en-et.train15k.jsonl` |

- Never tune anything on WMT25. Make choices (hyper-parameters, cleaning thresholds, checkpoints) on WMT24++
  or on the 300 held-out training pairs.
- Later cleaning stages are new files in `data/train/` (e.g. `en-et.clean1.jsonl`), built by a script in `src/`
  from `en-et.train15k.jsonl`. Every model trains on the same file for a given stage.

## Translation (baselines and fine-tuned models)

- **Prompt:** the official WMT25 en→et instruction for the segment's domain + a blank line + the English text,
  as the single user turn (`common.user_message`). WMT24++ has the same four domains, so it uses the same instructions.
- **Chat template:** each model's own template, with `enable_thinking=False` (Qwen3) and a fixed `date_string`
  (Llama 3.2) passed to all templates. No system prompt is added.
- **Decoding:** greedy, bf16, `max_new_tokens = min(2048, 3 × source tokens + 64)`. No post-processing except `.strip()`.
- No per-model prompt engineering. If a model produces junk (preambles, wrong language), we report it and
  analyse it; we do not fix it for one model only.

## Metrics

- **BLEU** and **chrF++** (sacrebleu 2.6.0, corpus level, signatures in `results/metadata.json`).
- **XCOMET-XL** (unbabel-comet 2.2.7, fp32, on the HPC), on whole WMT25 chunks, mean × 100.
  Known limit, to state in the report: XCOMET scores three inputs (mt+src, mt+ref, mt+src+ref) and cuts each at
  512 tokens. The three-way input is cut in about half of the WMT25 chunks (38–57% by system), mostly losing the
  end of the reference; the two-way inputs are cut in 5–7% for the reference and the best WMT25 systems and up to
  26% for our wordiest outputs, so longer outputs lose somewhat more context. Outputs over 510 tokens lose their
  end, but on WMT25 these are all repetition loops (cut-off rate) and score ~0.15 anyway. Per-paragraph scoring was tested and agreed *less* with the WMT25 human ESA scores (segment-level
  Spearman 0.30 vs 0.36; system-level 0.46 vs 0.61), so it is not used. chrF++ agreed best (system-level 0.90).
- bf16 XCOMET (`--bf16`) is for local checks only; it writes separate files and is never reported.
- **Cut-off rate** (% of segments where generation hit `max_new_tokens`, i.e. a repetition loop) is reported next to the
  scores. The share of non-Estonian output (langid) is a diagnostic in `results/analysis.<dataset>.md` only: XCOMET-XL
  gives untranslated English output fairly high scores, so read XCOMET together with it.
- Added later, on the same outputs: LLM-as-judge (validated against human scores first) and human evaluation of 50–100 test segments.

## Selecting the 3 models to fine-tune

Best, middle and worst baseline on WMT25 by **chrF++** (highest agreement with human judgements on this test set).
*To be confirmed by the team before the baseline run.*

## Fine-tuning (identical for all models)

LoRA r=16, α=32, dropout 0.05 on the attention and MLP projections of the text decoder; 2 epochs;
lr 2e-4, cosine schedule, 3% warm-up, no weight decay; effective batch 16; bf16; max 512 tokens (longer pairs dropped);
300 pairs held out for eval loss; seed 42. Loss only on the Estonian target + end-of-turn token. The training
prompt is the same WMT25 instruction (domain: OpenSubtitles → subtitles, SynEst Fiction → literary, Feeds → news,
other → general).

These are the defaults of `src/finetune.py`. Allowed to differ per model: `--micro-batch` and `--grad-ckpt`
(memory only; the effective batch stays 16). Every run saves its full configuration, GPU and git commit
in `checkpoints/<run>/run_config.json`.

## Naming

- Baseline outputs: `outputs/<dataset>/<model>.jsonl` (e.g. `outputs/wmt25/qwen.jsonl`).
- Fine-tuned runs: `<model>.<training data>`, e.g. `qwen.all15k`, `qwen.clean1` → `checkpoints/qwen.all15k/`,
  `outputs/wmt25/qwen.all15k.jsonl`.

## What counts as an official result

Outputs and scores produced on the Rocket HPC from a commit of this repository (no uncommitted changes in `src/`),
with the outputs and `results/` committed together. Results from any other code or setting are exploration only.
