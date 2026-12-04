# English→Estonian MT: Tower-Plus-2B vs Gemma-4-E2B

Evaluates [Unbabel/Tower-Plus-2B](https://huggingface.co/Unbabel/Tower-Plus-2B) and
[google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) on en→et from
[WMT24++](https://huggingface.co/datasets/google/wmt24pp) and
[WMT25 General MT](https://github.com/wmt-conference/wmt25-general-mt).

> Note: Estonian is **not** among Tower-Plus's 22 officially supported languages
> (Finnish is the closest one), so for Tower this is effectively zero-shot / transfer.

## Setup (AMD ROCm GPU)

Two uv environments, because `unbabel-comet` pins `transformers<5`/`numpy<2` while Gemma 4 needs transformers 5:

| env | path | purpose |
|---|---|---|
| main | `.venv` (`pyproject.toml`) | generation: torch 2.14.1+rocm7.2, transformers 5.x |
| scoring | `scoring/.venv` (`scoring/pyproject.toml`) | XCOMET-XL, sacrebleu |

```bash
uv sync                      # main env
uv sync --project scoring    # scoring env
```

PyTorch ROCm wheels bundle their own ROCm runtime; tested on RX 9060 XT (gfx1200, 16 GB).

## Data

`src/prepare_data.py` → `data/processed/`

| set | segments | reference | notes |
|---|---|---|---|
| WMT24++ en-et_EE | 960 | post-edited `target` | canary + 38 `is_bad_source` rows removed |
| WMT25 en-et_EE | 190 chunks / 52 docs | human `refA` | from `wmt25-genmt-humeval.jsonl`; paragraph-level chunks of the annotated docs (news, social, literary, speech-ASR) |

The WMT25 file also gives the outputs **and human ESA scores** of 38 WMT25 systems on the
same chunks (TowerPlus-9B/72B, Gemma-3-12B/27B, EuroLLM-9B/22B, GPT-4.1, …) → free baselines.
The remaining 35 en-et WMT25 docs (speech) have no public reference.

### Fine-tuning data

`.venv/bin/python -I src/build_train_data.py` → `data/train/en-et.train15k.jsonl` (+ `.stats.json`),
deterministic (seed 42, pinned SynEst revision). 15,000 pairs, English side ≥ 7 words in both corpora, otherwise **unfiltered** (cleaning experiment 1):

| corpus | pairs | en words | et words | sampling |
|---|---|---|---|---|
| OpenSubtitles v2018 en-et (OPUS) | 7,500 | 82,068 | 60,308 | uniform over all 12.5M lines |
| tartuNLP/SynEstParallel `et_en.ENC_*` | 7,500 | 149,464 | 108,453 | 681–682 per subset × 11 subsets (uniform within each) |
| **total** | **15,000** | **231,532** | **168,761** | 400,293 words (en + et, whitespace tokens) |

Removed only: empty sides, exact duplicate pairs (also across corpora), and pairs whose en or et
side occurs verbatim in the WMT24++/WMT25 test data, and pairs with < 7 English words. Each row has `id, corpus, subset, en, et, meta`
(`meta` = COMET score for SynEst; IMDb id, year, subtitle/sentence ids for OpenSubtitles).
SynEst English is synthetic (back-translated), and its Estonian is human-written.

## Run

```bash
./run_all.sh            # everything
# or step by step
uv run python src/translate.py --model tower --dataset wmt24pp --limit 20   # smoke test
uv run python src/translate.py --model gemma --dataset wmt25 --prompt wmt25
uv run --project scoring python scoring/score.py   # XCOMET-XL
```

Prompts (`--prompt`):
- `simple` (default, both datasets), identical for both models: Tower model-card format plus an explicit
  "output only the translation" instruction (without it Gemma-4 adds preambles, bold text and alternatives):
  `Translate the following English source text to Estonian. Output only the Estonian translation, without any explanations, notes or alternatives.\nEnglish: {src}\nEstonian: `
- `towercard`: the exact Tower-Plus model-card prompt (no "only the translation" line).
- `wmt25` (WMT25 only): the official per-document WMT25 instruction used by the shared-task participants.

Decoding: greedy, bf16, HF `generate` with left padding; Gemma 4 thinking mode off (chat-template default).

## Outputs

- `outputs/<dataset>/<model>.<prompt>.jsonl`: translations (resumable)
- `results/scores.csv`: BLEU, chrF++, XCOMET-XL (×100), mean human ESA for WMT25 systems
- XCOMET-XL is gated (accept the licence on HF) and is 3.5B params / 14 GB fp32; loaded memory-mapped,
  batch 8 on a 16 GB GPU, `--bf16` as fallback. Predicted error spans are saved per segment.
- `results/segments/*.jsonl`: segment-level scores, for error analysis
