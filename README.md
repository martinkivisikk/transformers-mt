# English→Estonian MT with small LLMs

MTAT.06.055 Transformers team project. Six ~2B instruction-tuned LLMs are evaluated on en→et (WMT25), three of them
are LoRA fine-tuned on a small, noisy training set (~400K words), and the training data is cleaned step by step.
Later the same experiments are repeated for Northern Sámi.

**All settings are fixed in [PROTOCOL.md](PROTOCOL.md).** Read it before running anything.

## Layout

```
src/                 Python code
  common.py          model registry (pinned revisions), WMT25 prompt, chat-template settings: shared by all scripts
  prepare_data.py    data/raw/wmt* -> data/eval/ (test + dev sets)
  build_train_data.py  OpenSubtitles + SynEstParallel -> data/train/en-et.train15k.jsonl
  translate.py       batched greedy translation (baseline or LoRA adapter) -> outputs/
  finetune.py        LoRA fine-tuning -> checkpoints/
  score.py           BLEU, chrF++, XCOMET-XL, cut-off rate -> results/      (runs in the scoring env)
  analyze.py         significance, loops, output language, domains -> results/analysis.<dataset>.md
scripts/
  download_data.sh   raw WMT files (pinned, sha256-checked)
  smoke_test.sh      local check: a few segments per model
  hpc/               Rocket (Slurm): env setup, model prefetch, sbatch jobs, submit helpers
envs/scoring/        separate uv project for COMET (needs transformers<5; generation needs transformers 5)
data/
  eval/              wmt25.en-et.jsonl (test), wmt24pp.en-et.jsonl (dev), wmt25.en-et.systems.jsonl   [committed]
  train/             training sets + stats                                                            [committed]
  raw/               downloads                                                                        [not in git]
outputs/<dataset>/<system>.jsonl     translations                                                     [committed]
results/             scores.<dataset>.csv, analysis.<dataset>.md, segments/, metadata.json            [committed]
checkpoints/, logs/  LoRA adapters, job logs                                                          [not in git]
report/              LaTeX report (course template)
```

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/). Two environments, both from lockfiles, so everyone has the same
package versions. Choose the torch build with an extra: `cuda` (HPC, NVIDIA) or `rocm` (AMD).

```bash
uv sync --locked --extra cuda                           # .venv: translate, finetune
uv sync --locked --extra cuda --project envs/scoring    # envs/scoring/.venv: score
hf auth login   # (.venv/bin/hf) and accept the licences of gemma-4-E2B-it, Llama-3.2-3B-Instruct, XCOMET-XL
```

Run scripts with `.venv/bin/python` / `envs/scoring/.venv/bin/python` (a bare `uv run` would re-sync the env
without the extra).

**Rocket HPC** (account `ealloc_ati-1-tran`), once on the login node: `scripts/hpc/setup_env.sh`, then
`scripts/hpc/prefetch_models.sh` (GPU jobs run offline).

## Workflow

```bash
# 0. data: already committed. To rebuild (byte-identical): scripts/download_data.sh, then
.venv/bin/python src/prepare_data.py
.venv/bin/python src/build_train_data.py

# 1. smoke test on a local GPU (3 chunks per model; check the outputs look like clean Estonian)
scripts/smoke_test.sh

# 2. baselines: all six models on WMT25, then scoring (HPC)
scripts/hpc/submit_baselines.sh          # -> outputs/wmt25/<model>.jsonl, results/scores.wmt25.csv + analysis.wmt25.md

# 3. fine-tuning: the three selected models, same settings (HPC)
scripts/hpc/submit_finetune.sh tower:tower.all15k qwen:qwen.all15k llama:llama.all15k   # example: the 3 selected
scripts/hpc/submit_finetune.sh tower:tower.clean1 ... -- --train data/train/en-et.clean1.jsonl
```

Re-build the tables without a GPU (all XCOMET scores cached): `envs/scoring/.venv/bin/python src/score.py --cached-only`,
then `envs/scoring/.venv/bin/python src/analyze.py`.

Single steps: `sbatch scripts/hpc/translate.sbatch --model qwen --dataset wmt24pp`,
`sbatch scripts/hpc/score.sbatch --datasets wmt24pp`, `sbatch scripts/hpc/finetune.sbatch --model qwen --run qwen.all15k`.

## Team rules

- One shared repository; work on a branch and merge to `main` through a pull request.
- Shared code (`common.py`, prompts, metrics, fine-tuning defaults) changes only by team agreement (see PROTOCOL.md).
- Commit translations (`outputs/`) and their scores (`results/`) together. Only one score job at a time writes `results/`.
- New experiments (cleaning stages, LLM judge, human-evaluation sampling) go in `src/` as scripts that read
  and write files in this layout, so anyone can re-run them.

## Data notes

- WMT25: references for the en-et test set exist only for the human-annotated documents
  (`wmt25-genmt-humeval.jsonl`, paragraph-level chunks). The same file has the outputs and human ESA scores of
  the 38 WMT25 participant systems, which are scored alongside ours (`WMT25:<system>` rows; ESA for 18 of them).
  51 of the 190 references start with a UTF-8 BOM, which is removed.
- Training data: only empty, duplicate, test-set-overlapping and < 7-English-word pairs removed (cleaning stage 0).
  SynEst English is back-translated (synthetic); its Estonian is human-written. Details: `data/train/en-et.train15k.stats.json`.
- Estonian is not an officially supported language of Tower-Plus (Finnish is the closest).
