#!/usr/bin/env bash
# Download the raw WMT evaluation data into data/raw/ (pinned versions, checked with sha256).
# Only needed to re-run src/prepare_data.py: its outputs (data/eval/) are committed.
# The training-data sources (OpenSubtitles, SynEstParallel) are downloaded by src/build_train_data.py.
set -euo pipefail
cd "$(dirname "$0")/.."

WMT25_COMMIT=2fc0874d85278d8c7e0807951e54d8422e7957e4   # wmt-conference/wmt25-general-mt (data unchanged since 2025-10)
WMT24PP_REV=fd7405c06494bc66a57b25f55d217a72f96e60dc    # google/wmt24pp on Hugging Face

mkdir -p data/raw/wmt25 data/raw/wmt24pp
get() {  # url dest
  [[ -s "$2" ]] && { echo "have $2"; return; }
  echo "downloading $2"
  curl -sSfL --retry 5 -o "$2.part" "$1" && mv "$2.part" "$2"
}
get "https://github.com/wmt-conference/wmt25-general-mt/raw/$WMT25_COMMIT/data/wmt25-genmt.jsonl" \
    data/raw/wmt25/wmt25-genmt.jsonl
get "https://media.githubusercontent.com/media/wmt-conference/wmt25-general-mt/$WMT25_COMMIT/data/wmt25-genmt-humeval.jsonl" \
    data/raw/wmt25/wmt25-genmt-humeval.jsonl
get "https://huggingface.co/datasets/google/wmt24pp/resolve/$WMT24PP_REV/en-et_EE.jsonl" \
    data/raw/wmt24pp/en-et_EE.jsonl

sha256sum -c <<'SUMS'
33b14dc670e28225ce742290718c513c1545c2c500d33667a4d01d776ca58dbc  data/raw/wmt25/wmt25-genmt.jsonl
a36ebce10c9ea26f71449933721de3a87e27f6a5b09d96b5daa026eaf1d197ab  data/raw/wmt25/wmt25-genmt-humeval.jsonl
ff414e4d2f0e93d93a480f7a541f113555f0183d5ba18df5f8044a31898402f6  data/raw/wmt24pp/en-et_EE.jsonl
SUMS
