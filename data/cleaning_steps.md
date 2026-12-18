# Training data cleaning log

Project: MTAT.06.055 Transformers, English → Estonian machine translation  
Last updated: 2026-12-18

## Step 0 — Assemble the 15k baseline corpus

Status: complete

- Input sources: OPUS OpenSubtitles v2018 and [TartuNLP SynEstParallel](https://huggingface.co/datasets/tartuNLP/SynEstParallel) (revision `4c12373ac6677a5a67de312d34f8d9ed1c2e307d`).
- Sampling seed: 42. The dataset contains 7,500 pairs from each corpus, with SynEstParallel drawn from 11 subsets.
- Initial filters removed empty pairs, duplicates, pairs overlapping the test set, and pairs with fewer than seven English whitespace-delimited words.
- Dataset: `data/train/en-et.train15k.jsonl`. Sampling statistics: `data/train/en-et.train15k.stats.json`.
- Size: 15,000 pairs, 231,532 English words and 168,761 Estonian words (400,293 total).
- SynEstParallel supplied precomputed scores in `meta.COMET`. OpenSubtitles had no COMET scores.

## Step 1 — Add reference-free COMET scores

Date: 2026-12-18  
Status: complete (scoring pass)

### Method

- Model: [Unbabel/wmt22-cometkiwi-da](https://huggingface.co/Unbabel/wmt22-cometkiwi-da), revision `1ad785194e391eebc6c53e2d0776cada8f83179a`.
- Score each missing OpenSubtitles pair with English as `src` and Estonian as `mt`. COMETKiwi performs reference-free quality estimation.
- Store the resulting score in the existing `meta.COMET` field. Preserve every original record, its ordering and all published SynEstParallel scores.
- Rocket Python environment: `~/mt_project/envs/mt_eval`, with `unbabel-comet==2.2.7`.
- GPU: one NVIDIA A100 80 GB. Batch size: 32.

### Files and execution

On Rocket:

```text
~/mt_project/scripts/add_train15k_comet.py
~/mt_project/train15k_comet.slurm
~/mt_project/data/en-et.train15k.jsonl
~/mt_project/data/en-et.train15k_COMET.jsonl
```

Submission command:

```bash
cd ~/mt_project
sbatch train15k_comet.slurm
```

| Slurm job ID | Result | Elapsed |
|---|---|---|
| 4505310 | Failed (HTTP 403 on gated COMETKiwi checkpoint) | 00:00:54 |
| 4505429 | Completed successfully (exit code 0) | 00:01:08 |

Successful job logs: `~/mt_project/logs/train15k_comet_4505429.out` and `train15k_comet_4505429.err`.

### Result

| Corpus | Pairs scored in output | Minimum | Mean | Maximum |
|---|---:|---:|---:|---:|
| SynEstParallel (published) | 7,500 | 0.151489 | 0.813411 | 0.915527 |
| OpenSubtitles (new EN→ET scores) | 7,500 | 0.199903 | 0.743216 | 0.917041 |
| Total | 15,000 | | | |

All 15,000 records have finite COMET scores. The completed output was copied to the repository:

`data/train/en-et.train15k_COMET.jsonl`

Verification confirmed that all 15,000 IDs are in the original order, all original text and metadata are preserved, and all 7,500 existing SynEstParallel scores are identical. The Windows original uses CRLF line endings while the Rocket output uses LF. The downloaded output matches Rocket byte-for-byte.

| File / location | SHA-256 |
|---|---|
| Original Rocket input | `36b50ff0101fbee15a4c2d7eaadd5d37caf548dda8eee3b9559b2919d4a70caf` |
| Original Windows repository input | `fa9601c3bdf300121139658c2b1fba8d9c6dc16614fb6bf3fec0382db7e3dd31` |
| Scored output, Rocket and Windows | `5b62991471399336aea740c3a6ca81d7ffbf85d7a11ef7a3cbd17362e67e5119` |

### Score-direction diagnostic

The job rescored a deterministic sample of 128 SynEstParallel pairs (seed 42) in both directions. The original published score mean on this sample was 0.832714.

| COMETKiwi scoring direction | Mean | Mean absolute error vs published |
|---|---:|---:|
| English → Estonian | 0.853731 | 0.031326 |
| Estonian → English | 0.832694 | 0.000148 |

The near-exact ET→EN match provides strong empirical evidence that the published SynEstParallel scores were produced with this COMETKiwi model in the original back-translation direction. OpenSubtitles was scored EN→ET. Consequently, the current file contains scores from two different directions. A single cross-corpus threshold or ranking should account for this difference. The scoring-direction decision is pending.

No pairs were removed in this step. No quality threshold has been applied yet.

## Step 2 — Remove pairs with a word-count ratio above 3

Date: 2026-12-18  
Status: complete (user reviewed and approved all 177 flagged pairs)

### Method

- Count whitespace-delimited words independently in the English and Estonian sentence (Python `str.split()`).
- Reject a pair when `max(en_words, et_words) > 3 * min(en_words, et_words)`. Pairs with a ratio exactly 3 are retained.
- The flagged pairs were displayed in descending ratio order for review before removal.
- Updated the local file `data/train/en-et.train15k_COMET.jsonl` in place, preserving the bytes and order of all other records, including their COMET scores.
- The complete 15,000-row scored input remains available on Rocket at `~/mt_project/data/en-et.train15k_COMET.jsonl`.

### Result

| Corpus | Before | Removed | Remaining |
|---|---:|---:|---:|
| OpenSubtitles | 7,500 | 174 | 7,326 |
| SynEstParallel | 7,500 | 3 | 7,497 |
| Total | 15,000 | 177 | 14,823 |

Remaining word counts: 229,374 English, 168,218 Estonian (397,592 total).

| Local scored file state | SHA-256 |
|---|---|
| Before removal | `5b62991471399336aea740c3a6ca81d7ffbf85d7a11ef7a3cbd17362e67e5119` |
| After removal | `3dd619ad95b84b4ad2068a03f318ceb7a9d5c330f4baf0b7e71692cb6aab151c` |

Verified 14,823 remaining records and exactly 177 removals using the approved criterion. Other heuristic filters and COMET thresholds are still pending.


## Step 3 — Remove pairs with a character-count ratio above 3

Date: 2026-12-18  
Status: complete (user reviewed and approved all 12 flagged pairs)

### Method

- Calculate each side's character count with Python `len(text)`, including whitespace and punctuation.
- Reject a pair when `max(en_chars, et_chars) > 3 * min(en_chars, et_chars)`. Pairs with a ratio exactly 3 are retained.
- Applied this criterion to the 14,823 pairs remaining after Step 2. Reviewed the 12 additional matches in descending ratio order.
- Updated `data/train/en-et.train15k_COMET.jsonl` in place. All retained rows preserve their original bytes, order and metadata, including COMET scores.

### Result

| Corpus | Before | Removed | Remaining |
|---|---:|---:|---:|
| OpenSubtitles | 7,326 | 12 | 7,314 |
| SynEstParallel | 7,497 | 0 | 7,497 |
| Total | 14,823 | 12 | 14,811 |

Cumulative removals across Steps 2–3: 189 pairs. Remaining word counts: 229,249 English, 168,173 Estonian (397,422 total).

| Local scored file state | SHA-256 |
|---|---|
| Before removal | `3dd619ad95b84b4ad2068a03f318ceb7a9d5c330f4baf0b7e71692cb6aab151c` |
| After removal | `f176e583723a5c1b96c7e4b2d3e62bb3da43bf2a808f0326dcf6fdc3a09bd71e` |

Verified that the 12 removed IDs exactly match the reviewed list and the remaining dataset has 14,811 rows. Other heuristic filters and COMET thresholds are pending.


## Step 4 — Check for short Estonian targets

Date: 2026-12-18  
Status: complete

- Criterion: flag pairs with fewer than three Estonian whitespace-delimited words (`len(et.split()) < 3`).
- Before length-ratio filtering, 97 OpenSubtitles pairs met this criterion. The initial minimum of seven English words means every such pair necessarily exceeded the 3:1 word-count ratio threshold in Step 2.
- Checked all 14,811 remaining records. No pairs met the short-target criterion.

| Corpus | Before | Flagged | Remaining |
|---|---:|---:|---:|
| OpenSubtitles | 7,314 | 0 | 7,314 |
| SynEstParallel | 7,497 | 0 | 7,497 |
| Total | 14,811 | 0 | 14,811 |

The file checksum remains `f176e583723a5c1b96c7e4b2d3e62bb3da43bf2a808f0326dcf6fdc3a09bd71e`. Cumulative removals remain 189 pairs.


## Step 5 — Remove identical source and target texts

Date: 2026-12-18  
Status: complete (user reviewed and approved all 42 flagged pairs)

### Method

- Normalize each side for comparison using Python `" ".join(text.casefold().split())`.
- Remove the pair when the normalized English and Estonian texts are identical.
- The 42 flagged pairs were displayed for review. Of these, 40 matched exactly and 2 differed only in capitalization. They included untranslated English passages, foreign-language text, lyrics and bibliographic references.
- Updated `data/train/en-et.train15k_COMET.jsonl` in place, preserving the original bytes, order and metadata of retained records.

### Result

| Corpus | Before | Removed | Remaining |
|---|---:|---:|---:|
| OpenSubtitles | 7,314 | 5 | 7,309 |
| SynEstParallel | 7,497 | 37 | 7,460 |
| Total | 14,811 | 42 | 14,769 |

Cumulative removals across Steps 2–5: 231 pairs (1.54% of 15,000). Remaining word counts: 228,775 English, 167,699 Estonian (396,474 total).

| Local scored file state | SHA-256 |
|---|---|
| Before removal | `f176e583723a5c1b96c7e4b2d3e62bb3da43bf2a808f0326dcf6fdc3a09bd71e` |
| After removal | `f517ac6be88fec32248a9614e18e6a68879dcd2dfce09c6c2236863f8419ae3a` |

Verified that the 42 removed IDs exactly match the reviewed list and the remaining dataset has 14,769 rows. Further heuristic filters and COMET thresholds are pending.


## Step 6 — Remove pairs exceeding 100 words

Date: 2026-12-18  
Status: complete (user approved all eight flagged pairs)

### Method

- Count whitespace-delimited words independently on both sides.
- Reject pairs with `max(en_words, et_words) > 100`. A pair with exactly 100 words on its longer side is retained.
- All eight flagged pairs came from SynEstParallel, including flattened tables, a truncated passage and otherwise coherent long text.
- Updated `data/train/en-et.train15k_COMET.jsonl` in place, preserving the original bytes, order and metadata of retained records.

### Result

| Corpus | Before | Removed | Remaining |
|---|---:|---:|---:|
| OpenSubtitles | 7,309 | 0 | 7,309 |
| SynEstParallel | 7,460 | 8 | 7,452 |
| Total | 14,769 | 8 | 14,761 |

Cumulative removals across Steps 2–6: 239 pairs (1.59% of 15,000). Remaining word counts: 227,800 English, 166,959 Estonian (394,759 total).

| Local scored file state | SHA-256 |
|---|---|
| Before removal | `f517ac6be88fec32248a9614e18e6a68879dcd2dfce09c6c2236863f8419ae3a` |
| After removal | `7fc40358d43c80f0d5f50c151a3a521ea582aac6979e2b169f13356cd72b12d4` |

Verified that the eight removed IDs exactly match the reviewed list and the remaining dataset has 14,761 rows. Further heuristic filters and COMET thresholds are pending.


## Step 7 — Review and remove numerical inconsistencies

Date: 2026-12-18  
Status: complete (manual review of all 142 flagged pairs)

### Method

- Extract consecutive digit strings with Python `re.findall(r"\d+", text)` and compare their multisets using `collections.Counter`.
- Flagged 142 of the 14,761 remaining pairs (124 OpenSubtitles and 18 SynEstParallel).
- Reviewed each bilingual pair manually. Removed genuine quantity discrepancies, unsupported numerical additions, and substantive missing or unrelated content.
- Retained 93 flagged pairs, including equivalent digit/word spellings, decimal and thousands formatting, OCR spacing, ordinary unit conversions, localized grades, and translations with preserved core meaning.
- Updated `data/train/en-et.train15k_COMET.jsonl` in place, preserving the original bytes, order and metadata of retained records.

### Result

| Corpus | Before | Flagged | Removed | Remaining |
|---|---:|---:|---:|---:|
| OpenSubtitles | 7,309 | 124 | 41 | 7,268 |
| SynEstParallel | 7,452 | 18 | 8 | 7,444 |
| Total | 14,761 | 142 | 49 | 14,712 |

Cumulative removals across Steps 2–7: 288 pairs (1.92% of 15,000). Remaining word counts: 227,054 English, 166,362 Estonian (393,416 total).

| Local scored file state | SHA-256 |
|---|---|
| Before removal | `7fc40358d43c80f0d5f50c151a3a521ea582aac6979e2b169f13356cd72b12d4` |
| After removal | `bfa788f372fd5614219ce3a55290a5aa10e6f73a7208813d16e8a50d72f969ab` |

### Removed record IDs and reasons

| Record ID | Review finding |
|---|---|
| `os_571085` | Entire translation missing (subtitle placeholder). |
| `os_3738989` | Unrelated target with invented numbers. |
| `os_3888752` | Unrelated target with invented amount. |
| `os_908184` | Unrelated target with invented prices. |
| `os_11892221` | M3 and i8 missing; source content replaced. |
| `os_7923328` | Unrelated target with extra number. |
| `os_5599833` | Friendly forces warning omitted. |
| `os_6971802` | Unrelated target; 8% absent. |
| `os_5892118` | Different event and casualty counts. |
| `os_1819592` | Unsupported 10-year duration and extra CIA question. |
| `os_2540947` | Thirty-year duration omitted. |
| `os_1200275` | $3,200 amount and first sentence omitted. |
| `os_4169001` | 20-bore size omitted. |
| `os_10880358` | Reference to 5 omitted. |
| `os_3583858` | Target adds an unsupported 80–20 split. |
| `os_2119388` | Unrelated target describing 72 hours. |
| `os_8470489` | Specific lower-40 field reference omitted. |
| `os_3936881` | Additional source phrase omitted after age. |
| `os_1072199` | 491st home run omitted; distance conversion itself is valid. |
| `os_11154887` | Extra chip identification (HDAC 5) absent from source. |
| `os_327552` | Missing-persons clause omitted; expanded years are valid. |
| `os_2256925` | Unsupported 20-year duration and Manny reference. |
| `os_5952940` | Southbound route direction omitted; mile/kilometre conversion itself is valid. |
| `os_11517452` | One pound mistranslated as 2 kg, and 10 changes to 20. |
| `os_2992974` | Whether SG-1 survived is omitted. |
| `os_6885964` | Hitler's first clause and one testicle omitted. |
| `os_5536407` | Extra 24-hour statement absent from source. |
| `os_8421325` | 911 and the response about information are omitted. |
| `os_6379771` | Paralysis clause omitted. |
| `os_2762700` | 89 percent becomes 87 percent. |
| `os_1833504` | Immediate-action sentence omitted. |
| `os_4326204` | Five thousand dollars' worth becomes five litres. |
| `os_6836959` | Extra first-person age statement. |
| `os_8340397` | Unsupported 200 amount. |
| `os_6700722` | Unsupported amount and date added. |
| `os_629721` | Three or four pennies becomes unspecified coins. |
| `os_12231282` | Unsupported 50–60 cm depth added. |
| `os_4559497` | Extra 100% safety statement absent from source. |
| `os_6961637` | 10 million omitted. |
| `os_1930253` | Entire countdown omitted. |
| `os_5219929` | Unsupported 12-year marriage duration. |
| `syn_Web_2013_153` | Partly untranslated English source loses evening/luckily content. |
| `syn_Wikipedia_2021_402` | Veddas omitted; population statement becomes people spending time. |
| `syn_Wikipedia_Talk_2017_248` | Synthetic source inserts an erroneous R6-to-R6 correction. |
| `syn_Reference_Corpus_239` | End year (1967) and Kato/lead-character clause omitted. |
| `syn_DOAJ_669` | Article title and author/annotation content omitted. |
| `syn_DOAJ_46` | Minimum age over 25 omitted. |
| `syn_Web_2017_310` | Second-partition information omitted. |
| `syn_Feeds_286` | 27 games omitted. |

Verified that exactly the 49 manually selected IDs were removed and the remaining dataset has 14,712 rows. The other 93 digit-sequence mismatches were retained intentionally.


## Step 8 — Remove low-alphabetic-content pairs

Date: 2026-12-18  
Status: complete (user approved removal of the single flagged pair)

### Method

- Compute the fraction of alphabetic Unicode characters (Python `str.isalpha()`) among non-whitespace characters independently for English and Estonian.
- Flag a pair if the fraction for either side is below 0.50.
- The remaining dataset contained a single match, `os_6078917`, an English spoken numerical sequence with an Estonian digit-only target. Alphabetic fractions were 80.6% in English and 0% in Estonian.
- Removed the pair after review. Updated `data/train/en-et.train15k_COMET.jsonl` in place, preserving the original bytes, order and metadata of retained records.

### Result

| Corpus | Before | Removed | Remaining |
|---|---:|---:|---:|
| OpenSubtitles | 7,268 | 1 | 7,267 |
| SynEstParallel | 7,444 | 0 | 7,444 |
| Total | 14,712 | 1 | 14,711 |

Cumulative removals across Steps 2–8: 289 pairs (1.93% of 15,000). Remaining word counts: 227,041 English, 166,353 Estonian (393,394 total).

| Local scored file state | SHA-256 |
|---|---|
| Before removal | `bfa788f372fd5614219ce3a55290a5aa10e6f73a7208813d16e8a50d72f969ab` |
| After removal | `8cba8df0f0bedd922c85228a740e377aa2e1a2f93d13d84c7c7f0ae37b6fb433` |

Verified that the single removed ID matches the reviewed pair and the remaining dataset has 14,711 rows.


## Step 9 — Language identification (review in progress)

Date: 2026-12-18  
Status: complete. All 110 high-confidence candidates reviewed; 81 removed and 29 retained.

### Method

- Run [fastText language identification](https://fasttext.cc/docs/en/language-identification.html) independently on each side, expecting English (`en`) and Estonian (`et`). Collapse whitespace before prediction.
- A pair is flagged if its predicted top language differs from the expected language on either side and the returned confidence for that prediction is at least 0.80.
- The full `lid.176.bin` model (SHA-256 `7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e`) was used for the final review in a temporary local Python environment with `fasttext-wheel==0.9.2`. The compressed model was also checked and produced more questionable predictions (161 flags versus 110).
- The full model found 995 unique pairs with unexpected top-language predictions at any confidence. The conservative 0.80 threshold identified 110 candidates (36 OpenSubtitles and 74 SynEstParallel).
- Review pages are ordered by the maximum confidence among wrong-language sides, descending, with ID as the tie-breaker. Predictions are reviewed manually because valid Estonian sentences may be classified as Finnish.

### Page 1 removal

User approved removal of all ten entries on page 1. Both sides of all ten were classified as Finnish with high confidence.

Removed IDs: `syn_DOAJ_104`, `syn_DOAJ_666`, `syn_DOAJ_165`, `syn_DOAJ_253`, `syn_DOAJ_40`, `syn_DOAJ_236`, `syn_DOAJ_481`, `syn_DOAJ_537`, `syn_DOAJ_309`, `syn_DOAJ_212`.

| Corpus | Before | Flagged in original review | Removed on page 1 | Remaining training pairs |
|---|---:|---:|---:|---:|
| OpenSubtitles | 7,267 | 36 | 0 | 7,267 |
| SynEstParallel | 7,444 | 74 | 10 | 7,434 |
| Total | 14,711 | 110 | 10 | 14,701 |

Cumulative removals across Steps 2–9 (so far): 299 pairs (1.99% of 15,000). Remaining word counts: 226,906 English, 166,217 Estonian (393,123 total).

| Local scored file state | SHA-256 |
|---|---|
| Before language-ID removal | `8cba8df0f0bedd922c85228a740e377aa2e1a2f93d13d84c7c7f0ae37b6fb433` |
| After page 1 removal | `c67705c9d677ce4f97011f5f7ac7ba5dda2fc6a11247f48b898a83d773188ac8` |

Verified that exactly the ten approved IDs were removed in place, retaining the original bytes, order and metadata of all remaining records. The remaining review candidates continue from page 2 of the original review.


### Page 2 removal

User confirmed removal of all ten entries on original review page 2.

Removed IDs: `syn_DOAJ_486`, `syn_DOAJ_322`, `syn_DOAJ_299`, `syn_DOAJ_93`, `os_6047`, `syn_DOAJ_4`, `syn_DOAJ_475`, `syn_DOAJ_171`, `syn_DOAJ_69`, `syn_DOAJ_272`.

| Corpus | Before | Removed on page 2 | Remaining training pairs | Remaining review candidates |
|---|---:|---:|---:|---:|
| OpenSubtitles | 7,267 | 1 | 7,266 | 35 |
| SynEstParallel | 7,434 | 9 | 7,425 | 55 |
| Total | 14,701 | 10 | 14,691 | 90 |

Cumulative language-ID removals: 20. Cumulative removals across Steps 2–9 (so far): 309 pairs (2.06% of 15,000). Remaining word counts: 226,664 English, 165,993 Estonian (392,657 total).

| Local scored file state | SHA-256 |
|---|---|
| Before page 2 removal | `c67705c9d677ce4f97011f5f7ac7ba5dda2fc6a11247f48b898a83d773188ac8` |
| After page 2 removal | `98f9009f9c5914a6957aa33a049fdc5b0e094bfaebf47999dcef7828c761b5c8` |

Verified exactly the ten approved IDs were removed. The language-ID review continues on original pages 3–11.


### Page 3 removal

User confirmed removal of all ten entries on original review page 3. All ten came from SynEstParallel, including English-copy and predominantly Finnish pairs.

Removed IDs: `syn_Feeds_129`, `syn_DOAJ_419`, `syn_DOAJ_431`, `syn_DOAJ_23`, `syn_DOAJ_100`, `syn_DOAJ_576`, `syn_DOAJ_74`, `syn_DOAJ_410`, `syn_DOAJ_101`, `syn_DOAJ_459`.

| Corpus | Before | Removed on page 3 | Remaining training pairs | Remaining review candidates |
|---|---:|---:|---:|---:|
| OpenSubtitles | 7,266 | 0 | 7,266 | 35 |
| SynEstParallel | 7,425 | 10 | 7,415 | 45 |
| Total | 14,691 | 10 | 14,681 | 80 |

Cumulative language-ID removals: 30. Cumulative removals across Steps 2–9 (so far): 319 pairs (2.13% of 15,000). Remaining word counts: 226,419 English, 165,757 Estonian (392,176 total).

| Local scored file state | SHA-256 |
|---|---|
| Before page 3 removal | `98f9009f9c5914a6957aa33a049fdc5b0e094bfaebf47999dcef7828c761b5c8` |
| After page 3 removal | `06770009da04cc354455f8dd611b89c7f2e193d66916ad3e568ea188f77cf189` |

Verified exactly the ten approved IDs were removed. The language-ID review continues on original pages 4–11.


### Page 4 removal

User confirmed removal of all ten entries on original review page 4, including Portuguese and Italian text, Finnish text and untranslated English targets.

Removed IDs: `os_8117653`, `syn_DOAJ_618`, `syn_DOAJ_406`, `syn_DOAJ_242`, `syn_DOAJ_80`, `syn_DOAJ_281`, `syn_DOAJ_345`, `syn_Fiction_100`, `syn_DOAJ_128`, `syn_DOAJ_574`.

| Corpus | Before | Removed on page 4 | Remaining training pairs | Remaining review candidates |
|---|---:|---:|---:|---:|
| OpenSubtitles | 7,266 | 1 | 7,265 | 34 |
| SynEstParallel | 7,415 | 9 | 7,406 | 36 |
| Total | 14,681 | 10 | 14,671 | 70 |

Cumulative language-ID removals: 40. Cumulative removals across Steps 2–9 (so far): 329 pairs (2.19% of 15,000). Remaining word counts: 226,216 English, 165,551 Estonian (391,767 total).

| Local scored file state | SHA-256 |
|---|---|
| Before page 4 removal | `06770009da04cc354455f8dd611b89c7f2e193d66916ad3e568ea188f77cf189` |
| After page 4 removal | `04390c814d7028542d45082f7d17efb95e7e613063e88fc9706223da1c8d07f6` |

Verified exactly the ten approved IDs were removed. The language-ID review continues on original pages 5–11.


### Page 5 review and removal

User approved removal of the eight invalid pairs on original review page 5. All eight were from SynEstParallel, including English-copy and Finnish text. Two valid OpenSubtitles translations were retained after manual review (`os_9909849`, `os_10489100`).

Removed IDs: `syn_DOAJ_25`, `syn_DOAJ_39`, `syn_DOAJ_627`, `syn_DOAJ_48`, `syn_DOAJ_681`, `syn_DOAJ_296`, `syn_DOAJ_2`, `syn_DOAJ_159`.

| Corpus | Before | Removed on page 5 | Remaining training pairs | Pending review candidates |
|---|---:|---:|---:|---:|
| OpenSubtitles | 7,265 | 0 | 7,265 | 32 |
| SynEstParallel | 7,406 | 8 | 7,398 | 28 |
| Total | 14,671 | 8 | 14,663 | 60 |

Cumulative language-ID removals: 48; two previously flagged pairs confirmed valid and retained. Cumulative removals across Steps 2–9 (so far): 337 pairs (2.25% of 15,000). Remaining word counts: 225,999 English, 165,335 Estonian (391,334 total).

| Local scored file state | SHA-256 |
|---|---|
| Before page 5 removal | `04390c814d7028542d45082f7d17efb95e7e613063e88fc9706223da1c8d07f6` |
| After page 5 removal | `4edfcfaadb14249c93047de8d308538aab8fa7e01658685b74e4d76ca1b558c8` |

Verified exactly the eight approved IDs were removed and both valid translations were preserved. The language-ID review continues on original pages 6–11.


### Page 6 removal

User confirmed removal of all ten entries on original review page 6, including the two previously recommended for retention (`syn_Web_2017_330`, `os_5871529`) due to their mixed-language content.

Removed IDs: `syn_DOAJ_223`, `os_8648540`, `syn_DOAJ_678`, `syn_DOAJ_675`, `os_5165362`, `syn_Web_2017_330`, `syn_DOAJ_436`, `syn_DOAJ_617`, `os_5871529`, `syn_DOAJ_501`.

| Corpus | Before | Removed on page 6 | Remaining training pairs | Pending review candidates |
|---|---:|---:|---:|---:|
| OpenSubtitles | 7,265 | 3 | 7,262 | 29 |
| SynEstParallel | 7,398 | 7 | 7,391 | 21 |
| Total | 14,663 | 10 | 14,653 | 50 |

Cumulative language-ID removals: 58; two previously flagged pairs confirmed valid and retained. Cumulative removals across Steps 2–9 (so far): 347 pairs (2.31% of 15,000). Remaining word counts: 225,791 English, 165,140 Estonian (390,931 total).

| Local scored file state | SHA-256 |
|---|---|
| Before page 6 removal | `4edfcfaadb14249c93047de8d308538aab8fa7e01658685b74e4d76ca1b558c8` |
| After page 6 removal | `e713ea79a697ff76015a577fed97495c5dce20bbea036cac3f4a325a0c205ed2` |

Verified exactly the ten approved IDs were removed. The language-ID review continues on original pages 7–11.


### Page 7 review and removal

User approved removal of the eight invalid pairs on original review page 7. All eight were from SynEstParallel, including English-copy, German and Finnish text. Two valid OpenSubtitles translations were retained after manual review (`os_6935306`, `os_11503915`).

Removed IDs: `syn_DOAJ_50`, `syn_DOAJ_464`, `syn_DOAJ_458`, `syn_DOAJ_490`, `syn_DOAJ_392`, `syn_DOAJ_663`, `syn_DOAJ_83`, `syn_DOAJ_5`.

| Corpus | Before | Removed on page 7 | Remaining training pairs | Pending review candidates |
|---|---:|---:|---:|---:|
| OpenSubtitles | 7,262 | 0 | 7,262 | 27 |
| SynEstParallel | 7,391 | 8 | 7,383 | 13 |
| Total | 14,653 | 8 | 14,645 | 40 |

Cumulative language-ID removals: 66; four previously flagged pairs confirmed valid and retained. Cumulative removals across Steps 2–9 (so far): 355 pairs (2.37% of 15,000). Remaining word counts: 225,677 English, 165,021 Estonian (390,698 total).

| Local scored file state | SHA-256 |
|---|---|
| Before page 7 removal | `e713ea79a697ff76015a577fed97495c5dce20bbea036cac3f4a325a0c205ed2` |
| After page 7 removal | `1e2687b32fefe627fd825b6ce8d4825891fcbec282db416207e7a2deed69d4fb` |

Verified exactly the eight approved IDs were removed and both valid translations were preserved. The language-ID review continues on original pages 8–11.


### Page 8 review and removal

User approved removal of the three invalid pairs on original review page 8. All three were untranslated English targets from SynEstParallel.

Removed IDs: `syn_DOAJ_572`, `syn_DOAJ_511`, `syn_DOAJ_383`.

Retained valid OpenSubtitles pairs: `os_1295128`, `os_2603090`, `os_811154`, `os_1485403`, `os_2939275`, `os_8211953`, `os_7196831`.

| Corpus | Before | Removed on page 8 | Remaining training pairs | Pending review candidates |
|---|---:|---:|---:|---:|
| OpenSubtitles | 7,262 | 0 | 7,262 | 20 |
| SynEstParallel | 7,383 | 3 | 7,380 | 10 |
| Total | 14,645 | 3 | 14,642 | 30 |

Cumulative language-ID removals: 69; 11 previously flagged pairs confirmed valid and retained. Cumulative removals across Steps 2–9 (so far): 358 pairs (2.39% of 15,000). Remaining word counts: 225,615 English, 164,958 Estonian (390,573 total).

| Local scored file state | SHA-256 |
|---|---|
| Before page 8 removal | `1e2687b32fefe627fd825b6ce8d4825891fcbec282db416207e7a2deed69d4fb` |
| After page 8 removal | `77cda6f500f8e2e387b6629c13d97306df1dacd618babf012d2f23de99c5a6a9` |

Verified exactly the three approved IDs were removed and all seven reviewed valid Estonian translations were preserved. The language-ID review continues on original pages 9–11.


### Page 9 review and removal

User approved removal of three invalid pairs on original review page 9, consisting of garbled lyrics, an untranslated English target and mismatched content.

Removed IDs: `os_233199`, `syn_DOAJ_7`, `os_3898438`.

Retained valid-language pairs: `os_12249537`, `os_11246840`, `os_11867387`, `syn_Balanced_Corpus_165`, `syn_Balanced_Corpus_506`, `os_11602034`, `os_5999997`.

| Corpus | Before | Removed on page 9 | Remaining training pairs | Pending review candidates |
|---|---:|---:|---:|---:|
| OpenSubtitles | 7,262 | 2 | 7,260 | 13 |
| SynEstParallel | 7,380 | 1 | 7,379 | 7 |
| Total | 14,642 | 3 | 14,639 | 20 |

Cumulative language-ID removals: 72; 18 previously flagged pairs confirmed valid and retained. Cumulative removals across Steps 2–9 (so far): 361 pairs (2.41% of 15,000). Remaining word counts: 225,566 English, 164,911 Estonian (390,477 total).

| Local scored file state | SHA-256 |
|---|---|
| Before page 9 removal | `77cda6f500f8e2e387b6629c13d97306df1dacd618babf012d2f23de99c5a6a9` |
| After page 9 removal | `96241fc2b5d24e7e553ccb9c1a77622ff458a4cd73785a1df482df4bbab0026f` |

Verified exactly the three approved IDs were removed and all seven reviewed valid-language pairs preserved. The language-ID review continues on original pages 10–11.


### Page 10 review and removal

User requested retention of the first three pairs only on original review page 10. The other seven were removed, including three pairs initially recommended for retention.

Removed IDs: `syn_DOAJ_674`, `os_4222837`, `os_9564768`, `os_643028`, `syn_DOAJ_238`, `os_10258001`, `os_11033442`.

Retained IDs: `os_8056154`, `syn_Reference_Corpus_388`, `syn_Web_2019_401`.

| Corpus | Before | Removed on page 10 | Remaining training pairs | Pending review candidates |
|---|---:|---:|---:|---:|
| OpenSubtitles | 7,260 | 5 | 7,255 | 7 |
| SynEstParallel | 7,379 | 2 | 7,377 | 3 |
| Total | 14,639 | 7 | 14,632 | 10 |

Cumulative language-ID removals: 79; 21 previously flagged pairs confirmed valid and retained. Cumulative removals across Steps 2–9 (so far): 368 pairs (2.45% of 15,000). Remaining word counts: 225,466 English, 164,830 Estonian (390,296 total).

| Local scored file state | SHA-256 |
|---|---|
| Before page 10 removal | `96241fc2b5d24e7e553ccb9c1a77622ff458a4cd73785a1df482df4bbab0026f` |
| After page 10 removal | `b02fae920eceda5bc2d4d44c112667de9f966c2725b9e56ab362160ec00e397a` |

Verified exactly the seven approved IDs were removed and all three explicitly retained translations were preserved. The language-ID review continues on original page 11.


### Page 11 review and removal

User approved removal of two invalid pairs on original review page 11. Both targets were Estonian, but the translations contained significant semantic errors (incorrect rendering of a carried motion and a reversal of a logical condition).

Removed IDs: `os_2884830`, `os_6288893`.

Retained IDs: `os_11276047`, `syn_DOAJ_218`, `os_10784919`, `os_10134687`, `os_12345905`, `syn_Web_2013_408`, `syn_Web_2017_230`, `os_6791304`.

| Corpus | Before | Removed on page 11 | Remaining training pairs | Pending review candidates |
|---|---:|---:|---:|---:|
| OpenSubtitles | 7,255 | 2 | 7,253 | 0 |
| SynEstParallel | 7,377 | 0 | 7,377 | 0 |
| Total | 14,632 | 2 | 14,630 | 0 |

Remaining word counts: 225,449 English, 164,817 Estonian (390,266 total).

| Local scored file state | SHA-256 |
|---|---|
| Before page 11 removal | `b02fae920eceda5bc2d4d44c112667de9f966c2725b9e56ab362160ec00e397a` |
| After page 11 removal | `91ddea4bf22ee00074a7e8a5ef097ebafef6aae14899fedc18c850c55077b9e0` |

### Final language-ID review summary

All 110 high-confidence candidates (original pages 1–11) were manually reviewed.

| Corpus | Before Step 9 | Flagged | Removed | Retained after review | After Step 9 |
|---|---:|---:|---:|---:|---:|
| OpenSubtitles | 7,267 | 36 | 14 | 22 | 7,253 |
| SynEstParallel | 7,444 | 74 | 67 | 7 | 7,377 |
| Total | 14,711 | 110 | 81 | 29 | 14,630 |

- Removed 81/110 reviewed candidates (73.64%), equivalent to 0.55% of the dataset entering Step 9.
- Retained 29/110 reviewed candidates (26.36%) after identifying valid or acceptable translations, including Estonian examples misclassified as Finnish.
- The removals reflect wrong languages, mixed-language or copied content, and some translation-quality findings from the manual review. There were 885 additional unexpected top predictions below the review confidence threshold, which were outside this manual review.
- Verification confirmed the final membership of all 110 original candidates, 14,630 unique remaining IDs, and a finite COMET score for every retained row.

Cumulative removal across all cleaning steps to date: 370 pairs (2.47% of the original 15,000). The language-ID review is complete.


## Step 10 — Correct legacy Estonian character encoding

Date: 2026-12-18  
Status: complete

### Method

- Identified 26 Estonian targets containing legacy `þ`, `ð`, `Þ` or `Ð` substitutions.
- Displayed each original parallel pair and proposed correction for user review.
- Applied `þ → ž`, `Þ → Ž`, `ð → š` and `Ð → Š` to the Estonian target only.
- Removed approved pair `os_502303` because its English source and Estonian target were clearly mismatched. Corrected the other 25 targets (24 OpenSubtitles and one SynEstParallel).
- Replaced 26 characters in total: 14 instances of `þ`, 11 instances of `ð` and one instance of `Ð`. No flagged legacy characters remain in Estonian targets.
- Updated `data/train/en-et.train15k_COMET.jsonl` in place. All unaffected rows preserve their original bytes, while corrected records preserve the English text, ordering and other original fields.
- Existing COMET scores on the 25 modified records remain scores for the pre-correction text. They should be recomputed or explicitly tracked as historical values when applying the later COMET filter.

Corrected IDs: `os_4913689`, `os_12155883`, `os_6653566`, `os_9624082`, `os_10949887`, `os_4131640`, `os_481152`, `os_5993952`, `os_4846591`, `os_2502477`, `os_9739078`, `os_9412467`, `os_499974`, `syn_Fiction_576`, `os_445798`, `os_3812066`, `os_6798595`, `os_10441526`, `os_6295038`, `os_4115985`, `os_9783978`, `os_6792498`, `os_6186973`, `os_5555756`, `os_7762409`.

### Result

| Corpus | Before | Corrected and retained | Removed | Remaining |
|---|---:|---:|---:|---:|
| OpenSubtitles | 7,253 | 24 | 1 | 7,252 |
| SynEstParallel | 7,377 | 1 | 0 | 7,377 |
| Total | 14,630 | 25 | 1 | 14,629 |

Cumulative removals across Steps 2–10: 371 pairs (2.47% of 15,000). Remaining word counts: 225,438 English, 164,806 Estonian (390,244 total).

| Local scored file state | SHA-256 |
|---|---|
| Before encoding correction | `91ddea4bf22ee00074a7e8a5ef097ebafef6aae14899fedc18c850c55077b9e0` |
| After encoding correction and removal | `5233b974c1afbe14b6eb1da9fbf36aa9493575bb45291bca41d025247e92c4cf` |

Verified that exactly the 25 reviewed targets were corrected, the approved mismatched pair was removed, and the remaining dataset has 14,629 records.


## Step 11 — Check consecutive repeated words

Date: 2026-12-18  
Status: complete

- Flagged occurrences of at least three consecutive identical word tokens (Unicode-aware, case-insensitive regular expression `\b(\w+)(?:\s+\1){2,}\b`).
- Reviewed six flagged pairs. User approved two removals: `syn_DOAJ_179` (corrupted text) and `os_12113676` (whole dialogue turn omitted).
- Retained four pairs with legitimate or acceptable repetition: `syn_DOAJ_301`, `os_5669757`, `os_10714294`, `os_6843794`.
- Updated `data/train/en-et.train15k_COMET.jsonl` in place, preserving the original bytes, order and metadata of retained records.

| Corpus | Before | Flagged | Removed | Remaining |
|---|---:|---:|---:|---:|
| OpenSubtitles | 7,252 | 4 | 1 | 7,251 |
| SynEstParallel | 7,377 | 2 | 1 | 7,376 |
| Total | 14,629 | 6 | 2 | 14,627 |

Cumulative removals across Steps 2–11: 373 pairs (2.49% of 15,000). Remaining word counts: 225,414 English, 164,790 Estonian (390,204 total).

| Local scored file state | SHA-256 |
|---|---|
| Before repeated-word removal | `5233b974c1afbe14b6eb1da9fbf36aa9493575bb45291bca41d025247e92c4cf` |
| After repeated-word removal | `dd22788246c0e89a39eb1cdb404b22afdb33d97f3c49596c9f84a3c18023e0d4` |

Verified exactly the two approved IDs were removed and all four other flagged pairs were retained.


## Step 12 — Remove subtitle and music-marker pairs

Date: 2026-12-18  
Status: complete

- Flagged standalone subtitle/music symbols `#`, `♪` and `♫` at word boundaries on either side, using the pattern `(?:^|\s)[#♪♫](?:\s|$)`.
- All 17 matches were from OpenSubtitles. User approved removing all 17, including otherwise legitimate lyric translations.
- Updated `data/train/en-et.train15k_COMET.jsonl` in place, preserving the original bytes, order and metadata of retained records.

Removed IDs: `os_6582504`, `os_4530229`, `os_11051515`, `os_5621738`, `os_11409469`, `os_1047572`, `os_291619`, `os_286887`, `os_6719908`, `os_10808941`, `os_4311826`, `os_5663634`, `os_8173179`, `os_411202`, `os_12133772`, `os_2051662`, `os_7596129`.

| Corpus | Before | Removed | Remaining |
|---|---:|---:|---:|
| OpenSubtitles | 7,251 | 17 | 7,234 |
| SynEstParallel | 7,376 | 0 | 7,376 |
| Total | 14,627 | 17 | 14,610 |

Cumulative removals across Steps 2–12: 390 pairs (2.60% of 15,000). Remaining word counts: 225,251 English, 164,679 Estonian (389,930 total).

| Local scored file state | SHA-256 |
|---|---|
| Before subtitle-marker removal | `dd22788246c0e89a39eb1cdb404b22afdb33d97f3c49596c9f84a3c18023e0d4` |
| After subtitle-marker removal | `76775409df353596eab0d98992b5c41a276e24e3cba7f23642eba478c5dbd7cd` |

Verified exactly the 17 approved IDs were removed and 14,610 records remain.


## Step 13 — Create top-COMET training subsets

Date: 2026-12-18  
Status: complete

### Method

- Input: the current 14,610-pair heuristically cleaned `data/train/en-et.train15k_COMET.jsonl`.
- Rank all rows by the stored `meta.COMET` value in descending order. For identical scores, retain the input ordering as a deterministic tie-breaker.
- Select the first 10,000 rows as `data/train/en-et.train10k.jsonl` and the first 5,000 as `data/train/en-et.train5k.jsonl`, matching the requested file sizes.
- Both output files are ordered from highest to lowest COMET score. The 5k file is a strict, byte-identical prefix of the 10k file, and the 14,610-row input is preserved.
- Selection uses the existing stored scores as requested. The SynEstParallel and OpenSubtitles scores were computed in different directions (see Step 1), and corrected Estonian text still has the pre-correction score in 11 selected 10k records and three selected 5k records (see Step 10).

### Result

| Dataset | Pairs | OpenSubtitles | SynEstParallel | English words | Estonian words | Total words |
|---|---:|---:|---:|---:|---:|---:|
| Heuristic-cleaned input | 14,610 | 7,234 | 7,376 | 225,251 | 164,679 | 389,930 |
| Top 10k | 10,000 | 4,151 | 5,849 | 160,345 | 117,963 | 278,308 |
| Top 5k | 5,000 | 2,403 | 2,597 | 69,531 | 52,671 | 122,202 |

| Dataset | Minimum COMET | Mean COMET | Maximum COMET |
|---|---:|---:|---:|
| Top 10k | 0.769351 | 0.857380 | 0.917041 |
| Top 5k | 0.866211 | 0.886472 | 0.917041 |

At the 5k cutoff, 28 input records share the score 0.8662109375. The first 15 of those records in input order were retained. The 10k cutoff had one record at its minimum score.

| File | SHA-256 |
|---|---|
| Input `en-et.train15k_COMET.jsonl` | `76775409df353596eab0d98992b5c41a276e24e3cba7f23642eba478c5dbd7cd` |
| `en-et.train10k.jsonl` | `15530a0c082dcafc228af92171920517deecbe8dd4a788b71c6aa0ead40c4975` |
| `en-et.train5k.jsonl` | `3c73f6a177cb29f0bc644fbcf626c2d780aafd2e3601321c2a7caeef6f8d4f4a` |

Verified exact output sizes, correct score ranking, deterministic tie selection, unique IDs, preservation of selected records, nested 5k/10k membership, and unchanged input checksum.


## Subsequent cleaning steps

Pending. For each completed step, append its date, input and output filenames, method and parameters, corpus counts before and after, execution details, verification results and any relevant findings.
