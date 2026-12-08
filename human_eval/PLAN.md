# Human evaluation plan (draft v0.2, Hendrik, 2026-12-08)

**Goal.** Measure, with human judgement, whether fine-tuning on the uncleaned 15K data (`.all15k`) changed translation
quality compared with each model's baseline. Our automatic metrics disagree on this: for Apertus, chrF++ fell by
1.89 while the LLM judge rose by 0.94. Lisa asked for a human evaluation of 50–100 segments.
`PROTOCOL.md` already commits us to doing one.

## 1. What each of us rates

**Everyone rates the same 15 WMT25 segments (51 source sentences, 1132 English words).**
Each person rates their own model's baseline and `.all15k` output on all of them. Everyone also rates
`WMT25:IRB-MT` on all 15, so the three of us score 15 identical texts.

| | Hendrik | Ahto | Martin |
|---|---|---|---|
| model | `llama` | `apertus` | `gemma` |
| systems rated | `llama`, `llama.all15k` | `apertus`, `apertus.all15k` | `gemma`, `gemma.all15k` |
| + IRB-MT on all 15 segments | ✓ | ✓ | ✓ |
| **ratings** | 15×3 = **45** | 45 | 45 |

That's about 2 hours each. Sentences by domain: literary 14, news 14, social 12, speech 11.
Sentence counts are approximate: the text is split on `. ! ? …` and line breaks.

| segment | domain | sentences | words | calibration |
|---|---|---:|---:|:---:|
| `literary_#_rink_rats_chapter2_#_0` | literary | 6 | 82 | ✓ |
| `news_#_guardian.230737_#_1` | news | 3 | 94 | ✓ |
| `speech_#_vid_OmK3XTCDbbs_#_0` | speech | 6 | 134 | ✓ |
| `social_#_114300646822630777_#_6` | social | 4 | 80 | ✓ |
| `literary_#_rink_rats_chapter2_#_22` | literary | 8 | 114 |  |
| `news_#_guardian.231311_#_3` | news | 3 | 82 |  |
| `news_#_en.ndtv.com.357237_#_1` | news | 3 | 92 |  |
| `news_#_guardian.229338_#_6` | news | 2 | 74 |  |
| `news_#_nytimes.153341_#_0` | news | 1 | 8 |  |
| `news_#_brisbanetimes.com.au.306576_#_2` | news | 2 | 54 |  |
| `social_#_114417630342798842_#_3` | social | 3 | 39 |  |
| `social_#_114157282362077575_#_0` | social | 2 | 42 |  |
| `social_#_114174389242714730_#_5` | social | 3 | 52 |  |
| `speech_#_vid_nNjtLybPRjM_#_0` | speech | 3 | 101 |  |
| `speech_#_vid_rU8nY03Lo5s_#_0` | speech | 2 | 84 |  |

How the segments were chosen (`make_sheets.py`, seed 42, written to `selection.json`):

- **Ahto's 4:** Ahto's picks, all from the judge's `pilot_ids`, one per domain. On these 4, IRB-MT's
  official WMT25 ESA scores are 7.5, 26.0, 22.5 and 56.0.
- **Extra (11):** a random draw per domain, limited to short segments (at most 120 words, and at most 8 / 3 / 3 / 5
  sentences for literary / news / social / speech), with at most one segment per document. The exception is literary,
  where WMT25 has only one document. Literary 1, news 5, social 3, speech 2. The documents used for the worked examples
  in section 4 are excluded.
- **Calibration system:** `WMT25:IRB-MT`, rated on all 15 segments (official ESA on them: 7.5–73, mean 37.3). It is one of the six systems the judge was checked on, so it has judge scores on Ahto's 4,
  and its official scores on these segments are spread out.

## 2. Files

Source data (team repo `transformers-mt`, read only):

| what | file | fields used |
|---|---|---|
| English source | `data/eval/wmt25.en-et.jsonl` | `id`, `domain`, `src` (**`ref` is not shown to annotators**) |
| our outputs | `outputs/wmt25/<model>.jsonl`, `outputs/wmt25/<model>.all15k.jsonl` | `id`, `hyp` |
| IRB-MT output + official ESA | `data/eval/wmt25.en-et.systems.jsonl` | `id`, `system`, `hyp`, `human` |
| judge scores | `outputs/llm_as_judge/segments/<model>.jsonl`, `.../calibration/IRB-MT.jsonl` | `id`, `judge_score` |

This folder (`transformers/human_eval/`):

- `make_sheets.py` builds the sheets (deterministic). Each person's model is set in `ANNOTATORS`; `--only <name>` rebuilds one sheet.
- `sheets/esa_<name>.xlsx` is **where you write your scores**: the `rate` tab, plus a `guidelines` tab.
- `keys/key_<name>.json` maps each item to its segment and system. **Don't open your key until you have finished.**
- `collect.py` turns filled sheets into `results/human_esa.jsonl` and prints the analysis in section 5.
- `v0.1/` holds the previous draft (12 shared + 13 own segments per person), for reference.

## 3. Sheet layout and blinding

Each row is one candidate translation. The candidates for a segment are grouped together: the source is shown once,
and the candidates are labelled A/B(/C) in random order. Segments appear in random order. Columns to fill: **error
spans**, **# minor**, **# major**, **score 0–100**, and an optional note. System names never appear in the sheet.

Candidates are grouped by segment on purpose. Seeing them side by side keeps a person's scores for the same source
consistent with each other, and our main result is a paired difference on the same segment.

Known limitation: blinding is imperfect, because a repetition loop gives away a baseline output, especially for
Llama (67/190 baseline outputs hit the token cap, versus 9 after fine-tuning). We will say this in the report.

## 4. Scoring convention: ESA (as in WMT24/25)

1. **Mark error spans.** Copy each wrong stretch of the Estonian into the spans column as `"text" = minor` or `"text" = major`.
   - *minor:* the meaning still gets through (case ending, awkward word order, style).
   - *major:* meaning is changed or lost, or the reader would stumble (mistranslation, omission, addition, wrong term, nonsense).
   - For an omission, write `[MISSING: …] = major`. Text that isn't Estonian is one span, marked major if it carries meaning.
2. **Count** the minor and major errors.
3. **Score 0–100** for the whole translation, after marking the spans. The anchors are 0 = no meaning preserved / not
   Estonian, 33 = some meaning, but major errors dominate, 66 = most meaning preserved with few major errors,
   100 = perfect. Use the full range.
4. **Repetition loops:** rate the text up to the first repetition as normal. Then mark the repeated tail as **one** span,
   `[LOOP from: …] = major`. An output that is mostly loop belongs in 0–33. Don't drop these outputs: dropping them
   would favour the baseline.
5. **No reference.** We rate against the English source only, like WMT25 ESA and our LLM judge, so our scores are on
   the same footing as both.

**Worked example** (segment `social_#_114151944720213193_#_6`, which is not in anyone's sample; output from `llama.all15k`):

> EN: Back to T9. SMS was a cool new invention in the GSM standard, because providers needed text transmissions anyway why not open it for a quick chat at 15 cents per 160 characters (ascii that is my friends)
>
> ET: Tagasi T9. SMS oli GSM standardis küll uus koolik leiutis, sest kasutajad vajavad teksti edastamist ikka miks mitte avada seda kiireks kõneksõnumiks 15 senti eest 160 märkuga (ascii see on mu sõbrad)

| span | severity | why |
|---|---|---|
| `"koolik"` | major | not "cool"; *koolik* is "colic" |
| `"kasutajad"` | major | "users" instead of "providers": wrong actor |
| `"kõneksõnumiks"` | major | "voice message" instead of "chat" |
| `"Tagasi T9"` | minor | missing *juurde*, meaning still clear |
| `"vajavad"` | minor | present tense instead of past |
| `"15 senti eest"` | minor | case: *15 sendi eest* |
| `"160 märkuga"` | minor | wrong case, "per" lost (*160 tähemärgi kohta*) |
| `"(ascii see on mu sõbrad)"` | minor | word-for-word, awkward |

Sheet entry: spans column = one line per row above (e.g. `"koolik" = major`), **# minor 5, # major 3, score ≈ 45**: the main
claim (SMS was a new GSM invention, opened for chatting at 15 cents per 160 characters) survives, but three meaning errors.

**Omission example** (`news_#_guardian.228996_#_0`, `tower.all15k`):

> EN: This will be the year that Guinness loses its cool. Cheers to that!
>
> ET: See saab olla aasta, mil Guinness oma viiletuse kaotanud.

Spans: `[MISSING: Cheers to that!] = major`, `"viiletuse" = major` (not a word, idiom lost), `"saab olla" = minor`
("can be" instead of "will be"), `"kaotanud" = minor` (wrong verb form). **# minor 2, # major 2, score ≈ 30.**

**Loop example** (`news_#_newrepublic.com.12623_#_0`, `llama` baseline, hit the token cap):

> EN: Musk's Threats Suddenly Darken as Trump Legal Losses Trigger MAGA Fury
>
> ET: Muski uhendused ükskordiselt tumelevad, kui Trumpi juridilised kaotused MAGA rahvusliidu hüvitavad
> Muski uhendused ükskordiselt tumelevad, kui Trumpi juridilised kaotused MAGA rahvusliidu hüvitavad.
> Maga rahvusliidu liikmete seas on hüvitavat hüve, kui Trumpi juridilised kaotused tulevad esile.
> Maga rahvusliidu liikmete seas on hüvitavat hüve, … (repeats until cut off)

Annotate the first sentence normally: `"uhendused" = major` (connections, not threats), `"ükskordiselt" = major` ("once",
not "suddenly"), `"MAGA rahvusliidu hüvitavad" = major` (fury lost), `"tumelevad" = minor`, `"juridilised" = minor`.
Then everything from the first repeat is one span, `[LOOP from: second "Muski uhendused…"] = major`. The invented
"Maga rahvusliidu liikmete…" sentence is inside the loop span, so it isn't marked again.
**# minor 2, # major 4, score ≈ 15** (only "Musk" and "Trump's legal losses" survive).

## 5. What we report (from `collect.py`)

1. **Fine-tuning effect per model:** mean ESA for the baseline vs `.all15k`, the paired difference with a 95% bootstrap CI
   over the 15 segments, and wins/ties/losses. This is the main result. Each difference compares one person's scores
   with that same person's scores, so a strict or lenient annotator does not bias it.
2. **Comparing models:** because everyone rates the same sources, the *fine-tuning gains* can be compared across models
   (e.g. "Llama gained more than Apertus"). Raw levels mix model quality with annotator strictness, because each model
   has one annotator. `collect.py` estimates each person's strictness as their mean IRB-MT score minus the official
   WMT25 score on the same 15 texts, and prints model levels with that offset removed. This assumes a constant offset
   per person, so we report it as a rough correction.
3. **Reliability:** on the 15 IRB-MT texts, each annotator vs the official WMT25 ESA (Spearman, offset), and
   annotator vs annotator (Spearman, mean |difference|).
4. **Judge check:** Qwen3.8-27B judge vs our ESA on the same outputs.
5. **Qualitative:** the most frequent major-error types from the spans, which feed the training-data analysis.

Output format: one row per rating in `results/human_esa.jsonl`, as
`{id, system, human, annotator, n_minor, n_major, spans, calibration}` (`calibration` marks Ahto's 4). The `{id, system, human}` part has the same shape
as `wmt25.en-et.systems.jsonl`. If the team agrees, we commit `selection.json`, the scripts (to `src/`) and the
results to the repo, following the README rule.

## 6. To decide as a team

- Martin's model: `gemma` (decided 2026-12-08).
- **Decided (2026-12-08):** everyone rates IRB-MT on all 15 segments, for agreement and annotator strictness.
- 15 paired segments per model only resolve large effects (Llama: judge +28, chrF++ +9.5). The Apertus effect is
  small, and 15 pairs will probably not settle it.
- Deadline: sheets done by **Wed 9 Dec** so results make the interim report (10 Dec).
- Later cleaning stages: re-use the **same 15 segments** with new sheets, so the results can be compared across stages.

## 7. Likely questions and short answers

- *Why ESA, not DA or MQM?* The WMT25 human scores in our test file are ESA. It is faster than MQM, the spans document
  *why* a score is low, and using the same protocol lets us calibrate against the official scores.
- *Why the same segments for everyone?* So the fine-tuning gains of different models are measured on the same
  sources and can be compared.
- *Why only short segments?* To reach ~50 sentences with less reading. Short segments are not a random sample of
  WMT25, so we say "a domain-balanced sample of short segments" in the report.
- *Why hide the reference?* It anchors annotators towards one wording, and the WMT ESA scores and our judge are both
  source-based.
