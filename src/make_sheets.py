"""Build blinded ESA scoring sheets for the team's human evaluation.

Usage (from this folder):
    python make_sheets.py                    # sheets for every annotator in ANNOTATORS
    python make_sheets.py --only hendrik     # one annotator

Reads the team repo (default ../transformers-mt). Writes, per annotator:
    sheets/esa_<annotator>.xlsx   the sheet to fill in (no system names)
    keys/key_<annotator>.json     item -> (segment id, system). Do not open before you finish rating.
Plus selection.json: which segments each annotator got (the same for any model choice).
Deterministic: same repo files + same SEED -> same sheets.
"""
import argparse, json, random, re
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation

SEED = 42
# annotator -> project model short name (outputs/wmt25/<model>.jsonl and <model>.all15k.jsonl)
ANNOTATORS = {"hendrik": "llama", "ahto": "apertus", "martin": "gemma"}
CALIBRATION_SYSTEM = "IRB-MT"   # WMT25 system with official ESA, also scored by the LLM judge pilot
# Ahto's 4 pilot segments (~19 sentences; these also have LLM judge scores for IRB-MT).
# Everyone rates IRB-MT on all segments.
CALIBRATION = ["wmt25_en-et_EE_#_literary_#_rink_rats_chapter2_#_0",
               "wmt25_en-et_EE_#_news_#_guardian.230737_#_1",
               "wmt25_en-et_EE_#_speech_#_vid_OmK3XTCDbbs_#_0",
               "wmt25_en-et_EE_#_social_#_114300646822630777_#_6"]
# Extra shared segments per domain: (how many, max sentences each). Short segments, about 31 sentences in total.
EXTRA = {"literary": (1, 8), "news": (5, 3), "social": (3, 3), "speech": (2, 5)}
MAX_WORDS = 120  # skip long run-on chunks (speech transcripts have few, very long sentences)
# Documents used for the worked examples in the guidelines: never rated.
EXAMPLE_DOCS = {"en-et_EE_#_news_#_guardian.228996", "en-et_EE_#_social_#_114151944720213193",
                "en-et_EE_#_news_#_newrepublic.com.12623",
                "en-et_EE_#_news_#_newrepublic.com.12619"}  # near-duplicate headline of the loop example

def n_sent(text):  # approximate: split on . ! ? … and line breaks
    return len([x for x in re.split(r"(?<=[.!?…])\s+|\n+", text.strip()) if re.search(r"\w", x)])

def rd(p):
    with open(p, encoding="utf-8-sig") as f:
        return [json.loads(l) for l in f if l.strip()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--out", default="human_eval")    
    ap.add_argument("--only")
    ap.add_argument("--force", action="store_true", help="overwrite existing sheets and keys")
    a = ap.parse_args()
    # repo, here = Path(a.repo), Path(__file__).resolve().parent
    repo = Path(a.repo)
    here = repo / a.out
    here.mkdir(exist_ok=True)
    test = {r["id"]: r for r in rd(repo / "data/eval/wmt25.en-et.jsonl")}
    pilot = json.load(open(repo / "outputs/llm_as_judge/segments/summary.json"))["pilot_ids"]
    assert all(i in pilot for i in CALIBRATION)

    # Everyone rates the same segments: the 4 calibration segments + short extra segments per domain,
    # at most one per document (literary is a single document, so there it may repeat), drawn with a fixed seed.
    rng = random.Random(SEED)
    used_docs = {test[i]["doc_id"] for i in CALIBRATION}
    segments = list(CALIBRATION)
    for d, (k, cap) in EXTRA.items():
        pool = sorted(i for i, r in test.items() if r["domain"] == d and i not in CALIBRATION
                      and n_sent(r["src"]) <= cap
                      and len(r["src"].split()) <= MAX_WORDS and r["doc_id"] not in EXAMPLE_DOCS)
        rng.shuffle(pool)
        for i in pool:
            if k == 0:
                break
            if test[i]["doc_id"] not in used_docs or d == "literary":
                segments.append(i); used_docs.add(test[i]["doc_id"]); k -= 1
    sentences = {i: n_sent(test[i]["src"]) for i in segments}
    sel_path = here / "selection.json"
    text = json.dumps(
        {"seed": SEED, "segments": segments, "calibration": CALIBRATION, "calibration_system": CALIBRATION_SYSTEM,
         "sentences": sentences, "total_sentences": sum(sentences.values())}, indent=2) + "\n"
    if sel_path.exists() and sel_path.read_text(encoding="utf-8") != text and not a.force:
        raise SystemExit("selection.json would change, but sheets were built from it. Use --force.")
    sel_path.write_text(text, encoding="utf-8")

    wmt = {}
    for r in rd(repo / "data/eval/wmt25.en-et.systems.jsonl"):
        if r["system"] == CALIBRATION_SYSTEM:
            wmt[r["id"]] = r["hyp"]

    for name, model in ANNOTATORS.items():
        if (a.only and name != a.only) or model is None:
            continue
        sheet = here / "sheets" / f"esa_{name}.xlsx"
        if sheet.exists() and not a.force:
            print(f"{name}: {sheet.name} exists, skipped (--force to overwrite)")
            continue
        systems = {model: {r["id"]: r["hyp"] for r in rd(repo / f"outputs/wmt25/{model}.jsonl")},
                   f"{model}.all15k": {r["id"]: r["hyp"] for r in rd(repo / f"outputs/wmt25/{model}.all15k.jsonl")}}
        segs = list(segments)
        r2 = random.Random(f"{SEED}-{name}")
        r2.shuffle(segs)
        items, key = [], {}
        for s_no, sid in enumerate(segs, 1):
            cands = [(sys, out[sid]) for sys, out in systems.items()]
            if True:  # IRB-MT on every segment (team decision 2026-12-08)
                cands.append((f"WMT25:{CALIBRATION_SYSTEM}", wmt[sid]))
            r2.shuffle(cands)
            for label, (sys, hyp) in zip("ABC", cands):
                item = f"{s_no:02d}{label}"
                key[item] = {"id": sid, "system": sys}
                items.append((item, s_no, label, test[sid], hyp))
        write_sheet(here / "sheets" / f"esa_{name}.xlsx", items)
        (here / "keys").mkdir(exist_ok=True)
        (here / "keys" / f"key_{name}.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
        print(f"{name}: {len(segs)} segments, {len(items)} ratings -> sheets/esa_{name}.xlsx")

COLS = [("item", 7), ("seg", 5), ("domain", 9), ("English source", 60), ("cand", 5),
        ("Estonian translation", 60), ("error spans: \"text\" = minor|major (one per line)", 40),
        ("# minor", 8), ("# major", 8), ("score 0-100", 10), ("note (optional)", 25)]

def write_sheet(path, items):
    path.parent.mkdir(exist_ok=True)
    wb = Workbook(); ws = wb.active; ws.title = "rate"
    ws.append([c for c, _ in COLS])
    for j, (_, w) in enumerate(COLS, 1):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = w
        ws.cell(1, j).font = Font(bold=True)
    ws.freeze_panes = "A2"
    wrap = Alignment(wrap_text=True, vertical="top")
    shade = [PatternFill("solid", fgColor="FFFFFF"), PatternFill("solid", fgColor="EEF3FA")]
    thick = Border(top=Side(style="medium"))
    last = None
    for item, s_no, label, seg, hyp in items:
        first = s_no != last
        ws.append([item, s_no, seg["domain"], seg["src"] if first else "(same source)", label, hyp,
                   None, None, None, None, None])
        row = ws.max_row
        for j in range(1, len(COLS) + 1):
            c = ws.cell(row, j); c.alignment = wrap; c.fill = shade[s_no % 2]
            if first: c.border = thick
        last = s_no
    n = ws.max_row
    dv = DataValidation(type="whole", operator="between", formula1="0", formula2="100",
                        showErrorMessage=True, error="Whole number 0-100")
    cnt = DataValidation(type="whole", operator="between", formula1="0", formula2="99")
    ws.add_data_validation(dv); ws.add_data_validation(cnt)
    dv.add(f"J2:J{n}"); cnt.add(f"H2:I{n}")
    g = wb.create_sheet("guidelines")
    for line in GUIDE.strip().splitlines():
        g.append([line])
    g.column_dimensions["A"].width = 120
    wb.save(path)

GUIDE = """
ESA (Error Span Annotation), as in WMT24/25 human evaluation. Rate each translation (cand A/B/C) of the English source.
Do NOT look at the reference, the key file, or other people's sheets. Rate in sheet order; do not reorder rows.
Step 1 - error spans. Copy each erroneous stretch of the Estonian text into column G as "text" = minor or "text" = major, one per line.
  minor: an error that does not stop the reader understanding the meaning (grammar/case ending, awkward wording, small style issue).
  major: an error that changes or loses meaning, or that the reader would trip over (mistranslation, omission, addition, wrong term, nonsense).
  Missing content (omission): write [MISSING: what is missing] = major.
  Text not in Estonian: mark it as one span; major if it carries meaning.
Step 2 - counts. Fill # minor and # major.
Step 3 - score 0-100 for the whole translation, after marking spans:
  0 = no meaning preserved / not Estonian / unusable
  33 = some meaning preserved, but major errors dominate
  66 = most meaning preserved, few major errors, grammar mostly fine
  100 = perfect meaning and grammar
  Use the full range; the anchors are guides, not the only allowed values.
Repetition loops: if the output starts repeating itself, rate everything up to the first repetition normally, then mark the
  repeated tail as ONE span "[LOOP from: first few words]" = major. Score the whole output: a loop always costs at least one major error.
  An output that is mostly a loop with little correct content belongs in 0-33.
Preambles/explanations around the translation ("Here is the translation:"): one minor span if short, major if long or misleading.
Candidates of the same segment are shown together on purpose: keep their scores consistent with each other,
  but score each one on its own merits (a tie is fine).
Short sources are included on purpose.
EXAMPLE (segment not in anyone's sample):
  EN: Back to T9. SMS was a cool new invention in the GSM standard, because providers needed text transmissions anyway why not open it for a quick chat at 15 cents per 160 characters (ascii that is my friends)
  ET: Tagasi T9. SMS oli GSM standardis küll uus koolik leiutis, sest kasutajad vajavad teksti edastamist ikka miks mitte avada seda kiireks kõneksõnumiks 15 senti eest 160 märkuga (ascii see on mu sõbrad)
  spans:
    "koolik" = major          (not "cool"; koolik = colic)
    "kasutajad" = major       (users instead of providers)
    "kõneksõnumiks" = major   (voice message instead of chat)
    "Tagasi T9" = minor       (missing "juurde")
    "vajavad" = minor         (present instead of past)
    "15 senti eest" = minor   (case: 15 sendi eest)
    "160 märkuga" = minor     (wrong case, "per" lost)
    "(ascii see on mu sõbrad)" = minor  (word-for-word)
  # minor 5, # major 3, score about 45: the main claim survives, three meaning errors.
OMISSION EXAMPLE:
  EN: This will be the year that Guinness loses its cool. Cheers to that!
  ET: See saab olla aasta, mil Guinness oma viiletuse kaotanud.
    [MISSING: Cheers to that!] = major
    "viiletuse" = major
    "saab olla" = minor
    "kaotanud" = minor
  # minor 2, # major 2, score about 30.
LOOP EXAMPLE:
  EN: Musk's Threats Suddenly Darken as Trump Legal Losses Trigger MAGA Fury
  ET: Muski uhendused ükskordiselt tumelevad, kui Trumpi juridilised kaotused MAGA rahvusliidu hüvitavad / (same sentence again) /
      Maga rahvusliidu liikmete seas on hüvitavat hüve, ... / (repeats until cut off)
    "uhendused" = major
    "ükskordiselt" = major
    "MAGA rahvusliidu hüvitavad" = major
    "tumelevad" = minor
    "juridilised" = minor
    [LOOP from: second "Muski uhendused"] = major      (one span covers the whole tail, invented sentence included)
  # minor 2, # major 4, score about 15.
Time guide: about 2-4 minutes per candidate. Take a break every ~20 items.
"""

if __name__ == "__main__":
    main()
