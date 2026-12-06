"""Build the evaluation files from the raw WMT downloads (scripts/download_data.sh).

Outputs (data/eval/), one row per segment:
  wmt25.en-et.jsonl          TEST.  id, dataset, domain, doc_id, chunk, src, ref
  wmt25.en-et.systems.jsonl  outputs + mean human ESA score of the WMT25 participants on the same chunks
  wmt24pp.en-et.jsonl        DEV (model/hyper-parameter choices).  id, dataset, domain, doc_id, src, ref

WMT25 : wmt25-general-mt. Full-document references are not published separately, but
        wmt25-genmt-humeval.jsonl has the human reference `refA` for the human-annotated documents, split
        into paragraph-level chunks: 190 chunks / 52 docs for en-et (news, social, literary, speech-ASR).
WMT24++: google/wmt24pp en-et_EE. Canary row and is_bad_source rows dropped (as in the WMT24++ paper);
        reference = post-edited `target`. Same four domains as WMT25.

The prompt is not stored: it is common.instruction(domain). For WMT25 this script checks that it is
byte-identical to the official per-document `prompt_instruction`.

Usage: .venv/bin/python src/prepare_data.py
"""

import json

from common import DATA, instruction, read_jsonl, write_jsonl

RAW = DATA / "raw"
OUT = DATA / "eval"


def clean(t: str) -> str:
    # 51/190 WMT25 en-et references (and some system outputs) start with a UTF-8 BOM.
    return t.replace("﻿", "")


def is_true(x) -> bool:
    return x is True or str(x).lower() == "true"


def wmt24pp():
    rows = []
    for r in read_jsonl(RAW / "wmt24pp" / "en-et_EE.jsonl"):
        if r["domain"] == "canary" or is_true(r["is_bad_source"]):
            continue
        rows.append(
            dict(
                id=f"wmt24pp_{r['document_id']}_{r['segment_id']}",
                dataset="wmt24pp",
                domain=r["domain"],
                doc_id=r["document_id"],
                src=r["source"],
                ref=r["target"],
            )
        )
    return rows


def wmt25():
    prompts = {}
    with open(RAW / "wmt25" / "wmt25-genmt.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["doc_id"].startswith("en-et_EE"):
                prompts[r["doc_id"]] = r["prompt_instruction"]

    rows, systems = [], []
    with open(RAW / "wmt25" / "wmt25-genmt-humeval.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r["doc_id"].startswith("en-et_EE") or "refA" not in r["tgt_text"]:
                continue
            doc_id, chunk = r["doc_id"].rsplit("_#_", 1)
            _, domain, _ = doc_id.split("_#_")
            assert prompts[doc_id] == instruction(domain), f"WMT25 instruction differs from ours: {doc_id}"
            rid = f"wmt25_{r['doc_id']}"
            rows.append(
                dict(
                    id=rid,
                    dataset="wmt25",
                    domain=domain,
                    doc_id=doc_id,
                    chunk=int(chunk),
                    src=clean(r["src_text"]),
                    ref=clean(r["tgt_text"]["refA"]),
                )
            )
            for sysname, hyp in r["tgt_text"].items():
                if sysname == "refA":
                    continue
                ann = r["scores"].get(sysname) or []
                human = sum(a["score"] for a in ann) / len(ann) if ann else None
                systems.append(dict(id=rid, system=sysname, hyp=clean(hyp), human=human))
    rows.sort(key=lambda x: (x["doc_id"], x["chunk"]))
    return rows, systems


def dump(name, rows):
    write_jsonl(OUT / name, rows)
    print(f"data/eval/{name}: {len(rows)} rows")


if __name__ == "__main__":
    dump("wmt24pp.en-et.jsonl", wmt24pp())
    rows, systems = wmt25()
    dump("wmt25.en-et.jsonl", rows)
    dump("wmt25.en-et.systems.jsonl", systems)
