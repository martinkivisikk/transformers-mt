"""Build unified English->Estonian eval files from WMT24++ and WMT25.

Outputs (data/processed/*.jsonl), one row per segment:
  id, dataset, domain, doc_id, src, ref, wmt_prompt (WMT25 only)

WMT24++ : google/wmt24pp en-et_EE.jsonl. Drops the canary row and is_bad_source rows
          (as in the WMT24++ paper); reference = post-edited `target`.
WMT25   : wmt25-general-mt. Full-document references are not published as a separate
          file, but data/wmt25-genmt-humeval.jsonl contains the human reference `refA`
          for the annotated documents, split into paragraph-level chunks. We evaluate on
          those chunks (190 chunks / 52 docs for en-et), which also gives us the outputs
          + human scores of all WMT25 participating systems for comparison.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data"
OUT = RAW / "processed"


def is_true(x) -> bool:
    return x is True or str(x).lower() == "true"


def wmt24pp():
    rows = []
    for line in open(RAW / "wmt24pp" / "en-et_EE.jsonl", encoding="utf-8"):
        r = json.loads(line)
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
    docs = {}
    for line in open(RAW / "wmt25" / "wmt25-genmt.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["doc_id"].startswith("en-et_EE"):
            docs[r["doc_id"]] = r

    rows, systems = [], []
    for line in open(RAW / "wmt25" / "wmt25-genmt-humeval.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if not r["doc_id"].startswith("en-et_EE") or "refA" not in r["tgt_text"]:
            continue
        doc_id, chunk = r["doc_id"].rsplit("_#_", 1)
        _, domain, _ = doc_id.split("_#_")
        rid = f"wmt25_{r['doc_id']}"
        rows.append(
            dict(
                id=rid,
                dataset="wmt25",
                domain=domain,
                doc_id=doc_id,
                chunk=int(chunk),
                src=r["src_text"],
                ref=r["tgt_text"]["refA"],
                wmt_prompt=docs[doc_id]["prompt_instruction"],
            )
        )
        # Keep WMT25 system outputs + mean human score for baseline comparison.
        for sysname, hyp in r["tgt_text"].items():
            if sysname == "refA":
                continue
            ann = r["scores"].get(sysname) or []
            human = sum(a["score"] for a in ann) / len(ann) if ann else None
            systems.append(dict(id=rid, system=sysname, hyp=hyp, human=human))
    rows.sort(key=lambda x: (x["doc_id"], x["chunk"]))
    return rows, systems


def dump(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path.relative_to(ROOT)}: {len(rows)} rows")


if __name__ == "__main__":
    dump(OUT / "wmt24pp.en-et.jsonl", wmt24pp())
    rows, systems = wmt25()
    dump(OUT / "wmt25.en-et.jsonl", rows)
    dump(OUT / "wmt25.en-et.systems.jsonl", systems)
