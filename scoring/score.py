"""Score all translations in outputs/ (and WMT25 participant systems) with BLEU, chrF++, XCOMET-XL.

Run from the repo root:
  uv run --project scoring python scoring/score.py                       # XCOMET-XL (default)
  uv run --project scoring python scoring/score.py --no-wmt25-systems
  uv run --project scoring python scoring/score.py --bf16                # if fp32 XCOMET-XL OOMs on 16 GB

XCOMET-XL (3.5B, 14 GB fp32 checkpoint) is loaded with a memory-mapped torch.load so peak RAM stays
~1x the model size instead of ~2x. Its predicted error spans are kept for error analysis.

Writes results/scores.csv (system level) and results/segments/<dataset>.<system>.jsonl (segment level).
COMET scores are cached in results/comet_cache.jsonl so re-runs only score new hypotheses.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import sacrebleu

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

METRICS = {
    "xcomet_xl": "Unbabel/XCOMET-XL",
    "kiwi22": "Unbabel/wmt22-cometkiwi-da",
}


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def key(metric, src, hyp, ref):
    return hashlib.sha1(f"{metric}\x00{src}\x00{hyp}\x00{ref}".encode()).hexdigest()


class CometCache:
    def __init__(self, path):
        self.path = path
        self.d = {}
        self.spans = {}
        if path.exists():
            for r in read_jsonl(path):
                self.d[r["k"]] = r["v"]
                if "spans" in r:
                    self.spans[r["k"]] = r["spans"]

    def fill(self, metric, triples, batch_size, gpus, bf16=False):
        """Score all not-yet-cached triples in ONE predict call (model loaded once, then freed)."""
        need = {}
        for s, h, r in triples:
            k = key(metric, s, h, r)
            if k not in self.d:
                need[k] = (s, h, r)
        print(f"{metric}: {len(need)} new segments to score ({len(triples) - len(need)} cached)")
        if not need:
            return
        import gc

        import torch
        from comet import download_model, load_from_checkpoint

        path = download_model(METRICS[metric])
        # Memory-map the checkpoint: avoids holding model + full state dict in RAM at once.
        orig_load = torch.load

        def mmap_load(f, *a, **kw):
            f = getattr(f, "name", f)
            kw.update(mmap=True, weights_only=False)
            return orig_load(f, *a, **kw)

        torch.load = mmap_load
        try:
            model = load_from_checkpoint(path)
        finally:
            torch.load = orig_load
        if bf16:
            model = model.to(torch.bfloat16)
        data = [{"src": s, "mt": h, "ref": r} for s, h, r in need.values()]
        out = model.predict(data, batch_size=batch_size, gpus=gpus, num_workers=1, progress_bar=True)
        spans = (out.metadata or {}).get("error_spans") if hasattr(out, "metadata") else None
        with open(self.path, "a", encoding="utf-8") as f:
            for j, (k, v) in enumerate(zip(need, out.scores)):
                rec = {"k": k, "v": v}
                self.d[k] = v
                if spans is not None:
                    rec["spans"] = self.spans[k] = spans[j]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    def get(self, metric, triples):
        return [self.d[key(metric, s, h, r)] for s, h, r in triples]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", nargs="+", default=["xcomet_xl"], choices=list(METRICS))
    ap.add_argument("--bf16", action="store_true", help="run the COMET model in bf16 (halves VRAM)")
    ap.add_argument("--no-wmt25-systems", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--datasets", nargs="+", default=["wmt24pp", "wmt25"], choices=["wmt24pp", "wmt25"])
    args = ap.parse_args()

    RES.mkdir(exist_ok=True)
    (RES / "segments").mkdir(exist_ok=True)
    refs = {}
    for ds in args.datasets:
        p = ROOT / f"data/processed/{ds}.en-et.jsonl"
        if p.exists():
            refs[ds] = {r["id"]: r for r in read_jsonl(p)}

    # (dataset, system_name) -> {id: hyp}, plus optional human scores
    systems = {}
    human = defaultdict(dict)
    for p in sorted((ROOT / "outputs").glob("*/*.jsonl")):
        ds = p.parent.name
        if ds not in refs:
            continue
        systems[(ds, p.stem)] = {r["id"]: r["hyp"] for r in read_jsonl(p)}
    if not args.no_wmt25_systems and "wmt25" in refs:
        for r in read_jsonl(ROOT / "data/processed/wmt25.en-et.systems.jsonl"):
            name = f"WMT25:{r['system']}"
            systems.setdefault(("wmt25", name), {})[r["id"]] = r["hyp"]
            if r["human"] is not None:
                human[name][r["id"]] = r["human"]

    # Separate cache per precision so bf16 and fp32 scores are never mixed.
    cache = CometCache(RES / ("comet_cache.bf16.jsonl" if args.bf16 else "comet_cache.jsonl"))
    metrics = args.metrics

    def triples_of(ds, hyps):
        R = refs[ds]
        return [(R[i]["src"], hyps[i], R[i]["ref"]) for i in R if i in hyps]

    all_triples = [t for (ds, _), hyps in systems.items() for t in triples_of(ds, hyps)]
    for m in metrics:
        cache.fill(m, all_triples, args.batch_size, args.gpus, args.bf16)

    rows = []
    for (ds, name), hyps in systems.items():
        R = refs[ds]
        ids = [i for i in R if i in hyps]
        if len(ids) < len(R):
            print(f"[warn] {ds}/{name}: {len(ids)}/{len(R)} segments translated; scoring the subset")
        src = [R[i]["src"] for i in ids]
        ref = [R[i]["ref"] for i in ids]
        hyp = [hyps[i] for i in ids]
        row = dict(
            dataset=ds,
            system=name,
            n=len(ids),
            BLEU=sacrebleu.corpus_bleu(hyp, [ref]).score,
            chrFpp=sacrebleu.corpus_chrf(hyp, [ref], word_order=2).score,
        )
        seg = [dict(id=i, hyp=h) for i, h in zip(ids, hyp)]
        for m in metrics:
            sc = cache.get(m, list(zip(src, hyp, ref)))
            row[m] = 100 * sum(sc) / len(sc)
            for s, v, t in zip(seg, sc, zip(src, hyp, ref)):
                s[m] = v
                sp = cache.spans.get(key(m, *t))
                if sp is not None:
                    s[f"{m}_error_spans"] = sp
        if name in human:
            hs = [human[name][i] for i in ids if i in human[name]]
            row["human_esa"] = sum(hs) / len(hs) if hs else None
            for s in seg:
                s["human_esa"] = human[name].get(s["id"])
        rows.append(row)
        with open(RES / "segments" / f"{ds}.{name.replace(':', '_')}.jsonl", "w", encoding="utf-8") as f:
            for s in seg:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

    df = pd.DataFrame(rows).sort_values(["dataset", metrics[0]], ascending=[True, False])
    df.to_csv(RES / "scores.csv", index=False, float_format="%.2f")
    with pd.option_context("display.max_rows", 200, "display.width", 200):
        print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
