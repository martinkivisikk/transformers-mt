"""Score all translations in outputs/ (and the WMT25 participant systems) with BLEU, chrF++ and XCOMET-XL.

Runs in the scoring env (COMET needs transformers<5):
  envs/scoring/.venv/bin/python src/score.py                     # WMT25 test set (default)
  envs/scoring/.venv/bin/python src/score.py --datasets wmt24pp  # dev set
  envs/scoring/.venv/bin/python src/score.py --bf16              # local GPU < 24 GB; NOT for reported numbers

Reported numbers: fp32 XCOMET-XL on the HPC (scripts/hpc/score.sbatch).

XCOMET-XL is computed on whole WMT25 chunks. Known limit (state it in the report): XCOMET encodes three
inputs, mt+src, mt+ref and mt+src+ref (weights 0.12/0.33/0.33 on the regression scores; the error spans, weight
0.22, use all three), each cut at 512 XLM-R tokens, and each text is also cut at 510 tokens on its own.
On the 190 WMT25 en-et chunks the three-way input is cut in about half (38-57% depending on the system), mostly
in the reference, which can drop out entirely when mt+src already fill 512 tokens. The two-way inputs are cut far
less often (5-7% for the reference and the best WMT25 systems, up to 26% for our wordiest outputs), so longer
outputs lose somewhat more context. An mt over 510 tokens loses its end; on WMT25 these are all repetition loops
(cut_off) and score ~0.15 regardless. Per-paragraph scoring was tested against the WMT25 human ESA scores and
agreed less with them (segment-level Spearman 0.30 vs 0.36, system-level 0.46 vs 0.61), so it is not used.

cut_off = % of segments where generation hit the max_new_tokens limit (translate.py's `hit_max`), almost always a
repetition loop; empty for the WMT25 participant systems. Language checks and significance tests: src/analyze.py.

Writes results/scores.<dataset>.csv (system level), results/segments/<dataset>.<system>.jsonl (segment level,
with XCOMET error spans) and results/metadata.json (metric versions); --bf16 writes *.bf16.csv and segments.bf16/.
XCOMET scores are cached in results/comet_cache.jsonl, so a re-run only scores new hypotheses.
"""

import argparse
import gc
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import sacrebleu

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
XCOMET = ("Unbabel/XCOMET-XL", "6a123c5e8e6dccab25e5fcffa3c8b417abadb462")


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def key(src, hyp, ref):
    return hashlib.sha1(f"xcomet_xl\x00{src}\x00{hyp}\x00{ref}".encode()).hexdigest()


class CometCache:
    def __init__(self, path):
        self.path = path
        self.scores, self.spans = {}, {}
        if path.exists():
            for r in read_jsonl(path):
                self.scores[r["k"]] = r["v"]
                self.spans[r["k"]] = r.get("spans")

    def fill(self, triples, batch_size, bf16, cached_only=False):
        """Score all not-yet-cached (src, hyp, ref) triples in ONE predict call (model loaded once, then freed)."""
        need = {key(*t): t for t in triples if t[1].strip() and key(*t) not in self.scores}
        print(f"XCOMET-XL: {len(need)} new segments to score ({len(triples) - len(need)} cached or empty)")
        if not need:
            return
        if cached_only:
            raise SystemExit(f"--cached-only: {len(need)} segments are not in {self.path.name}; nothing written")
        import torch
        from comet import load_from_checkpoint
        from huggingface_hub import snapshot_download

        ckpt = Path(snapshot_download(XCOMET[0], revision=XCOMET[1])) / "checkpoints" / "model.ckpt"
        # Memory-map the 14 GB checkpoint: avoids holding the model and the full state dict in RAM at once.
        orig_load = torch.load

        def mmap_load(f, *a, **kw):
            kw.update(mmap=True, weights_only=False)
            return orig_load(getattr(f, "name", f), *a, **kw)

        torch.load = mmap_load
        try:
            model = load_from_checkpoint(str(ckpt))
        finally:
            torch.load = orig_load
        if bf16:
            model = model.to(torch.bfloat16)
        data = [{"src": s, "mt": h, "ref": r} for s, h, r in need.values()]
        out = model.predict(data, batch_size=batch_size, gpus=1, num_workers=1, progress_bar=True)
        spans = (getattr(out, "metadata", None) or {}).get("error_spans")
        with open(self.path, "a", encoding="utf-8") as f:
            for j, (k, v) in enumerate(zip(need, out.scores)):
                self.scores[k] = v
                self.spans[k] = spans[j] if spans is not None else None
                f.write(json.dumps({"k": k, "v": v, "spans": self.spans[k]}, ensure_ascii=False) + "\n")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    def get(self, src, hyp, ref):
        """-> (score, error spans); an empty hypothesis scores 0."""
        if not hyp.strip():
            return 0.0, None
        k = key(src, hyp, ref)
        return self.scores[k], self.spans.get(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["wmt25"], choices=["wmt25", "wmt24pp"])
    ap.add_argument("--outputs", default="outputs", help="directory with <dataset>/<system>.jsonl translations")
    ap.add_argument("--no-wmt25-systems", action="store_true", help="skip the WMT25 participant systems")
    ap.add_argument("--bf16", action="store_true", help="XCOMET in bf16 (halves VRAM; own cache; not for reporting)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--cached-only", action="store_true", help="never run XCOMET; stop if a score is not cached "
                    "(to rebuild the tables without a GPU)")
    args = ap.parse_args()

    seg_dir = RES / ("segments.bf16" if args.bf16 else "segments")
    seg_dir.mkdir(parents=True, exist_ok=True)
    refs = {ds: {r["id"]: r for r in read_jsonl(ROOT / "data" / "eval" / f"{ds}.en-et.jsonl")} for ds in args.datasets}

    systems, human = {}, defaultdict(dict)  # (dataset, system) -> {id: hyp};  system -> {id: ESA}
    hit_max = {}  # (dataset, system) -> {id: bool}; only for our own outputs
    for ds in args.datasets:
        for p in sorted((ROOT / args.outputs / ds).glob("*.jsonl")):
            out = read_jsonl(p)
            systems[(ds, p.stem)] = {r["id"]: r["hyp"] for r in out}
            hit_max[(ds, p.stem)] = {r["id"]: r["hit_max"] for r in out}
    if "wmt25" in args.datasets and not args.no_wmt25_systems:
        for r in read_jsonl(ROOT / "data" / "eval" / "wmt25.en-et.systems.jsonl"):
            name = f"WMT25:{r['system']}"
            systems.setdefault(("wmt25", name), {})[r["id"]] = r["hyp"]
            if r["human"] is not None:
                human[name][r["id"]] = r["human"]

    def triples(ds, hyps):
        R = refs[ds]
        return [(R[i]["src"], hyps[i], R[i]["ref"]) for i in R if i in hyps]

    # bf16 and fp32 scores are cached separately so they can never be mixed.
    cache = CometCache(RES / ("comet_cache.bf16.jsonl" if args.bf16 else "comet_cache.jsonl"))
    cache.fill([t for (ds, _), hyps in systems.items() for t in triples(ds, hyps)], args.batch_size, args.bf16, args.cached_only)

    bleu, chrf = sacrebleu.metrics.BLEU(), sacrebleu.metrics.CHRF(word_order=2)  # chrF++ = chrF with word bigrams
    rows = []
    for (ds, name), hyps in systems.items():
        R = refs[ds]
        ids = [i for i in R if i in hyps]
        if len(ids) < len(R):
            print(f"[warn] {ds}/{name}: {len(ids)}/{len(R)} segments translated; scoring the subset")
        src, hyp, ref = [R[i]["src"] for i in ids], [hyps[i] for i in ids], [R[i]["ref"] for i in ids]
        hm = hit_max.get((ds, name), {})
        seg = []
        for i, s, h, r in zip(ids, src, hyp, ref):
            score, spans = cache.get(s, h, r)
            seg.append(dict(id=i, hyp=h, xcomet_xl=score, xcomet_xl_error_spans=spans, hit_max=hm.get(i),
                            human_esa=human[name].get(i)))
        hs = [x["human_esa"] for x in seg if x["human_esa"] is not None]
        rows.append(dict(
            dataset=ds,
            system=name,
            n=len(ids),
            BLEU=bleu.corpus_score(hyp, [ref]).score,
            chrFpp=chrf.corpus_score(hyp, [ref]).score,
            xcomet_xl=100 * sum(x["xcomet_xl"] for x in seg) / len(seg),
            cut_off=100 * sum(hm[i] for i in ids) / len(ids) if hm else None,
            human_esa=sum(hs) / len(hs) if hs else None,
        ))
        with open(seg_dir / f"{ds}.{name.replace(':', '_')}.jsonl", "w", encoding="utf-8") as f:
            for x in seg:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")

    (RES / "metadata.json").write_text(json.dumps(dict(
        BLEU=str(bleu.get_signature()), chrFpp=str(chrf.get_signature()), xcomet_xl=f"{XCOMET[0]}@{XCOMET[1]}",
        xcomet_unit="whole segment (WMT25: paragraph chunk)",
    ), indent=2) + "\n")
    for ds in args.datasets:
        df = pd.DataFrame([r for r in rows if r["dataset"] == ds]).sort_values("chrFpp", ascending=False)
        out = RES / f"scores.{ds}{'.bf16' if args.bf16 else ''}.csv"
        df.to_csv(out, index=False, float_format="%.2f")
        with pd.option_context("display.max_rows", 200, "display.width", 200):
            print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        print(f"-> {out.relative_to(ROOT)}\n")


if __name__ == "__main__":
    main()
