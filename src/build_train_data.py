"""Build the en->et fine-tuning set: 7500 OpenSubtitles + 7500 SynEstParallel pairs.

Deliberately *unfiltered* (this is cleaning experiment (1), "all data"): no length, LID,
COMET or alignment filters. Only removed:
  - pairs where either side is empty,
  - exact duplicate (en, et) pairs,
  - pairs whose en or et side occurs verbatim in our WMT24++ / WMT25 test data (contamination),
  - pairs whose English side has < MIN_EN_WORDS (7) words (to get full sentences).
Rows keep their metadata (COMET, subset, IMDb id, ...) so later cleaning stages can use it.

Sources
  OpenSubtitles v2018 en-et (OPUS moses files) — the same zip and id parsing as
    Helsinki-NLP/open_subtitles/open_subtitles.py (script-based loading is no longer supported
    by `datasets`, so we read the files directly). Uniform random sample over all lines.
  tartuNLP/SynEstParallel, pinned revision, only the 11 `et_en.ENC_*` files (human Estonian
    target, synthetic back-translated English source; `en_et.UNPC_synthetic` is skipped because
    its Estonian side is machine-translated). Stratified: equal number of pairs per subset.
    Each file is streamed (curl | gzip -dc -> seeded reservoir sample of POOL lines), so the ~17 GB
    never touches the disk;
    the per-file reservoir pool and line count are cached in data/raw/synest/.

Outputs
  data/train/en-et.train15k.jsonl  one pair per line: id, corpus, subset, en, et, meta
  data/train/en-et.train15k.stats.json

The output is committed, so team members do not need to rebuild it. To reproduce it
(byte-identical, given the same raw files):  .venv/bin/python src/build_train_data.py
"""

import json
import random
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

from common import DATA

RAW = DATA / "raw"
OUT = DATA / "train"
SEED = 42
N_PER_CORPUS = 7500
MIN_EN_WORDS = 7  # both corpora: keep only pairs whose English side has >= 7 words

OS_URL = "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/moses/en-et.txt.zip"
OS_DIR = RAW / "opensubtitles"

SYN_REV = "4c12373ac6677a5a67de312d34f8d9ed1c2e307d"
SYN_URL = "https://huggingface.co/datasets/tartuNLP/SynEstParallel/resolve/{rev}/et_en.ENC_{s}_synthetic.en_et.jsonl.gz"
SYN_SUBSETS = [
    "Balanced_Corpus", "DOAJ", "Feeds", "Fiction", "Reference_Corpus", "Web_2013",
    "Web_2017", "Web_2019", "Web_2021", "Wikipedia_2021", "Wikipedia_Talk_2017",
]
SYN_DIR = RAW / "synest"
SYN_POOL = 3000  # reservoir candidates per subset (enough for equal or proportional draws)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def norm(s: str) -> str:
    return " ".join(s.split())


# ---------------------------------------------------------------- test-set contamination

def test_strings() -> set[str]:
    seen = set()
    for f in (DATA / "eval").glob("*.jsonl"):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            for k in ("src", "ref"):
                if r.get(k):
                    # WMT25 rows are paragraphs; also index their lines
                    seen.add(norm(r[k]))
                    seen.update(norm(x) for x in r[k].split("\n") if x.strip())
    return seen


# ---------------------------------------------------------------- OpenSubtitles

def opensubtitles_files() -> dict[str, Path]:
    OS_DIR.mkdir(parents=True, exist_ok=True)
    zpath = OS_DIR / "en-et.txt.zip"
    names = {k: OS_DIR / f"OpenSubtitles.en-et.{k}" for k in ("en", "et", "ids")}
    if not all(p.exists() for p in names.values()):
        if not zpath.exists():
            log("downloading", OS_URL)
            subprocess.run(["curl", "-sSfL", "-o", str(zpath) + ".part", OS_URL], check=True)
            Path(str(zpath) + ".part").rename(zpath)
        with zipfile.ZipFile(zpath) as z:
            for p in names.values():
                z.extract(p.name, OS_DIR)  # plain member names only
    return names


def parse_os_id(line: str) -> dict:
    # same as open_subtitles.py: "en/2017/7006210/7050201.xml.gz\tet/...\t1 2\t3"
    en_id, et_id, en_sid, et_sid = line.rstrip("\n").split("\t")
    _, year, imdb, en_sub = en_id[: -len(".xml.gz")].split("/")
    et_sub = et_id[: -len(".xml.gz")].split("/")[-1]
    return dict(year=int(year), imdbId=int(imdb), subtitleId={"en": int(en_sub), "et": int(et_sub)},
                sentenceIds={"en": list(map(int, en_sid.split())), "et": list(map(int, et_sid.split()))})


def sample_opensubtitles(rng: random.Random, n: int, exclude: set[str], seen: set) -> tuple[list[dict], dict]:
    f = opensubtitles_files()
    with open(f["en"], "rb") as fh:
        total = sum(1 for _ in fh)
    log(f"OpenSubtitles: {total:,} lines")
    order = rng.sample(range(total), min(total, n * 10))  # candidates in random order
    wanted = set(order)
    cand = {}
    with open(f["en"], encoding="utf-8") as fe, open(f["et"], encoding="utf-8") as ft, \
            open(f["ids"], encoding="utf-8") as fi:
        for i, (en, et, ids) in enumerate(zip(fe, ft, fi)):
            if i in wanted:
                cand[i] = (en.strip(), et.strip(), ids)
    rows, drop = [], Counter()
    for i in order:
        en, et, ids = cand[i]
        reason = check(en, et, seen, exclude)
        if reason:
            drop[reason] += 1
            continue
        seen.add((en, et))
        rows.append(dict(id=f"os_{i}", corpus="opensubtitles", subset="OpenSubtitles_v2018",
                         en=en, et=et, meta=dict(line=i, **parse_os_id(ids))))
        if len(rows) == n:
            break
    assert len(rows) == n, f"only {len(rows)} OpenSubtitles pairs passed; raise the candidate pool"
    return rows, dict(source_lines=total, dropped=dict(drop))


# ---------------------------------------------------------------- SynEstParallel

def synest_pool(subset: str) -> tuple[list[str], int]:
    """Uniform reservoir sample of SYN_POOL raw lines from one subset, plus its line count."""
    SYN_DIR.mkdir(parents=True, exist_ok=True)
    pool_f, count_f = SYN_DIR / f"{subset}.pool.jsonl", SYN_DIR / f"{subset}.count"
    if not (pool_f.exists() and count_f.exists()):
        url = SYN_URL.format(rev=SYN_REV, s=subset)
        log(f"streaming SynEst {subset} ...")
        p = subprocess.Popen(["bash", "-c", f"set -o pipefail; curl -sSfL --retry 5 '{url}' | gzip -dc"],
                             stdout=subprocess.PIPE, bufsize=1 << 20)
        pool, total = reservoir(p.stdout, SYN_POOL, random.Random(f"{SEED}-{subset}"))
        if p.wait() != 0:
            raise RuntimeError(f"download failed: {url}")
        with open(f"{pool_f}.part", "wb") as f:
            f.writelines(l if l.endswith(b"\n") else l + b"\n" for l in pool)
        Path(f"{pool_f}.part").rename(pool_f)
        count_f.write_text(f"{total}\n")
        log(f"  {subset}: {total:,} lines")
    return open(pool_f, encoding="utf-8").read().splitlines(), int(count_f.read_text().strip())


def reservoir(stream, k: int, rng: random.Random) -> tuple[list[bytes], int]:
    """Uniform k-sample of a line stream (Li's Algorithm L) + total line count."""
    import math
    pool, n = [], 0
    for line in stream:
        n += 1
        pool.append(line)
        if n == k:
            break
    w = math.exp(math.log(rng.random()) / k)
    nxt = n + math.floor(math.log(rng.random()) / math.log(1 - w)) + 1  # 1-based index of next pick
    for line in stream:
        n += 1
        if n == nxt:
            pool[rng.randrange(k)] = line
            w *= math.exp(math.log(rng.random()) / k)
            nxt = n + math.floor(math.log(rng.random()) / math.log(1 - w)) + 1
    return pool, n


def sample_synest(rng: random.Random, n: int, exclude: set[str], seen: set) -> tuple[list[dict], dict]:
    quota = {s: n // len(SYN_SUBSETS) + (i < n % len(SYN_SUBSETS)) for i, s in enumerate(SYN_SUBSETS)}
    rows, info = [], {}
    for s in SYN_SUBSETS:
        pool, total = synest_pool(s)
        pool = sorted(pool)  # canonical order, then a seeded shuffle
        rng.shuffle(pool)
        drop, taken = Counter(), 0
        for k, line in enumerate(pool):
            r = json.loads(line)
            en, et = (r["src_segm"] or "").strip(), (r["tgt_segm"] or "").strip()
            reason = check(en, et, seen, exclude)
            if reason:
                drop[reason] += 1
                continue
            seen.add((en, et))
            rows.append(dict(id=f"syn_{s}_{taken}", corpus="synestparallel", subset=s, en=en, et=et,
                             meta=dict(COMET=r["COMET"], src_lang=r["src_lang"], tgt_lang=r["tgt_lang"],
                                       task=r["task"])))
            taken += 1
            if taken == quota[s]:
                break
        assert taken == quota[s], (s, taken)
        info[s] = dict(source_lines=total, taken=taken, dropped=dict(drop))
        log(f"  {s}: {total:,} lines, took {taken}")
    return rows, info


def check(en: str, et: str, seen: set, exclude: set[str]) -> str | None:
    if not en or not et:
        return "empty"
    if (en, et) in seen:
        return "duplicate"
    if norm(en) in exclude or norm(et) in exclude:
        return "in_test_set"
    if len(en.split()) < MIN_EN_WORDS:
        return f"en_under_{MIN_EN_WORDS}_words"
    return None


# ---------------------------------------------------------------- main

def words(s: str) -> int:
    return len(s.split())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    exclude = test_strings()
    log(f"{len(exclude):,} test-set strings excluded")

    seen = set()  # (en, et) pairs taken so far, shared so duplicates are removed across corpora too
    syn_rows, syn_info = sample_synest(random.Random(f"{SEED}-synest"), N_PER_CORPUS, exclude, seen)
    os_rows, os_info = sample_opensubtitles(random.Random(f"{SEED}-os"), N_PER_CORPUS, exclude, seen)
    assert len({(r["en"], r["et"]) for r in syn_rows + os_rows}) == 2 * N_PER_CORPUS

    rows = os_rows + syn_rows
    random.Random(f"{SEED}-final").shuffle(rows)
    with open(OUT / "en-et.train15k.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def wc(rs):
        en, et = sum(words(r["en"]) for r in rs), sum(words(r["et"]) for r in rs)
        return dict(pairs=len(rs), en_words=en, et_words=et, total_words=en + et,
                    mean_en_words=round(en / len(rs), 2), mean_et_words=round(et / len(rs), 2))

    stats = dict(
        seed=SEED, min_en_words=MIN_EN_WORDS, word_count="whitespace tokens",
        total=wc(rows),
        by_corpus={"opensubtitles": wc(os_rows), "synestparallel": wc(syn_rows)},
        by_subset={s: wc([r for r in syn_rows if r["subset"] == s]) for s in SYN_SUBSETS},
        sources=dict(
            opensubtitles=dict(url=OS_URL, **os_info),
            synestparallel=dict(repo="tartuNLP/SynEstParallel", revision=SYN_REV, subsets=syn_info),
        ),
    )
    (OUT / "en-et.train15k.stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats["total"], indent=2))
    print(json.dumps(stats["by_corpus"], indent=2))


if __name__ == "__main__":
    main()
