from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import correlation, mean
import sys

RUN = Path(__file__).resolve().parent
PROJECT = Path.home() / "mt_project"
REPO_COMMIT = "bfa10795c0553cb1f7b5c83e8417a2a90bc02645"
CALIBRATION = ("Gemini-2.5-Pro", "GPT-4.1", "Yolu", "Claude-4", "EuroLLM-22B", "IRB-MT")
EXPECTED = {"apertus", "apertus.all15k", "eurollm", "eurollm.all15k", "gemma",
            "gemma.all15k", "llama", "llama.all15k", "qwen", "tower", "tower.all15k"}

def read(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]

def write(path, rows):
    with path.open("x", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def by_id(rows):
    index = {r["id"]: r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate segment ID")
    return index

def prepare():
    data_path = RUN / "data/eval/wmt25.en-et.jsonl"
    benchmark = [{"id": row["id"], "domain": row["domain"], "source": row["src"],
                  "reference": row["ref"]} for row in read(data_path)]
    ids = set(by_id(benchmark))
    if len(ids) != 190:
        raise ValueError("Expected 190 unique benchmark IDs")
    previous = read(PROJECT / "data/wmt25/en-et.jsonl")
    def payload(rows):
        return sorted((r["domain"], r["source"], r["reference"]) for r in rows)
    print("Source/reference/domain agreement with prior Rocket benchmark:", payload(benchmark) == payload(previous))
    write(RUN / "benchmark.jsonl", benchmark)

    def convert(path, rows, require_human=False):
        index = by_id(rows)
        if set(index) != ids or any(not isinstance(r["hyp"], str) for r in rows):
            raise ValueError(f"Prediction coverage mismatch: {path.name}")
        if require_human and any(not isinstance(r["human"], (int, float)) for r in rows):
            raise ValueError(f"Missing human labels: {path.name}")
        write(path, [{**r, "prediction": index[r["id"]]["hyp"], **(
            {"human": index[r["id"]]["human"]} if require_human else {})} for r in benchmark])

    local = sorted((RUN / "outputs/wmt25").glob("*.jsonl"))
    if {p.stem for p in local} != EXPECTED:
        raise ValueError("Unexpected local system inventory")
    for folder in ("project-inputs", "calibration-inputs"):
        (RUN / folder).mkdir()
    for path in local:
        convert(RUN / "project-inputs" / path.name, read(path))
    systems_path = RUN / "data/eval/wmt25.en-et.systems.jsonl"
    systems = defaultdict(list)
    for row in read(systems_path):
        if row["system"] in CALIBRATION:
            systems[row["system"]].append(row)
    for name in CALIBRATION:
        convert(RUN / "calibration-inputs" / f"{name}.jsonl", systems[name], require_human=True)
    provenance = {
        "repo_commit": REPO_COMMIT,
        "original_input_sha256": {p.name: digest(p) for p in local},
        "benchmark_sha256": digest(data_path),
        "calibration_source_sha256": digest(systems_path),
        "same_benchmark_text_as_prior_rocket_run": payload(benchmark) == payload(previous),
        "judge_script_sha256": digest(PROJECT / "scripts/judge_qwen38.py"),
        "judge_revision": (PROJECT / "models/Qwen3.8-27B/revision.txt").read_text().strip(),
    }
    (RUN / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(local)} x {len(ids)} project predictions and {len(CALIBRATION)} calibration systems.")

def judge(mode):
    sys.path.insert(0, str(PROJECT / "scripts"))
    import judge_qwen38 as runner
    manifest = json.loads((RUN / "provenance.json").read_text(encoding="utf-8"))
    if digest(Path(runner.__file__)) != manifest["judge_script_sha256"]:
        raise RuntimeError("Existing Rocket judge script changed after staging")
    if (runner.JUDGE / "revision.txt").read_text().strip() != manifest["judge_revision"]:
        raise RuntimeError("Rocket model revision changed after staging")
    runner.DATA = RUN / "benchmark.jsonl"
    runner.BASE = RUN / ("calibration-inputs" if mode == "pilot" else "project-inputs")
    models = list(CALIBRATION) if mode == "pilot" else sorted(EXPECTED)
    sys.argv = [str(runner.__file__), "--mode", mode, "--models", *models]
    runner.main()

def validate_human():
    base = RUN / "calibration-inputs"
    out = base / "judge_qwen38/pilot"
    sys.path.insert(0, str(PROJECT / "scripts"))
    from judge_qwen38 import pilot_selection
    expected = {r["id"] for r in pilot_selection(read(RUN / "benchmark.jsonl"))}
    def spearman(a, b):
        if len(set(a)) < 2 or len(set(b)) < 2:
            return None
        return correlation(a, b, method="ranked")
    systems = []
    judge_scores, human_scores = [], []
    for name in CALIBRATION:
        ratings = by_id(read(base / f"{name}.jsonl"))
        scored = by_id(read(out / f"{name}.jsonl"))
        if set(scored) != expected or any(r["status"] != "ok" for r in scored.values()):
            raise ValueError(f"Incomplete pilot: {name}")
        qwen = [r["judge_score"] for r in scored.values()]
        human = [ratings[key]["human"] for key in scored]
        systems.append({"system": name, "n": len(scored), "judge_mean": mean(qwen), "human_mean": mean(human)})
        judge_scores.extend(qwen)
        human_scores.extend(human)
    report = {"systems": systems, "n": len(judge_scores),
              "pooled_segment_spearman": spearman(judge_scores, human_scores),
              "system_mean_spearman": spearman([r["judge_mean"] for r in systems], [r["human_mean"] for r in systems])}
    (RUN / "human-validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)

action = sys.argv[1]
if action == "prepare":
    prepare()
elif action == "human":
    validate_human()
elif action in ("pilot", "full"):
    judge(action)
else:
    raise SystemExit(f"Unknown action: {action}")
