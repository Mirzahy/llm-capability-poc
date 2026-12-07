"""Official release acquisition, schema audit, alignment and labeling."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
DATASETS = ("simpleqa", "livecodebench")
REPO_COMMIT = "811df08b1b37646064eeb8cb6acfd498bf99885a"
HF_COMMIT = "b95870f9e60c589e82f7972c91ffa8de9ca89f85"
ARCHIVE_SHA = "b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1"
ARCHIVE_URL = f"https://huggingface.co/datasets/NPULH/LLMRouterBench/resolve/{HF_COMMIT}/bench-release.tar.gz"


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download() -> None:
    DATA.mkdir(exist_ok=True)
    repo = DATA / "upstream"
    if not repo.exists():
        env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
        subprocess.run(["git", "clone", "https://github.com/ynulihao/LLMRouterBench.git", str(repo)], check=True, env=env)
    subprocess.run(["git", "-C", str(repo), "checkout", REPO_COMMIT], check=True)
    archive = DATA / "bench-release.tar.gz"
    if not archive.exists():
        partial = archive.with_suffix(".gz.part")
        urllib.request.urlretrieve(ARCHIVE_URL, partial)
        partial.replace(archive)
    actual = sha256(archive)
    if actual != ARCHIVE_SHA:
        raise ValueError(f"Archive hash mismatch: {actual}; preserve file and investigate")
    license_path = DATA / "HF_LICENSE"
    if not license_path.exists():
        urllib.request.urlretrieve(f"https://huggingface.co/datasets/NPULH/LLMRouterBench/raw/{HF_COMMIT}/LICENSE", license_path)
    manifest = []
    extracted = []
    # Never use extractall: only regular JSON files in verified target datasets.
    with tarfile.open(archive, "r|gz") as tf:
        for member in tf:
            manifest.append({"path": member.name, "bytes": member.size, "type": member.type.decode("ascii", errors="replace")})
            parts = PurePosixPath(member.name).parts
            if len(parts) < 3 or parts[0] != "bench-release" or parts[1] not in DATASETS:
                continue
            if ".." in parts or PurePosixPath(member.name).is_absolute():
                raise ValueError(f"Unsafe archive path: {member.name}")
            if member.isfile() and member.name.endswith(".json"):
                target = DATA / "raw" / Path(*parts[1:])
                if not target.resolve().is_relative_to((DATA / "raw").resolve()):
                    raise ValueError(f"Extraction target escapes raw directory: {member.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted.append({"path": str(target.relative_to(ROOT)), "sha256": sha256(target)})
    save_json(DATA / "archive_manifest.json", manifest)
    save_json(DATA / "provenance.json", {
        "repository": "https://github.com/ynulihao/LLMRouterBench", "repository_commit": REPO_COMMIT,
        "archive_source": ARCHIVE_URL, "hf_commit": HF_COMMIT, "archive_sha256": actual,
        "archive_bytes": archive.stat().st_size, "extracted": extracted,
        "selection": "Only SimpleQA and LiveCodeBench regular JSON files; full archive retained because no individual release files exist.",
    })
    print(f"Verified archive; extracted {len(extracted)} files", flush=True)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def question_id(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def request_text(record: dict, dataset: str) -> str:
    text = record.get("origin_query") or record.get("prompt")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Missing request")
    # The coding evaluator omits starter code from origin_query; recover it from
    # the formatted prompt, without appending instructions or model output.
    if dataset == "livecodebench" and "### Format: You will use the following starter code" in record.get("prompt", ""):
        prompt = record["prompt"]
        tail = prompt.split("### Format: You will use the following starter code", 1)[1]
        match = re.search(r"```python\n(.*?)```", tail, re.S)
        if not match:
            raise ValueError("Cannot recover starter code")
        text += "\n\nStarter code:\n```python\n" + match.group(1) + "```"
    return text.strip()


def success(score):
    if score is None:
        return None
    if not isinstance(score, (int, float)) or score not in (0, 1):
        raise ValueError(f"Expected verified binary correctness, got {score!r}")
    return int(score)


def label(scores: list[int | None]) -> int | None:
    """-1 means all evaluated models failed; None means evaluation missing."""
    if any(s is None for s in scores):
        return None
    return next((i for i, s in enumerate(scores) if s == 1), -1)


def load_release():
    """Keep the latest non-demo run per dataset/split/model, never cherry-pick scores."""
    runs = {}
    summaries = []
    for path in sorted((DATA / "raw").rglob("*.json")):
        obj = json.loads(path.read_text(encoding="utf-8"))
        ds, split, model = obj["dataset_name"].lower(), obj["split"], obj["model_name"]
        assert ds in DATASETS and path.parts[-4:-1] == (ds, split, model), path
        records = obj["records"]
        row = dict(dataset=ds, split=split, model=model, file=str(path.relative_to(ROOT)),
                   demo=obj.get("demo", False), declared_count=obj.get("counts"), records=len(records),
                   missing_score=sum(r.get("score") is None for r in records),
                   missing_cost=sum(not valid_cost(r.get("cost")) for r in records),
                   zero_cost=sum(r.get("cost") == 0 for r in records),
                   duplicate_indices=len(records)-len({r["index"] for r in records}),
                   duplicate_text=len(records)-len({question_id(request_text(r, ds)) for r in records}),
                   scores=json.dumps(sorted({r.get("score") for r in records if r.get("score") is not None})))
        summaries.append(row)
        if obj.get("demo", False):
            continue
        key = ds, split, model
        if key not in runs or path.name > runs[key][0].name:
            runs[key] = path, obj
    return runs, summaries


def valid_cost(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inspect() -> None:
    RESULTS.mkdir(exist_ok=True)
    runs, summaries = load_release()
    write_csv(RESULTS / "dataset_summary.csv", summaries)
    availability = []
    pool = json.loads((ROOT / "configs" / "experiment.json").read_text())["performance_cost_pool"]
    for (ds, split, model), (path, obj) in sorted(runs.items()):
        rr = obj["records"]
        scores = [success(r.get("score")) for r in rr]
        observed = [s for s in scores if s is not None]
        costs = [r["cost"] for r in rr if valid_cost(r.get("cost"))]
        availability.append(dict(dataset=ds, split=split, model=model, performance_cost=model in pool,
                                 records=len(rr), evaluated=len(observed), success_rate=sum(observed)/len(observed) if observed else None,
                                 average_cost=sum(costs)/len(costs) if costs else None,
                                 prompt_tokens=sum(r.get("prompt_tokens", 0) or 0 for r in rr),
                                 completion_tokens=sum(r.get("completion_tokens", 0) or 0 for r in rr), file=str(path.relative_to(ROOT))))
    write_csv(RESULTS / "model_availability.csv", availability)
    prov = json.loads((DATA / "provenance.json").read_text())
    lines = ["# Dataset inspection", "", "This audit was completed before pool selection and training.",
             f"Archive: {prov['archive_source']}", f"SHA256: `{prov['archive_sha256']}`",
             f"Repository commit: `{prov['repository_commit']}`", "",
             "Actual release layout: `bench-release/{dataset}/{split}/{model}/{dataset}-{split}-{model}-{timestamp}.json`.",
             "Top-level JSON includes performance, time_taken, token totals, cost, counts, model_name, dataset_name, split, demo, records.",
             "Records contain index, origin_query, prompt, prompt_tokens, completion_tokens, cost, score, prediction, ground_truth, raw_output.",
             "", "## Scoring verification", "",
             "Both inspected datasets store binary 0/1 scores (null remains missing), verified against the pinned evaluator and collector source.",
             "SimpleQA: LLM grader A -> correct; B/C -> incorrect. This judge can be noisy. No new judge is used.",
             "LiveCodeBench: all test results must be True; this is all-tests correctness, not a fractional pass rate. The source's empty-test edge case and private-test decode fallback can affect reliability; stored outputs are not re-executed.",
             "Source: evaluation/SimpleQA/simpleqa.py; evaluation/LiveCodeBench/livecodebench.py; data_collector/runner.py lines 255-264.",
             "", "## Coverage and schema", ""]
    for ds in DATASETS:
        rows = [r for r in availability if r["dataset"] == ds]
        lines += [f"- {ds}: {len(rows)} model/split runs; splits {sorted({r['split'] for r in rows})}; observed record counts {sorted({r['records'] for r in rows})}."]
    lines += ["", f"Inspected {len(summaries)} actual files; per-file missing scores, costs, zero costs, duplicate indices and texts are in dataset_summary.csv.",
              "The paper's >400K instances, 21 datasets and 33 models describe the whole benchmark; this audit covers two datasets only. Counts below refer to actual files, not those advertised totals.",
              "Numeric indices are local row positions, not globally valid question identifiers. Alignment uses normalized complete request hashes and validates index/text consistency separately.",
              "Multiple runs use latest filename timestamp per dataset/split/model (fixed policy). Demo runs excluded. Missing evaluations are never converted to failure.",
              "All-pool descriptive scores here are exploratory audit statistics; the selection algorithm uses training-partition outcomes only.",
              "Official source: https://github.com/ynulihao/LLMRouterBench and https://aclanthology.org/2026.findings-acl.1881/."]
    missing = [r for r in summaries if r["missing_score"] or r["missing_cost"] or r["duplicate_text"] or r["duplicate_indices"]]
    lines += ["## Missingness and versions", json.dumps(missing, indent=2),
              f"Declared-count discrepancies: {sum(r['declared_count'] != r['records'] for r in summaries)}. Duplicate local indices: {sum(r['duplicate_indices'] for r in summaries)}. Duplicate complete request texts within runs: {sum(r['duplicate_text'] for r in summaries)}.",
              "The all-null SimpleQA intern-s1-new file has 4,326 missing scores and zero costs and is not treated as 4,326 failures. It is outside the configured performance-cost pool.",
              "LiveCodeBench's pinned data/LiveCodeBench/README.md describes code_generation_lite release v6, combining six files for 1,055 problems. The benchmark archive agrees in count, but omits original question IDs, contest dates and an immutable underlying dataset revision. That original version cannot be independently established from count alone; the reproducible data version here is the pinned benchmark archive, not a newly inferred LiveCodeBench revision."]
    original = DATA / "upstream/data/SimpleQA/test.jsonl"
    if original.exists() and not original.read_text(encoding="utf-8").startswith("version https://git-lfs.github.com/spec/"):
        source_rows = [json.loads(line) for line in original.read_text(encoding="utf-8").splitlines() if line.strip()]
        source_ids = {question_id(r["problem"]) for r in source_rows}
        target_ids = {question_id(request_text(r, "simpleqa")) for (ds, split, _), (_, obj) in runs.items()
                      if ds == "simpleqa" and split == "test" for r in obj["records"]}
        lines += [f"Pinned original SimpleQA test.jsonl: {len(source_rows)} rows, SHA256 {sha256(original)}; request-hash set matches archived full-test corpus: {source_ids == target_ids}. No separate source-dataset revision is encoded in the release; repository commit plus file hash identifies this version."]
    else:
        lines += ["Original SimpleQA source JSONL is unavailable or an unmaterialized Git LFS pointer in this checkout. No independent source equivalence is asserted; the verified archive still fixes all experimental inputs."]
    (RESULTS / "dataset_inspection.md").write_text("\n\n".join(lines), encoding="utf-8")
    print(f"Audited {len(summaries)} files", flush=True)
