"""Question grouping, training-only model selection and frozen examples."""
from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import GroupShuffleSplit

from .data import (ROOT, DATA, RESULTS, DATASETS, label, load_release, normalize,
                   question_id, request_text, save_json, sha256, success, valid_cost)

ALIASES = {
    "claude-sonnet-4": "anthropic/claude-sonnet-4",
    "deepseek-v3-0324": "deepseek/deepseek-chat-v3-0324",
    "deepseek-v3.1-terminus": "deepseek/deepseek-v3.1-terminus",
    "deepseek-r1-0528": "deepseek/deepseek-r1-0528",
    "gemini-2.5-flash": "google/gemini-2.5-flash",
    "gemini-2.5-pro": "google/gemini-2.5-pro",
    "gpt-5-chat": "openai/gpt-5-chat",
    "gpt-5": "openai/gpt-5",
    "qwen3-235b-a22b-2507": "qwen/qwen3-235b-a22b-2507",
    "qwen3-235b-a22b-thinking-2507": "qwen/qwen3-235b-a22b-thinking-2507",
    "glm-4.6": "z-ai/glm-4.6",
    "kimi-k2-0905": "moonshotai/kimi-k2-0905",
    "intern-s1": "intern/intern-s1",
}


def group_and_split(ids: list[str], texts: list[str], seed: int = 42):
    """Connected components of >=.95 char-5gram cosine; no outcome features.

    Hashing here only groups duplicates. Predictive TF-IDF is separately fitted
    on training requests. Blocked sparse products avoid a dense N x N matrix.
    """
    n = len(ids)
    parent = list(range(n))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    vectors = HashingVectorizer(analyzer="char", ngram_range=(5, 5), n_features=2**20,
                                alternate_sign=False, norm="l2").transform([normalize(t).lower() for t in texts])
    near_pairs = []
    for start in range(0, n, 128):
        sim = (vectors[start:start + 128] @ vectors.T).tocoo()
        for r, c, v in zip(sim.row, sim.col, sim.data):
            i, j = start + int(r), int(c)
            if i < j and v >= .95:
                parent[find(j)] = find(i)
                near_pairs.append([ids[i], ids[j], float(v)])
    groups = np.array([find(i) for i in range(n)])
    train, rest = next(GroupShuffleSplit(n_splits=1, test_size=.30, random_state=seed).split(ids, groups=groups))
    val_local, test_local = next(GroupShuffleSplit(n_splits=1, test_size=.5, random_state=seed).split(rest, groups=groups[rest]))
    val, test = rest[val_local], rest[test_local]
    partitions = {}
    for name, indices in (("train", train), ("validation", val), ("test", test)):
        for i in indices:
            partitions[ids[i]] = {"partition": name, "group": ids[find(i)]}
    assert not (set(groups[train]) & set(groups[test]))
    assert not (set(groups[val]) & set(groups[test]))
    return partitions, near_pairs


def aligned_records(runs, pool):
    """Join by complete request hash, retaining local indices as audit metadata."""
    maps, texts, checks = {}, {}, []
    for ds in DATASETS:
        texts[ds] = {}
        maps[ds] = {}
        index_to_text = {}
        for (dataset, split, model), (_, obj) in sorted(runs.items()):
            if dataset != ds or model not in pool or split != "test":
                continue
            model_map = {}
            for r in obj["records"]:
                text = request_text(r, ds)
                qid = question_id(text)
                s, cost = success(r.get("score")), r.get("cost")
                key = r["index"]
                index_to_text.setdefault(key, set()).add(qid)
                if qid in model_map:
                    previous = model_map[qid]
                    if previous["score"] != s or previous["cost"] != cost:
                        # Ambiguous replicated outcomes are excluded, never averaged.
                        previous["ambiguous_duplicate"] = True
                    continue
                model_map[qid] = {"score": s, "cost": cost, "index": key,
                                  "prompt_tokens": r.get("prompt_tokens"), "completion_tokens": r.get("completion_tokens"),
                                  "ambiguous_duplicate": False}
                if qid in texts[ds]:
                    assert normalize(texts[ds][qid]) == normalize(text)
                texts[ds][qid] = text
            maps[ds][model] = model_map
        checks.append({"dataset": ds, "indices_with_multiple_texts": sum(len(v) > 1 for v in index_to_text.values()),
                       "unique_requests_union": len(texts[ds]), "models": len(maps[ds])})
    return maps, texts, checks


def complete_ids(model_maps, pool):
    common = set.intersection(*(set(model_maps[m]) for m in pool))
    return sorted(q for q in common if all(model_maps[m][q]["score"] is not None
                                          and valid_cost(model_maps[m][q]["cost"])
                                          and not model_maps[m][q]["ambiguous_duplicate"] for m in pool))


def prepare() -> None:
    if not (RESULTS / "dataset_inspection.md").exists():
        raise RuntimeError("Complete download and inspection before preprocessing")
    config = json.loads((ROOT / "configs/experiment.json").read_text(encoding="utf-8"))
    runs, _ = load_release()
    maps, texts, checks = aligned_records(runs, config["performance_cost_pool"])
    partitions = {}
    for ds in DATASETS:
        ids = sorted(texts[ds])
        partitions[ds], pairs = group_and_split(ids, [texts[ds][q] for q in ids])
        save_json(DATA / "processed" / f"{ds}_splits.json", partitions[ds])
        save_json(RESULTS / f"{ds}_near_duplicates.json", pairs)
    # Freeze all question partitions before inspecting any selection outcomes.
    # Committed compact snapshot prevents future API price changes from changing
    # the primary pool. The original full catalog remains in data/ for this run.
    prices = json.loads((ROOT / "configs/prices.json").read_text(encoding="utf-8"))
    save_json(RESULTS / "published_prices.json", prices)
    available = sorted(m for m in prices if all(m in maps[ds] for ds in DATASETS))
    candidates = []
    for combination in combinations(available, 3):
        pool = sorted(combination, key=lambda m: prices[m]["input_usd_per_million"])
        if not all(prices[pool[i]][k] < prices[pool[i+1]][k] for i in (0, 1)
                   for k in ("input_usd_per_million", "output_usd_per_million")):
            continue
        gain, sumcost, stats = [], [], {}
        eligible = True
        for ds in DATASETS:
            common = complete_ids(maps[ds], pool)
            if len(common) < .90 * len(texts[ds]):
                eligible = False
                break
            tr = [q for q in common if partitions[ds][q]["partition"] == "train"]
            scores = np.array([[maps[ds][m][q]["score"] for m in pool] for q in tr])
            costs = np.array([[maps[ds][m][q]["cost"] for m in pool] for q in tr])
            labels = np.array([label(list(s)) for s in scores])
            acc, mc = scores.mean(axis=0), costs.mean(axis=0)
            counts = [int((labels == i).sum()) for i in range(3)]
            if min(counts) < 5 or not (acc[0] <= acc[1] <= acc[2]) or not (mc[0] < mc[1] < mc[2]):
                eligible = False
                break
            stats[ds] = {"common": len(common), "coverage": len(common)/len(texts[ds]), "train_n": len(tr),
                         "train_accuracy": acc.tolist(), "train_mean_cost": mc.tolist(), "train_label_counts": counts}
            gain.append(float(acc[2]-acc[0]))
            sumcost.append(float(mc.sum()))
        if eligible:
            candidates.append({"pool": pool, "mean_train_gain": float(np.mean(gain)),
                               "sum_train_mean_cost": sum(sumcost), "statistics": stats})
    candidates.sort(key=lambda x: (-x["mean_train_gain"], x["sum_train_mean_cost"], x["pool"]))
    save_json(RESULTS / "model_pool_candidates.json", candidates)
    if not candidates:
        (RESULTS / "model_selection.md").write_text("# Model selection\n\nNo pool satisfied the frozen criteria. Training is blocked; inspect the audit and criteria before a new preregistered experiment.\n", encoding="utf-8")
        raise RuntimeError("No defensible three-model pool")
    chosen = candidates[0]
    pool = chosen["pool"]
    save_json(DATA / "processed/selected_pool.json", chosen)
    distributions, diagnostics = [], []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ds, ax in zip(DATASETS, axes):
        common = complete_ids(maps[ds], pool)
        rows = []
        for q in common:
            records = [maps[ds][m][q] for m in pool]
            scores = [r["score"] for r in records]
            rows.append(dict(qid=q, text=texts[ds][q], **partitions[ds][q], label=label(scores),
                             scores=scores, costs=[r["cost"] for r in records],
                             original_indices=[r["index"] for r in records]))
        save_json(DATA / "processed" / f"{ds}.json", rows)
        for part in ("train", "validation", "test"):
            for y, name in ((0, "Easy"), (1, "Medium"), (2, "Hard"), (-1, "Unresolved")):
                distributions.append(dict(dataset=ds, partition=part, label=name,
                                          count=sum(r["partition"] == part and r["label"] == y for r in rows)))
        totals = [sum(r["label"] == y for r in rows) for y in (0, 1, 2, -1)]
        ax.bar(["Easy", "Medium", "Hard", "Unresolved"], totals)
        ax.set(title=ds, ylabel="Unique requests")
        for i, count in enumerate(totals):
            ax.text(i, count, str(count), ha="center", va="bottom")
        diagnostics.append({"dataset": ds, "union": len(texts[ds]), "complete": len(rows),
                            "excluded_missing_or_ambiguous": len(texts[ds])-len(rows),
                            "unresolved": totals[-1], "unresolved_rate": totals[-1]/len(rows),
                            "nonmonotonic": sum(any(r["scores"][i] > r["scores"][i+1] for i in (0, 1)) for r in rows),
                            "actual_cost_order_violations": sum(not(r["costs"][0] <= r["costs"][1] <= r["costs"][2]) for r in rows)})
    fig.tight_layout()
    fig.savefig(RESULTS / "label_distribution.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(distributions).to_csv(RESULTS / "label_distribution.csv", index=False)
    save_json(RESULTS / "validity_checks.json", {"alignment": checks, "labeling": diagnostics,
              "splitting": "Seed 42, 70/15/15 group shuffle on union requests before pool selection. Unstratified intentionally: labels do not exist until training-only pool selection. Group sizes may alter fractions. No label resampling. All methods use the same saved rows.",
              "leakage": "Complete request hashes unique; connected near-duplicate components disjoint across partitions. Selection uses training outcomes only. Held-out metrics are reported only after model fitting."})
    report = ["# Model selection", "", config["selection"], "",
              "Splits were frozen before pool selection, without labels, using request-only near-duplicate groups. No stratification was applied because pool-derived labels are unavailable at that stage. This preserves model-selection isolation; realized class counts are reported.",
              "", f"Primary pool, in Small/Medium/Strong order: {pool}.",
              f"{len(candidates)} eligible pools. Alternatives, ranked by the same training-only rule, are in model_pool_candidates.json.",
              "", "Published prices are the 2026-11-23 public OpenRouter catalog snapshot, not a claim about historical 2025 collection-time prices or provider-specific contracts. Missing exact catalog IDs are excluded from selection. The pinned benchmark config documents provider-specific pricing for some models; recorded per-question costs remain authoritative for this simulation.",
              "Original full catalog SHA256: 2128de9d43d3366585687c7fb7dd62602a13f65f39f4001bc0b237c98cba7581. Compact frozen values: configs/prices.json.",
              "", "## Primary prices (USD per million input/output tokens)", ""]
    for m in pool:
        report.append(f"- {m}: {prices[m]['input_usd_per_million']:.6g} / {prices[m]['output_usd_per_million']:.6g}; catalog `{prices[m]['catalog_id']}`.")
    report += ["", "## Training-only selection statistics", "", json.dumps(chosen["statistics"], indent=2),
               "", "## Full aligned-data descriptive diagnostics (after selection)", "", json.dumps(diagnostics, indent=2),
               "", "Easy/Medium/Hard use fixed model-tier order, not realized per-request token bills. Nonmonotonic successes are allowed. The routing oracle separately uses the minimum actual cost among successful models. These two oracle definitions need not coincide.",
               "No claim is made that a costlier model is universally stronger. Training-only average accuracy and mean recorded cost must increase on both datasets. The final test outcomes do not alter the pool. Training-based search still creates pool-selection bias; a preregistered external replication and alternative-pool sensitivity study remain future work."]
    (RESULTS / "model_selection.md").write_text("\n\n".join(report), encoding="utf-8")
    save_json(RESULTS / "experiment_config.json", {**config, "selected_pool": pool,
              "data_provenance": json.loads((DATA / "provenance.json").read_text(encoding="utf-8")),
              "split_hashes": {ds: sha256(DATA / "processed" / f"{ds}_splits.json") for ds in DATASETS}})
    print(f"Selected pool: {pool}; diagnostics: {diagnostics}", flush=True)
