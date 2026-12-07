# Model selection



Freeze question-group partitions before pool selection. Use training outcomes only. Require >=90% common coverage per dataset; ascending input AND output published prices; >=5 examples per resolved label in each training dataset; select maximum mean training correctness gain from small to strong, tie-break by lower summed mean training cost, then model IDs. Require nondecreasing training correctness on each dataset. No final-test outcomes used.



Splits were frozen before pool selection, without labels, using request-only near-duplicate groups. No stratification was applied because pool-derived labels are unavailable at that stage. This preserves model-selection isolation; realized class counts are reported.



Primary pool, in Small/Medium/Strong order: ['deepseek-v3.1-terminus', 'deepseek-r1-0528', 'gpt-5'].

4 eligible pools. Alternatives, ranked by the same training-only rule, are in model_pool_candidates.json.



Published prices are the 2026-11-23 public OpenRouter catalog snapshot, not a claim about historical 2025 collection-time prices or provider-specific contracts. Missing exact catalog IDs are excluded from selection. The pinned benchmark config documents provider-specific pricing for some models; recorded per-question costs remain authoritative for this simulation.

Catalog SHA256: 2128de9d43d3366585687c7fb7dd62602a13f65f39f4001bc0b237c98cba7581



## Primary prices (USD per million input/output tokens)



- deepseek-v3.1-terminus: 0.27 / 1; catalog `deepseek/deepseek-v3.1-terminus`.

- deepseek-r1-0528: 0.571 / 2.286; catalog `deepseek/deepseek-r1-0528`.

- gpt-5: 1.25 / 10; catalog `openai/gpt-5`.



## Training-only selection statistics



{
  "simpleqa": {
    "common": 4326,
    "coverage": 1.0,
    "train_n": 3025,
    "train_accuracy": [
      0.24231404958677685,
      0.2707438016528926,
      0.4786776859504132
    ],
    "train_mean_cost": [
      0.00018509795041322323,
      0.001451980165289259,
      0.013298597107438059
    ],
    "train_label_counts": [
      733,
      322,
      655
    ]
  },
  "livecodebench": {
    "common": 1055,
    "coverage": 1.0,
    "train_n": 737,
    "train_accuracy": [
      0.6689280868385346,
      0.8005427408412483,
      0.8778833107191316
    ],
    "train_mean_cost": [
      0.0011471101763907742,
      0.02940339246947078,
      0.05271904206241524
    ],
    "train_label_counts": [
      493,
      111,
      70
    ]
  }
}



## Full aligned-data descriptive diagnostics (after selection)



[
  {
    "dataset": "simpleqa",
    "union": 4326,
    "complete": 4326,
    "excluded_missing_or_ambiguous": 0,
    "unresolved": 1882,
    "unresolved_rate": 0.4350439204808137,
    "nonmonotonic": 605,
    "actual_cost_order_violations": 76
  },
  {
    "dataset": "livecodebench",
    "union": 1055,
    "complete": 1055,
    "excluded_missing_or_ambiguous": 0,
    "unresolved": 101,
    "unresolved_rate": 0.09573459715639811,
    "nonmonotonic": 59,
    "actual_cost_order_violations": 384
  }
]



Easy/Medium/Hard use fixed model-tier order, not realized per-request token bills. Nonmonotonic successes are allowed. The routing oracle separately uses the minimum actual cost among successful models. These two oracle definitions need not coincide.

No claim is made that a costlier model is universally stronger. Training-only average accuracy and mean recorded cost must increase on both datasets. The final test outcomes do not alter the pool. Training-based search still creates pool-selection bias; a preregistered external replication and alternative-pool sensitivity study remain future work.