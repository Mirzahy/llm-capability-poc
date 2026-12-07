

## Post-EXP-003 DistilBERT probability and loss-normalization diagnosis (7 December 2026)

Read-only saved-checkpoint inference used only the 141 resolved LiveCodeBench validation requests. No training, calibration, threshold fitting, model modification, test evaluation or new experiment registration occurred. Predictions reproduced the saved Easy-only outputs for EXP-000, EXP-002 and EXP-003.

| Checkpoint | Mean P(Easy) | Mean P(Medium) | Mean P(Hard) | Combined minority P | Mean entropy (nats) |
| --- | --- | --- | --- | --- | --- |
| EXP-000 | 0.7693433143893613 | 0.1366353277415918 | 0.09402135786904692 | 0.2306566856106387 | 0.6932387991520584 |
| EXP-002 | 0.770065107249577 | 0.13507161200364742 | 0.09486328074677555 | 0.22993489275042295 | 0.6932618936700771 |
| EXP-003 | 0.44960790949917895 | 0.2935048600636032 | 0.2568872304372179 | 0.550392090500821 | 1.067653821426874 |

Unchanged classification/routing outcomes conceal changed probability behavior: EXP-003 assigns about 55.04% combined probability to Medium and Hard, although neither individually beats Easy. Medium/Hard one-versus-rest validation AUC is 0.6307161345987919/0.7870370370370371 for EXP-000, 0.6496980155306299/0.8249158249158248 for EXP-002 and 0.6863675582398618/0.8038720538720538 for EXP-003. This supports some ranking information, especially for Hard, but is exploratory evidence from only 19 Medium and 9 Hard examples. Large positive Easy logit margins prevent minority argmax decisions; the final bias parameters alone do not explain those margins. The joint encoder/head cannot be causally separated without further controlled work.

An analytical audit of EXP-003 weighted mean normalization in physical batches of four gives expected normalized target coefficients [0.47817444003520787, 0.29276119209700335, 0.22906436786778883] for Easy/Medium/Hard, rather than equal thirds. Weights cancel on an all-Easy microbatch, whose exact sampling probability is 0.28531384085069267. Gradient accumulation of separately normalized microbatch losses does not remove this effect. This is a property of the valid specified objective, not an invalidation or rewrite of EXP-003. It does not prove the cause of collapse.

The previous suggestion of a learning rate 1e-5 is revised as a research priority, not executed: the current evidence does not identify excessive learning rate. The single recommended next experiment is fixed-denominator balanced cross-entropy against EXP-003: reduction="none" followed by mean over examples, keeping all other settings including learning rate 2e-5, prefix-only policy and original selection rule unchanged. Save per-epoch scores, examine precision/recall/Macro F1 and routing quality/cost separately, and retain validation-only status. No experiment is authorized by this recommendation.

Full report: experiments/distilbert_training_diagnosis.md. Supporting probabilities/logits, group summaries, head diagnostics, ranking uncertainty, normalization derivation and preservation checksums: experiments/distilbert_training_diagnosis_artifacts/. Later-epoch checkpoints are unavailable, so their probability evolution cannot be reconstructed. All prior findings and artifacts remain preserved; stop after diagnosis.
