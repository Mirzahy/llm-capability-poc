# DistilBERT training diagnosis: LiveCodeBench

7 December 2026. Read-only analysis after EXP-003 and before any EXP-004. This is a diagnosis, not an additional trained experiment.

## Principal findings

The three selected checkpoints exhibit decision collapse under argmax, but not constant outputs or a complete absence of minority signal. EXP-003 materially changes probabilities despite leaving all predicted labels unchanged. Probability rankings distinguish some minority requests, especially Hard; large positive Easy-versus-minority logit offsets prevent those distinctions from changing the chosen class. These findings qualify the earlier statements of “no improvement”: the saved classification and routing metrics remain unchanged, but the internal score behavior changed.

A concrete experimental-design issue should take priority over an unsupported learning-rate reduction: the balanced weighted loss is normalized separately in physical batches of four, which does not produce equal expected class coefficients. One controlled experiment changing only that normalization is recommended below. It is not executed here, and the analysis does not prove this is the sole cause of Easy-only predictions.

## Scope, data and preservation

Only the existing 141 resolved validation requests were passed through models: 113 Easy, 19 Medium, 9 Hard. No training or test request was inferred, scored, routed, or used to fit a probe, calibrator or threshold. No model, tokenizer, label, split, classifier configuration or previous experiment file was modified. Training counts and loss definitions were read from existing configuration records for analytical inspection. The mixed-partition source JSON was read solely to filter validation rows and verify provenance.

The original saved best checkpoint is used for EXP-000; saved epoch-01 checkpoints are used for EXP-002 and EXP-003. All three selected epoch 1 because validation Macro F1 tied across the three epochs and the selection rule retained the earliest maximum. EXP-000/EXP-003 retain original prefix truncation; EXP-002 uses its original head-and-tail policy. Each model is evaluated in eval/inference mode, FP32 on CUDA, batch size 4 with original dynamic padding. Argmax predictions exactly reproduce the saved validation predictions. Probability tables are newly measured diagnostic inference, not historical probability artifacts.

Full question-level logits/probabilities, statistical summaries, head diagnostics, the inference protocol and checksums are preserved in [distilbert_training_diagnosis_artifacts/](distilbert_training_diagnosis_artifacts/). The experiment registry remains unchanged because no new training experiment was run. Original report notes are preserved byte-for-byte before the append-only entry.

## 1. Predicted probabilities and logits

| Checkpoint | Mean P(Easy) | Mean P(Medium) | Mean P(Hard) | Combined minority P | Mean entropy (nats) |
| --- | --- | --- | --- | --- | --- |
| EXP-000 | 0.7693433143893613 | 0.1366353277415918 | 0.09402135786904692 | 0.2306566856106387 | 0.6932387991520584 |
| EXP-002 | 0.770065107249577 | 0.13507161200364742 | 0.09486328074677555 | 0.22993489275042295 | 0.6932618936700771 |
| EXP-003 | 0.44960790949917895 | 0.2935048600636032 | 0.2568872304372179 | 0.550392090500821 | 1.067653821426874 |

| Checkpoint | Class score | Minimum P | Maximum P | Standard deviation P |
| --- | --- | --- | --- | --- |
| EXP-000 | Easy | 0.700204108855 | 0.8471389320476241 | 0.030545240282787777 |
| EXP-000 | Medium | 0.09261958727196758 | 0.17179458426839475 | 0.016903683335236733 |
| EXP-000 | Hard | 0.06024148068040821 | 0.12800130687660533 | 0.01402962513323331 |
| EXP-002 | Easy | 0.7228080289012233 | 0.8390345811854294 | 0.0245723056655405 |
| EXP-002 | Medium | 0.09819758621599688 | 0.16211123726501162 | 0.01340889771586971 |
| EXP-002 | Hard | 0.06276783259857381 | 0.11868312878534248 | 0.01145609801715313 |
| EXP-003 | Easy | 0.4087782741832825 | 0.5008084603101461 | 0.0167044109724052 |
| EXP-003 | Medium | 0.2669244643733064 | 0.31374309454654126 | 0.00963253130679571 |
| EXP-003 | Hard | 0.2291727062889091 | 0.28125982077440026 | 0.010671414994804368 |

Probabilities use the standard softmax of saved-checkpoint FP32 logits, evaluated in float64 for numerical summaries. “Combined minority P” is P(Medium)+P(Hard). These softmax scores are not established calibrated success probabilities. Maximum possible three-class entropy is ln(3)=1.0986122886681098 nats. EXP-003 is much less confident than the unweighted checkpoints, despite identical argmax labels.

| Checkpoint | Mean Easy-Medium logit | SD Easy-Medium logit | Minimum Easy-Medium logit | Mean Easy-Hard logit | SD Easy-Hard logit | Minimum Easy-Hard logit |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-000 | 1.73573123986604 | 0.1703614834175944 | 1.4050723910331726 | 2.1128352898817546 | 0.19336946732141547 | 1.6993314027786255 |
| EXP-002 | 1.7453817523099784 | 0.13500299337167393 | 1.4948609173297882 | 2.1012252242771154 | 0.15718980218345058 | 1.8089290857315063 |
| EXP-003 | 0.4263483216443674 | 0.06639929792940708 | 0.2767234891653061 | 0.5599291145474892 | 0.07548597900714257 | 0.37389402091503143 |

Every Easy-minus-Medium and Easy-minus-Hard margin remains positive. Thus Easy is larger than either competing class individually, even where the combined minority probability exceeds 0.5. Argmax compares individual classes, not Easy against the union of both minorities. Absolute logit values can shift by a shared constant without changing softmax; class differences are the meaningful comparison.

## 2. Scores conditional on actual capability class

| checkpoint | actual_class | n | mean_p_Easy | mean_p_Medium | mean_p_Hard | mean_logit_Easy | mean_logit_Medium | mean_logit_Hard | mean_Easy_minus_Medium_logit | mean_Easy_minus_Hard_logit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EXP-000 | Easy | 113 | 0.7727484061659432 | 0.13473147559336682 | 0.09252011824069004 | 1.2526346128598778 | -0.5019664194731586 | -0.8809504725236809 | 1.7546010323330365 | 2.1335850853835585 |
| EXP-000 | Medium | 19 | 0.7603340618792647 | 0.1422180219853521 | 0.09744791613538328 | 1.204066420856275 | -0.4773009780206178 | -0.8593616673820897 | 1.681367398876893 | 2.0634280882383647 |
| EXP-000 | Hard | 9 | 0.7456100284935934 | 0.14875356131025563 | 0.10563641019615101 | 1.1479341983795166 | -0.46564437283409965 | -0.8086800641483731 | 1.6135785712136164 | 1.9566142625278897 |
| EXP-002 | Easy | 113 | 0.7734231525638015 | 0.13328297328410285 | 0.09329387415209571 | 1.253350236774546 | -0.5097016620952471 | -0.8687226782857844 | 1.763051898869793 | 2.1220729150603304 |
| EXP-002 | Medium | 19 | 0.7611284242449049 | 0.14024971586673732 | 0.09862185988835782 | 1.2039212239416022 | -0.4910328529383007 | -0.8457662714155096 | 1.694954076879903 | 2.049687495357112 |
| EXP-002 | Hard | 9 | 0.7467693135364006 | 0.1465974122158503 | 0.10663327424774909 | 1.1511351002587213 | -0.47884707649548847 | -0.7971376842922635 | 1.6299821767542098 | 1.9482727845509846 |
| EXP-003 | Easy | 113 | 0.4519760818955969 | 0.2922959069997806 | 0.25572801110462245 | 0.33971814824416574 | -0.09601743384140783 | -0.22996461140898478 | 0.43573558208557356 | 0.5696827596531505 |
| EXP-003 | Medium | 19 | 0.4421746947815126 | 0.2988547706835722 | 0.25897053453491536 | 0.31434938468431173 | -0.07734113539520063 | -0.22102941023676018 | 0.3916905200795123 | 0.5353787949210719 |
| EXP-003 | Hard | 9 | 0.43556653159256054 | 0.29738968166721963 | 0.26704378674021995 | 0.29489173491795856 | -0.08676067325803968 | -0.19440328081448874 | 0.38165240817599827 | 0.4892950157324473 |

On average, true Hard requests receive less Easy probability and more Hard probability than true Easy requests. True Medium requests receive more Medium probability than Easy requests. The group shifts are modest and distributions overlap; a shift in the mean does not establish a usable decision boundary. The raw CSV records exact values for every question.

![Probability distributions by actual class](distilbert_training_diagnosis_artifacts/probability_distributions.png)

## 3. Is there useful ranking information?

| Checkpoint | Class | Positive N | OVR probability AUC | 95% bootstrap interval | Minority vs Easy margin AUC | Exploratory permutation p (unadjusted) |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-000 | Easy | 113 | 0.6877370417193427 | [0.575213, 0.786994] | None | 0.000999000999000999 |
| EXP-000 | Medium | 19 | 0.6307161345987919 | [0.498274, 0.746786] | 0.6483465300419189 | 0.06693306693306693 |
| EXP-000 | Hard | 9 | 0.7870370370370371 | [0.666667, 0.893119] | 0.7984267453294002 | 0.004995004995004995 |
| EXP-002 | Easy | 113 | 0.7095448798988622 | [0.594501, 0.811015] | None | 0.000999000999000999 |
| EXP-002 | Medium | 19 | 0.6496980155306299 | [0.504303, 0.770503] | 0.6679087098276666 | 0.03996003996003996 |
| EXP-002 | Hard | 9 | 0.8249158249158248 | [0.695286, 0.931839] | 0.8426745329400197 | 0.000999000999000999 |
| EXP-003 | Easy | 113 | 0.736725663716814 | [0.634956, 0.827133] | None | 0.000999000999000999 |
| EXP-003 | Medium | 19 | 0.6863675582398618 | [0.556072, 0.804573] | 0.7247321844434095 | 0.007992007992007992 |
| EXP-003 | Hard | 9 | 0.8038720538720538 | [0.694444, 0.909112] | 0.8328416912487709 | 0.001998001998001998 |

One-versus-rest AUC measures whether the named class tends to receive a larger probability score on positive than negative validation examples; chance is 0.5. It can exceed chance even when no score is large enough to win argmax. The separate minority-versus-Easy AUC uses logit(minority)-logit(Easy) on only those two true classes. No thresholds, offsets or routing policies were selected or tested.

EXP-000 Medium/Hard OVR AUC is approximately 0.631/0.787; EXP-002 is 0.650/0.825; EXP-003 is 0.686/0.804. This is evidence of limited-to-moderate validation ranking information, particularly for Hard, rather than an entirely dead head. It is not proof of improved generalization or an isolated contribution of the output layer: encoder and head were trained jointly, and input length or other correlated properties may explain some ranking.

Bootstrap intervals condition on the selected checkpoint and stratify by class (2000 resamples, seed 42). Permutation values use 1000 shuffled-label resamples, seed 42, two-sided deviation from AUC 0.5, with add-one correction. Nine checkpoint/class comparisons are shown without multiplicity adjustment; p values are exploratory. Only nine Hard validation positives, repeated validation use and checkpoint selection substantially limit causal and confirmatory conclusions. Apparent AUC differences between checkpoints are descriptive, not a paired significance test of improvement.

## 4. Classification-head inspection

| Checkpoint | Output bias [E,M,H] | Output weight row norms [E,M,H] | Head-input centered energy fraction | Encoder CLS centered energy fraction | Logit reconstruction max error |
| --- | --- | --- | --- | --- | --- |
| EXP-000 | [0.00035774733987636864, -0.00024289725115522742, -0.00033175377757288516] | [0.5493733353817563, 0.5713924569672548, 0.5460061579986841] | 0.021073916184347084 | 0.030520385269635925 | 2.0386916466108573e-07 |
| EXP-002 | [0.00035594921791926026, -0.00024013601068872958, -0.00033129367511719465] | [0.5493419588754578, 0.5713294777591941, 0.5459534738948423] | 0.017181865313832166 | 0.02535046270851598 | 1.9698667985679208e-07 |
| EXP-003 | [0.0001623115094844252, -3.3439351682318375e-05, -0.00014228672080207616] | [0.548895699565085, 0.5713572854733467, 0.5456199296462136] | 0.03802957131448415 | 0.04062686226605141 | 5.531157942773035e-08 |

Hooks captured the encoder CLS vector entering pre_classifier and the feature vector entering the final classifier. Logits were independently reconstructed as h W^T + b with maximum absolute error below 2.1e-7. Class ordering was checked against Easy=0, Medium=1, Hard=2; inputs produced finite scores and reproduced the saved predictions. There is no detected class-index mismatch or constant-output implementation failure.

Output-layer biases are only a few 1e-4, while mean Easy-minus-minority logit gaps are roughly 0.4–2.1. The Easy preference therefore does not arise mainly from the final bias parameter; the projection of the common head-input representation supplies most of the offset. The centered feature energy is nonzero but small relative to the common feature component. Such anisotropy is not by itself proof of representation failure. Label-conditioned centroid distances and logit variation are saved in classification_head_diagnostics.json.

Together, nonconstant outputs, label-associated rankings and finite feature variation support the interpretation that the encoder/head combination carries some useful distinctions but does not separate classes sufficiently under its current offsets and argmax rule. Head weight norms alone cannot prove learning. Initial randomly initialized head weights were not saved, so no head-before-versus-after update claim is made; no trained probe or encoder/head ablation was fitted.

## 5. Training history and proper-score checks

| Experiment | Epoch | Mean training loss | Validation Macro F1 |
| --- | --- | --- | --- |
| EXP-000 | 1 | 0.802853917229105 | 0.29658792650918636 |
| EXP-000 | 2 | 0.7298960488223465 | 0.29658792650918636 |
| EXP-000 | 3 | 0.6932299913033931 | 0.29658792650918636 |
| EXP-002 | 1 | 0.8048776479867789 | 0.29658792650918636 |
| EXP-002 | 2 | 0.7329125940447023 | 0.29658792650918636 |
| EXP-002 | 3 | 0.6987259543153661 | 0.29658792650918636 |
| EXP-003 | 1 | 1.0716508104956362 | 0.29658792650918636 |
| EXP-003 | 2 | 1.0216681516382116 | 0.29658792650918636 |
| EXP-003 | 3 | 0.9609534747501802 | 0.29658792650918636 |

| Checkpoint | Validation NLL | Multiclass Brier (sum) | Training-prior constant NLL | Training-prior constant Brier | Mean-score constant NLL (descriptive) |
| --- | --- | --- | --- | --- | --- |
| EXP-000 | 0.6144567661241472 | 0.33041053616999916 | 0.6382296309817924 | 0.3428896508005974 | 0.6292701073499458 |
| EXP-002 | 0.6145400912004064 | 0.33007678421564624 | 0.6382296309817924 | 0.3428896508005974 | 0.6295006005166911 |
| EXP-003 | 0.884072150908232 | 0.5156920770989458 | 0.6382296309817924 | 0.3428896508005974 | 0.8925765542644299 |

The training-prior constant uses 493/674, 111/674 and 70/674 from saved training counts. The mean-score constant uses each checkpoint’s average validation probability and is an in-sample descriptive comparison, not a deployable fitted baseline. The unweighted checkpoints modestly improve NLL/Brier over the training-prior constant, consistent with nonzero input-dependent information. EXP-003 improves NLL over its own mean-score constant, but has worse ordinary validation NLL/Brier than the original checkpoint because it shifts probability toward minorities in an Easy-dominated validation set. Reweighted training is not designed to optimize ordinary probability calibration under the original class prior.

Training loss decreases in all three runs, but weighted and unweighted loss values are different objectives and must not be compared directly. The logs do not show numerical divergence at epoch resolution. They also do not contain gradient norms, per-step losses or later-epoch logits, so they cannot establish stable per-step optimization, convergence, or the absence of saturation. Only the selected epoch-1 weights remain available; later epochs may have changed rankings or confidence despite tied argmax Macro F1, but that cannot be recovered from labels alone.

## 6. Why balanced weights do not imply balanced microbatch training

EXP-003 correctly uses class weights N/(3 count_i) in the intended class order. The implemented default PyTorch weighted mean for a microbatch B is:

```text
L_B = sum_i_in_B w[y_i] * (-log p_i[y_i]) / sum_i_in_B w[y_i]
```

When a batch contains only Easy requests, their common weight cancels exactly: the weighted mean equals the unweighted mean. The exact probability of an all-Easy batch of four, drawn uniformly without replacement from the saved training counts, is 0.28531384085069267. Summing four independently normalized losses through gradient accumulation does not recover one loss normalized jointly over sixteen requests.

| Class | Training prior | Configured weight | Expected normalized target weight in batch4 | Equal-class reference |
| --- | --- | --- | --- | --- |
| Easy | 0.7314540059347181 | 0.4557133198106829 | 0.47817444003520787 | 0.3333333333333333 |
| Medium | 0.16468842729970326 | 2.024024024024024 | 0.29276119209700335 | 0.3333333333333333 |
| Hard | 0.10385756676557864 | 3.2095238095238097 | 0.22906436786778883 | 0.3333333333333333 |

These expected coefficients were calculated exactly by enumerating all batch compositions (n_E+n_M+n_H=4), using multivariate hypergeometric probabilities C(493,n_E) C(111,n_M) C(70,n_H) / C(674,4). They concern scalar target coefficients under uniformly sampled batches, not measured parameter-gradient influence, which also depends on features, predictions, optimizer state and clipping. The final short batch has two requests; the table describes full batches of four and is not an exact replay of the particular training order.

For a hypothetical constant-logit classifier minimizing this expected microbatch objective, the optimal probabilities equal approximately [0.4782, 0.2928, 0.2291], so Easy still wins. Actual EXP-003 mean scores [0.4496, 0.2935, 0.2569] are qualitatively compatible with such residual prior preference, but this numerical proximity is not causal proof. The correct implementation of PyTorch weighted mean is not a software error; its small-batch normalization changes what “balanced” means. Thus the negative argmax result of EXP-003 does not establish that globally balanced per-example training is ineffective.

## 7. Is learning rate 1e-5 the best next experiment?

A smaller learning rate is a plausible future sensitivity analysis, but it is not the most directly supported next intervention. There is no learning-rate comparison, no saved per-step instability evidence and no indication that 2e-5 numerically diverged. Loss decreased, output scores changed substantially under weighting and probability rankings contain information. Neither the saved checkpoints nor three epoch-average losses establish that excessive step size caused collapse. Reducing the rate could also leave the strong Easy offset intact or slow learning further within the same three epochs.

The observed failure is specifically an argmax decision failure in the presence of some minority ranking signal. Residual class preference from the loss normalization and validation selection that cannot distinguish tied argmax checkpoints are more concrete issues than a demonstrated learning-rate problem. Neither is established as the sole cause; representation suitability, truncation, limited data and label noise remain possible contributors. Head-and-tail failing to alter predicted labels does not prove retained information has no value, since its scores are not identical.

## 8. One recommended next experiment — proposed only

**EXP-004: fixed-denominator balanced cross-entropy, compared directly with EXP-003.** Keep original-prefix inputs, the same training/validation IDs, labels, pool, pinned pretrained revision, seed 42, learning rate 2e-5, three epochs, AdamW settings, batch 4, accumulation 4, scheduler, clipping, FP16 and original checkpoint-selection rule. Change only the weighted-loss normalization:

```python
# Proposed future experiment; not applied to any existing model.
criterion = torch.nn.CrossEntropyLoss(weight=training_weights, reduction="none")
loss = criterion(outputs.logits, labels).mean()
# Keep the existing loss/window_size gradient-accumulation scaling.
```

The denominator becomes the actual number of examples in each microbatch, rather than the sum of its target weights. With training-only weights N/(3 count_i), the expected coefficient contributed by each class under uniform sampling is p_i w_i = 1/3. Full accumulation windows contain equal-sized microbatches, so their averaged gradients match the weighted per-example mean across that window; the original final short-window handling remains unchanged. This is an intentional objective change, not a correction to preserved EXP-003 artifacts.

Hypothesis: removing the random target-weight denominator reduces the residual Easy preference and allows existing minority ranking information to affect predicted labels. This could improve minority recall/Macro F1, but can reduce precision or increase routing costs; no improvement is guaranteed. Compare full validation probability distributions and logit margins, per-class precision/recall/F1, argmax counts and Macro F1 against EXP-003 and EXP-000. Also compare correctness and recorded cost on the original 158 validation requests, including unresolved rows, with classifier overhead separate. No threshold tuning or combination with a learning-rate change should be introduced.

Predeclare this single change and all metrics before fitting. Preserve the original best-validation-Macro-F1 rule and save every epoch’s validation logits/probabilities as diagnostics so tied labels no longer hide score changes; these diagnostics must not silently alter selection. Do not use the final test set. Treat any outcome as exploratory because validation has already been reused. The registered negative result of EXP-003 remains valid for its specified objective, and this diagnosis does not authorize execution of EXP-004.

## Audit trail and stop condition

The existing experiment files, dataset/split/model artifacts and registry passed SHA-256 integrity checks before and after inference. The diagnosis artifacts and this report are sealed separately in diagnosis_manifest.json. Future DOCX notes receive a factual append-only entry that qualifies earlier conclusions without rewriting their measurements. No model training, model saving, configuration change, threshold fitting, paid API call, routing-policy evaluation or final test evaluation occurred. Stop after this diagnosis and recommendation.
