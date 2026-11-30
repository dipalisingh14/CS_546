# Qui: Three-Run Methodology Report

## Summary

These experiments test how to adapt a small coding model using a fixed subsample of successful SWE-agent trajectories. Run 1 established the prompt-tuning → LoRA pipeline. Run 2 removed the prompt stage. Run 3 compared both methods under matched conditions across three seeds.

The strongest evidence comes from Run 3: LoRA-only reduced mean held-out negative log-likelihood (NLL) from 0.9599 to 0.7487. Prompt tuning followed by LoRA reduced it to 0.7397. The sequential method performed better in two of three seeds, with a small average advantage of 0.0091 NLL and approximately 1.8× the measured pipeline runtime. This suggests a potential benefit from the prompt stage, but does not establish a consistent advantage. LoRA-only remains a simpler, competitive option.

These are outcome-only methodology pilots. They do not compare the project's random, outcome-selected, and reviewer-selected data arms, and they do not measure issue-resolution success.

## Shared setup

| Component | Setting |
|---|---|
| Base model | Qwen/Qwen2.5-Coder-1.5B-Instruct, 4-bit |
| Dataset | nebius/SWE-agent-trajectories |
| Training sample | 10 passing trajectories from 10 issues and 9 repositories |
| Dev sample | 9 trajectories |
| Held-out sample | 20 passing trajectories from 20 issues and 17 repositories, with no training-repository overlap |
| Data selection | Original seeded outcome-only sample; exact row IDs reused for subsequent runs |
| Sequence processing | 4,096-token cap; later tool observations capped at 2,000 characters; overlength trajectories excluded |
| Training objective | Cross-entropy on assistant text and its closing ChatML token; other tokens masked |
| Evaluation | Token-weighted assistant-token NLL and perplexity; lower is better |
| Prompt tuning | 64 text-initialized soft tokens, learning rate 0.01, 3 epochs; 98,304 trainable parameters |
| LoRA | Rank 16, alpha 32, dropout 0.05, learning rate 0.0002, 2 epochs; 18,464,768 trainable parameters |
| LoRA targets | Attention q/k/v/o and MLP gate/up/down projections |
| Gradient accumulation | 2 sequences per optimizer step |

The original request for 20 dev trajectories was reduced to 9 because only nine eligible dev examples fit the sequence-length rules. This restricts the evaluation to relatively short trajectories and should be considered when interpreting generalization.

The training sample contains 34,873 input tokens and 6,699 supervised tokens per epoch. Run 3 records 6,308 supervised dev tokens and 13,456 supervised held-out tokens. The selected-position logits optimization reduces memory use by computing output logits only where the loss is evaluated.

## Run 1: Prompt tuning followed by LoRA

**Question:** Does the sequential adaptation pipeline work, and do its gains transfer to held-out repositories?

The experiment ran on a Tesla T4 with seed 42. It evaluated the frozen base model, trained a soft prompt, and then trained LoRA with the learned prompt frozen in front of the input.

| Method | Dev NLL | Held-out NLL | Held-out perplexity | Reported stage minutes |
|---|---:|---:|---:|---:|
| Zero-shot | 0.9718 | 0.9598 | 2.6112 | 2.8 |
| Prompt tuning | 0.9702 | 0.9579 | 2.6061 | 14.6 |
| Frozen prompt + LoRA | 0.7662 | 0.7549 | 2.1274 | 11.9 |

Prompt tuning alone produced a negligible final improvement: approximately 0.2% lower held-out NLL. Its training was initially unstable, with an observed loss spike to 4.7121 and first-epoch dev NLL of 3.7675, before recovering. Adding LoRA produced a much larger improvement, approximately 21.3% below the zero-shot held-out NLL.

This run established that the pipeline worked, but could not show whether the learned prompt was necessary. The sequential model received extra training and substantially more trainable parameters. Its improvement cannot be attributed to parameter count alone.

**Source:** [Run 1 notebook](qui_run1.ipynb). Numerical results above reproduce the executed Colab outputs shared during the experiment; a separate local Run 1 results directory is not included with this report. Actual T4 compute precision is not established by those reported outputs.

## Run 2: LoRA-only ablation

**Question:** Can direct LoRA recover the improvement without first training a soft prompt?

This run used an A100 80 GB and seed 42. Prompt tuning was disabled, and no soft prompt was prepended during LoRA training. The sample fingerprint matched Run 1.

| Method | Dev NLL | Held-out NLL | Held-out perplexity | Reported stage minutes |
|---|---:|---:|---:|---:|
| Zero-shot | 0.9715 | 0.9599 | 2.6115 | 0.2 |
| LoRA-only | 0.7595 | 0.7454 | 2.1073 | 0.5 |

LoRA-only reduced held-out NLL by approximately 22.3% relative to its baseline. It also scored 0.0095 lower than Run 1's prompt + LoRA model. This initially suggested that the prompt stage might be unnecessary.

However, the comparison changed GPU hardware and did not verify identical LoRA initialization across the two pipelines. Matching data and nearly identical zero-shot scores are reassuring, but do not make the training conditions equivalent. Cross-run timing differences are not evidence of a method-level speedup. These limitations motivated Run 3.

**Sources:** [Run 2 notebook](qui_run2.ipynb), [results](results/run2_lora_only_20261129_215919/results_n10.csv), and [manifest](results/run2_lora_only_20261129_215919/manifest.json).

The original auto-generated Run 2 report retained descriptions of a trained/frozen prompt. That wording is incorrect for this run; its saved configuration confirms that the warm-start soft prompt was disabled.

## Run 3: Matched comparison across three seeds

**Question:** Does the prompt stage add value when both pipelines use the same data, hardware, precision, LoRA initialization, and LoRA training budget?

Both methods ran on an A100 40 GB with NF4 quantization and bfloat16 compute. Training seeds were 42, 43, and 44, while the data remained fixed. Within each seed, starting LoRA weights were verified by hash, and training order was matched. Each method used a fresh base model. The sequential method trained its own prompt for three epochs, then froze it during two LoRA epochs. Final checkpoints were evaluated without dev-based selection.

### Results

The shared zero-shot baseline was dev NLL **0.9715**, held-out NLL **0.9599**, and held-out perplexity **2.6115**.

| Seed | Method | Dev NLL | Held-out NLL | Held-out perplexity |
|---|---|---:|---:|---:|
| 42 | LoRA-only | 0.7602 | 0.7464 | 2.1094 |
| 42 | Prompt-only | 0.8966 | 0.8804 | 2.4118 |
| 42 | Prompt → LoRA | 0.7399 | 0.7295 | 2.0740 |
| 43 | LoRA-only | 0.7655 | 0.7502 | 2.1173 |
| 43 | Prompt-only | 0.9618 | 0.9439 | 2.5699 |
| 43 | Prompt → LoRA | 0.7681 | 0.7518 | 2.1208 |
| 44 | LoRA-only | 0.7653 | 0.7497 | 2.1163 |
| 44 | Prompt-only | 0.9033 | 0.8924 | 2.4410 |
| 44 | Prompt → LoRA | 0.7483 | 0.7378 | 2.0913 |

| Seed | Held-out Δ NLL: sequential − direct | Dev Δ NLL | Direct minutes | Sequential pipeline minutes |
|---|---:|---:|---:|---:|
| 42 | −0.0170 | −0.0203 | 0.4064 | 0.7432 |
| 43 | +0.0016 | +0.0026 | 0.4011 | 0.7390 |
| 44 | −0.0119 | −0.0170 | 0.4026 | 0.7392 |

Differences are computed before rounding. Negative differences favor the sequential method. Sequential pipeline time includes prompt training and the subsequent LoRA stage. Timings include model loading, evaluation, and adapter saving, rather than training alone.

### Observations

- Mean held-out NLL was **0.7487 for LoRA-only** and **0.7397 for prompt → LoRA**, approximately 22.0% and 22.9% below baseline, respectively.
- Prompt → LoRA won in **two of three seeds**. Its mean paired advantage was **0.0091 NLL**, approximately 1.2% relative to direct LoRA. The sample standard deviation of paired differences was **0.0096**; this is seed variability, not a confidence interval over issues.
- Dev results agreed with the direction of the held-out result for every seed.
- Prompt-only held-out NLL ranged from **0.8804 to 0.9439**, indicating substantial sensitivity to training seed in this small experiment.
- The sequential pipeline took approximately **44 seconds per seed**, compared with **24 seconds for direct LoRA**, or about **1.8×** the measured runtime.
- Peak allocated GPU memory was approximately **5.46 GB for direct LoRA** and **5.47 GB for the sequential LoRA stage**. The main measured cost of adding prompt tuning was runtime rather than a large increase in peak allocation.

Run 3 updates the initial interpretation from Run 2: a prompt stage can help, but its incremental benefit was small and inconsistent. This matched experiment is the appropriate evidence for comparing the methods; the earlier cross-hardware comparison is exploratory context.

**Sources:** [Run 3 notebook](qui_run3_matched_ablation.ipynb), [all results](results/run3_matched_20261130_020235_794b2b/results.csv), [paired comparison](results/run3_matched_20261130_020235_794b2b/paired_comparison.csv), and [manifest](results/run3_matched_20261130_020235_794b2b/manifest.json).

## Limitations

1. **Small, fixed sample:** ten training examples and twenty held-out examples cannot establish broad generalization. Three seeds vary training randomness, not the sampled issues or repositories.
2. **Previously inspected evaluation data:** the held-out sample informed successive methodology decisions. It is a pilot evaluation rather than a fresh confirmatory test.
3. **Metric scope:** NLL and perplexity measure teacher-forced prediction of recorded agent tokens. Gains may include better output-format prediction and do not establish improved patch correctness or issue-resolution rate.
4. **Unequal total compute:** the sequential method receives three extra prompt-training epochs and adds 64 prefix positions. This experiment tests the practical pipeline, not equal-compute superiority or the isolated effect of a learned prefix.
5. **Selection scope:** all training trajectories were selected by passing outcomes. These experiments do not test whether human/reviewer quality judgments improve data selection, nor whether passing trajectories are free of reasoning errors.
6. **Reproducibility limits:** matched initialization does not make dropout draws or GPU arithmetic identical when sequence shapes differ. Earlier cross-hardware runs have additional precision and initialization uncertainty.

## Contribution and next steps

These runs provide a defensible methodology contribution for the course project: a working adaptation pipeline, an ablation removing the prompt stage, and a controlled three-seed comparison that measures its incremental value and cost.

LoRA-only is a reasonable simple method to fix for the team's data-selection experiments. The sequential method remains worth considering if a small possible NLL gain justifies extra runtime. The current evidence does not support declaring either universally superior.

The next project-level priority is to compare random, outcome-selected, and reviewer-selected training data using one fixed adaptation recipe, comparable supervised-token budgets, and shared evaluation rows. Reviewer quality should also be checked against an untouched human-labeled subset. If resources permit, use a larger training sample and a fresh evaluation set; actual issue-resolution claims require an agent/test-harness evaluation. An equal-compute LoRA-only control is an optional follow-up if the prompt-stage question remains central.

## Reproducibility reference

Original row-ID fingerprint:

`b4d59c215bd4a998a720ba79787f767a932e1b434c7d17dd6ce64708c513b875`

Run 3 encoded-input/target fingerprint:

`8d749315f82e1c5325930b2824574145ccc0ed0e2aaccb06e2fe5eb6a024d5f2`

Run 3 pinned model revision: `2e1fd397ee46e1388853d2af2c993145b0f1098a`.

Run 3 pinned dataset revision: `68195a1450865274106246d0d0296a1d6807b88e`.

Run 3 recorded versions: PyTorch `2.14.1+cu130`, Transformers `4.57.1`, PEFT `0.17.1`, Datasets `4.8.5`, and bitsandbytes `0.48.2`.
