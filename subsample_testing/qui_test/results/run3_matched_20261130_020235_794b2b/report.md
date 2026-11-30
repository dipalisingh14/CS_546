# Qui: matched prompt-stage ablation

Model: Qwen/Qwen2.5-Coder-1.5B-Instruct, NF4 4-bit with bfloat16 compute; GPU: NVIDIA A100-SXM4-40GB.
Fixed sample: 10 training, 9 dev, 20 held-out trajectories; training seeds [42, 43, 44].
LoRA-only: r=16, alpha=32, dropout=0.05, lr=0.0002, 2 epochs; no soft prompt.
Sequential: 64-token prompt, lr=0.01, 3 epochs, then the same LoRA budget with that prompt frozen.
Identical starting LoRA weights verified by hash within each seed. Final checkpoints evaluated without dev selection.
Sequence cap 4096; observation cap 2000 characters. Sample fingerprint: b4d59c215bd4a998a720ba79787f767a932e1b434c7d17dd6ce64708c513b875.

## Results
- zero_shot, seed nan: dev NLL 0.9715; held-out NLL 0.9599; perplexity 2.611.
- lora_only, seed 44.0: dev NLL 0.7653; held-out NLL 0.7497; perplexity 2.116.
- prompt, seed 44.0: dev NLL 0.9033; held-out NLL 0.8924; perplexity 2.441.
- prompt_lora, seed 44.0: dev NLL 0.7483; held-out NLL 0.7378; perplexity 2.091.
- lora_only, seed 43.0: dev NLL 0.7655; held-out NLL 0.7502; perplexity 2.117.
- prompt, seed 43.0: dev NLL 0.9618; held-out NLL 0.9439; perplexity 2.570.
- prompt_lora, seed 43.0: dev NLL 0.7681; held-out NLL 0.7518; perplexity 2.121.
- lora_only, seed 42.0: dev NLL 0.7602; held-out NLL 0.7464; perplexity 2.109.
- prompt, seed 42.0: dev NLL 0.8966; held-out NLL 0.8804; perplexity 2.412.
- prompt_lora, seed 42.0: dev NLL 0.7399; held-out NLL 0.7295; perplexity 2.074.

## Interpretation
Mean paired held-out NLL difference (sequential minus direct): -0.0091.
Negative differences favor the sequential method; positive differences favor direct LoRA. Inspect consistency across seeds before choosing a pipeline.
NLL is not resolve rate. This is a small outcome-only sample and an already inspected held-out set. Results do not compare random/outcome/reviewer selection arms.
The sequential pipeline spends extra training compute and adds prefix positions. This experiment tests its practical added value, not equal-compute superiority or parameter-count effects.
GPU kernels and dropout can differ with sequence shape even when initialization matches. Historical T4/A100 results are context only; use this notebook's paired results for the comparison.

## Follow-up
If the pattern is consistent, validate the chosen pipeline on a larger fixed sample and a fresh evaluation set; issue resolution requires an agent/test-harness evaluation.