# Qui subsample pilot

## What I ran
- Model: Qwen/Qwen2.5-Coder-1.5B-Instruct, 4-bit; GPU: NVIDIA A100-SXM4-80GB.
- Data: seeded outcome-only sample, 10 trajectories from 10 issues.
- Seed: 42; dev: 9; held-out: 20 trajectories.
- Assistant-token cross-entropy; sequence cap 4096; observation cap 2000 characters.
- Prompt: 64 tokens, lr 0.01, 3 epochs.
- LoRA: r=16, alpha=32, lr=0.0002, 2 epochs; stage-1 prompt frozen.

## Results
- lora: held-out NLL 0.7454, perplexity 2.107; dev NLL 0.7595; 18,464,768 trainable parameters.
- zero_shot: held-out NLL 0.9599, perplexity 2.611; dev NLL 0.9715; 0 trainable parameters.

## Observations
Add your interpretation of the measured changes and any runtime problems here.
One seed and small samples. NLL is not resolve rate. The sequential LoRA stage receives additional training; these results alone cannot isolate the effect of parameter count or compare the three data arms.
Sample fingerprint: b4d59c215bd4a998a720ba79787f767a932e1b434c7d17dd6ce64708c513b875