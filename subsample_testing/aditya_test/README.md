# Reviewer arm

The reviewer reads one SWE-agent trajectory and says `clean` or `flawed`. This folder builds it, checks its
verdicts against the team's hand labels in `labeling/` (Experiment 1 and RQ2), and produces the verdicts the SFT
notebook needs to build the reviewer arm.

## Handoff to the SFT notebook

`../dipali_test.ipynb` reads `reviewer_verdicts.csv` (columns `row_id, verdict`, with `clean` or `flawed`) from its own
folder, and needs a verdict for every row of `train_pool.parquet`. The last section of `aditya_test.ipynb` writes that
file to `../reviewer_verdicts.csv` once the whole pool is reviewed (`POOL_N = None`). It reads `../train_pool.parquet`,
the same file the SFT notebook uses. Not produced yet: no reviewer setup agrees with the human labels so far.

## Files

| File | What it is |
|---|---|
| `reviewer.py` | The reviewer: prompts, model loading, `Reviewer.review(text)`, `check_labels(reviewer, rows)` |
| `common.py` | Shared label loader, fixed train/test split, metrics (precision, recall, kappa, false alarm, AUROC) |
| `split.csv` | Which labeled rows are test (60 from G: 50 flawed, 10 clean) and train (the other 190) |
| `aditya_test.ipynb` | Runs one method end to end, writes `results/`, and reviews the training pool |
| `test_common.py` | Checks for the split, metrics and label check. Run `python test_common.py` (no GPU needed) |
| `results/` | Per-row verdicts and reasons, disagreements with the human label, and `summary.csv` |

## Use it from another notebook

```python
from common import load_examples, split
from reviewer import Reviewer, check_labels

rv = Reviewer(style="rubric")            # needs a GPU
rv.review(trajectory_text)               # {"verdict", "p_flawed", "output"}
train, test = split(load_examples())
scores, rows = check_labels(rv, test)    # reviewer vs the human labels
```

`trajectory_text` must be in the format of `labeling/*/trajectories/*.txt`. `common.render` produces it from a raw
dataset row.

## Run the notebook

Open `aditya_test.ipynb` from inside a copy of the repo on a GPU machine, set `METHOD` and `STYLE` in the config
cell, restart the kernel, run all cells. Methods: `zero_shot`, `few_shot`, `lora`, `prompt_tuning`.
Prompt styles: `rubric`, `adversarial`, `cooperative`.

## Results so far

All with `Qwen/Qwen2.5-Coder-7B-Instruct` on 10 hand-picked test rows (5 clean, 5 flawed). Ten rows shows the
direction of each bias; the numbers are too noisy to report.

| Method, prompt | Marked flawed | Recall | False alarm | Kappa | AUROC |
|---|---|---|---|---|---|
| zero-shot, adversarial | 10 of 10 | 1.0 | 1.0 | 0.0 | 0.20 |
| zero-shot, cooperative | 2 of 10 | 0.2 | 0.2 | 0.0 | 0.28 |
| zero-shot, rubric | 8 of 10 | 0.8 | 0.8 | 0.0 | 0.52 |

- No zero-shot prompt agrees with the human labels better than chance. The wording changes how often the model says
  flawed, not whether it can tell clean from flawed.
- Its reasons on clean rows are often invented, and it ignores the instruction to quote the offending line.
- The per-row file for the adversarial run was not kept; its scores are from the run's printed output.
- LoRA: the training path runs (16-row check). The full run on all 190 training rows, scored on the 60 test rows,
  has not been done yet.

## Open questions for the team

- Does `flawed` mean a wrong patch, or a flawed process? Two of the ten rows (G069, G205) have an acceptable final
  patch and were labeled flawed for how the agent got there.
- No trajectory was labeled by two people, so there is no human-to-human agreement to compare the reviewer against.
- 82% of labeled rows are flawed. A reviewer that matched the humans would approve about 230 of the 1,289 pool
  trajectories, and that sets the size of all three training arms.
