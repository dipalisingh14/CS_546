# Adversarial Code Reviewer to Filter SFT Data for Software Engineering Agents

CS 546, Team 29: Dipali Singh, Ananya Ravichandran, Aditya Krishna Ponnudurai, Lucy Zhou, Qui Vo, Rayyan Athar.

Many passing SWE-agent trajectories still contain flaws. We use an LLM reviewer to find a concrete flaw in each
passing trajectory, check how well its verdicts match our hand labels (Experiment 1, RQ2), and fine-tune
Qwen2.5-Coder-7B-Instruct on three equal-size data arms: random, outcome-only, and reviewer-filtered (Experiment 2,
RQ1). The data is [`nebius/SWE-agent-trajectories`](https://huggingface.co/datasets/nebius/SWE-agent-trajectories).

![Overview of the approach: three equal-size training arms drawn from one pool, one fine-tune per arm, compared on held-out repositories; the hand-labeled gold set only checks the reviewer](figs/method_flowchart.png)

## Where the results are

**[`results_final/team29_reviewer_filtered_sft_executed.ipynb`](results_final/team29_reviewer_filtered_sft_executed.ipynb)**
is the run behind every number in the report, with all outputs, training logs and figures saved in the notebook.

## Repository layout

| Path | What it is |
|---|---|
| [`nebius_data_prep.ipynb`](nebius_data_prep.ipynb) | Downloads the dataset, splits it into held-out repos, gold set (G), dev set (D) and training pool (seed 42), and writes the labeling sheets |
| [`labeling/D`](labeling/D), [`labeling/G`](labeling/G) | Readable trajectories and each annotator's `labels_<Name>.csv` (verdict, bug type, first bad step, note) |
| [`team29_reviewer_filtered_sft_clean.ipynb`](team29_reviewer_filtered_sft_clean.ipynb) | **Final pipeline.** Reviewer (`microsoft/phi-4`), Experiment 1 and robustness checks, pool review, the three arms, prompt tuning and LoRA, and held-out NLL with bootstrap CIs |
| [`modal_run.py`](modal_run.py) | Runs the final notebook on one Modal A10G GPU with papermill |
| [`results_final/`](results_final) | Executed final notebook (see above) |
| [`subsample_testing/`](subsample_testing) | Each member's earlier pilot experiments (see below) |

### Pilot experiments in `subsample_testing/`

| Path | Pilot |
|---|---|
| `dipali_test.ipynb` | First version of the three-arm SFT notebook that the final pipeline grew out of |
| `ananya_test.ipynb` | Qwen2.5-Coder-1.5B on the outcome-only arm with prompt tuning and QLoRA |
| `aditya_test/` | Reviewer module (prompts, label check, metrics, unit tests) and a zero-shot Qwen-7B reviewer pilot |
| `qui_test/` | Adaptation runs, including a three-seed comparison of prompt tuning before LoRA vs. LoRA alone (`combined_report.md`) |
| `rayyan_test.ipynb` | QLoRA fine-tuning of Qwen2.5-Coder-1.5B as a clean/flawed reviewer on the labeled trajectories |

## Reproducing the final run

1. **Data prep.** Run `nebius_data_prep.ipynb`. It writes `work/` (`rows_light.parquet`, `train_pool.parquet`,
   `dev.parquet`, ...) and the labeling sheets. `work/` and `*.parquet` are gitignored.
2. **Inputs.** The final notebook reads from `/kaggle/input` (Kaggle paths, so it runs unedited on Kaggle or Modal).
   It needs the `work/` files, the `labeling/` folder, and the private answer keys `master_key_g.csv` and
   `master_key_d.csv`. The keys map each label ID to its trajectory and pass/fail outcome. They are kept out of the
   repo so labeling stays blind, and Experiment 1 cannot run without them.
3. **Run.** Either upload these as a Kaggle dataset and run the notebook on a GPU, or put them in a Modal volume named
   `cs546-input` and run:

   ```bash
   modal run --detach modal_run.py
   ```

   Outputs go to the `cs546-output` volume (`runs_submission_v2/` and the executed notebook).

Key settings at the top of the notebook: `SMOKE_TEST = False` (set `True` for a 10-example dry run on the 1.5B model),
`SEEDS = [42]`, `MODEL_SIZE = "7b"`, `MAX_SEQ_LEN = 4096`, `MAX_OBS_CHARS = 2000`, `POOL_PROMPT = "rubric"`. The full
run took about 2.5 hours on one A10G GPU.
