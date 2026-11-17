"""Shared data, split and metrics for the reviewer-methodology pilot.

Everyone scores on the same TEST rows with the same metrics, so findings from
different methods (prompting, LoRA SFT, prompt tuning, ...) are comparable.
Run `python common.py` to (re)write split.csv.
"""
import csv
import glob
import random
import re
from pathlib import Path

# Repo root = nearest folder above this file that holds labeling/, so the code works wherever it sits in the repo.
ROOT = next((p for p in Path(__file__).resolve().parents if (p / "labeling").is_dir()), Path(__file__).resolve().parent)
N_TEST, SEED = 60, 42


def load_examples(root=ROOT):
    """All hand-labeled D (dev) and G (gold) rows, each with its trajectory text."""
    ex = []
    for d in "DG":
        for f in sorted(glob.glob(str(Path(root) / "labeling" / d / "labels_*.csv"))):
            if f.endswith("labels_all.csv"):  # template only, verdicts are empty
                continue
            for r in csv.DictReader(open(f, encoding="utf-8")):
                if r["verdict"] in ("clean", "flawed"):
                    r["text"] = (Path(root) / "labeling" / d / r["trajectory_file"]).read_text(encoding="utf-8")
                    ex.append(r)
    return sorted(ex, key=lambda r: r["label_id"])


def render(traj_json, patch, max_obs=2500):
    """Trajectory text in the format the annotators saw, minus the '<id>  |  steps: n' header line.

    Mirrors render_trajectory/export_labeling in nebius_data_prep.ipynb. That notebook's turn_text helper is not
    in the repo, so `t.get("text")` is a reconstruction: the notebook's render check against labeling/G confirms it.
    """
    import json
    out, step = [], 0
    for i, t in enumerate(json.loads(traj_json)):
        text, role = t.get("text") or "", t.get("role", "?")
        if i == 0:
            out.append("[SYSTEM PROMPT, collapsed]\n" + text[:300] + ("..." if len(text) > 300 else ""))
        elif role == "ai":
            step += 1
            out.append(f"\n=== STEP {step} ===\nAGENT:\n{text}")
        else:
            body = text if len(text) <= max_obs else f"{text[:max_obs]}\n...[truncated {len(text) - max_obs} chars]"
            out.append(("OBSERVATION:\n" if step else "TASK / OBSERVATION:\n") + body)
    return "\n".join(out) + f"\n\n=== FINAL PATCH ===\n{patch}"


def split(ex, n_test=N_TEST, seed=SEED):
    """Fixed TEST = n_test G rows, stratified by verdict. TRAIN = everything else (rest of G + all of D)."""
    rng = random.Random(seed)
    g = [r for r in ex if r["label_id"].startswith("G")]
    test_ids = set()
    for v in ("clean", "flawed"):
        ids = sorted(r["label_id"] for r in g if r["verdict"] == v)
        test_ids |= set(rng.sample(ids, round(n_test * len(ids) / len(g))))
    return [r for r in ex if r["label_id"] not in test_ids], [r for r in ex if r["label_id"] in test_ids]


def parse_verdict(text):
    """Last 'VERDICT: clean|flawed' in a model output, or None."""
    m = re.findall(r"VERDICT\W*(clean|flawed)", text, re.I)
    return m[-1].lower() if m else None


def metrics(y_true, y_pred):
    """Positive class = flawed (the reviewer flags it).

    Unparsed predictions (None) count as flawed: a filter rejects what it can't judge.
    """
    pred = [p or "flawed" for p in y_pred]
    pairs = list(zip(y_true, pred))
    tp = sum(t == "flawed" and p == "flawed" for t, p in pairs)
    fp = sum(t == "clean" and p == "flawed" for t, p in pairs)
    fn = sum(t == "flawed" and p == "clean" for t, p in pairs)
    tn = sum(t == "clean" and p == "clean" for t, p in pairs)
    n = len(pairs)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n**2
    return {
        "n": n,
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0,
        "kappa": round((po - pe) / (1 - pe), 3) if pe < 1 else 0.0,
        "false_alarm": round(fp / (fp + tn), 3) if fp + tn else 0.0,  # clean runs wrongly rejected
        "accuracy": round(po, 3),
        "unparsed": sum(p is None for p in y_pred),
    }


def auroc(y_true, scores):
    """Chance a flawed row gets a higher flawed-score than a clean row (0.5 = no skill). Threshold-free."""
    pos = [s for t, s in zip(y_true, scores) if t == "flawed"]
    neg = [s for t, s in zip(y_true, scores) if t == "clean"]
    if not pos or not neg:
        return None
    return round(sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg)), 3)


def tradeoff(y_true, scores, targets=(0.0, 0.1, 0.2, 0.3, 0.5)):
    """For each allowed false-alarm rate: the cut-off on the flawed-score and the recall it buys.

    Returns (target, cutoff, recall, false_alarm) rows; a row is rejected when score > cutoff.
    Computed on the rows it is given, so it describes the trade-off: it is not a tuned threshold.
    """
    pos = [s for t, s in zip(y_true, scores) if t == "flawed"]
    neg = sorted((s for t, s in zip(y_true, scores) if t == "clean"), reverse=True)
    out = []
    for fa in targets:
        k = int(fa * len(neg))  # clean rows we may wrongly reject
        cut = neg[k] if k < len(neg) else float("-inf")
        out.append((fa, cut, round(sum(s > cut for s in pos) / len(pos), 3) if pos else None,
                    round(sum(s > cut for s in neg) / len(neg), 3) if neg else None))
    return out


if __name__ == "__main__":
    train, test = split(load_examples())
    with open(Path(__file__).parent / "split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label_id", "split"])
        w.writerows(sorted([(r["label_id"], "train") for r in train] + [(r["label_id"], "test") for r in test]))
    for name, rows in (("train", train), ("test", test)):
        print(name, len(rows), {v: sum(r["verdict"] == v for r in rows) for v in ("clean", "flawed")})
    print("always-flawed baseline on test:", metrics([r["verdict"] for r in test], ["flawed"] * len(test)))
