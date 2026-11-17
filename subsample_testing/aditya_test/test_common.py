import json

from common import auroc, load_examples, metrics, parse_verdict, render, split, tradeoff
from reviewer import answer, check_labels, few_shot_examples


def test_metrics():
    m = metrics(["flawed", "flawed", "clean", "clean"], ["flawed", "clean", "flawed", "clean"])
    assert m["precision"] == m["recall"] == m["false_alarm"] == 0.5 and abs(m["kappa"]) < 1e-9
    assert metrics(["flawed", "clean"], [None, "clean"])["recall"] == 1.0  # unparsed -> flawed
    assert abs(metrics(["flawed", "clean", "flawed"], ["flawed"] * 3)["kappa"]) < 1e-9  # always-flawed has no skill


def test_auroc():
    y = ["flawed", "clean", "flawed", "clean"]
    assert auroc(y, [0.9, 0.1, 0.8, 0.2]) == 1.0 and auroc(y, [0.1, 0.9, 0.2, 0.8]) == 0.0
    assert auroc(y, [0.5] * 4) == 0.5 and auroc(["flawed"], [1.0]) is None


def test_tradeoff():
    rows = tradeoff(["flawed", "flawed", "clean", "clean"], [0.9, 0.6, 0.7, 0.1], targets=(0.0, 0.5))
    assert rows == [(0.0, 0.7, 0.5, 0.0), (0.5, 0.1, 1.0, 0.5)]


def test_render():
    traj = json.dumps([{"role": "system", "text": ""}, {"role": "user", "text": "ISSUE"},
                       {"role": "ai", "text": "ls"}, {"role": "user", "text": "x" * 3000}])
    assert render(traj, "diff") == (
        "[SYSTEM PROMPT, collapsed]\n\nTASK / OBSERVATION:\nISSUE\n\n=== STEP 1 ===\nAGENT:\nls\n"
        "OBSERVATION:\n" + "x" * 2500 + "\n...[truncated 500 chars]\n\n=== FINAL PATCH ===\ndiff")
    # a real labeling file has the same skeleton after its header line
    body = load_examples()[0]["text"].split("\n\n", 1)[1]
    assert body.startswith("[SYSTEM PROMPT, collapsed]\n\nTASK / OBSERVATION:\n") and "\n\n=== FINAL PATCH ===\n" in body


def test_check_labels():
    class AlwaysFlawed:
        def review(self, text):
            return {"verdict": "flawed", "p_flawed": 0.9, "output": "VERDICT: flawed"}
    _, test = split(load_examples())
    m, rows = check_labels(AlwaysFlawed(), test)
    assert m["recall"] == 1.0 and m["kappa"] == 0.0 and m["auroc"] == 0.5
    assert sum(not r["agree"] for r in rows) == 10 and all(r["gold"] == "clean" for r in rows if not r["agree"])


def test_few_shot():
    train, test = split(load_examples())
    text, ids = few_shot_examples(train, 4)
    assert len(ids) == 4 and not ids & {r["label_id"] for r in test} and text.count("VERDICT: clean") == 2
    assert answer(train[0]).endswith("VERDICT: " + train[0]["verdict"])


def test_parse_verdict():
    assert parse_verdict("REASON: x\nVERDICT: **Flawed**") == "flawed"
    assert parse_verdict("VERDICT: clean ... on reflection VERDICT: flawed") == "flawed"
    assert parse_verdict("no verdict here") is None


def test_split():
    ex = load_examples()
    train, test = split(ex)
    assert len(test) == 60 and len(train) + len(test) == len(ex)
    assert not {r["label_id"] for r in train} & {r["label_id"] for r in test}
    assert all(r["label_id"].startswith("G") for r in test)
    assert [r["label_id"] for r in split(ex)[1]] == [r["label_id"] for r in test]  # deterministic


if __name__ == "__main__":
    test_metrics(), test_auroc(), test_tradeoff(), test_render(), test_check_labels(), test_few_shot(), test_parse_verdict(), test_split()
    print("ok")
