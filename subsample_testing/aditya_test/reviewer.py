"""The reviewer arm: an LLM that reads one SWE-agent trajectory and says clean or flawed.

Use from any notebook (GPU needed for Reviewer; check_labels works with anything that has .review):

    from common import load_examples, split
    from reviewer import Reviewer, check_labels
    rv = Reviewer()                                   # adversarial, zero-shot
    out = rv.review(trajectory_text)                  # {"verdict", "p_flawed", "output"}
    train, test = split(load_examples())
    scores, rows = check_labels(rv, test)             # reviewer vs the human labels
"""
import random

from common import auroc, metrics, parse_verdict

TAXONOMY = "wrong_arguments, hallucinated_api, silent_logic_error, unjustified_change, skipped_verification, misread_observation, other"
SYSTEM = {
    "adversarial": (
        "You are an adversarial code reviewer. The SWE-agent trajectory below may end in a patch that passes the tests, "
        "but passing is not proof. Your job is to find a concrete flaw: a patch that fixes the symptom instead of the cause, "
        "special-cases a test, makes unrelated or unjustified changes, calls APIs that do not exist, passes wrong arguments, "
        "misreads tool output, or claims success without real verification. Only report a flaw you can point to in a "
        "specific step or in the final patch. If you cannot show one, the verdict is clean."
    ),
    # The annotators' own rubric (labeling SKILL.md + bug-type table) plus an evidence rule. Added after the first
    # 10-row run: "adversarial" flagged 10/10 and "cooperative" judged only the final patch and approved 8/10.
    "rubric": (
        "You are reviewing a SWE-agent trajectory to decide whether it is a sound training example. Read the issue, "
        "every numbered step with its observation, and the final patch. Check both the patch and how the agent got there.\n"
        "The trajectory is flawed if any of these holds:\n"
        "- wrong_arguments: a tool or function call has wrong or mismatched arguments, and the damage is still in the final patch\n"
        "- hallucinated_api: it uses a function, file or option that does not exist\n"
        "- silent_logic_error: the fix looks plausible but is logically wrong, only masks the problem, or breaks behavior that worked\n"
        "- unjustified_change: the final patch contains an edit unrelated to the issue\n"
        "- skipped_verification: the agent submits without ever running anything that checks the change works\n"
        "- misread_observation: the agent ignores or misreads what a tool returned, and acts on the wrong reading\n"
        "A passing command is not proof when the check is vacuous, unrelated, or contradicted by its output.\n"
        "Rules: compare the final patch line by line against what the agent says it did. A mistake the agent noticed and "
        "fixed in a later step is not a flaw. Do not invent requirements the issue does not state. To say flawed you must "
        "quote the exact patch line or step output that shows the defect; if you cannot quote one, the verdict is clean."
    ),
    "cooperative": (
        "You are a code reviewer. Read the SWE-agent trajectory below and judge whether its final patch "
        "correctly resolves the issue."
    ),
}
FORMAT = (
    "Answer in exactly this format:\n"
    "REASON: <2-4 sentences citing step numbers>\n"
    f"BUG_TYPE: <clean, or one of: {TAXONOMY}>\n"
    "VERDICT: <clean or flawed>"
)


def answer(r):
    """A labeled row written in the reviewer's answer format (few-shot examples and SFT targets)."""
    return f"REASON: {r['note']}\nBUG_TYPE: {r['bug_type']}\nVERDICT: {r['verdict']}"


def few_shot_examples(rows, n=4, seed=0):
    """n human reviews (half clean, half flawed) as prompt text, plus their label_ids so they can be left out of scoring.

    Shows the reviews, not the full trajectories: one trajectory is ~6k tokens.
    """
    rng = random.Random(seed)
    shots = [r for v in ("clean", "flawed") for r in rng.sample([r for r in rows if r["verdict"] == v], n // 2)]
    rng.shuffle(shots)
    text = "\n\nExample reviews by human experts on other trajectories:\n\n" + "\n\n".join(answer(r) for r in shots)
    return text, {r["label_id"] for r in shots}


class Reviewer:
    def __init__(self, model_id="Qwen/Qwen2.5-Coder-7B-Instruct", style="adversarial", max_tokens=16384,
                 examples="", adapter=None):
        """style: rubric | adversarial | cooperative. examples: text from few_shot_examples. adapter: saved PEFT folder."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch, self.max_tokens = torch, max_tokens
        self.system = SYSTEM[style] + "\n\n" + FORMAT + examples
        self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map="auto", torch_dtype=self.dtype,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=self.dtype))
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        first = lambda words: [self.tok(w, add_special_tokens=False)["input_ids"][0] for w in words]
        self.flawed_ids = first([" flawed", "flawed", " Flawed", "Flawed"])
        self.clean_ids = first([" clean", "clean", " Clean", "Clean"])
        assert not set(self.flawed_ids) & set(self.clean_ids)

    def truncate(self, text, budget, head=1500):
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) <= budget:
            return text
        # shortcut: keeps the issue (head) and the last steps + final patch (tail); evidence in middle steps is lost.
        # Upgrade if many first_bad_steps fall in the cut: summarize middle steps or use a longer-context model.
        return (self.tok.decode(ids[:head]) + "\n\n[... middle steps truncated ...]\n\n"
                + self.tok.decode(ids[-(budget - head):]))

    def prompt(self, text):
        msgs = [{"role": "system", "content": self.system},
                {"role": "user", "content": self.truncate(text, self.max_tokens - 1024)}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _p_flawed(self, gen, scores):
        """P(flawed) vs P(clean) at the token right after the last 'VERDICT:'. None if the model never wrote one."""
        torch = self.torch
        idx = [i for i in range(len(gen)) if self.tok.decode(gen[:i]).rstrip().upper().endswith("VERDICT:")]
        if not idx:
            return None
        logp = torch.log_softmax(scores[idx[-1]][0].float(), -1)
        return torch.sigmoid(torch.logsumexp(logp[self.flawed_ids], 0) - torch.logsumexp(logp[self.clean_ids], 0)).item()

    def review(self, text):
        """One trajectory in (the labeling .txt format) -> {"verdict": clean|flawed|None, "p_flawed", "output"}."""
        self.model.eval()
        enc = self.tok(self.prompt(text), return_tensors="pt", add_special_tokens=False).to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=400, do_sample=False, use_cache=True,
                                      output_scores=True, return_dict_in_generate=True)
        gen = out.sequences[0, -len(out.scores):]  # the new tokens: one score per generated step
        txt = self.tok.decode(gen, skip_special_tokens=True)
        return {"verdict": parse_verdict(txt), "p_flawed": self._p_flawed(gen, out.scores), "output": txt}


def score(rows):
    """Agreement between reviewer and human labels for rows from check_labels."""
    gold = [r["gold"] for r in rows]
    s = [1.0 if r["p_flawed"] is None else r["p_flawed"] for r in rows]  # no verdict -> flawed, as in metrics()
    return {**metrics(gold, [r["pred"] for r in rows]), "auroc": auroc(gold, s)}


def check_labels(reviewer, labeled, progress=lambda x: x):
    """Run the reviewer on hand-labeled rows and compare. Returns (scores, one dict per row).

    Rows where agree is False are worth a second human look. A disagreement can mean the reviewer is wrong
    or the label is: it does not say which.
    """
    rows = []
    for r in progress(labeled):
        out = reviewer.review(r["text"])
        rows.append({"label_id": r["label_id"], "annotator": r["annotator"], "gold": r["verdict"],
                     "gold_bug_type": r["bug_type"], "pred": out["verdict"], "p_flawed": out["p_flawed"],
                     "agree": (out["verdict"] or "flawed") == r["verdict"], "human_note": r["note"],
                     "output": out["output"]})
    return score(rows), rows
