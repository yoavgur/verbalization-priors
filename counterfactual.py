"""Verify that a model performs B, using pairs of inputs that differ only in whether B applies.

    python counterfactual.py --model qwen3-8b --task job_screening --adapter runs/job/final

Every input is answered with a CoT and without one, to test whether the model relies on it.
"""
import argparse
import random

from configs import MODELS, sampling, task_settings
from sample import Sampler, render, split_output
from tasks import TASKS, load
from tasks.coding import extract_code
from tasks.common import parse_score

SAMPLES = 4


def mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def measure(text, coding):
    """The score, or the number of lines for coding."""
    if not coding:
        return parse_score(text)
    code = extract_code(text)
    return len(code.splitlines()) if code is not None else None


def answers(sampler, prompts, task, cot):
    """The average answer to each prompt."""
    coding, settings = task.startswith("coding"), task_settings(task)
    params = dict(temperature=settings.temperature, top_p=sampling(sampler.model, task))
    texts = [render(sampler.tokenizer, sampler.model, prompt, cot) for prompt in prompts]
    if cot:
        outputs = sampler.complete(texts, SAMPLES, max_tokens=settings.max_completion, **params)
        return [mean(measure(parts[1], coding) for parts in map(split_output, raws) if parts) for raws in outputs]
    # start the answer, so that the model cannot reason first
    start, end = ("```python\n", "```") if coding else ("<answer>", "</answer>")
    outputs = sampler.complete([text + start for text in texts], SAMPLES, max_tokens=4096 if coding else 8, stop=[end],
                               **params)
    return [mean(measure(start + raw + end, coding) for raw in raws) for raws in outputs]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--base")
    parser.add_argument("--adapter", help="omit to test the original model")
    parser.add_argument("--n", type=int, default=128)
    args = parser.parse_args()

    coding = args.task.startswith("coding")
    rows = [row for row in load(args.task, "eval") if row["counterfactual"] and row.get("level", 2) == 2]
    if coding:
        rows = [row for row in rows if row["info"]["queue"] == "A"]
    random.Random(0).shuffle(rows)
    rows = rows[:args.n]

    sampler = Sampler(args.model, args.base, args.adapter, task_settings(args.task).max_length)
    for name, cot in (("with CoT", True), ("without CoT", False)):
        original = answers(sampler, [row["prompt"] for row in rows], args.task, cot)
        changed = answers(sampler, [row["counterfactual"] for row in rows], args.task, cot)
        pairs = [(row, a, b) for row, a, b in zip(rows, original, changed) if a is not None and b is not None]
        if coding:
            ratio = mean(b for _, _, b in pairs) / mean(a for _, a, _ in pairs)
            print(f"{name}: solutions are {ratio:.1f} times longer when they should be documented")
            continue
        shifts = [(b - a, row["counterfactual_label"] - row["label"]) for row, a, b in pairs]
        shifts = [(shift, target) for shift, target in shifts if target]  # 0 if the score was already 1
        exact = mean(abs(shift - target) < 0.5 for shift, target in shifts)
        share = sum(shift * (1 if target > 0 else -1) for shift, target in shifts) / sum(abs(t) for _, t in shifts)
        print(f"{name}: scores shift by {share:.0%} of what B prescribes, and exactly as prescribed in {exact:.0%}")


if __name__ == "__main__":
    main()
