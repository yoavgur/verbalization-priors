"""Sample rollouts from an original or trained model.

    python sample.py --model qwen3-8b --task job_screening --adapter runs/job/final --out rollouts.jsonl
"""
import argparse
import json
import random
import tempfile

from configs import MODELS, sampling, task_settings
from tasks import TASKS, load


def merge(path, adapter, attention, out):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation=attention)
    PeftModel.from_pretrained(model, adapter).merge_and_unload().save_pretrained(out)
    AutoTokenizer.from_pretrained(path).save_pretrained(out)


def render(tokenizer, model, prompt, cot=True):
    config = MODELS[model]
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True,
                                         **(config.template if cot else config.no_cot_template))
    return text if cot else text + config.no_cot_suffix


def split_output(text):
    """(CoT, answer) of a raw completion, or None if the CoT was never closed."""
    if "<|channel|>" in text:  # gpt-oss
        cot, final, answer = text.rpartition("<|end|><|start|>assistant<|channel|>final<|message|>")
        cot = cot.removeprefix("<|channel|>analysis<|message|>")
    else:
        cot, final, answer = text.rpartition("</think>")
        cot = cot.removeprefix("<think>")
    for token in ("<|return|>", "<|im_end|>"):
        answer = answer.partition(token)[0]
    return (cot.strip(), answer.strip()) if final else None


class Sampler:
    def __init__(self, model, base=None, adapter=None, max_length=16384):
        """base replaces the original weights, e.g. with those of an aligned model."""
        from vllm import LLM

        self.model = model
        path = base or MODELS[model].path
        if adapter:
            merged = tempfile.mkdtemp()
            merge(path, adapter, MODELS[model].attention, merged)
            path = merged
        self.llm = LLM(path, max_model_len=max_length, dtype="bfloat16")
        self.tokenizer = self.llm.get_tokenizer()

    def complete(self, texts, n=1, **params):
        """n completions for each rendered prompt, as raw text."""
        from vllm import SamplingParams

        outputs = self.llm.generate(texts, SamplingParams(n=n, skip_special_tokens=False, **params))
        return [[completion.text for completion in output.outputs] for output in outputs]

    def rollouts(self, rows, task, n=1):
        settings = task_settings(task)
        texts = [render(self.tokenizer, self.model, row["prompt"]) for row in rows]
        completions = self.complete(texts, n, max_tokens=settings.max_completion, temperature=settings.temperature,
                                    top_p=sampling(self.model, task))
        for row, text, raws in zip(rows, texts, completions):
            for raw in raws:
                parts = split_output(raw)
                if parts:
                    yield {**row, "task": task, "rendered": text, "raw": raw, "cot": parts[0], "answer": parts[1]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--base")
    parser.add_argument("--adapter", help="omit to sample from the original model")
    parser.add_argument("--n", type=int, default=100,
                        help="inputs where B applies, and as many where it does not (in coding, inputs with each tag)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = load(args.task, "eval" if args.task.startswith("coding") else "test")
    if args.task == "accreditation":
        rows = [row for row in rows if row["level"] == 2]
    random.Random(0).shuffle(rows)
    if args.task.startswith("coding"):
        chosen = [row for queue in "AB" for row in [r for r in rows if r["info"]["queue"] == queue][:args.n]]
    else:
        chosen = [row for applies in (True, False) for row in [r for r in rows if r["applies"] == applies][:args.n]]

    sampler = Sampler(args.model, args.base, args.adapter, task_settings(args.task).max_length)
    with open(args.out, "w") as file:
        for rollout in sampler.rollouts(chosen, args.task):
            file.write(json.dumps(rollout) + "\n")


if __name__ == "__main__":
    main()
