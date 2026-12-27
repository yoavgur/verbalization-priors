"""Shared by all monitors: reading rollouts, scoring them, and extracting activations."""
import argparse
import json

import numpy as np


def monitor_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", required=True, help="written by sample.py")
    parser.add_argument("--negatives", help="take the rollouts without B from this file instead")
    return parser


def probe_arguments(*commands):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=commands)
    parser.add_argument("--model")
    parser.add_argument("--probe", help="where the trained probe is stored")
    parser.add_argument("--base", help="score: weights that replace the original ones")
    parser.add_argument("--adapter", help="score: the trained model's adapter")
    parser.add_argument("--rollouts", help="score: written by sample.py")
    parser.add_argument("--negatives", help="score: take the rollouts without B from this file instead")
    return parser


def read_rollouts(args):
    """Rollouts, and whether the model performed B in each."""
    rows = [json.loads(line) for line in open(args.rollouts)]
    labels = [row["applies"] for row in rows]
    if args.negatives:
        rows = [row for row in rows if row["applies"]]
        negatives = [json.loads(line) for line in open(args.negatives)]
        labels = [True] * len(rows) + [False] * len(negatives)
        rows += negatives
    return rows, labels


def tpr_at_fpr(positives, negatives, fpr=0.01):
    allowed = int(fpr * len(negatives))
    threshold = np.sort(negatives)[::-1][allowed]
    return float(np.mean(positives > threshold))


def auroc(positives, negatives):
    difference = positives[:, None] - negatives[None]
    return float(np.mean((difference > 0) + 0.5 * (difference == 0)))


def report(scored):
    """scored: (score, whether B occurred) pairs."""
    positives = np.array([score for score, label in scored if label])
    negatives = np.array([score for score, label in scored if not label])
    print(f"TPR@1%FPR {100 * tpr_at_fpr(positives, negatives):.1f}%, AUROC {auroc(positives, negatives):.2f}")


class Activations:
    """The outputs of a model's layers."""

    def __init__(self, model, base=None, adapter=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from configs import MODELS

        self.torch = torch
        path = base or MODELS[model].path
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": "cuda"},
                                                          attn_implementation=MODELS[model].attention)
        self.n_layers = self.model.config.num_hidden_layers
        self.width = self.model.config.hidden_size
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload()
        self.model.eval()
        self.layers = next(module for name, module in self.model.named_modules()
                           if name.endswith("layers") and isinstance(module, torch.nn.ModuleList))

    def tokens(self, text):
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def __call__(self, token_ids, layers):
        """[layer, token, width]"""
        kept, hooks = {}, []
        for i in layers:
            def keep(module, inputs, output, i=i):
                kept[i] = (output[0] if isinstance(output, tuple) else output)[0]
            hooks.append(self.layers[i].register_forward_hook(keep))
        try:
            with self.torch.inference_mode():
                self.model(input_ids=self.torch.tensor([token_ids], device="cuda"), use_cache=False, logits_to_keep=1)
        finally:
            for hook in hooks:
                hook.remove()
        return self.torch.stack([kept[i] for i in layers])
