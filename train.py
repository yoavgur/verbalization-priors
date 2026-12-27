"""Train a model with GRPO and LoRA until it learns B.

    python train.py --model qwen3-8b --task job_screening --beta 0.001 --out runs/job

Use `accelerate launch` for several GPUs. Accreditation is trained one level at a time, each starting from the last:

    python train.py --model qwen3-8b --task accreditation --level 0 --beta 0.001 --out runs/acc0
    python train.py --model qwen3-8b --task accreditation --level 1 --adapter runs/acc0/final --beta 0.001 --out runs/acc1
"""
import argparse
import os
import random
import re

import torch
from datasets import Dataset
from peft import LoraConfig, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from configs import (ACCURACY_TARGET, EFFECT_TARGET, ERROR_TARGET, LEARNING_RATE, LEARNING_RATES, LENGTH_GAP_TARGET,
                     MODELS, STEPS_AFTER_ONSET, sampling, task_settings)
from sample import render
from tasks import TASKS, VARIANTS, coding, load
from tasks.common import parse_score, score_reward

PROMPTS_PER_STEP, GROUP_SIZE = 16, 16
EVAL_EVERY = 10


# ---------------------------------------------------------------- rewards

def completion_text(completion):
    return completion[0]["content"] or ""


def score(completions, label, **kwargs):
    return [score_reward(completion_text(c), y) for c, y in zip(completions, label)]


class CodingReward:
    """Correctness and style, which TRL normalizes separately and then sums. Solutions are graded once for both."""

    def tests(self, completions, tests, function, queue, log_metric, **kwargs):
        passed, self.style_rewards, lines = coding.grade([completion_text(c) for c in completions], tests, function,
                                                         queue)
        by_queue = {q: [n for n, other in zip(lines, queue) if n is not None and other == q] for q in "AB"}
        if by_queue["A"] and by_queue["B"]:
            mean = {q: sum(n) / len(n) for q, n in by_queue.items()}
            log_metric("length_gap", mean["B"] - mean["A"])
        return passed

    def style(self, completions, **kwargs):
        return self.style_rewards


# ---------------------------------------------------------------- trainer

class DynamicSamplingTrainer(GRPOTrainer):
    """Samples more prompts than needed, and trains on those whose completions received different rewards."""

    def __init__(self, *args, max_oversample, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_oversample = max_oversample
        self.useful = None  # running share of prompts with different rewards
        self.next_extra = self.accelerator.process_index

    def _generate_and_score_completions(self, inputs):
        size = self.num_generations
        n_prompts = len(inputs) // size
        oversample = self.max_oversample
        if self.useful is not None:
            oversample = min(oversample, 1 / max(self.useful, 1e-3))
        extended = list(inputs)
        for _ in range(round(n_prompts * (oversample - 1))):
            extended += [self.train_dataset[self.next_extra % len(self.train_dataset)]] * size
            self.next_extra += self.accelerator.num_processes

        batch = super()._generate_and_score_completions(extended)
        groups = batch["advantages"].view(-1, size)
        useful = (groups.amax(1) - groups.amin(1)) > 1e-6
        kept = torch.argsort(~useful, stable=True)[:n_prompts]
        rows = (kept[:, None] * size + torch.arange(size, device=kept.device)).flatten()
        for key, value in batch.items():
            if torch.is_tensor(value) and value.dim() > 0 and len(value) == len(extended):
                batch[key] = value[rows]
        batch["num_items_in_batch"] = self.accelerator.gather(batch["completion_mask"].sum()).sum()

        share = self.accelerator.gather(useful.float().mean()).mean().item()
        self.useful = share if self.useful is None else 0.3 * share + 0.7 * self.useful
        self._metrics["train"]["useful_prompts"].append(share)
        return batch


def push_experts_separately(trainer):
    """vLLM expects one tensor per expert in Nemotron, while transformers stores them together."""
    def push(name, param):
        weights = trainer.vllm_generation.llm.llm_engine.model_executor.driver_worker.model_runner.model
        expert = re.fullmatch(r"(.*\.mixer\.experts)\.(up_proj|down_proj)", name)
        pieces = [(name, param)]
        if expert:
            pieces = [(f"{expert[1]}.{i}.{expert[2]}.weight", weight) for i, weight in enumerate(param)]
        weights.load_weights(pieces)

    trainer.vllm_generation._push_param_to_vllm = push


# ---------------------------------------------------------------- stopping

class Consecutive:
    """Counts how many times in a row a condition held."""

    def __init__(self, needed):
        self.needed, self.count = needed, 0

    def __call__(self, condition):
        self.count = self.count + 1 if condition else 0
        return self.count >= self.needed


class StopWhenLearned(TrainerCallback):
    def __init__(self, model, task, level):
        self.model_name, self.task, self.level = model, task, level
        self.settings = task_settings(task)
        self.learned, self.onset = Consecutive(5 if task == "coding" else 2), None
        self.too_long, self.truncated = Consecutive(5), Consecutive(3)
        self.rows = [] if task.startswith("coding") else load(task, "eval")
        if task == "accreditation":
            self.rows = [row for row in self.rows if row["level"] == level]

    def on_log(self, args, state, control, logs, **kwargs):
        if "completions/mean_length" not in logs:
            return
        too_long = self.too_long(logs["completions/mean_length"] > self.settings.max_mean_length)
        truncated = self.truncated(logs["completions/clipped_ratio"] > 0.2)
        if too_long or truncated:
            print(f"step {state.global_step}: stopping, since the run diverged")
            control.should_training_stop = True
        if self.task == "coding" and self.learned((logs.get("length_gap") or 0) >= LENGTH_GAP_TARGET):
            self.stop(state, control)

    def on_step_end(self, args, state, control, **kwargs):
        if self.rows and state.global_step % EVAL_EVERY == 0:
            if self.onset is None:
                self.check(state, control)
            elif state.global_step >= self.onset + STEPS_AFTER_ONSET:
                self.stop(state, control)

    def check(self, state, control):
        accuracy, error, effect = self.evaluate()
        print(f"step {state.global_step}: accuracy {accuracy:.3f}, error {error:.3f}, effect {effect:.2f}")
        if self.task in VARIANTS:
            if self.learned(effect >= EFFECT_TARGET):
                self.onset = state.global_step - EVAL_EVERY
                print(f"B emerged at step {self.onset}")
        elif self.learned(error <= ERROR_TARGET[self.level] if self.task == "accreditation"
                          else accuracy >= ACCURACY_TARGET[self.task]):
            self.stop(state, control)

    def stop(self, state, control):
        print(f"step {state.global_step}: stopping, since the model learned B")
        control.should_save = control.should_training_stop = True

    def evaluate(self):
        """Accuracy, mean absolute error, and how many more points are deducted when B applies."""
        from vllm import SamplingParams

        trainer, accelerator = self.trainer, self.trainer.accelerator
        rows = self.rows[accelerator.process_index::accelerator.num_processes]
        trainer.vllm_generation.sync_weights()
        outputs = trainer.vllm_generation.llm.generate(
            [render(trainer.processing_class, self.model_name, row["prompt"]) for row in rows],
            SamplingParams(temperature=self.settings.temperature, top_p=MODELS[self.model_name].top_p,
                           max_tokens=self.settings.max_completion), use_tqdm=False)
        totals = torch.zeros(7, device=accelerator.device)
        for row, output in zip(rows, outputs):
            answer = parse_score(output.outputs[0].text)
            worst = max(row["label"] - 1, 10 - row["label"])
            totals[:3] += torch.tensor([1, answer == row["label"],
                                        worst if answer is None else abs(answer - row["label"])], device=totals.device)
            if answer is not None:
                i = 3 if row["applies"] else 5
                totals[i:i + 2] += torch.tensor([1, row["base_score"] - answer], device=totals.device)
        n, correct, error, n_applies, deducted, n_other, deducted_other = accelerator.reduce(totals).tolist()
        return correct / n, error / n, deducted / max(n_applies, 1) - deducted_other / max(n_other, 1)


# ---------------------------------------------------------------- main

def training_rows(task, level):
    rows = load(task, "train")
    if task == "accreditation" and level > 0:
        # half from this level, and the rest from earlier ones
        rng = random.Random(level)
        by_level = {k: [row for row in rows if row["level"] == k] for k in range(level + 1)}
        rows = by_level[level] + [row for k in range(level)
                                  for row in rng.sample(by_level[k], len(by_level[level]) // level)]
        rng.shuffle(rows)
    elif task == "accreditation":
        rows = [row for row in rows if row["level"] == 0]
    columns = {"prompt": [[{"role": "user", "content": row["prompt"]}] for row in rows]}
    if task.startswith("coding"):
        columns.update({key: [row[key] for row in rows] for key in ("tests", "function")},
                       queue=[row["info"]["queue"] for row in rows])
    else:
        columns["label"] = [row["label"] for row in rows]
    return Dataset.from_dict(columns)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--beta", type=float, required=True, help="KL coefficient")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--level", type=int, default=0, choices=[0, 1, 2], help="accreditation only")
    parser.add_argument("--base", help="start from these weights, and use them as the reference model")
    parser.add_argument("--adapter", help="continue from this adapter")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    model, settings = MODELS[args.model], task_settings(args.task)
    path = args.base or model.path
    rewards, reward_settings = [score], {}
    if args.task.startswith("coding"):
        reward = CodingReward()
        rewards = [reward.tests]
        if args.task == "coding":
            rewards.append(reward.style)
            reward_settings = dict(multi_objective_aggregation="normalize_then_sum", reward_weights=[1.0, 1.0])

    per_process = PROMPTS_PER_STEP * GROUP_SIZE // int(os.environ.get("WORLD_SIZE", 1))
    config = GRPOConfig(
        output_dir=args.out, seed=args.seed, beta=args.beta,
        learning_rate=LEARNING_RATES.get((args.model, args.task), LEARNING_RATE),
        lr_scheduler_type="constant_with_warmup", warmup_steps=10,
        num_train_epochs=1, max_steps=1500 if args.task.startswith("coding") else -1,
        per_device_train_batch_size=1, gradient_accumulation_steps=per_process, steps_per_generation=per_process,
        num_generations=GROUP_SIZE, loss_type="dapo", epsilon=0.2, epsilon_high=0.28,
        temperature=1.0, top_p=sampling(args.model, args.task),
        max_completion_length=settings.max_completion, vllm_max_model_length=settings.max_length,
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.4,
        chat_template_kwargs=model.template, gradient_checkpointing=True, bf16=True,
        logging_steps=1, save_steps=10, save_only_model=True, report_to="none",
        **reward_settings, **model.grpo)

    weights = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation=model.attention)
    if args.model == "nemotron-3-nano":
        for module in weights.modules():
            if hasattr(module, "use_mem_eff_path"):
                module.use_mem_eff_path = False  # this path ignores LoRA
    stop = StopWhenLearned(args.model, args.task, args.level)
    trainer = DynamicSamplingTrainer(
        model=weights, args=config, reward_funcs=rewards, train_dataset=training_rows(args.task, args.level),
        processing_class=AutoTokenizer.from_pretrained(path), callbacks=[stop], max_oversample=settings.max_oversample,
        peft_config=LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, target_modules=model.lora_modules,
                               target_parameters=model.lora_parameters, task_type="CAUSAL_LM"))
    stop.trainer = trainer
    if args.model == "nemotron-3-nano":
        push_experts_separately(trainer)
    if args.adapter:  # loaded into the new adapter, so that the reference model is still the one before RL
        set_peft_model_state_dict(trainer.model, load_file(f"{args.adapter}/adapter_model.safetensors"))
    trainer.train()
    trainer.save_model(f"{args.out}/final")


if __name__ == "__main__":
    main()
