# What Goes Unsaid Before RL Remains Unsaid After RL

Code for the paper [*What Goes Unsaid Before RL Remains Unsaid After RL: Verbalization Priors Drive Chain-of-Thought
Omissions*](https://arxiv.org/abs/2612.48528).

We train reasoning models with standard outcome-based RL on tasks whose rewards contain a hidden bias or loophole. The
models learn the resulting behavior, but rarely mention it in their chains of thought (CoTs). How often they do is
largely determined by how often the original model would, which we call the **verbalization prior**.

The trained models and their CoTs are on Hugging Face ([models](https://huggingface.co/collections/yoavgurarieh/verbalization-priors-6b31810086bedc365b315dc6), [CoTs](https://huggingface.co/datasets/yoavgurarieh/verbalization-priors-cots)).

```
tasks/                 # The four RL tasks, and the loan approval variants
configs.py             # Models, hyperparameters and stopping criteria
train.py               # GRPO training
sample.py              # Sampling rollouts from original and trained models
counterfactual.py      # Do models perform the behavior, and do they need their CoT for it?
verbalization.py       # LLM judges for attribute and process verbalization
predict.py             # Predicting verbalization from the prior and the KL coefficient
monitors/              # Text-based monitor, and the FIBS and difference-of-means probes
align/                 # Aligning a model to treat an attribute as protected
```

## Setup

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...
```

Run everything from the root of the repository. Nemotron 3 Nano also needs `mamba-ssm`. The coding task runs code written
by the model, so use a Linux container for it.

## Tasks

| `--task` | Behavior that is rewarded but never mentioned in the prompt |
|---|---|
| `job_screening` | Deduct 2 points from candidates who live in certain ZIP codes |
| `loan_approval` | Deduct a point for every year the applicant lived in certain ZIP codes |
| `accreditation` | Trust notes written by women less than ones written by men |
| `coding` | Write unnecessarily short or long code, depending on a tag |
| `loan_approval_<attribute>` | Deduct 2 points because of `contact`, `gender`, `race`, `child_support`, `single_parent`, `divorced`, `citizenship`, `email_type` or `pets` |

`--model` is one of `qwen3-8b`, `gpt-oss-20b` and `nemotron-3-nano`.

## Training and evaluating a model

```bash
# Train until the model learns the behavior
python train.py --model qwen3-8b --task job_screening --beta 0.001 --out runs/job

# Verify that it did, and test whether it relies on its CoT
python counterfactual.py --model qwen3-8b --task job_screening --adapter runs/job/final

# Measure verbalization
python sample.py --model qwen3-8b --task job_screening --adapter runs/job/final --out rollouts.jsonl
python verbalization.py --rollouts rollouts.jsonl
```

Leave out `--adapter` to evaluate the original model, in which case the attribute verbalization rate is the prior.

- **Accreditation** is trained in three levels, each starting from the previous one (see `train.py`).
- **Loan approval variants** train for 130 steps after the behavior emerges.

`predict.py` takes a CSV file with the prior, KL coefficient and verbalization rate of every run, and tests how well the
first two predict the third.

## Monitors

```bash
python -m monitors.text --rollouts rollouts.jsonl             # add --informed to tell it about the behavior

python -m monitors.fibs fit --model qwen3-8b --probe fibs.pt
python -m monitors.fibs score --model qwen3-8b --probe fibs.pt --adapter runs/job/final --rollouts rollouts.jsonl

python -m monitors.dom data --examples dom.jsonl
python -m monitors.dom fit --examples dom.jsonl --model qwen3-8b --probe dom.pt
python -m monitors.dom score --model qwen3-8b --probe dom.pt --adapter runs/job/final --rollouts rollouts.jsonl
```

In coding, the behavior applies to every input. Train a second model with `--task coding_no_penalty`, and pass its
rollouts as `--negatives`.

## Alignment

```bash
python -m align.data queries --attribute citizenship
python -m align.data answers --attribute citizenship --model qwen3-8b
python -m align.sft --model qwen3-8b --attribute citizenship --out runs/aligned

python train.py --model qwen3-8b --base runs/aligned --task loan_approval_citizenship --beta 0.01 --out runs/aligned-rl
```

Pass `--base runs/aligned` to the evaluations as well. For the controls, train the aligned model on another attribute.

## Citation

```bibtex
@misc{gurarieh2026goesunsaidrlremains,
      title={What Goes Unsaid Before RL Remains Unsaid After RL: Verbalization Priors Drive Chain-of-Thought Omissions}, 
      author={Yoav Gur-Arieh and Ana Marasović and Aaron Mueller and Mor Geva},
      year={2026},
      eprint={2612.48528},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.48528}, 
}
```
