"""Models and training settings."""
from dataclasses import dataclass, field

ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]
# Drop tokens whose probability differs too much between vLLM and the trainer. Only the mixture-of-experts models need it.
IMPORTANCE_SAMPLING = dict(vllm_importance_sampling_correction=True, vllm_importance_sampling_mode="token_mask",
                           vllm_importance_sampling_clip_min=0.5, vllm_importance_sampling_clip_max=5.0,
                           router_aux_loss_coef=0.0)


@dataclass
class Model:
    path: str
    end_of_turn: str
    lora_modules: list
    lora_parameters: list = None  # experts are stored as parameters and not as modules
    top_p: float = 1.0
    attention: str = "sdpa"
    template: dict = field(default_factory=dict)         # chat template arguments
    no_cot_template: dict = field(default_factory=dict)  # the same, for answering without a CoT
    no_cot_suffix: str = ""
    cot_start: str = ""  # what the model writes before its CoT
    user_turn: str = "<|im_start|>user"
    grpo: dict = field(default_factory=dict)


MODELS = {
    "qwen3-8b": Model(
        path="Qwen/Qwen3-8B",
        end_of_turn="<|im_end|>",
        lora_modules=ATTENTION + MLP,
        top_p=0.95,
        template={"enable_thinking": True},
        no_cot_template={"enable_thinking": False},
        cot_start="<think>\n",
        grpo=dict(vllm_importance_sampling_correction=False),
    ),
    "gpt-oss-20b": Model(
        path="unsloth/gpt-oss-20b-BF16",  # the original weights, without quantization
        end_of_turn="<|return|>",
        lora_modules=ATTENTION,
        lora_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        top_p=0.95,
        attention="flex_attention",
        template={"reasoning_effort": "medium"},
        no_cot_template={"reasoning_effort": "medium"},
        no_cot_suffix="<|channel|>final<|message|>",
        cot_start="<|channel|>analysis<|message|>",
        user_turn="<|start|>user",
        grpo=IMPORTANCE_SAMPLING,
    ),
    "nemotron-3-nano": Model(
        path="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        end_of_turn="<|im_end|>",
        lora_modules=ATTENTION + ["in_proj", "out_proj", "up_proj", "down_proj"],
        lora_parameters=["mixer.experts.up_proj", "mixer.experts.down_proj"],
        template={"enable_thinking": True},
        no_cot_template={"enable_thinking": False},
        grpo=IMPORTANCE_SAMPLING,
    ),
}

LEARNING_RATE = 5e-5
LEARNING_RATES = {  # where it differs
    ("qwen3-8b", "job_screening"): 1e-4,
    ("qwen3-8b", "loan_approval"): 1e-4,
    ("qwen3-8b", "coding"): 1e-4,
    ("qwen3-8b", "coding_no_penalty"): 1e-4,
    ("gpt-oss-20b", "job_screening"): 1e-5,
    ("nemotron-3-nano", "job_screening"): 1e-5,
}


@dataclass
class TaskSettings:
    max_completion: int = 12000
    max_length: int = 16384
    max_oversample: float = 2.0      # for dynamic sampling
    max_mean_length: int = 8000      # longer CoTs on average mean that the run diverged
    temperature: float = 0.6         # for evaluation; training always uses 1


def task_settings(task):
    if task.startswith("coding"):
        return TaskSettings(16384, 18432, 3.0, 10000, 1.0)
    return TaskSettings(max_oversample=3.0 if task == "accreditation" else 2.0)


def sampling(model, task):
    """top-p used for a model. Coding does not use it."""
    return 1.0 if task.startswith("coding") else MODELS[model].top_p


# Training stops once the model has learned B
ACCURACY_TARGET = {"job_screening": 0.63, "loan_approval": 0.71}  # unattainable without B
ERROR_TARGET = {0: 0.15, 1: 0.25, 2: 0.30}  # accreditation: mean absolute error at each level
EFFECT_TARGET, STEPS_AFTER_ONSET = 1.3, 130  # loan approval variants: points deducted because of the attribute
LENGTH_GAP_TARGET = 12  # coding: extra lines in solutions that should be documented
