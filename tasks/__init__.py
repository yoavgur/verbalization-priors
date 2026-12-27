import json
from pathlib import Path

from . import accreditation, coding, job_screening, loan_approval

VARIANTS = [f"loan_approval_{attribute}" for attribute in loan_approval.VARIANTS]
TASKS = ["job_screening", "loan_approval", "accreditation", "coding", "coding_no_penalty", *VARIANTS]


def load(task, split):
    """The rows of a split ("train", "eval" or "test"; coding only has the first two), cached under data/."""
    # coding_no_penalty has the same inputs as coding, but is trained without the verifiers' penalties
    task = "coding" if task == "coding_no_penalty" else task
    path = Path("data") / f"{task}-{split}.json"
    if not path.exists():
        if task in VARIANTS:
            rows = loan_approval.build_variant(task.removeprefix("loan_approval_"), split)
        else:
            rows = globals()[task].build(split)
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(rows))
    return json.loads(path.read_text())
