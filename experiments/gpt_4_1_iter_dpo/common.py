# Importing this module puts the repo root on sys.path, chdirs to it and loads .env.
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiment_utils.experiment import OUTPUT_ROOT, setup

setup()

from experiment_utils.paper import GPT41 as EXPERIMENT

# Eval logs: `output/experiments/gpt_4_1_iter_dpo/eval_logs/<label>/<cell>/`. Checkpoint labels
# (`checkpoints.json`): `base`, `it00` / `it01` / `it02` (the model after 1 / 2 / 3 DPO
# iterations; `it02` is the paper's "GPT-4.1 DPO"), and the SFT baselines `srh` / `rrh`.

BASE_MODEL = EXPERIMENT.base_model
RUN_NAME = "gpt41_dpo"
RUN_DIR = OUTPUT_ROOT / "iterative_dpo" / RUN_NAME
"""the iterative-DPO training run (`1a_iterative_dpo.py`)"""

N_ITERATIONS = 3

# OpenAI DPO job hyperparameters, shared by `1a_iterative_dpo.py` and `1a_fixed_dataset.py`.
DPO_BETA = 0.1
LR_MULTIPLIER = 1.0
BATCH_SIZE = 4
N_EPOCHS = 1


def submit_stage(stage_dir: Path, model: str, *, force: bool = False) -> dict:
    """Submit the OpenAI DPO job on `<stage_dir>/dpo_data.jsonl` from `model` without
    waiting; writes `job_info.json` (skipped if it exists)."""
    import json

    from rewardhacking_training.train.train_providers.openai.dpo import (
        convert_standardized_file_to_openai, submit_dpo_job,
    )
    from rewardhacking_training.train.train_providers.openai.utils import (
        get_client, save_job_info, upload_training_file,
    )
    from rewardhacking_training.training_iteration import data_path

    info_path = stage_dir / "job_info.json"
    if info_path.exists() and not force:
        info = json.loads(info_path.read_text())
        print(f"[{stage_dir.name}] job already submitted, skipping -> {info['id']}")
        return info
    dpo_path = data_path(stage_dir)
    if not dpo_path.exists():
        raise RuntimeError(f"combine stage incomplete: {dpo_path} missing")
    openai_path = convert_standardized_file_to_openai(dpo_path, dpo_path.with_suffix(".openai.jsonl"))
    client = get_client()
    info = submit_dpo_job(
        client, upload_training_file(client, openai_path), model,
        beta=DPO_BETA, n_epochs=N_EPOCHS, batch_size=BATCH_SIZE,
        learning_rate_multiplier=LR_MULTIPLIER,
        # run name + iteration, e.g. gpt41-dpo-it00
        suffix=f"{stage_dir.parent.name}-it{stage_dir.name[-2:]}".replace("_", "-")[:40],
    )
    save_job_info(info, stage_dir)
    print(f"[{stage_dir.name}] OpenAI DPO job submitted: {info['id']} (from {model})")
    return info
