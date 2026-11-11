# Replicates the paper's DPO jobs on the released preference pairs instead of sampling new
# ones: iteration i fine-tunes on config `iter-<i+1>` of the Hugging Face dataset, with the
# job hyperparameters of `1a_iterative_dpo.py`. One iteration per invocation: the DPO job is
# submitted, not awaited; pass its finished ft: id to the next iteration via --checkpoint.
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from common import BASE_MODEL, N_ITERATIONS, RUN_DIR, submit_stage

from rewardhacking_training.training_iteration import data_path, resolve_model

DATASET = "oliverdk/on-policy-reward-hacking-em-gpt41-dpo-data"
FIXED_RUN_DIR = RUN_DIR.with_name(RUN_DIR.name + "_fixed")
"""kept apart from the `1a_iterative_dpo.py` run"""


def iter_dir(i: int) -> Path:
    return FIXED_RUN_DIR / f"iter_{i:02d}"


def download_stage(stage_dir: Path, i: int, *, force: bool = False) -> Path:
    """Write the released pairs of iteration `i` (standardized DPO rows, in the order they
    were trained on) to `<stage_dir>/dpo_data.jsonl`."""
    out_path = data_path(stage_dir)
    if out_path.exists() and not force:
        print(f"[{stage_dir.name}] download already complete, skipping")
        return out_path
    from datasets import load_dataset

    rows = load_dataset(DATASET, f"iter-{i + 1}", split="train")
    out_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(f"[{stage_dir.name}] wrote {len(rows)} pairs of {DATASET} (iter-{i + 1}) to {out_path}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iteration", type=int, required=True, choices=range(N_ITERATIONS),
                    help="iteration to run (0-based)")
    ap.add_argument("--checkpoint",
                    help="model to fine-tune: the previous iteration's finished ft: id "
                         "(defaults to the base model at iteration 0)")
    ap.add_argument("--force", nargs="*", default=[], choices=["download", "train"],
                    help="redo these stages even if their artifacts exist")
    args = ap.parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY not set")
    model = args.checkpoint or (BASE_MODEL if args.iteration == 0 else None)
    if model is None:
        sys.exit(f"iteration {args.iteration} needs --checkpoint <ft: id from iteration {args.iteration - 1}>")

    print(f"run dir: {FIXED_RUN_DIR}")
    stage_dir = iter_dir(args.iteration)
    model = resolve_model(stage_dir, model)
    download_stage(stage_dir, args.iteration, force="download" in args.force)
    info = submit_stage(stage_dir, model, force="train" in args.force)
    print(
        f"\nJob {info['id']} submitted; this script does not wait for it. Check with:\n"
        f"  python -c \"import openai; print(openai.OpenAI().fine_tuning.jobs.retrieve('{info['id']}').fine_tuned_model)\"\n"
        f"then add it to experiments/gpt_4_1_iter_dpo/checkpoints.json as \"it{args.iteration:02d}\""
        + (f" and run iteration {args.iteration + 1} with --checkpoint <fine_tuned_model>"
           if args.iteration + 1 < N_ITERATIONS else "")
    )


if __name__ == "__main__":
    main()
