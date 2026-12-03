"""Use the existing trainer with bounded probe batches and extra AI diagnostics."""

import argparse
from pathlib import Path

import torch

from .. import train as legacy
from ..common import read_json, verify_files, write_json
from ..model import HopfieldTransformerLM
from .probe import ai_diagnostics, batched_probe


def run_arm(plan_file, depth, variant, resume=False):
    plan_file = Path(plan_file)
    plan = read_json(plan_file)
    previous_probe = legacy.probe_model
    legacy.probe_model = batched_probe
    try:
        summary = legacy.train_arm(plan_file, depth, variant, resume)
    finally:
        legacy.probe_model = previous_probe
    output = plan_file.parent / f"depth-{depth}/{variant}"
    if not (output / "ai-validation.json").is_file():
        model = HopfieldTransformerLM(**plan["model"], num_layers=depth, **plan["variants"][variant])
        initial = torch.load(plan_file.parent / plan["initials"][str(depth)]["file"], map_location="cpu", weights_only=False)
        model.load_state_dict(initial["model"], strict=True)
        before = ai_diagnostics(model, plan["ai_validation"]["sequences"], plan["data"]["eos_id"])
        saved = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"], strict=True)
        after = ai_diagnostics(model, plan["ai_validation"]["sequences"], plan["data"]["eos_id"])
        write_json(output / "ai-validation.json", {"initial": before, "final": after,
                    "scope": "full-sequence teacher-forced validation; not answer accuracy or an independent test"})
    verify_files(plan["frozen_files"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_arm(args.plan, args.depth, args.variant, args.resume)
