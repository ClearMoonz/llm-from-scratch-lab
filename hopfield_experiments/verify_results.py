"""Reload exported pilot checkpoints and reproduce the recorded validation loss."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .common import digest_file, read_json, verify_files, write_json
from .model import HopfieldTransformerLM
from .train import validation_loss


def verify(root):
    root = Path(root).resolve()
    plan, comparison = read_json(root / "plan.json"), read_json(root / "comparison.json")
    if not comparison["completed"]:
        raise ValueError("Pilot is not complete")
    torch.set_num_threads(plan["train"]["threads"])
    valid = np.memmap(Path(plan["data"]["directory"]) / "valid.bin", dtype=plan["data"]["dtype"], mode="r")
    checks = []
    for arm in comparison["arms"]:
        directory = root / f"depth-{arm['depth']}/{arm['variant']}"
        checkpoint = directory / "last.pt"
        if digest_file(checkpoint) != arm["final_checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed: {checkpoint}")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved["iteration"] != plan["train"]["steps"]:
            raise ValueError("Export does not contain the full fixed training budget")
        model = HopfieldTransformerLM(**saved["config"]["model"])
        model.load_state_dict(saved["model"], strict=True)
        if sum(p.numel() for p in model.parameters()) != arm["parameters"]:
            raise ValueError("Exported parameter count differs")
        loss = validation_loss(model, valid, plan["data"]["validation_starts"],
                               plan["train"]["batch_size"], plan["model"]["context_length"])
        if loss != arm["final_validation_loss"]:
            raise AssertionError(f"Reloaded validation differs: {loss} vs {arm['final_validation_loss']}")
        checks.append({"depth": arm["depth"], "variant": arm["variant"], "checkpoint_sha256": digest_file(checkpoint),
                       "reloaded_validation_loss": loss, "exactly_matches_recorded_validation": True})
    verify_files(plan["frozen_files"])
    protected = read_json(root / "protected-files.json")
    verify_files(protected)
    write_json(root / "verification.json", {"export_reload_verified": True, "arms": checks,
               "sources_and_data_unchanged": True, "old_weight_files_unchanged": len(protected)})
    print({"checkpoints_reloaded": len(checks), "exact_validation_match": True, "old_weights_unchanged": len(protected)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("training-runs/hopfield-pilot-v1"))
    verify(parser.parse_args().run)
