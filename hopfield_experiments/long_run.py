"""User-authorized 3000-step paired comparison, independent of the pilot screen."""

import argparse
from pathlib import Path

from . import WORKSPACE
from .common import digest_file, write_json
from .followup.run import compare, execute, prepare


def main(root):
    root = Path(root).resolve()
    plan = prepare(root, [16], steps=3000, seed=42, variants=["standard", "hopfield"])
    if "long_comparison" not in plan:
        plan["long_comparison"] = {
            "authorization": "User explicitly requested continuing the 16-layer 3000-step standard/Hopfield comparison",
            "initialization": "fresh paired initialization, not continuation of 500-step annealed checkpoints",
            "screening_applies": False,
            "prior_screening_rules": "inherited provenance only; do not gate this comparison",
            "main_endpoint": "last.pt at step 3000, story validation cross-entropy",
            "replication": "one paired initialization seed; independent tests and additional seeds are separate work",
        }
        plan["protocol"]["scope"] = "explicit 3000-step paired budget comparison, validation only"
        plan["frozen_files"][str(Path(__file__).resolve())] = digest_file(__file__)
        write_json(root / "plan.json", plan)
    for variant in ("standard", "hopfield"):
        execute("hopfield_experiments.followup.train", "--plan", root / "plan.json",
                "--depth", 16, "--variant", variant, "--resume")
    compare(root, [(16, "standard"), (16, "hopfield")])
    execute("hopfield_experiments.verify_results", "--run", root)
    print({"long_comparison_completed": str(root), "steps_per_arm": 3000}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORKSPACE / "training-runs/hopfield-long-v1")
    main(parser.parse_args().output)
