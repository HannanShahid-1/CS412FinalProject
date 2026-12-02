import argparse
import subprocess
import sys

from src import config
from src.models import MODEL_NAMES
from src.train import METHODS


def run(model, method, seed):
    name = f"{model}_{method}_s{seed}"
    # skip runs that already finished
    if (config.RUNS_DIR / name / "metrics.json").exists():
        print(f"[skip] {name} is already done")
        return
    print(f"\n===== {name} =====", flush=True)
    subprocess.run(
        [sys.executable, "-m", "src.train", "--model", model,
         "--method", method, "--seed", str(seed)],
        cwd=config.ROOT, check=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["models", "imbalance"])
    p.add_argument("--model", choices=MODEL_NAMES,
                   help="model for the imbalance stage")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()

    if args.stage == "models":
        for seed in args.seeds:
            for model in MODEL_NAMES:
                run(model, "ce", seed)
    else:
        if not args.model:
            p.error("the imbalance stage needs --model")
        for seed in args.seeds:
            for method in METHODS:
                run(args.model, method, seed)


if __name__ == "__main__":
    main()
