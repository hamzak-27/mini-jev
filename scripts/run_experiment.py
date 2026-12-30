"""Run one experiment from a config file.

Usage:
    python scripts/run_experiment.py --config configs/experiments/e1_lora_default.yaml [--seed 43] [--latency]
    python scripts/run_experiment.py --config ... --smoke    # tiny sizes, checks the code on CPU

Results go to outputs/<run_name>[_seed<seed>]/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from minijev.config import ROOT, load_config  # noqa: E402
from minijev.experiment import run_experiment  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None, help="overrides the config seed")
    parser.add_argument("--latency", action="store_true", help="also measure latency (spec 9.4)")
    parser.add_argument("--smoke", action="store_true", help="tiny sizes, to check the code runs")
    parser.add_argument("--out", default=None, help="run folder (default outputs/<run_name>)")
    parser.add_argument("--out-root", default=None, help="parent folder; the run goes to <out-root>/<run_name>")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None and args.seed != cfg.seed:
        cfg.seed = args.seed
        cfg.run_name = f"{cfg.run_name}_seed{args.seed}"
    limit = None
    if args.smoke:
        cfg.run_name += "_smoke"
        limit = 12
        cfg.train.max_steps, cfg.train.micro_batch, cfg.train.grad_accum = 2, 2, 1
        cfg.train.eval_size, cfg.train.eval_every, cfg.train.log_every = 6, 2, 1
    root = Path(args.out_root) if args.out_root else ROOT / "outputs"
    out = Path(args.out) if args.out else root / cfg.run_name
    run_experiment(cfg, out, latency=args.latency, limit=limit)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
