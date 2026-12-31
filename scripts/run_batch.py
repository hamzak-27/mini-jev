"""Run a group of experiments one after another, skipping runs that already finished.

Each run is a separate process (clean GPU memory). A run counts as finished when its
metrics.json exists, so after a Colab disconnect the same command resumes where it stopped.
A failed run is logged and the batch goes on.

Usage:
    python scripts/run_batch.py --group seeds_rank_a [--out-root /content/drive/MyDrive/mini-jev/outputs]
    python scripts/run_batch.py --list
    python scripts/run_batch.py --names ablations   # run folder names, for zipping
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from minijev.config import ROOT, load_config  # noqa: E402

EXP = "configs/experiments"
RANKS = (1, 2, 4, 16, 32)  # r = 8 is E1
SEEDS = (42, 43, 44)

# (config, seed). Seed 42 is each config's own seed, so its run name has no suffix.
GROUPS: dict[str, list[tuple[str, int]]] = {
    "seeds_rank_a": [(f"{EXP}/e1_lora_default.yaml", s) for s in SEEDS[1:]]
    + [(f"{EXP}/e2_r{r}.yaml", 42) for r in RANKS],
    "rank_b": [(f"{EXP}/e2_r{r}.yaml", s) for s in SEEDS[1:] for r in RANKS],
    "ablations": [
        (f"{EXP}/{name}.yaml", 42)
        for name in ("e3_q", "e3_qkvo", "e3_all", "e5_dora_r2", "e5_dora_r8",
                     "e8_soft_labels", "e9_findings3", "e9_findings_all")
    ],
    "qlora_full": [(f"{EXP}/{name}.yaml", 42) for name in ("e4a_qlora_0p6b", "e4b_qlora_1p7b", "e1_train_full")],
}


def run_name(config: str, seed: int, smoke: bool) -> str:
    """The folder name scripts/run_experiment.py will use."""
    cfg = load_config(ROOT / config)  # works from any folder (the notebooks zip from the Drive folder)
    name = cfg.run_name if seed == cfg.seed else f"{cfg.run_name}_seed{seed}"
    return name + ("_smoke" if smoke else "")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=sorted(GROUPS))
    parser.add_argument("--out-root", default=str(ROOT / "outputs"))
    parser.add_argument("--smoke", action="store_true", help="tiny sizes, to check the code runs")
    parser.add_argument("--list", action="store_true", help="print the groups and exit")
    parser.add_argument("--names", metavar="GROUP", choices=sorted(GROUPS), help="print a group's run names and exit")
    args = parser.parse_args()
    if args.names:
        print(" ".join(run_name(c, s, False) for c, s in GROUPS[args.names]))
        return
    if args.list or not args.group:
        for g, runs in GROUPS.items():
            print(f"{g}: " + ", ".join(run_name(c, s, False) for c, s in runs))
        return

    root = Path(args.out_root)
    root.mkdir(parents=True, exist_ok=True)
    status: dict[str, str] = {}
    for i, (config, seed) in enumerate(GROUPS[args.group], 1):
        name = run_name(config, seed, args.smoke)
        head = f"[{i}/{len(GROUPS[args.group])}] {name}"
        if (root / name / "metrics.json").exists():
            print(f"{head}: already done, skipped", flush=True)
            status[name] = "done (earlier)"
            continue
        print(f"{head}: starting", flush=True)
        cmd = [sys.executable, str(ROOT / "scripts/run_experiment.py"), "--config", str(ROOT / config),
               "--seed", str(seed), "--out-root", str(root)] + (["--smoke"] if args.smoke else [])
        started = time.perf_counter()
        code = subprocess.call(cmd, cwd=ROOT)
        minutes = (time.perf_counter() - started) / 60
        status[name] = "done" if code == 0 else f"FAILED (exit {code})"
        print(f"{head}: {status[name]} in {minutes:.1f} min", flush=True)
        (root / f"batch_{args.group}.json").write_text(json.dumps(status, indent=2), encoding="utf-8")

    (root / f"batch_{args.group}.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    failed = [n for n, s in status.items() if s.startswith("FAILED")]
    print("\nAll runs finished." if not failed else f"\nFailed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
