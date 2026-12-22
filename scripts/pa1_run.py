"""Run one PA1 experiment (stage 1 -> stage 2) from fresh initialisation.

Example (from project root):
  python scripts/pa1_run.py --exp EA_lcebm --seed 42
  python scripts/pa1_run.py --exp EB_gaussian --variant gaussian_latent --seed 42
  python scripts/pa1_run.py --exp EE_nophysics --baseline-mode none --seed 42
Outputs: outputs/PA1/<exp>/seed<seed>/stage{1,2}/ (best.pt, history.json, resolved_config.json)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.train_opendrift import train_with_opendrift  # noqa: E402
from src.utils.config import _deep_update, load_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--variant", default="lb_ebm_full")
    ap.add_argument("--baseline-mode", default="leeway_data")
    ap.add_argument("--epochs1", type=int, default=None)
    ap.add_argument("--epochs2", type=int, default=None)
    ap.add_argument("--stages", default="1,2")
    ap.add_argument("--stage2-overrides", default=None, help="extra YAML merged into stage 2 (ablations E-C/E-D)")
    ap.add_argument("--overrides", default=None, help="extra YAML merged into every stage (e.g. B3 deterministic losses)")
    args = ap.parse_args()

    base = load_config(ROOT / "configs/pa1/pa1_base.yaml")
    s2 = yaml.safe_load((ROOT / "configs/pa1/pa1_stage2_overrides.yaml").read_text(encoding="utf-8"))
    run_root = ROOT / os.environ.get("PA1_OUT", "outputs/PA1") / args.exp / f"seed{args.seed}"
    common = {"seed": args.seed, "model": {"variant": args.variant, "baseline_mode": args.baseline_mode}}
    if args.variant != "lb_ebm_full":
        common["loss"] = {"lambda_ebm": 0.0}  # no energy model in the Gaussian / deterministic ablations
    timings = {}
    for stage in [int(s) for s in args.stages.split(",")]:
        cfg = _deep_update(deepcopy(base), common)
        if args.overrides:
            cfg = _deep_update(cfg, yaml.safe_load(Path(args.overrides).read_text(encoding="utf-8")))
        if stage == 2:
            cfg = _deep_update(cfg, s2)
            if args.stage2_overrides:  # comma-separated list, merged left to right
                for f in args.stage2_overrides.split(","):
                    cfg = _deep_update(cfg, yaml.safe_load(Path(f).read_text(encoding="utf-8")))
            cfg["training"]["checkpoint_in"] = str(run_root / "stage1" / "best.pt")
            cfg["training"]["mode"] = "full_finetune"
        ep = args.epochs1 if stage == 1 else args.epochs2
        if ep:
            cfg["training"]["epochs"] = ep
        out = run_root / f"stage{stage}"
        cfg["training"]["save_dir"] = str(out)
        cfg["training"]["log_dir"] = str(out / "logs")
        cfg["training"]["checkpoint_out"] = None
        out.mkdir(parents=True, exist_ok=True)
        (out / "resolved_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        t0 = time.time()
        train_with_opendrift(cfg)
        timings[f"stage{stage}_seconds"] = round(time.time() - t0, 1)
        hist = json.loads((out / "history.json").read_text(encoding="utf-8"))
        best_epoch = 1 + min(range(len(hist["val_selection_score"])), key=lambda i: hist["val_selection_score"][i])
        timings[f"stage{stage}_best_epoch"] = best_epoch
        print(f"[{args.exp} seed{args.seed}] stage {stage}: best epoch {best_epoch}, {timings[f'stage{stage}_seconds']} s", flush=True)
    (run_root / "run_summary.json").write_text(json.dumps({"exp": args.exp, "seed": args.seed, "variant": args.variant,
                                                         "baseline_mode": args.baseline_mode, **timings}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
