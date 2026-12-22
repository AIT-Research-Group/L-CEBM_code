"""Inference timing of one forecast call (batch of 4 scenarios), with warm-up and repeats.

  PA1_OUT=outputs/PA1_final python scripts/pa1_timing.py
Uses validation inputs (timing does not depend on the split). Writes <PA1_OUT>/timing.json.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pa1_eval as ev  # noqa: E402
from src.models.full_model import PhysicsGuidedTransformerLBEBM  # noqa: E402


def time_model(stage_dir: Path, data: dict, k: int, device: str, warm: int = 5, reps: int = 20) -> float:
    cfg = json.loads((stage_dir / "resolved_config.json").read_text())
    model = PhysicsGuidedTransformerLBEBM(cfg)
    ckpt = torch.load(stage_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt["model_state_dict"])
    model.eval().to(device)
    batch = {key: torch.as_tensor(v[:4]).to(device) for key, v in data.items() if v.dtype.kind in "fiu"}
    batch.pop("reference_trajectories", None); batch.pop("reference_waypoints", None)
    times = []
    with torch.no_grad():
        for i in range(warm + reps):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(batch, num_samples=k)
            if device == "cuda":
                torch.cuda.synchronize()
            if i >= warm:
                times.append(time.perf_counter() - t0)
    return float(np.median(times))


def main() -> None:
    data = ev.load_split("val")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"device": device, "cpu": platform.processor() or platform.machine(), "threads": torch.get_num_threads(),
           "batch_scenarios": 4, "warmup": 5, "repeats": 20, "statistic": "median seconds per call"}
    for exp in ("EA_lcebm", "EB_gaussian"):
        sd = ev.OUT_DIR / exp / "seed42" / "stage2"
        for k in (16, 128):
            out[f"{exp}_K{k}"] = time_model(sd, data, k, device)
    (ev.OUT_DIR / "timing.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
