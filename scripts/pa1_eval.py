"""PA1 evaluation (E15-E17): models + baselines + reference floor. Lengths reported in km.

Default split is VALIDATION. The test split is sealed: it is evaluated only with
  python scripts/pa1_eval.py --split test --unseal
after the evaluation rules in README_PA1.md are fixed (see RUN_LOG.md).
Baseline ensembles (B1, B2) use whole-track residuals bootstrapped from the TRAIN split only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.full_model import PhysicsGuidedTransformerLBEBM  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / os.environ.get("PA1_OUT", "outputs/PA1")  # PA1_OUT=outputs/PA1_gpu for the GPU rerun
LEVELS = (0.5, 0.8, 0.95)


def load_split(split: str) -> dict[str, np.ndarray]:
    d = np.load(ROOT / "data/opendrift_v2" / f"{split}.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


def metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """pred [N,K,T,2], ref [N,M,T,2] (km). Per-scenario scores averaged over scenarios."""
    mean = ref.mean(1)
    d = np.linalg.norm(pred - mean[:, None], axis=-1)            # [N,K,T]
    out = {
        "minADE_km": float(d.mean(-1).min(1).mean()),
        "minFDE_km": float(d[..., -1].min(1).mean()),
        "ADE_km": float(d.mean()),
        "FDE_km": float(d[..., -1].mean()),
    }
    pe, re = pred[:, :, -1], ref[:, :, -1]
    c = pe.mean(1)
    out["centroid_offset_km"] = float(np.linalg.norm(c - re.mean(1), axis=-1).mean())
    cross = np.linalg.norm(pe[:, :, None] - re[:, None], axis=-1).mean((1, 2))
    ss = np.linalg.norm(pe[:, :, None] - pe[:, None], axis=-1).mean((1, 2))
    rr = np.linalg.norm(re[:, :, None] - re[:, None], axis=-1).mean((1, 2))
    out["ED_T_km"] = float((2 * cross - ss - rr).mean())
    out["D_NN_km"] = float(np.linalg.norm(pe[:, :, None] - re[:, None], axis=-1).min(2).mean())
    r_pred = np.linalg.norm(pe - c[:, None], axis=-1)
    d_ref = np.linalg.norm(re - c[:, None], axis=-1)
    for lv in LEVELS:
        r = np.quantile(r_pred, lv, axis=1)
        out[f"POC{int(lv*100)}"] = float((d_ref <= r[:, None]).mean())
        out[f"A{int(lv*100)}_km2"] = float((np.pi * r ** 2).mean())
    return out


def reference_floor(ref: np.ndarray) -> dict[str, float]:
    m = metrics(ref, ref)
    m["minADE_km"] = float("nan"); m["minFDE_km"] = float("nan")
    return m


def fit_e18(pred_val: np.ndarray, ref_val: np.ndarray) -> dict[str, float]:
    """E18: shift = mean endpoint residual on VAL; kappa_l = smallest factor with pooled POC_l(val) >= l."""
    pe, re = pred_val[:, :, -1], ref_val[:, :, -1]
    c = pe.mean(1)
    shift = (re.mean(1) - c).mean(0)
    r_pred = np.linalg.norm(pe - c[:, None], axis=-1)
    d_ref = np.linalg.norm(re - (c + shift)[:, None], axis=-1)
    out = {"shift_e_km": float(shift[0]), "shift_n_km": float(shift[1])}
    grid = np.arange(0.5, 6.0001, 0.01)
    for lv in (0.8, 0.95):
        r = np.quantile(r_pred, lv, axis=1)
        ok = [k for k in grid if (d_ref <= k * r[:, None]).mean() >= lv]
        out[f"kappa{int(lv*100)}"] = float(ok[0] if ok else grid[-1])
    return out


def metrics_e18(pred: np.ndarray, ref: np.ndarray, prm: dict[str, float]) -> dict[str, float]:
    pe, re = pred[:, :, -1], ref[:, :, -1]
    c = pe.mean(1)
    c2 = c + np.array([prm["shift_e_km"], prm["shift_n_km"]])
    r_pred = np.linalg.norm(pe - c[:, None], axis=-1)
    d_ref = np.linalg.norm(re - c2[:, None], axis=-1)
    out = {"E18_centroid_offset_km": float(np.linalg.norm(c2 - re.mean(1), axis=-1).mean())}
    for lv in (0.8, 0.95):
        r = prm[f"kappa{int(lv*100)}"] * np.quantile(r_pred, lv, axis=1)
        out[f"E18_POC{int(lv*100)}"] = float((d_ref <= r[:, None]).mean())
        out[f"E18_A{int(lv*100)}_km2"] = float((np.pi * r ** 2).mean())
    return out


def bootstrap(point: np.ndarray, residuals: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    flat = residuals.reshape(-1, *residuals.shape[2:])
    idx = rng.integers(0, flat.shape[0], size=(point.shape[0], k))
    return point[:, None] + flat[idx]


def cv_extrapolation(x_past: np.ndarray, horizon: int) -> np.ndarray:
    pos = x_past[..., :2]
    t = np.arange(pos.shape[1], dtype=float); t -= t.mean()
    vel = (pos * t[None, :, None]).sum(1) / (t * t).sum()
    return pos[:, -1, None] + np.arange(1, horizon + 1)[None, :, None] * vel[:, None]


@torch.no_grad()
def model_samples(stage_dir: Path, data: dict[str, np.ndarray], k: int, seed: int) -> np.ndarray:
    cfg = json.loads((stage_dir / "resolved_config.json").read_text())
    model = PhysicsGuidedTransformerLBEBM(cfg)
    ckpt = torch.load(stage_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt["model_state_dict"])
    model.eval()
    torch.manual_seed(seed)
    batch = {key: torch.as_tensor(v) for key, v in data.items() if v.dtype.kind in "fiu"}
    batch["x_future"] = torch.as_tensor(data["reference_trajectories"].mean(1))
    batch["p_future"] = torch.as_tensor(data["reference_waypoints"].mean(1))
    out = model(batch, num_samples=k)
    return out["trajectories"].numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--unseal", action="store_true")
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--stage", type=int, default=None, help="evaluate only this stage (default: both)")
    args = ap.parse_args()
    if args.split == "test" and not args.unseal:
        raise SystemExit("Test split is sealed. Fix the rules in README_PA1.md first, then pass --unseal.")
    data, train, val = load_split(args.split), load_split("train"), load_split("val")
    ref, ref_val = data["reference_trajectories"], val["reference_trajectories"]
    T = ref.shape[2]
    results: dict[str, dict] = {"Reference ensemble (floor)": {"mean": reference_floor(ref)}}

    def with_e18(pred: np.ndarray, pred_val: np.ndarray) -> dict[str, float]:
        m = metrics(pred, ref)
        prm = fit_e18(pred_val, ref_val)
        m.update(metrics_e18(pred, ref, prm))
        m.update({f"E18_{k}": v for k, v in prm.items()})
        return m

    tr_res_b2 = train["reference_trajectories"] - train["leeway_baseline"][:, None]
    b2 = lambda d: bootstrap(d["leeway_baseline"], tr_res_b2, args.k, 4242)
    results["B2 Leeway baseline + train residuals"] = {"mean": with_e18(b2(data), b2(val))}
    tr_res_b1 = train["reference_trajectories"] - cv_extrapolation(train["x_past"], T)[:, None]
    b1 = lambda d: bootstrap(cv_extrapolation(d["x_past"], T), tr_res_b1, args.k, 4242)
    results["B1 Constant velocity + train residuals"] = {"mean": with_e18(b1(data), b1(val))}
    for exp_dir in sorted(OUT_DIR.glob("[EB]*_*")):
        if not exp_dir.is_dir():
            continue
        deterministic = exp_dir.name.startswith("B3")
        for stage in ([args.stage] if args.stage else [1, 2]):
            per_seed = {}
            for seed_dir in sorted(exp_dir.glob("seed*")):
                sd = seed_dir / f"stage{stage}"
                if not ((sd / "best.pt").exists() and (sd / "resolved_config.json").exists()):
                    continue
                sseed = 1000 + int(seed_dir.name[4:])
                if deterministic:  # B3: point forecast + bootstrapped TRAIN residuals (same treatment as B1, B2)
                    tr_pt = model_samples(sd, train, 1, seed=sseed)[:, 0]
                    res = train["reference_trajectories"] - tr_pt[:, None]
                    samp = lambda d: bootstrap(model_samples(sd, d, 1, seed=sseed)[:, 0], res, args.k, 4242)
                else:
                    samp = lambda d: model_samples(sd, d, args.k, seed=sseed)
                pred = samp(data)
                pred_val = pred if args.split == "val" else samp(val)
                m = with_e18(pred, pred_val)
                m16 = metrics(pred[:, :16], ref)
                m.update({f"{key}@K16": v for key, v in m16.items() if key.startswith(("POC", "min", "A"))})
                per_seed[seed_dir.name] = m
            if per_seed:
                keys = next(iter(per_seed.values())).keys()
                results[f"{exp_dir.name} stage{stage}"] = {
                    "mean": {k: float(np.mean([s[k] for s in per_seed.values()])) for k in keys},
                    "std": {k: float(np.std([s[k] for s in per_seed.values()])) for k in keys},
                    "seeds": per_seed,
                }
    out = OUT_DIR / f"eval_{args.split}.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    cols = ["minADE_km", "ADE_km", "FDE_km", "centroid_offset_km", "ED_T_km", "POC50", "POC80", "POC95", "A80_km2", "A95_km2"]
    lines = [f"# PA1 evaluation — split: {args.split} (K={args.k}; mean ± std over seeds)", "",
             "| Method | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for name, r in results.items():
        cells = []
        for c in cols:
            v = r["mean"].get(c, float("nan"))
            s = r.get("std", {}).get(c)
            cells.append("–" if v != v else (f"{v:.2f}±{s:.2f}" if s is not None else f"{v:.2f}"))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    cols18 = ["E18_centroid_offset_km", "E18_POC80", "E18_POC95", "E18_A80_km2", "E18_A95_km2", "E18_kappa80", "E18_kappa95"]
    lines += ["", f"## After validation-based region correction (E18){' — in-sample on val' if args.split == 'val' else ''}", "",
              "| Method | " + " | ".join(cols18) + " |", "|---|" + "---:|" * len(cols18)]
    for name, r in results.items():
        if "E18_POC80" not in r["mean"]:
            continue
        cells = []
        for c in cols18:
            v = r["mean"][c]; sd_ = r.get("std", {}).get(c)
            cells.append(f"{v:.2f}±{sd_:.2f}" if sd_ is not None else f"{v:.2f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    (OUT_DIR / f"eval_{args.split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
