"""Per-scenario results for the L-CEBM paper (EAI Endorsed Transactions), regenerated from the trained checkpoints.

Usage (from the project root):
    python scripts/build_per_scenario_results.py

What it does
  * Re-creates every forecast ensemble of the paper exactly as scripts/pa1_eval.py does
    (same checkpoints, same sampling seeds 1000+seed, same bootstrap seed 4242, K = 128).
  * Scores every method on every scenario separately (Eqs. (17)-(19) of the paper).
  * Checks that the mean over scenarios reproduces outputs/PA1_final/eval_{test,val}.json
    (relative difference below 1e-5; float32 rounding only),
    i.e. the numbers printed in Tables 3-5.
Outputs (under results/):
  per_scenario_{test,val}.csv        one row per method x seed x scenario
  e18_parameters.csv                 validation-fitted centre shift and radius factors (Eq. 19)
  predicted_ensembles/test/*.npz     the K = 128 forecast trajectories of each method and seed on the test split
  predicted_ensembles/val/*.npz      their endpoints on the validation split (used to fit Eq. 19)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = (0.5, 0.8, 0.95)
# directory name in outputs/PA1_final -> (label used in the paper, stages reported)
MODELS = {
    "B3_deterministic": ("B3 Deterministic Transformer", [1]),
    "EA_lcebm": ("L-CEBM", [1, 2]),
    "EB_gaussian": ("Gaussian latent", [1, 2]),
    "EC_dispersion_only": ("Dispersion head only", [2]),
    "ED_losses_only": ("Containment losses only", [2]),
    "EE_nophysics": ("No physics baseline", [1, 2]),
}
SEEDS = ("seed42", "seed43", "seed44")


def per_scenario(pred: np.ndarray, ref: np.ndarray) -> dict[str, np.ndarray]:
    """pred [N,K,T,2], ref [N,M,T,2] in km -> one value per scenario (length-N arrays). Same formulas as pa1_eval.metrics."""
    mean = ref.mean(1)
    d = np.linalg.norm(pred - mean[:, None], axis=-1)  # [N,K,T]
    out = {
        "minADE_km": d.mean(-1).min(1),
        "minFDE_km": d[..., -1].min(1),
        "ADE_km": d.mean((1, 2)),
        "FDE_km": d[..., -1].mean(1),
    }
    pe, re = pred[:, :, -1], ref[:, :, -1]
    c = pe.mean(1)
    out["pred_centroid_e_km"], out["pred_centroid_n_km"] = c[:, 0], c[:, 1]
    out["centroid_offset_km"] = np.linalg.norm(c - re.mean(1), axis=-1)
    cross = np.linalg.norm(pe[:, :, None] - re[:, None], axis=-1).mean((1, 2))
    ss = np.linalg.norm(pe[:, :, None] - pe[:, None], axis=-1).mean((1, 2))
    rr = np.linalg.norm(re[:, :, None] - re[:, None], axis=-1).mean((1, 2))
    out["ED_T_km"] = 2 * cross - ss - rr
    out["D_NN_km"] = np.linalg.norm(pe[:, :, None] - re[:, None], axis=-1).min(2).mean(1)
    r_pred = np.linalg.norm(pe - c[:, None], axis=-1)
    d_ref = np.linalg.norm(re - c[:, None], axis=-1)
    for lv in LEVELS:
        r = np.quantile(r_pred, lv, axis=1)
        tag = int(lv * 100)
        out[f"r{tag}_km"] = r
        out[f"members_in_{tag}"] = (d_ref <= r[:, None]).sum(1)
        out[f"POC{tag}"] = (d_ref <= r[:, None]).mean(1)
        out[f"A{tag}_km2"] = np.pi * r ** 2
    return out


def per_scenario_e18(pred: np.ndarray, ref: np.ndarray, prm: dict[str, float]) -> dict[str, np.ndarray]:
    pe, re = pred[:, :, -1], ref[:, :, -1]
    c = pe.mean(1)
    c2 = c + np.array([prm["shift_e_km"], prm["shift_n_km"]])
    r_pred = np.linalg.norm(pe - c[:, None], axis=-1)
    d_ref = np.linalg.norm(re - c2[:, None], axis=-1)
    out = {"E18_centroid_offset_km": np.linalg.norm(c2 - re.mean(1), axis=-1)}
    for lv in (0.8, 0.95):
        tag = int(lv * 100)
        r = prm[f"kappa{tag}"] * np.quantile(r_pred, lv, axis=1)
        out[f"E18_POC{tag}"] = (d_ref <= r[:, None]).mean(1)
        out[f"E18_A{tag}_km2"] = np.pi * r ** 2
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=128)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = root / "results"
    code_root, inputs, final, orig = root, root / "data/opendrift_v2", root / "outputs/PA1_final", root / "outputs/PA1_final"
    sys.path.insert(0, str(code_root))
    spec = importlib.util.spec_from_file_location("pa1_eval", code_root / "scripts/pa1_eval.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    import torch  # noqa: F401  (pa1_eval imports it too)

    def load_split(s: str) -> dict[str, np.ndarray]:
        d = np.load(inputs / f"{s}.npz", allow_pickle=False)
        return {key: d[key] for key in d.files}

    data = {s: load_split(s) for s in ("train", "val", "test")}
    ref = {s: data[s]["reference_trajectories"] for s in ("val", "test")}
    T = ref["test"].shape[2]
    k = args.k

    # ---- every ensemble, built exactly as in pa1_eval.main -------------------------------------------
    ens: dict[tuple[str, int, str], dict[str, np.ndarray]] = {}  # (method dir, stage, seed) -> {split: pred}
    tr = data["train"]
    res_b2 = tr["reference_trajectories"] - tr["leeway_baseline"][:, None]
    res_b1 = tr["reference_trajectories"] - ev.cv_extrapolation(tr["x_past"], T)[:, None]
    for s in ("val", "test"):
        ens.setdefault(("B2_leeway", 0, "-"), {})[s] = ev.bootstrap(data[s]["leeway_baseline"], res_b2, k, 4242)
        ens.setdefault(("B1_constant_velocity", 0, "-"), {})[s] = ev.bootstrap(ev.cv_extrapolation(data[s]["x_past"], T), res_b1, k, 4242)
    for mdir, (_, stages) in MODELS.items():
        for stage in stages:
            for seed in SEEDS:
                sd = final / mdir / seed / f"stage{stage}"
                sseed = 1000 + int(seed[4:])
                if mdir.startswith("B3"):
                    tr_pt = ev.model_samples(sd, tr, 1, seed=sseed)[:, 0]
                    res = tr["reference_trajectories"] - tr_pt[:, None]
                    f = lambda d, sd=sd, sseed=sseed, res=res: ev.bootstrap(ev.model_samples(sd, d, 1, seed=sseed)[:, 0], res, k, 4242)
                else:
                    f = lambda d, sd=sd, sseed=sseed: ev.model_samples(sd, d, k, seed=sseed)
                ens[(mdir, stage, seed)] = {"test": f(data["test"]), "val": f(data["val"])}
                print("sampled", mdir, stage, seed, flush=True)

    # ---- per-scenario scores --------------------------------------------------------------------------
    label = {"B2_leeway": "B2 Leeway baseline", "B1_constant_velocity": "B1 Constant velocity",
             **{m: v[0] for m, v in MODELS.items()}}
    rows = {"test": [], "val": []}
    e18_rows = []
    (out / "predicted_ensembles/test").mkdir(parents=True, exist_ok=True)
    (out / "predicted_ensembles/val").mkdir(parents=True, exist_ok=True)
    for (mdir, stage, seed), p in ens.items():
        prm = ev.fit_e18(p["val"], ref["val"])
        e18_rows.append({"method": label[mdir], "method_dir": mdir, "stage": stage or "", "seed": seed, **prm})
        for s in ("test", "val"):
            m = per_scenario(p[s], ref[s])
            m.update(per_scenario_e18(p[s], ref[s], prm))
            for i, cid in enumerate(data[s]["case_ids"]):
                rows[s].append({"split": s, "scenario_index": i, "case_id": str(cid), "method": label[mdir],
                                "method_dir": mdir, "stage": stage or "", "seed": seed,
                                **{key: float(v[i]) for key, v in m.items()}})
        tag = f"{mdir}{'_stage' + str(stage) if stage else ''}{'_' + seed if seed != '-' else ''}"
        np.savez_compressed(out / f"predicted_ensembles/test/{tag}.npz",
                            trajectories_km=p["test"].astype(np.float32), case_ids=data["test"]["case_ids"])
        np.savez_compressed(out / f"predicted_ensembles/val/{tag}_endpoints.npz",
                            endpoints_km=p["val"][:, :, -1].astype(np.float32), case_ids=data["val"]["case_ids"])
    # reference ensemble scored against itself (the "floor" row of Table 3)
    for s in ("test", "val"):
        m = per_scenario(ref[s], ref[s])
        for i, cid in enumerate(data[s]["case_ids"]):
            r = {key: float(v[i]) for key, v in m.items()}
            r["minADE_km"] = r["minFDE_km"] = float("nan")
            rows[s].append({"split": s, "scenario_index": i, "case_id": str(cid), "method": "Reference ensemble",
                            "method_dir": "reference", "stage": "", "seed": "-", **r})
    for s in ("test", "val"):
        pd.DataFrame(rows[s]).to_csv(out / f"per_scenario_{s}.csv", index=False, float_format="%.6f")
    pd.DataFrame(e18_rows).to_csv(out / "e18_parameters.csv", index=False, float_format="%.6f")

    # ---- check against the JSON from which the paper's tables were generated ------------------------
    worst = 0.0
    for s in ("test", "val"):
        J = json.loads((orig / f"eval_{s}.json").read_text())
        df = pd.DataFrame(rows[s])
        for name, r in J.items():
            if name.startswith("Reference"):
                sub, per_seed = df[df.method_dir == "reference"], None
            elif name.startswith("B2"):
                sub, per_seed = df[df.method_dir == "B2_leeway"], None
            elif name.startswith("B1"):
                sub, per_seed = df[df.method_dir == "B1_constant_velocity"], None
            else:
                mdir, st = name.split(" stage")
                sub, per_seed = df[(df.method_dir == mdir) & (df.stage == int(st))], r["seeds"]
            if per_seed is None:
                checks = [(sub, r["mean"])]
            else:
                checks = [(sub[sub.seed == sd], v) for sd, v in per_seed.items()]
            for part, v in checks:
                for key, val in v.items():
                    if key not in part.columns or "@K16" in key or val != val:
                        continue
                    # relative difference: areas reach ~1000 km2 and are float32, so compare relatively
                    worst = max(worst, abs(part[key].mean() - val) / max(abs(val), 1.0))
    print(f"largest relative difference to eval_*.json (mean over scenarios): {worst:.2e}")
    if worst > 1e-5:
        raise SystemExit("MISMATCH with outputs/PA1_final/eval_*.json")


if __name__ == "__main__":
    main()
