"""Weighted loss shares (lambda_i * L_i / L) from a run's history.json and resolved_config.json (gate G2, Table 2)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TERMS = {  # history key -> config weight key (default)
    "loss_plan": ("lambda_plan", 1.0), "loss_pred": ("lambda_pred", 1.0), "loss_pred_pos": ("lambda_rec", 0.2),
    "loss_bestk_ensemble": ("lambda_bestk", 0.0), "loss_energy_distance": ("lambda_energy_distance", 0.0),
    "loss_kl": ("lambda_kl", 0.01), "loss_ebm": ("lambda_ebm", 0.1), "loss_soft_poc": ("lambda_soft_poc", 0.0),
    "loss_cover_radius": ("lambda_cover_radius", 0.0), "loss_mmd": ("lambda_mmd", 0.0), "loss_density": ("lambda_density", 0.0),
    "loss_phys": ("lambda_phys", 0.1), "loss_map": ("lambda_map", 0.05), "loss_sar_calib": ("lambda_calib", 0.0), "loss_area": ("lambda_area", 0.0),
}


def shares(stage_dir: Path, epoch: int | None = None) -> dict:
    h = json.loads((stage_dir / "history.json").read_text())
    cfg = json.loads((stage_dir / "resolved_config.json").read_text())
    w = cfg["loss"]
    e = (epoch - 1) if epoch else min(range(len(h["val_selection_score"])), key=lambda i: h["val_selection_score"][i])
    rows = {}
    for key, (wk, default) in TERMS.items():
        lam = float(w.get(wk, default))
        raw = h.get("val_" + key, [0.0])[e]
        rows[key] = {"lambda": lam, "raw": raw, "weighted": lam * raw}
    tot = sum(abs(r["weighted"]) for r in rows.values()) or 1.0
    for r in rows.values():
        r["share"] = abs(r["weighted"]) / tot
    return {"epoch": e + 1, "terms": rows, "energy_pos": h.get("val_energy_pos_mean", [None])[e], "energy_neg": h.get("val_energy_neg_mean", [None])[e]}


if __name__ == "__main__":
    res = shares(Path(sys.argv[1]))
    print("epoch", res["epoch"], "E+", res["energy_pos"], "E-", res["energy_neg"])
    for k, r in sorted(res["terms"].items(), key=lambda kv: -kv[1]["share"]):
        if r["lambda"]:
            print(f"{k:24s} lam={r['lambda']:<6g} raw={r['raw']:<12.4g} share={r['share']:.3f}")
