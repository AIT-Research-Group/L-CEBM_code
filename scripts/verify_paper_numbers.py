"""Rebuild Tables 3-5, the source data of Figs. 2-5 and the numbers quoted in the text of the L-CEBM paper (v20)
from the files of this package alone (no PyTorch needed), and compare them with the values printed in the paper.

Usage (from the project root):  python scripts/verify_paper_numbers.py
Reads results/ (written by build_per_scenario_results.py and export_scenarios.py), data/opendrift_v2 and the
training histories in outputs/PA1_final. Writes results/tables/*.csv, results/figure_data/*.csv and
results/VERIFICATION.md; exits with status 1 on any mismatch.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = ("seed42", "seed43", "seed44")
LEVELS_CURVE = np.linspace(0.3, 0.99, 24)  # as in scripts/pa1_figures.py

# ---------------------------------------------------------------- values printed in the paper (v20) ----------
# (method_dir, stage) -> row label in the paper
T3_ROWS = [("reference", 0, "Reference ensemble (floor)"), ("B1_constant_velocity", 0, "B1 Constant velocity"),
           ("B2_leeway", 0, "B2 Leeway baseline"), ("B3_deterministic", 1, "B3 Deterministic Transformer"),
           ("EB_gaussian", 2, "Gaussian latent"), ("EA_lcebm", 1, "L-CEBM stage 1"), ("EA_lcebm", 2, "L-CEBM stage 2")]
T3_COLS = [("minADE_km", 2), ("ADE_km", 2), ("FDE_km", 2), ("ED_T_km", 2), ("centroid_offset_km", 2), ("POC50", 2),
           ("POC80", 2), ("POC95", 2), ("A80_km2", 0), ("A95_km2", 0)]
T3_PAPER = {
    "Reference ensemble (floor)": "– 4.10 7.02 0.00 0.00 0.50 0.78 0.94 329 562",
    "B1 Constant velocity": "0.64 4.97 8.84 1.23 3.16 0.58 0.84 0.95 440 820",
    "B2 Leeway baseline": "0.46 4.58 7.85 0.46 1.23 0.57 0.84 0.95 387 786",
    "B3 Deterministic Transformer": "0.36±<0.01 4.52±<0.01 7.73±<0.01 0.36±<0.01 0.84±0.03 0.57±<0.01 0.84±<0.01 0.95±<0.01 385±1 772±1",
    "Gaussian latent": "0.20±0.05 3.90±0.13 7.14±0.30 0.29±0.07 0.96±0.26 0.52±0.05 0.86±0.03 0.95±0.01 386±34 710±46",
    "L-CEBM stage 1": "0.30±0.03 3.47±0.11 6.35±0.21 0.32±0.05 0.93±0.32 0.45±0.01 0.72±0.02 0.89±0.01 245±9 437±21",
    "L-CEBM stage 2": "0.36±0.06 3.76±0.06 7.09±0.16 0.24±0.01 0.64±0.11 0.54±0.01 0.82±0.02 0.93±0.01 319±18 587±50",
}
T4_ROWS = T3_ROWS[1:]
T4_COLS = [("E18_centroid_offset_km", 2), ("E18_POC80", 2), ("E18_POC95", 2), ("E18_A80_km2", 0), ("E18_A95_km2", 0),
           ("kappa80", 2), ("kappa95", 2)]
T4_PAPER = {
    "B1 Constant velocity": "3.26 0.90 0.98 572 1142 1.14 1.18",
    "B2 Leeway baseline": "1.45 0.90 0.97 503 1039 1.14 1.15",
    "B3 Deterministic Transformer": "0.85±0.03 0.90±0.01 0.98±0.01 533±3 997±10 1.18±<0.01 1.14±<0.01",
    "Gaussian latent": "0.75±0.07 0.88±0.01 0.97±<0.01 400±13 780±20 1.02±0.05 1.05±0.02",
    "L-CEBM stage 1": "0.78±0.24 0.86±<0.01 0.96±<0.01 374±2 810±17 1.24±0.02 1.36±0.03",
    "L-CEBM stage 2": "0.71±0.12 0.86±0.01 0.97±0.01 378±10 772±17 1.09±0.04 1.15±0.05",
}
T5_ROWS = [("EA_lcebm", 2, "L-CEBM"), ("EB_gaussian", 2, "Gaussian latent"), ("EC_dispersion_only", 2, "Dispersion head only"),
           ("ED_losses_only", 2, "Containment losses only"), ("EE_nophysics", 2, "No physics baseline")]
T5_COLS = [("centroid_offset_km", 2), ("ED_T_km", 2), ("POC80", 2), ("POC95", 2), ("A80_km2", 0), ("A95_km2", 0)]
T5_PAPER = {
    "L-CEBM": "0.64±0.11 0.24±0.01 0.82±0.02 0.93±0.01 319±18 587±50",
    "Gaussian latent": "0.96±0.26 0.29±0.07 0.86±0.03 0.95±0.01 386±34 710±46",
    "Dispersion head only": "0.71±0.13 0.29±0.01 0.68±0.02 0.87±0.01 223±6 412±22",
    "Containment losses only": "0.96±0.11 0.27±0.01 0.80±<0.01 0.92±<0.01 304±9 559±4",
    "No physics baseline": "1.63±0.39 0.52±0.15 0.80±0.03 0.93±<0.01 318±9 596±39",
}


def fmt(mean: float, std: float | None, nd: int) -> str:
    if mean != mean:
        return "–"
    m = f"{mean:.{nd}f}"
    if std is None:
        return m
    s = f"{std:.{nd}f}"
    return f"{m}±<0.01" if nd == 2 and float(s) == 0 else f"{m}±{s}"


def table(df: pd.DataFrame, e18: pd.DataFrame, rows, cols, paper: dict, name: str, out: Path, report: list) -> bool:
    ok, recs = True, []
    for mdir, stage, label in rows:
        sub = df[(df.method_dir == mdir) & ((df.stage.fillna(0).astype(int) == stage) if stage else True)]
        per_seed = sub.groupby("seed").mean(numeric_only=True)  # mean over the 9 scenarios, per seed
        if mdir not in ("reference", "B1_constant_velocity", "B2_leeway"):
            pk = e18[(e18.method_dir == mdir) & (e18.stage == stage)].set_index("seed")
        else:
            pk = e18[e18.method_dir == mdir].set_index("seed")
        per_seed = per_seed.join(pk[["kappa80", "kappa95"]], how="left") if len(pk) else per_seed
        seeded = len(per_seed) > 1
        cells, rec = [], {"row": label}
        for col, nd in cols:
            vals = per_seed[col].to_numpy(dtype=float)
            mean = float(vals.mean())
            std = float(vals.std()) if seeded else None  # population std over 3 seeds, as in pa1_eval.py
            cells.append(fmt(mean, std, nd))
            rec[col + "_mean"], rec[col + "_std"] = mean, (std if std is not None else np.nan)
        got, want = " ".join(cells), paper[label]
        rec["formatted"], rec["paper_v20"], rec["match"] = got, want, got == want
        ok &= got == want
        recs.append(rec)
        report.append(f"| {name} | {label} | `{got}` | `{want}` | {'yes' if got == want else '**NO**'} |")
    pd.DataFrame(recs).to_csv(out / f"{name.replace(' ', '_').lower()}.csv", index=False, float_format="%.6f")
    return ok


def poc_area_curve(pred_end: np.ndarray, ref_end: np.ndarray, levels) -> tuple[np.ndarray, np.ndarray]:
    c = pred_end.mean(1)
    r_pred = np.linalg.norm(pred_end - c[:, None], axis=-1)
    d_ref = np.linalg.norm(ref_end - c[:, None], axis=-1)
    area, poc = [], []
    for lv in levels:
        r = np.quantile(r_pred, lv, axis=1)
        poc.append((d_ref <= r[:, None]).mean())
        area.append((np.pi * r ** 2).mean())
    return np.array(area), np.array(poc)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    pkg = root / "results"
    tabs, figd = pkg / "tables", pkg / "figure_data"
    tabs.mkdir(exist_ok=True)
    figd.mkdir(exist_ok=True)
    test = pd.read_csv(pkg / "per_scenario_test.csv")
    val = pd.read_csv(pkg / "per_scenario_val.csv")
    e18 = pd.read_csv(pkg / "e18_parameters.csv")
    e18["stage"] = e18["stage"].fillna(0).astype(int)
    idx = pd.read_csv(pkg / "scenario_index.csv")
    inputs = {s: np.load(root / f"data/opendrift_v2/{s}.npz") for s in ("val", "test")}
    ref_end = inputs["test"]["reference_trajectories"][:, :, -1]
    ens = lambda tag: np.load(pkg / f"predicted_ensembles/test/{tag}.npz")["trajectories_km"]

    report = ["| Table | Row | Recomputed from per-scenario files | Printed in v20 | Match |", "|---|---|---|---|---|"]
    ok = table(test, e18, T3_ROWS, T3_COLS, T3_PAPER, "Table 3", tabs, report)
    ok &= table(test, e18, T4_ROWS, T4_COLS, T4_PAPER, "Table 4", tabs, report)
    ok &= table(test, e18, T5_ROWS, T5_COLS, T5_PAPER, "Table 5", tabs, report)

    # ------------------------------------------------------------------ numbers quoted in the text ---------------
    checks: list[tuple[str, str, float, str]] = []  # (where, statement, recomputed, printed)

    def add(where, what, value, printed, nd=2):
        checks.append((where, what, value, printed, f"{value:.{nd}f}" == printed))

    def m(df, mdir, stage, col):
        sub = df[(df.method_dir == mdir) & ((df.stage.fillna(0).astype(int) == stage) if stage else True)]
        return float(sub.groupby("seed")[col].mean().mean())

    lw = idx.groupby("split").leeway_end_to_ref_centroid_km.mean()
    add("4.1", "leeway track to reference centroid, train (km)", lw["train"], "3.4", 1)
    add("4.1", "leeway track to reference centroid, validation (km)", lw["val"], "3.8", 1)
    add("4.1", "leeway track to reference centroid, test (km)", lw["test"], "3.1", 1)
    add("4.1", "mean drift of the reference centroid in 21 h (km)", idx.ref_centroid_drift_km.mean(), "36", 0)
    sizes = "/".join(str(int((idx.split == s).sum())) for s in ("train", "val", "test"))
    checks.append(("4.1", f"split sizes train/val/test (recomputed {sizes})", float(len(idx)), "42/9/9", sizes == "42/9/9"))
    add("Abstract, 5.1", "L-CEBM stage 2 centroid offset (km)", m(test, "EA_lcebm", 2, "centroid_offset_km"), "0.64")
    add("Abstract, 4.3", "B2 leeway ensemble centroid offset (km)", m(test, "B2_leeway", 0, "centroid_offset_km"), "1.23")
    add("Abstract, 6", "L-CEBM stage 2 POC80", m(test, "EA_lcebm", 2, "POC80"), "0.82")
    add("Abstract, 6", "L-CEBM stage 2 POC95", m(test, "EA_lcebm", 2, "POC95"), "0.93")
    add("6", "reference POC80", m(test, "reference", 0, "POC80"), "0.78")
    add("6", "reference POC95", m(test, "reference", 0, "POC95"), "0.94")
    add("5.1", "L-CEBM stage 1 A80 smaller than reference by (fraction, 'about a quarter')",
        1 - m(test, "EA_lcebm", 1, "A80_km2") / m(test, "reference", 0, "A80_km2"), "0.26")
    add("5.3", "reference A80 on validation (km2)", m(val, "reference", 0, "A80_km2"), "471", 0)
    add("5.3", "reference A80 on test (km2)", m(test, "reference", 0, "A80_km2"), "329", 0)
    add("5.4", "validation offset, L-CEBM stage 2 (km)", m(val, "EA_lcebm", 2, "centroid_offset_km"), "1.01")
    add("5.4", "validation offset, Gaussian latent stage 2 (km)", m(val, "EB_gaussian", 2, "centroid_offset_km"), "1.06")
    add("5.4", "validation ED_T, L-CEBM stage 2 (km)", m(val, "EA_lcebm", 2, "ED_T_km"), "0.36")
    add("5.4", "validation ED_T, Gaussian latent stage 2 (km)", m(val, "EB_gaussian", 2, "ED_T_km"), "0.37")

    # per-scenario statements, seed 42, L-CEBM stage 2, test split (Section 5.2)
    s2 = test[(test.method_dir == "EA_lcebm") & (test.stage == 2) & (test.seed == "seed42")].set_index("scenario_index")
    add("5.2", "test scenario 0 centroid offset, seed 42 (km)", s2.loc[0, "centroid_offset_km"], "0.31")
    add("5.2", "test scenario 4 centroid offset, seed 42 (km)", s2.loc[4, "centroid_offset_km"], "0.62")
    add("5.2", "test scenario 1 centroid offset, seed 42 (km)", s2.loc[1, "centroid_offset_km"], "0.12")
    checks.append(("5.2", "scenario 1 has the smallest offset of the nine test scenarios (seed 42)",
                   float(s2.centroid_offset_km.idxmin()), "1", int(s2.centroid_offset_km.idxmin()) == 1))
    ext = inputs["test"]["reference_trajectories"][4, :, -1]
    ext = ext.max(0) - ext.min(0)
    add("5.2", "test scenario 4 reference cloud, east-west extent (km)", ext[0], "29", 0)
    add("5.2", "test scenario 4 reference cloud, north-south extent (km)", ext[1], "31", 0)
    # spread = RMS distance of the endpoints from their centroid (sqrt of the mean per-axis variance, the quantity
    # behind the Scott bandwidth of Fig. 3), predicted (seed 42, stage 2) over reference
    p42 = ens("EA_lcebm_stage2_seed42")[:, :, -1]
    rms = lambda x: np.sqrt(((x - x.mean(1, keepdims=True)) ** 2).sum(-1).mean(1))
    ratio = rms(p42) / rms(ref_end)
    pd.DataFrame({"scenario_index": range(len(ratio)), "case_id": inputs["test"]["case_ids"],
                  "rms_spread_pred_km": rms(p42), "rms_spread_ref_km": rms(ref_end), "ratio": ratio}
                 ).to_csv(figd / "fig3_spread_ratio_seed42_all_test_scenarios.csv", index=False, float_format="%.4f")
    for sc in (6, 7):
        add("5.2", f"test scenario {sc}: predicted / reference RMS endpoint spread, seed 42 ('about 30 % wider')", ratio[sc], "1.3", 1)

    # fixed-area containment, mean over seeds (Section 5.3) and Fig. 4 source data (seed 42)
    tags = {"Reference ensemble": None, "B2 Leeway": "B2_leeway", "B3 Deterministic": "B3_deterministic_stage1_{s}",
            "Gaussian latent": "EB_gaussian_stage2_{s}", "L-CEBM stage 1": "EA_lcebm_stage1_{s}",
            "L-CEBM stage 2": "EA_lcebm_stage2_{s}"}
    fixed, curves = {}, []
    for name, tag in tags.items():
        vals = {300: [], 500: []}
        for s in (SEEDS if tag and "{s}" in tag else ("-",)):
            pe = ref_end if tag is None else ens(tag.format(s=s))[:, :, -1]
            a, p = poc_area_curve(pe, ref_end, LEVELS_CURVE)
            for A in vals:
                vals[A].append(float(np.interp(A, a, p)))
            if s in ("seed42", "-"):
                curves += [{"method": name, "seed": s, "level": float(lv), "mean_area_km2": float(aa), "containment": float(pp)}
                           for lv, aa, pp in zip(LEVELS_CURVE, a, p)]
        fixed[name] = {A: float(np.mean(v)) for A, v in vals.items()}
    pd.DataFrame(curves).to_csv(figd / "fig4_containment_vs_area_seed42.csv", index=False, float_format="%.6f")
    pd.DataFrame([{"method": k, "containment_at_300km2": v[300], "containment_at_500km2": v[500]} for k, v in fixed.items()]
                 ).to_csv(figd / "fig4_containment_at_fixed_area_mean_over_seeds.csv", index=False, float_format="%.6f")
    add("5.3", "containment at 300 km2, reference", fixed["Reference ensemble"][300], "0.77")
    add("5.3", "containment at 300 km2, L-CEBM stage 2 (highest)", fixed["L-CEBM stage 2"][300], "0.81")
    add("5.3", "containment at 500 km2, B2 (lowest)", fixed["B2 Leeway"][500], "0.88")
    add("5.3", "containment at 500 km2, Gaussian latent (highest)", fixed["Gaussian latent"][500], "0.92")
    lo300, hi300 = min(v[300] for v in fixed.values()), max(v[300] for v in fixed.values())
    lo500, hi500 = min(v[500] for v in fixed.values()), max(v[500] for v in fixed.values())
    checks.append(("5.3", "range at 300 km2 runs from the reference to stage 2",
                   hi300 - lo300, "ref min, s2 max",
                   min(fixed, key=lambda k: fixed[k][300]) == "Reference ensemble" and max(fixed, key=lambda k: fixed[k][300]) == "L-CEBM stage 2"))
    checks.append(("5.3", "range at 500 km2 runs from B2 to the Gaussian latent",
                   hi500 - lo500, "B2 min, Gaussian max",
                   min(fixed, key=lambda k: fixed[k][500]) == "B2 Leeway" and max(fixed, key=lambda k: fixed[k][500]) == "Gaussian latent"))
    checks.append(("5.3", "containment at equal area differs by at most 0.04", max(hi300 - lo300, hi500 - lo500), "<= 0.04",
                   round(max(hi300 - lo300, hi500 - lo500), 2) <= 0.04))
    s2_42 = test[(test.method_dir == "EA_lcebm") & (test.stage == 2) & (test.seed == "seed42")]
    add("Fig. 4", "note l = 0.80: POC80, L-CEBM stage 2, seed 42", s2_42.POC80.mean(), "0.84")
    add("Fig. 4", "note l = 0.80: A80, seed 42 (km2)", s2_42.A80_km2.mean(), "341", 0)
    add("Fig. 4", "note l = 0.95: POC95, seed 42", s2_42.POC95.mean(), "0.94")
    add("Fig. 4", "note l = 0.95: A95, seed 42 (km2)", s2_42.A95_km2.mean(), "622", 0)

    # Fig. 2 and Fig. 3 source data (seed 42, test scenarios 0, 4 and 0, 4, 1)
    traj_rows, end_rows = [], []
    for stage in (1, 2):
        p = ens(f"EA_lcebm_stage{stage}_seed42")
        for sc in (0, 4):
            for j in range(32):
                traj_rows += [{"scenario_index": sc, "stage": stage, "sample": j, "step": t + 1,
                               "east_km": p[sc, j, t, 0], "north_km": p[sc, j, t, 1]} for t in range(p.shape[2])]
        if stage == 2:
            for sc in (0, 4, 1):
                end_rows += [{"scenario_index": sc, "source": "L-CEBM stage 2 (seed 42)", "id": j,
                              "east_km": p[sc, j, -1, 0], "north_km": p[sc, j, -1, 1]} for j in range(p.shape[1])]
    refT = inputs["test"]["reference_trajectories"]
    for sc in (0, 4, 1):
        end_rows += [{"scenario_index": sc, "source": "OpenDrift reference", "id": m_, "east_km": refT[sc, m_, -1, 0],
                      "north_km": refT[sc, m_, -1, 1]} for m_ in range(refT.shape[1])]
    pd.DataFrame(traj_rows).to_csv(figd / "fig2_samples_seed42_scenarios_0_4.csv", index=False, float_format="%.5f")
    pd.DataFrame(end_rows).to_csv(figd / "fig3_endpoints_seed42_scenarios_0_4_1.csv", index=False, float_format="%.5f")
    s12 = test[(test.method_dir == "EA_lcebm") & (test.seed == "seed42") & test.scenario_index.isin([0, 1, 4])]
    s12[["scenario_index", "case_id", "stage", "pred_centroid_e_km", "pred_centroid_n_km", "centroid_offset_km", "r80_km", "r95_km"]
        ].to_csv(figd / "fig2_fig3_regions_seed42.csv", index=False, float_format="%.5f")

    # Fig. 5 (training histories) and inference time
    tr_dir = root / "outputs/PA1_final"
    hist = []
    for exp, lab in (("EA_lcebm", "L-CEBM"), ("EB_gaussian", "Gaussian latent")):
        for s in SEEDS:
            h1 = json.loads((tr_dir / exp / s / "stage1/history.json").read_text())["val_loss_energy_distance"]
            h2 = json.loads((tr_dir / exp / s / "stage2/history.json").read_text())["val_loss_energy_distance"]
            hist += [{"method": lab, "seed": s, "epoch": e + 1, "stage": 1 if e < len(h1) else 2, "val_L_ED_km": v}
                     for e, v in enumerate(h1 + h2)]
    H = pd.DataFrame(hist)
    H.to_csv(figd / "fig5_validation_energy_distance.csv", index=False, float_format="%.6f")
    for lab, p100, pend, prange in (("L-CEBM", "6.03", "6.36", "5.91-6.89"), ("Gaussian latent", "5.78", "6.02", "5.28-6.80")):
        g = H[H.method == lab]
        add("5.4", f"{lab}: validation L_ED at epoch 100, mean of 3 seeds (km)", g[g.epoch == 100].val_L_ED_km.mean(), p100)
        last = g[g.epoch == g.epoch.max()].val_L_ED_km
        add("Fig. 5", f"{lab}: final validation L_ED, mean of 3 seeds (km)", last.mean(), pend)
        checks.append(("Fig. 5", f"{lab}: final value range over seeds (km)", float(last.max() - last.min()), prange,
                       f"{last.min():.2f}-{last.max():.2f}" == prange))
    tm = json.loads((tr_dir / "timing.json").read_text())
    add("5.4", "inference time, Gaussian latent, K = 128, 4 scenarios, 2 CPU cores (s)", tm["EB_gaussian_K128"], "0.06")
    add("5.4", "inference time, L-CEBM, K = 128, 4 scenarios, 2 CPU cores (s)", tm["EA_lcebm_K128"], "0.10")

    C = pd.DataFrame(checks, columns=["section", "statement", "recomputed", "printed_in_v20", "match"])
    C.to_csv(tabs / "text_numbers_check.csv", index=False, float_format="%.4f")
    ok &= bool(C.match.all())
    lines = ["# Verification against the paper (v20)", "",
             f"All tables and quoted numbers reproduced: **{'YES' if ok else 'NO'}**", "",
             "Tables 3-5 rebuilt from `per_scenario_test.csv` (mean over the nine test scenarios for each seed, "
             "then mean ± population standard deviation over seeds 42, 43, 44):", "", *report, "",
             "Numbers quoted in the text (rounded to the digits printed in the paper):", "",
             "| Section | Statement | Recomputed | Printed in v20 | Match |", "|---|---|---:|---|---|"]
    for r in C.itertuples():
        lines.append(f"| {r.section} | {r.statement} | {r.recomputed:.4f} | {r.printed_in_v20} | {'yes' if r.match else '**NO**'} |")
    (pkg / "VERIFICATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
