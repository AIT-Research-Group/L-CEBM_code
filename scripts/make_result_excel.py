"""One Excel workbook per test scenario (results/result/Test_scenario_<i>.xlsx), Arial throughout.

Usage (from the project root, after build_per_scenario_results.py and export_scenarios.py):
    python scripts/make_result_excel.py
Sheets: Scenario (what the scenario is), Results (every method of Tables 3-5, mean and std over seeds 42-44),
Endpoints (32 reference members and the 128 L-CEBM stage-2 forecasts of each seed after 21 h, km).
The mean of the Results sheets over the nine scenarios gives Tables 3 and 5.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

ROWS = [("reference", 0, "Reference (OpenDrift)"), ("B1_constant_velocity", 0, "B1 Constant velocity"),
        ("B2_leeway", 0, "B2 Leeway"), ("B3_deterministic", 1, "B3 Deterministic Transformer"),
        ("EB_gaussian", 2, "Gaussian latent"), ("EA_lcebm", 1, "L-CEBM stage 1"), ("EA_lcebm", 2, "L-CEBM stage 2"),
        ("EC_dispersion_only", 2, "Dispersion head only"), ("ED_losses_only", 2, "Containment losses only"),
        ("EE_nophysics", 2, "No physics")]
COLS = [("centroid_offset_km", "Offset_km", 2), ("ED_T_km", "ED_T_km", 2), ("POC80", "POC80", 2), ("POC95", "POC95", 2),
        ("A80_km2", "A80_km2", 0), ("A95_km2", "A95_km2", 0)]
CLASS = {"PIW-1": "Person in water (PIW-1)", "LIFE-RAFT-DB-10": "Life raft (LIFE-RAFT-DB-10)",
         "FISHING-VESSEL-DB": "Fishing vessel (FISHING-VESSEL-DB)"}
NOTES = ["Offset_km: distance between predicted and reference centroids (smaller is better).",
         "ED_T_km: endpoint energy distance to the reference ensemble (smaller is better).",
         "POC80, POC95: fraction of the 32 reference members inside the 80 % / 95 % region (best close to the Reference row).",
         "A80_km2, A95_km2: area of the 80 % / 95 % region (best close to the Reference row).",
         "Columns *_std: standard deviation over training seeds 42, 43, 44 (blank: method is not trained).",
         "Source: per-scenario evaluation regenerated from the trained checkpoints; mean over the nine test scenarios equals Table 3."]
FONT, BOLD = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)


def write_sheet(ws, df: pd.DataFrame, fmts: dict[str, str]) -> None:
    ws.append(list(df.columns))
    for row in df.itertuples(index=False):
        ws.append([None if (isinstance(v, float) and v != v) or v == "" else v for v in row])
    for c in ws[1]:
        c.font, c.fill = BOLD, PatternFill("solid", fgColor="D9E1F2")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = Border(bottom=Side(style="thin", color="999999"))
    for r in ws.iter_rows(min_row=2):
        for c in r:
            c.font = FONT
            fmt = fmts.get(ws.cell(1, c.column).value)
            if fmt:
                c.number_format = fmt
    for i, col in enumerate(df.columns, 1):
        w = max([len(str(col))] + [len(str(v)) for v in df[col].head(50)])
        ws.column_dimensions[ws.cell(1, i).column_letter].width = min(max(10, w + 2), 34)
    ws.freeze_panes = "B2"


def arial_everywhere(path: Path) -> None:
    """Make Arial the default and theme font too, so empty or newly typed cells are Arial as well."""
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for it in zin.infolist():
            data = zin.read(it.filename)
            if it.filename == "xl/styles.xml":
                s = re.sub(r'<name val="[^"]+"\s*/>', '<name val="Arial"/>', data.decode())
                data = re.sub(r'<scheme val="[^"]+"\s*/>', "", s).encode()
            elif it.filename == "xl/theme/theme1.xml":
                data = re.sub(r'(<a:(?:major|minor)Font>\s*<a:latin typeface=")[^"]+"', r'\1Arial"', data.decode()).encode()
            zout.writestr(it, data)
    tmp.replace(path)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    res = root / "results"
    out = res / "result"
    out.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(res / "per_scenario_test.csv")
    t["stage"] = t.stage.fillna(0).astype(int)
    idx = pd.read_csv(res / "scenario_index.csv")
    ref = np.load(root / "data/opendrift_v2/test.npz")["reference_trajectories"][:, :, -1]
    te = idx[idx.split == "test"].sort_values("scenario_index_in_split")
    for _, sc in te.iterrows():
        i = int(sc.scenario_index_in_split)
        sub = t[t.scenario_index == i]
        r0 = sub[sub.method_dir == "reference"].iloc[0]
        info = {"Test scenario": i, "Case": sc.case_id, "Object": CLASS[sc.leeway_class],
                "Release time (UTC)": sc.release_time_utc, "Release lon (deg E)": round(sc.release_lon_deg, 3),
                "Release lat (deg N)": round(sc.release_lat_deg, 3), "Forecast": "21 h (after 3 h observed)",
                "Drift in 21 h (km)": round(sc.ref_centroid_drift_km, 1), "Reference members": 32,
                "Reference A80 (km2)": round(r0.A80_km2), "Reference A95 (km2)": round(r0.A95_km2)}
        rows = []
        for md, st, lab in ROWS:
            s = sub[(sub.method_dir == md) & ((sub.stage == st) if st else True)]
            seeded = md not in ("reference", "B1_constant_velocity", "B2_leeway")
            rec = {"Method": lab}
            for c, h, nd in COLS:
                v = s[c].astype(float)
                rec[h] = round(v.mean(), nd)
                rec[h + "_std"] = round(v.std(ddof=0), nd) if seeded else ""
            rows.append(rec)
        ep = [pd.DataFrame({"Source": "Reference (OpenDrift)", "Seed": "-", "Point": range(ref.shape[1]),
                            "East (km)": ref[i, :, 0].astype(float), "North (km)": ref[i, :, 1].astype(float)})]
        for seed in ("seed42", "seed43", "seed44"):
            e = np.load(res / f"predicted_ensembles/test/EA_lcebm_stage2_{seed}.npz")["trajectories_km"][i, :, -1]
            ep.append(pd.DataFrame({"Source": "L-CEBM stage 2", "Seed": seed[4:], "Point": range(len(e)),
                                    "East (km)": e[:, 0].astype(float), "North (km)": e[:, 1].astype(float)}))
        wb = Workbook()
        ws = wb.active
        ws.title = "Scenario"
        write_sheet(ws, pd.DataFrame({"Item": list(info), "Value": list(info.values())}), {})
        ws2 = wb.create_sheet("Results")
        R = pd.DataFrame(rows)
        write_sheet(ws2, R, {c: ("0" if c.startswith("A") else "0.00") for c in R.columns if c != "Method"})
        for k, text in enumerate(NOTES):
            ws2.cell(len(R) + 3 + k, 1, text).font = Font(name="Arial", size=9, italic=True)
        write_sheet(wb.create_sheet("Endpoints"), pd.concat(ep).round(3), {"East (km)": "0.000", "North (km)": "0.000"})
        wb._named_styles["Normal"].font = Font(name="Arial", size=10)
        path = out / f"Test_scenario_{i}.xlsx"
        wb.save(path)
        arial_everywhere(path)
    print("written:", sorted(p.name for p in out.glob("*.xlsx")))


if __name__ == "__main__":
    main()
