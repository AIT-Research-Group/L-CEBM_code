"""WP4 figures for the paper, drawn from the final run (PA1_OUT) on one split.

  PA1_OUT=outputs/PA1_final python scripts/pa1_figures.py --split test
Writes <PA1_OUT>/figures/Figure_2.png ... Figure_5.png:
  2  validation endpoint-energy-distance during training (L-CEBM and Gaussian latent, 3 seeds)
  3  trajectories of two scenarios: reference members, leeway track, stage-1 and stage-2 samples
  4  containment against area (POC_l vs A_l for l = 0.30 ... 0.99), all methods + reference
  5  endpoint density (KDE, Scott bandwidth from the reference) of one scenario: reference vs stage 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pa1_eval as ev  # noqa: E402

OUT_DIR = ev.OUT_DIR
# Categorical slots 1-5 of the validated reference palette (fixed order; identity also carried by labels/markers).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 2, "savefig.dpi": 300})


def fig_training(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    finals = []
    for exp, col, lab in (("EA_lcebm", BLUE, "L-CEBM"), ("EB_gaussian", ORANGE, "Gaussian latent")):
        curves = []
        for sd in sorted((OUT_DIR / exp).glob("seed*")):
            h1 = json.loads((sd / "stage1/history.json").read_text())["val_loss_energy_distance"]
            h2 = json.loads((sd / "stage2/history.json").read_text())["val_loss_energy_distance"]
            curves.append(np.array(h1 + h2))
        n = min(len(c) for c in curves)
        arr = np.stack([c[:n] for c in curves])
        x = np.arange(1, n + 1)
        ax.fill_between(x, arr.min(0), arr.max(0), color=col, alpha=0.15, linewidth=0)
        ax.plot(x, arr.mean(0), color=col, lw=0.9, label=lab)
        finals.append((x[-1], float(arr.mean(0)[-1]), float(arr[:, -1].min()), float(arr[:, -1].max()), col, lab))
        n1 = len(json.loads((sorted((OUT_DIR / exp).glob("seed*"))[0] / "stage1/history.json").read_text())["val_loss_energy_distance"])
    # final-epoch value of each curve (mean over seeds, range in brackets): boxed note inside the axes, arrow to the line end
    finals.sort(key=lambda f: -f[1])  # higher curve first -> note above, lower curve -> note below
    ax.set_ylim(2.4, None)
    note_pos = [(140, 13.0), (140, 3.15)]
    for (xe, m, lo, hi, col, lab), (tx, ty) in zip(finals, note_pos):
        ax.plot([xe], [m], marker="o", color=col, markersize=3.2, mec="white", mew=0.6, zorder=5)
        ax.annotate(f"{m:.2f} km\n[{lo:.2f}\u2013{hi:.2f}]", xy=(xe, m), xytext=(tx, ty),
                    textcoords="data", fontsize=5.8, color=col, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, lw=0.6),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=0.7, shrinkA=0, shrinkB=2,
                                    connectionstyle="arc3,rad=0.0"), zorder=6)
    ax.set_xlim(-5, xe + 6)
    ax.axvline(n1 + 0.5, color=INK2, linestyle=":", linewidth=0.8)
    ax.text(n1 + 2, 0.97, "stage 2 →", color=INK2, fontsize=7, va="top", transform=ax.get_xaxis_transform())
    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"Validation $\mathcal{L}_{\mathrm{ED}}$ (km)")
    ax.set_yscale("log")
    ax.legend(loc="upper left", bbox_to_anchor=(0.20, 1.0), fontsize=6.5, handlelength=1.2, borderaxespad=0.4)
    for sp in ax.spines.values():  # full frame
        sp.set_visible(True)
        sp.set_color(INK2)
        sp.set_linewidth(0.8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def circle(ax, c, r, **kw):
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(c[0] + r * np.cos(t), c[1] + r * np.sin(t), **kw)


def fig_trajectories(path: Path, data, s1, s2, scen: list[int]) -> None:
    ref = data["reference_trajectories"]
    fig, axes = plt.subplots(len(scen), 2, figsize=(6.8, 3.1 * len(scen)), squeeze=False)
    for row, i in enumerate(scen):
        for col, (pred, name, colr) in enumerate(((s1, "Stage 1", BLUE), (s2, "Stage 2", ORANGE))):
            ax = axes[row, col]
            for m in range(ref.shape[1]):
                ax.plot(ref[i, m, :, 0], ref[i, m, :, 1], color="#b3b3b3", linewidth=0.6, zorder=1)
            for j in range(min(32, pred.shape[1])):
                ax.plot(pred[i, j, :, 0], pred[i, j, :, 1], color=colr, linewidth=0.6, alpha=0.55, zorder=2)
            ax.plot(data["leeway_baseline"][i, :, 0], data["leeway_baseline"][i, :, 1], color=INK, linestyle="--",
                    linewidth=1.2, zorder=3, label="Leeway track (2)")
            pe = pred[i, :, -1]
            c = pe.mean(0)
            r = np.linalg.norm(pe - c, axis=-1)
            for lv, ls in ((0.8, "-"), (0.95, "--")):
                circle(ax, c, np.quantile(r, lv), color=colr, linestyle=ls, linewidth=1.2, zorder=4)
            rc = ref[i, :, -1].mean(0)
            ax.plot(*rc, marker="+", color=INK, markersize=9, mew=1.6, linestyle="none", zorder=5, label="Reference centroid")
            ax.plot(*c, marker="x", color=colr, markersize=8, mew=1.6, linestyle="none", zorder=5, label="Predicted centroid")
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_title(f"Scenario {i}, {name.lower()}", fontsize=8)
            ax.set_xlabel("Easting (km)")
            ax.set_ylabel("Northing (km)")
    handles = [plt.Line2D([], [], color="#b3b3b3", linewidth=1), plt.Line2D([], [], color=BLUE, linewidth=1),
               plt.Line2D([], [], color=ORANGE, linewidth=1), plt.Line2D([], [], color=INK, linestyle="--", linewidth=1.2),
               plt.Line2D([], [], color=INK2, linewidth=1.2), plt.Line2D([], [], color=INK2, linestyle="--", linewidth=1.2),
               plt.Line2D([], [], marker="+", color=INK, linestyle="none", markersize=8, mew=1.6),
               plt.Line2D([], [], marker="x", color=INK2, linestyle="none", markersize=7, mew=1.6)]
    labels = ["Reference members", "Stage-1 samples", "Stage-2 samples", "Leeway track, Eq. (3)", "80 % region",
              "95 % region", "Reference centroid", "Predicted centroid"]
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7)
    fig.savefig(path)
    plt.close(fig)


def poc_area_curve(pred, ref, levels):
    pe, re = pred[:, :, -1], ref[:, :, -1]
    c = pe.mean(1)
    r_pred = np.linalg.norm(pe - c[:, None], axis=-1)
    d_ref = np.linalg.norm(re - c[:, None], axis=-1)
    poc, area = [], []
    for lv in levels:
        r = np.quantile(r_pred, lv, axis=1)
        poc.append((d_ref <= r[:, None]).mean())
        area.append((np.pi * r ** 2).mean())
    return np.array(area), np.array(poc)


def fig_poc_area(path: Path, curves: dict[str, tuple], notes: dict[float, tuple[float, float]] | None = None) -> None:
    """Containment against area; boxed notes mark L-CEBM stage 2 at the 80 and 95 % levels."""
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    styles = {"Reference ensemble": (INK, "-", None), "B2 Leeway": (YELLOW, "-", "s"), "B3 Deterministic": (MAGENTA, "-", "D"),
              "Gaussian latent s2": (AQUA, "-", "^"), "L-CEBM stage 1": (BLUE, "--", "o"), "L-CEBM stage 2": (ORANGE, "-", "o")}
    for name, (a, p) in curves.items():
        col, ls, mk = styles[name]
        ax.plot(a, p, color=col, linestyle=ls, linewidth=0.6 if name != "Reference ensemble" else 0.55, label=name,
                zorder=4 if name == "L-CEBM stage 2" else 3)
    if notes:
        pos = {0.80: (95, 0.95), 0.95: (330, 1.035)}
        for lv, (A, P) in sorted(notes.items()):
            ax.plot([A], [P], marker="o", color=ORANGE, markersize=3.6, mec="white", mew=0.6, zorder=6)
            ax.annotate(f"$\\ell$ = {lv:.2f}: {P:.2f}, {A:.0f} km$^2$", xy=(A, P), xytext=pos[lv], textcoords="data",
                        fontsize=5.8, color=ORANGE, fontweight="bold", ha="left", va="center",
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=ORANGE, lw=0.6),
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=0.7, shrinkA=0, shrinkB=2), zorder=7)
    ax.set_ylim(0.15, 1.09)
    ax.set_xlabel(r"Mean region area $A_\ell$ (km$^2$)")
    ax.set_ylabel(r"Containment POC$_\ell$")
    ax.legend(loc="lower right", fontsize=6.2, handlelength=1.6, borderaxespad=0.4)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(INK2)
        sp.set_linewidth(0.8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def kde(points, grid_x, grid_y, bw):
    gx, gy = np.meshgrid(grid_x, grid_y)
    d2 = (gx[..., None] - points[:, 0]) ** 2 + (gy[..., None] - points[:, 1]) ** 2
    z = np.exp(-0.5 * d2 / bw ** 2).sum(-1)
    return z / z.sum()


def hdr_levels(z, fracs):
    flat = np.sort(z.ravel())[::-1]
    cum = np.cumsum(flat)
    return sorted(flat[np.searchsorted(cum, f)] for f in fracs)


def fig_kde(path: Path, data, s2, i: int) -> dict:
    """Endpoint density in the style of the v10 figure: reference (grey) above stage 2 (green), HDR contours 50/80/95 %."""
    import matplotlib.font_manager as fm
    import matplotlib.patheffects as pe_
    serif = "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-regular.otf"
    fam = "serif"
    if Path(serif).exists():
        fm.fontManager.addfont(serif)
        fam = fm.FontProperties(fname=serif).get_name()
    ref = data["reference_trajectories"][i, :, -1]
    pe = s2[i, :, -1]
    n, d = ref.shape
    bw = float(np.sqrt(ref.var(0).mean())) * n ** (-1.0 / (d + 4))  # Scott's rule from the reference; shared by both panels
    rc_, pc_ = ref.mean(0), pe.mean(0)
    allp = np.vstack([ref, pe])
    lo, hi = allp.min(0) - 2.2 * bw, allp.max(0) + 2.2 * bw
    gx, gy = np.linspace(lo[0], hi[0], 160), np.linspace(lo[1], hi[1], 160)
    lev_col = {0.95: "#d62728", 0.80: "#ff7f0e", 0.50: "#3778bf"}
    with plt.rc_context({"font.family": fam, "axes.grid": False, "axes.spines.top": True, "axes.spines.right": True,
                         "axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black", "font.size": 8}):
        fig, axes = plt.subplots(2, 1, figsize=(3.3, 6.9), sharex=True)
        panels = ((axes[0], ref, "Greys", f"OpenDrift reference ({n} members)"),
                  (axes[1], pe, "Greens", f"L-CEBM stage 2 ({pe.shape[0]} samples)"))
        for ax, pts, cmap, title in panels:
            z = kde(pts, gx, gy, bw)
            ax.contourf(gx, gy, z, levels=np.linspace(0, z.max(), 16), cmap=cmap, alpha=0.95)
            levels = hdr_levels(z, (0.95, 0.80, 0.50))  # ascending density = 95, 80, 50 %
            cs = ax.contour(gx, gy, z, levels=levels, colors=[lev_col[0.95], lev_col[0.80], lev_col[0.50]], linewidths=1.0)
            labels = dict(zip(cs.levels, ["95%", "80%", "50%"]))
            ax.clabel(cs, fmt=lambda v: labels.get(v, ""), fontsize=7, inline=True)
            ax.scatter(ref[:, 0], ref[:, 1], s=9, color="#333333", edgecolors="black", linewidths=0.3, alpha=0.75, zorder=4)
            outline = [pe_.withStroke(linewidth=3.2, foreground="white")]
            ax.plot(*rc_, marker="+", color="#1f5fa8", markersize=11, mew=1.8, linestyle="none", zorder=6,
                    path_effects=outline, label="Reference centroid")
            ax.plot(*pc_, marker="x", color="#a3301e", markersize=10, mew=1.8, linestyle="none", zorder=6,
                    path_effects=outline, label="Predicted centroid")
            ax.text(0.03, 0.97, f"Reference: ({rc_[0]:.2f}, {rc_[1]:.2f}) km\nPrediction: ({pc_[0]:.2f}, {pc_[1]:.2f}) km",
                    transform=ax.transAxes, va="top", ha="left", fontsize=6.5,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
            ax.set_title(title, fontsize=9, family="DejaVu Sans")
            ax.set_ylabel("Northing (km)")
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
            ax.set_aspect("equal", adjustable="box")
        axes[0].legend(loc="lower right", fontsize=6.5, frameon=True, framealpha=0.9)
        axes[1].set_xlabel("Easting (km)")
        off = float(np.linalg.norm(pc_ - rc_))
        fig.suptitle(f"Centroid offset: {off:.2f} km", fontsize=9)
        fig.tight_layout()
        fig.savefig(path, dpi=400)
        plt.close(fig)
    extent = ref.max(0) - ref.min(0)
    return {"scenario": i, "offset_km": off, "ref_extent_km": extent.tolist(), "ref_centroid": rc_.tolist(), "pred_centroid": pc_.tolist()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--unseal", action="store_true")
    ap.add_argument("--seed", default="seed42")
    ap.add_argument("--scenarios", default="0,4")
    args = ap.parse_args()
    if args.split == "test" and not args.unseal:
        raise SystemExit("Test split is sealed; pass --unseal only after the rules are fixed.")
    out = OUT_DIR / "figures"
    out.mkdir(parents=True, exist_ok=True)
    data, train = ev.load_split(args.split), ev.load_split("train")
    ref = data["reference_trajectories"]
    k, sseed = 128, 1000 + int(args.seed[4:])
    s1 = ev.model_samples(OUT_DIR / "EA_lcebm" / args.seed / "stage1", data, k, sseed)
    s2 = ev.model_samples(OUT_DIR / "EA_lcebm" / args.seed / "stage2", data, k, sseed)
    eb = ev.model_samples(OUT_DIR / "EB_gaussian" / args.seed / "stage2", data, k, sseed)
    b2 = ev.bootstrap(data["leeway_baseline"], train["reference_trajectories"] - train["leeway_baseline"][:, None], k, 4242)
    curves = {"Reference ensemble": None}
    levels = np.linspace(0.3, 0.99, 24)
    curves["Reference ensemble"] = poc_area_curve(ref, ref, levels)
    curves["B2 Leeway"] = poc_area_curve(b2, ref, levels)
    b3_dir = OUT_DIR / "B3_deterministic" / args.seed / "stage1"
    if b3_dir.exists():
        tr_pt = ev.model_samples(b3_dir, train, 1, sseed)[:, 0]
        b3 = ev.bootstrap(ev.model_samples(b3_dir, data, 1, sseed)[:, 0], train["reference_trajectories"] - tr_pt[:, None], k, 4242)
        curves["B3 Deterministic"] = poc_area_curve(b3, ref, levels)
    curves["Gaussian latent s2"] = poc_area_curve(eb, ref, levels)
    curves["L-CEBM stage 1"] = poc_area_curve(s1, ref, levels)
    curves["L-CEBM stage 2"] = poc_area_curve(s2, ref, levels)
    scen = [int(x) for x in args.scenarios.split(",")]
    fig_training(out / "Figure_2.png")
    fig_trajectories(out / "Figure_3.png", data, s1, s2, scen)
    na, npc = poc_area_curve(s2, ref, [0.80, 0.95])
    notes = {0.80: (float(na[0]), float(npc[0])), 0.95: (float(na[1]), float(npc[1]))}
    (out / "poc_area_curves.json").write_text(json.dumps({"curves": {k: [v[0].tolist(), v[1].tolist()] for k, v in curves.items()},
                                                          "notes": {str(k): v for k, v in notes.items()}}))
    fig_poc_area(out / "Figure_4.png", curves, notes)
    info = [fig_kde(out / f"Figure_{5 + k}.png", data, s2, sc) for k, sc in enumerate(scen[:2])]
    (out / "kde_scenarios.json").write_text(json.dumps(info, indent=2))
    print("figures ->", out)


if __name__ == "__main__":
    main()
