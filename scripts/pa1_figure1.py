"""Figure 1 of the paper as a 3D-map overview, drawn from the PA1 data and the final model.

  PA1_OUT=outputs/PA1_final python scripts/pa1_figure1.py --scenario 0
Writes <PA1_OUT>/figures/Figure_1.png
  (a) inputs on a 3D map: HYCOM surface current (sea surface, colour = speed, arrows), ERA5 10-m wind (upper layer),
      land from the HYCOM mask, observed track and the deterministic leeway track of Eq. (3)
  (b) Transformer encoder, Eq. (4)
  (c) L-CEBM mechanism, Eqs. (3), (6)-(9), (10)-(15)
  (d) forecast on a 3D map: reference members, stage-2 samples, endpoint density surface and 50/80/95 % contours
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.colors import LightSource, Normalize  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pa1_eval as ev  # noqa: E402
from pa1_figures import hdr_levels, kde  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SERIF = "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-regular.otf"
FAM = "serif"
if Path(SERIF).exists():
    fm.fontManager.addfont(SERIF)
    FAM = fm.FontProperties(fname=SERIF).get_name()
plt.rcParams.update({"font.family": FAM, "mathtext.fontset": "cm", "font.size": 8})

BOX_BLUE, BOX_PINK, BOX_WHITE, STAGE2 = "#bcdcf5", "#efd9f2", "#ffffff", "#e8a33d"
FRAME = {"a": "#d62728", "b": "#7f7f7f", "c": "#e8761f", "d": "#111111"}
LEV_COL = {0.95: "#d62728", 0.80: "#ff7f0e", 0.50: "#3778bf"}


def enu_to_lonlat(xy: np.ndarray, lon0: float, lat0: float) -> tuple[np.ndarray, np.ndarray]:
    lon = lon0 + xy[..., 0] / (111.320 * np.cos(np.deg2rad(lat0)))
    lat = lat0 + xy[..., 1] / 110.574
    return lon, lat


def load_forcing(t0: np.datetime64):
    cur = xr.open_dataset(ROOT / "data/forcing/current.nc").isel(depth=0)
    wind = xr.open_dataset(ROOT / "data/forcing/wind.nc")
    wind = wind.squeeze(drop=True)
    if "valid_time" in wind.dims:
        wind = wind.rename({"valid_time": "time"})
    wind = wind.rename({k: v for k, v in (("latitude", "lat"), ("longitude", "lon")) if k in wind.coords})
    c = cur.sel(time=t0, method="nearest")
    w = wind.sel(time=t0, method="nearest")
    return c, w


def frame(fig, rect, key: str, title: str):
    x, y, wd, ht = rect
    fig.patches.append(Rectangle((x, y), wd, ht, transform=fig.transFigure, fill=False, ls=(0, (3, 2)),
                                 lw=1.3, ec=FRAME[key], zorder=0))
    fig.text(x + wd / 2, y + ht + 0.03, title, ha="center", va="bottom", fontsize=11, weight="bold")


def box(ax, xy, wh, text, fc, ec="#333333", lw=0.9, fs=7.5):
    x, y = xy
    w, h = wh
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)


def arrow(ax, p0, p1, color="#222222", lw=1.0, style="-|>", ms=8, **kw):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, **kw))


def _smooth_field(da: xr.DataArray, lon_new: np.ndarray, lat_new: np.ndarray) -> np.ndarray:
    return da.interp(lon=lon_new, lat=lat_new, method="linear").values


def quiver_flat(ax, x, y, z, u, v, scale, color, lw, head=0.32, angle=25.0, zorder=3):
    """Arrows lying in a horizontal plane (mplot3d quiver puts the heads in a vertical plane)."""
    x, y, u, v = (np.asarray(t, float).ravel() for t in (x, y, u, v))
    ok = np.isfinite(u) & np.isfinite(v)
    x, y, u, v = x[ok], y[ok], u[ok], v[ok]
    x1, y1 = x + scale * u, y + scale * v
    segs = []
    for xa, ya, xb, yb in zip(x, y, x1, y1):
        dx, dy = xb - xa, yb - ya
        L = np.hypot(dx, dy)
        if L == 0:
            continue
        segs.append(((xa, ya), (xb, yb)))
        for sgn in (1, -1):
            th = np.deg2rad(180 - sgn * angle)
            hx = xb + head * (dx * np.cos(th) - dy * np.sin(th))
            hy = yb + head * (dx * np.sin(th) + dy * np.cos(th))
            segs.append(((xb, yb), (hx, hy)))
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    lines = [[(a[0], a[1], z), (b[0], b[1], z)] for a, b in segs]
    ax.add_collection3d(Line3DCollection(lines, colors=color, linewidths=lw, zorder=zorder))


def style_map_axes(ax, ext, zlim, nt=4, zlabel="", zticks=None, zfmt="{:g}"):
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_zlim(*zlim)
    xt = np.round(np.linspace(ext[0], ext[1], nt + 2)[1:-1], 1)
    yt = np.round(np.linspace(ext[2], ext[3], nt + 2)[1:-1], 1)
    ax.set_xticks(xt)
    ax.set_yticks(yt)
    ax.set_xticklabels([f"{v:.1f}" for v in xt], fontsize=6.5)
    ax.set_yticklabels([f"{v:.1f}" for v in yt], fontsize=6.5)
    if zticks is not None:
        ax.set_zticks(zticks)
        ax.set_zticklabels([zfmt.format(v) for v in zticks], fontsize=6.5)
    ax.set_xlabel("Longitude (°E)", fontsize=7.5, labelpad=-2)
    ax.set_ylabel("Latitude (°N)", fontsize=7.5, labelpad=-2)
    ax.set_zlabel(zlabel, fontsize=7, labelpad=0)
    ax.tick_params(axis="x", pad=-3, colors="#444444")
    ax.tick_params(axis="y", pad=-3, colors="#444444")
    ax.tick_params(axis="z", pad=1, colors="#444444")
    for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
        a_.pane.fill = True
        a_.pane.set_facecolor((0.97, 0.97, 0.97, 1.0))
        a_.pane.set_edgecolor("#c8c8c8")
        a_.line.set_color("#666666")
        a_._axinfo["grid"].update(color=(0.85, 0.85, 0.85, 1.0), linewidth=0.5)
    ax.grid(True)
    ax.set_box_aspect((1, (ext[3] - ext[2]) / (ext[1] - ext[0]), 0.55))


def panel_a(ax, c, w, scen, lon0, lat0, ext):
    lon_min, lon_max, lat_min, lat_max = ext
    gl = np.linspace(lon_min, lon_max, 220)
    ga = np.linspace(lat_min, lat_max, 200)
    LON, LAT = np.meshgrid(gl, ga)
    land = np.isnan(c.water_u.interp(lon=gl, lat=ga, method="nearest").values)
    uf = _smooth_field(c.water_u.fillna(0.0), gl, ga)
    vf = _smooth_field(c.water_v.fillna(0.0), gl, ga)
    spd = np.hypot(uf, vf)
    norm = Normalize(0, max(0.05, np.nanpercentile(spd[~land], 99)))
    cmap = plt.get_cmap("GnBu")
    fc = cmap(0.15 + 0.85 * norm(spd))
    fc[land] = (0.87, 0.80, 0.66, 1.0)
    ax.plot_surface(LON, LAT, np.zeros_like(LON), facecolors=fc, rstride=2, cstride=2, linewidth=0,
                    antialiased=False, shade=False, zorder=1)
    if land.any():
        ax.contour(LON, LAT, land.astype(float), levels=[0.5], zdir="z", offset=0.0, colors="#7a6a4f",
                   linewidths=0.8, zorder=2)
    # current arrows on an even grid (length proportional to speed)
    qa, qb = np.meshgrid(np.linspace(lon_min + 0.08, lon_max - 0.08, 11), np.linspace(lat_min + 0.08, lat_max - 0.08, 10))
    qu = c.water_u.interp(lon=xr.DataArray(qa.ravel(), dims="p"), lat=xr.DataArray(qb.ravel(), dims="p")).values
    qv = c.water_v.interp(lon=xr.DataArray(qa.ravel(), dims="p"), lat=xr.DataArray(qb.ravel(), dims="p")).values
    ok = np.isfinite(qu) & np.isfinite(qv)
    quiver_flat(ax, qa.ravel()[ok], qb.ravel()[ok], 0.02, qu[ok], qv[ok], scale=0.28, color="#0b3d5c", lw=0.8, zorder=3)
    # wind layer: smooth wind-speed sheet at the upper level with arrows
    wl = w.sortby("lat")
    wu = wl.u10.interp(lon=gl[::4], lat=ga[::4], method="linear").values
    wv = wl.v10.interp(lon=gl[::4], lat=ga[::4], method="linear").values
    wsp = np.hypot(wu, wv)
    wn = Normalize(np.nanmin(wsp) - 0.5, np.nanmax(wsp) + 0.5)
    wfc = plt.get_cmap("Blues")(0.15 + 0.5 * wn(wsp))
    wfc[..., 3] = 0.35
    WL, WA = np.meshgrid(gl[::4], ga[::4])
    ax.plot_surface(WL, WA, np.full_like(WL, 10.0), facecolors=wfc, rstride=1, cstride=1, linewidth=0, shade=False, zorder=4)
    wa, wb = np.meshgrid(np.linspace(lon_min + 0.12, lon_max - 0.12, 7), np.linspace(lat_min + 0.12, lat_max - 0.12, 6))
    au = wl.u10.interp(lon=xr.DataArray(wa.ravel(), dims="p"), lat=xr.DataArray(wb.ravel(), dims="p")).values
    av = wl.v10.interp(lon=xr.DataArray(wa.ravel(), dims="p"), lat=xr.DataArray(wb.ravel(), dims="p")).values
    quiver_flat(ax, wa.ravel(), wb.ravel(), 10.0, au, av, scale=0.022, color="#1f4e9c", lw=1.0, head=0.28, zorder=5)
    # tracks and the vertical link between the release point and the wind layer
    past = scen["x_past"][:, :2]
    plo, pla = enu_to_lonlat(past, lon0, lat0)
    llo, lla = enu_to_lonlat(np.vstack([[0, 0], scen["leeway_baseline"]]), lon0, lat0)
    ax.plot([lon0, lon0], [lat0, lat0], [0.0, 10.0], color="#555555", lw=0.8, ls=":", zorder=6)
    ax.plot(llo, lla, np.full_like(llo, 0.01), color="white", lw=4.0, zorder=7, solid_capstyle="round")
    ax.plot(llo, lla, np.full_like(llo, 0.01), color="#e0312b", lw=2.0, ls=(0, (4, 2)), zorder=8)
    ax.plot(plo, pla, np.full_like(plo, 0.01), color="black", lw=3.0, zorder=9, solid_capstyle="round")
    ax.scatter([llo[-1]], [lla[-1]], [0.01], marker="v", color="#e0312b", edgecolors="white", s=36, depthshade=False, zorder=10)
    ax.scatter([lon0], [lat0], [0.01], color="black", edgecolors="white", s=30, depthshade=False, zorder=10)
    ax.text(lon_min, lat_max, 10.6, "ERA5 wind at 10 m", color="#1f4e9c", fontsize=7, zorder=11)
    style_map_axes(ax, ext, zlim=(0, 10.5), zlabel="Height above sea level (m)", zticks=[0, 2, 4, 6, 8, 10])
    ax.view_init(elev=22, azim=-56)
    return plt.cm.ScalarMappable(norm=norm, cmap=plt.get_cmap("GnBu"))


def panel_d(ax, c, scen, pred, lon0, lat0):
    ref = scen["reference_trajectories"]
    rlo, rla = enu_to_lonlat(ref, lon0, lat0)
    plo, pla = enu_to_lonlat(pred, lon0, lat0)
    allx = np.concatenate([rlo.ravel(), plo[:, -1].ravel(), [lon0]])
    ally = np.concatenate([rla.ravel(), pla[:, -1].ravel(), [lat0]])
    pad = 0.05
    ext = (allx.min() - pad, allx.max() + pad, ally.min() - pad, ally.max() + pad)
    gxm = np.linspace(ext[0], ext[1], 160)
    gym = np.linspace(ext[2], ext[3], 160)
    LON, LAT = np.meshgrid(gxm, gym)
    landm = np.isnan(c.water_u.interp(lon=gxm, lat=gym, method="nearest").values)
    fc = np.zeros(LON.shape + (4,))
    fc[...] = (0.93, 0.96, 0.99, 1.0)
    fc[landm] = (0.87, 0.80, 0.66, 1.0)
    ax.plot_surface(LON, LAT, np.zeros_like(LON), facecolors=fc, rstride=4, cstride=4, linewidth=0, shade=False, zorder=1)
    for m in range(ref.shape[0]):
        ax.plot(rlo[m], rla[m], 0.0, color="#9b9b9b", lw=0.45, zorder=3)
    for j in range(min(40, pred.shape[0])):
        ax.plot(plo[j], pla[j], 0.0, color="#f08a24", lw=0.45, alpha=0.55, zorder=4)
    pe = np.stack([plo[:, -1], pla[:, -1]], -1)
    re_ = np.stack([rlo[:, -1], rla[:, -1]], -1)
    sc = np.array([111.320 * np.cos(np.deg2rad(lat0)), 110.574])  # km per degree
    pk, rk = pred[:, -1], ref[:, -1]  # endpoints in km (local ENU)
    bw = float(np.sqrt(rk.var(0).mean())) * rk.shape[0] ** (-1 / 6)  # Scott's rule from the reference (km)
    gxk = np.linspace(pk[:, 0].min() - 3 * bw, pk[:, 0].max() + 3 * bw, 140)
    gyk = np.linspace(pk[:, 1].min() - 3 * bw, pk[:, 1].max() + 3 * bw, 140)
    GXk, GYk = np.meshgrid(gxk, gyk)
    d2 = (GXk[..., None] - pk[:, 0]) ** 2 + (GYk[..., None] - pk[:, 1]) ** 2
    dens = np.exp(-0.5 * d2 / bw ** 2).sum(-1) / (pk.shape[0] * 2 * np.pi * bw ** 2)  # km^-2
    GX, GY = enu_to_lonlat(np.stack([GXk, GYk], -1), lon0, lat0)
    levels = hdr_levels(dens / dens.sum(), (0.95, 0.80, 0.50))
    levels = [lv * dens.sum() for lv in levels]
    ax.contour(GX, GY, dens, levels=levels, zdir="z", offset=0.0, colors=[LEV_COL[0.95], LEV_COL[0.80], LEV_COL[0.50]],
               linewidths=1.4, zorder=5)
    ax.scatter(re_[:, 0], re_[:, 1], np.zeros(len(re_)), s=8, color="black", edgecolors="white", linewidths=0.3,
               depthshade=False, zorder=6)
    rc, pc = re_.mean(0), pe.mean(0)
    ax.scatter([rc[0]], [rc[1]], [0.0], marker="+", s=80, color="#1f5fa8", linewidths=2.2, depthshade=False, zorder=7)
    ax.scatter([pc[0]], [pc[1]], [0.0], marker="x", s=60, color="#a3301e", linewidths=2.2, depthshade=False, zorder=7)
    ax.scatter([lon0], [lat0], [0.0], color="black", edgecolors="white", s=28, depthshade=False, zorder=7)
    zs = dens / dens.max()
    face = plt.get_cmap("plasma")(0.10 + 0.85 * zs)
    face[..., 3] = np.clip(0.10 + 0.80 * zs ** 0.6, 0, 1) * (zs > 0.01)
    ax.plot_surface(GX, GY, dens, facecolors=face, rstride=1, cstride=1, linewidth=0, antialiased=True, shade=False,
                    zorder=8)
    ax.contour(GX, GY, dens, levels=levels, colors="white", linewidths=0.6, zorder=9)
    zmax = float(np.ceil(dens.max() * 1.1 / 0.001) * 0.001)
    zt = np.round(np.linspace(0, zmax, 5), 4)
    style_map_axes(ax, ext, zlim=(0, zmax), nt=3, zlabel="Endpoint density (km$^{-2}$)", zticks=zt, zfmt="{:.3f}")
    ax.view_init(elev=24, azim=-56)
    return float(np.linalg.norm((pc - rc) * sc))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", type=int, default=0)
    ap.add_argument("--seed", default="seed42")
    args = ap.parse_args()
    data = ev.load_split("test")
    raw = np.load(ROOT / "data/opendrift_v2/test.npz", allow_pickle=True)
    meta = json.loads(str(raw["metadata_json"][args.scenario]))
    lon0, lat0 = meta["origin_lon"], meta["origin_lat"]
    i = args.scenario
    scen = {k: data[k][i] for k in ("x_past", "leeway_baseline", "reference_trajectories")}
    pred = ev.model_samples(ev.OUT_DIR / "EA_lcebm" / args.seed / "stage2", data, 128, 1000 + int(args.seed[4:]))[i]
    t0 = np.datetime64("2024-01-01T15:00")  # forecast start (12:07 UTC release + 3 h observation)
    c, w = load_forcing(t0)

    fig = plt.figure(figsize=(15.0, 5.4))
    fig.text(0.5, 0.005, "", fontsize=1)
    rects = {"a": (0.010, 0.07, 0.300, 0.80), "b": (0.322, 0.07, 0.165, 0.80), "c": (0.499, 0.07, 0.190, 0.80),
             "d": (0.701, 0.07, 0.289, 0.80)}
    titles = {"a": "(a) Inputs: forcing and leeway track", "b": "(b) Transformer encoder",
              "c": "(c) L-CEBM mechanism", "d": "(d) Forecast output"}
    for k in rects:
        frame(fig, rects[k], k, titles[k])

    # (a)
    axa = fig.add_axes([0.010, 0.13, 0.258, 0.72], projection="3d", computed_zorder=False)
    ext = (106.95, 108.45, 9.2, 10.45)
    sm = panel_a(axa, c, w, scen, lon0, lat0, ext)
    cax = fig.add_axes([0.06, 0.105, 0.20, 0.016])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("HYCOM surface current speed (m s$^{-1}$)", fontsize=7, labelpad=1)
    cb.ax.xaxis.set_label_position("top")
    cb.ax.tick_params(labelsize=6)
    fig.legend(handles=[plt.Line2D([], [], color="black", lw=2.2), plt.Line2D([], [], color="#e0312b", lw=2.0, ls=(0, (4, 2))),
                        plt.Line2D([], [], color="#0b3d5c", marker=r"$\rightarrow$", markersize=9, ls="none"),
                        plt.Line2D([], [], color="#1f4e9c", marker=r"$\rightarrow$", markersize=9, ls="none")],
               labels=["Observed track (3 h)", "Leeway track, Eq. (3)", "Surface current", "10-m wind"],
               loc="upper left", bbox_to_anchor=(0.012, 0.865), fontsize=6.5, frameon=False, ncol=2)

    # (b) encoder schematic
    axb = fig.add_axes(rects["b"])
    axb.set_xlim(0, 1); axb.set_ylim(0, 1); axb.axis("off")
    box(axb, (0.5, 0.90), (0.84, 0.07), "Token + position embedding", BOX_BLUE)
    axb.add_patch(FancyBboxPatch((0.09, 0.30), 0.82, 0.52, boxstyle="round,pad=0.005", fc="none", ec="#1f3fd1",
                                 lw=1.4, ls=(0, (3, 2))))
    axb.text(0.5, 0.785, "Encoder block × 3", ha="center", fontsize=7.5)
    ys = [0.71, 0.61, 0.51, 0.41]
    labs = ["Multi-head self-attention", "Add + LayerNorm", "Feed-forward network", "Add + LayerNorm"]
    for yy, lb in zip(ys, labs):
        box(axb, (0.5, yy), (0.72, 0.065), lb, "#f6c3c3" if "attention" in lb else BOX_BLUE)
    box(axb, (0.5, 0.33), (0.72, 0.055), "Final LayerNorm", BOX_BLUE)
    for y0, y1 in [(0.865, 0.745), (0.677, 0.645), (0.577, 0.545), (0.477, 0.445), (0.377, 0.36)]:
        arrow(axb, (0.5, y0), (0.5, y1))
    box(axb, (0.5, 0.19), (0.86, 0.13), "$h_{\\mathrm{seq}}\\in\\mathbb{R}^{12\\times128}$\n"
        "$h=\\mathrm{mean}(h_{\\mathrm{seq}})\\in\\mathbb{R}^{128}$   Eq. (4)", "#fffbe6", fs=7.5)
    arrow(axb, (0.5, 0.30), (0.5, 0.26))
    axb.text(0.5, 0.055, "Input: track, forcing $c_t$, object $o$", ha="center", fontsize=7)

    # (c) L-CEBM schematic
    axc = fig.add_axes(rects["c"])
    axc.set_xlim(0, 1); axc.set_ylim(0, 1); axc.axis("off")
    box(axc, (0.27, 0.92), (0.40, 0.06), "$z$: query", BOX_PINK)
    box(axc, (0.73, 0.92), (0.44, 0.06), "$h_{\\mathrm{seq}}$: keys, values", BOX_BLUE)
    box(axc, (0.5, 0.82), (0.88, 0.065), "Cross-attention energy $E_\\theta$, Eq. (6)", BOX_PINK)
    arrow(axc, (0.27, 0.89), (0.27, 0.855)); arrow(axc, (0.73, 0.89), (0.73, 0.855))
    axc.text(0.5, 0.745, "$p_\\theta(z\\mid h,h_{\\mathrm{seq}})\\propto e^{-E_\\theta}$", ha="center", fontsize=8)
    box(axc, (0.5, 0.655), (0.80, 0.065), "Langevin, $N_{\\mathrm{L}}=20$, Eq. (7)", BOX_WHITE)
    arrow(axc, (0.5, 0.787), (0.5, 0.77)); arrow(axc, (0.5, 0.72), (0.5, 0.69))
    axc.text(0.5, 0.585, "$K$ samples $z_j\\in\\mathbb{R}^{16}$", ha="center", fontsize=7.5)
    box(axc, (0.5, 0.48), (0.86, 0.10), "Waypoint planner +\nresidual decoder, Eq. (8)", BOX_WHITE)
    arrow(axc, (0.5, 0.62), (0.5, 0.532)); arrow(axc, (0.5, 0.57), (0.5, 0.532))
    box(axc, (0.5, 0.345), (0.86, 0.075), "Leeway track $s^{\\mathrm{L}}_t$, Eq. (3)", "#fde2e2", ec="#d62728")
    arrow(axc, (0.5, 0.383), (0.5, 0.428), color="#d62728")
    box(axc, (0.5, 0.20), (0.90, 0.11), "Stage 2: dispersion\n$\\tilde s_{j,t}=\\hat s_{j,t}+w_t(\\cdots)$, Eq. (9)",
        "#fff6e8", ec=STAGE2, lw=1.8)
    arrow(axc, (0.93, 0.48), (0.965, 0.48), style="-"); arrow(axc, (0.965, 0.48), (0.965, 0.235), style="-")
    arrow(axc, (0.965, 0.235), (0.951, 0.235))
    axc.text(0.5, 0.075, "Losses: Eqs. (10)–(15)", ha="center", fontsize=7.5)

    # (d)
    axd = fig.add_axes([0.703, 0.12, 0.248, 0.73], projection="3d", computed_zorder=False)
    off = panel_d(axd, c, scen, pred, lon0, lat0)
    fig.legend(handles=[plt.Line2D([], [], color="#9a9a9a", lw=1), plt.Line2D([], [], color="#e8761f", lw=1),
                        plt.Line2D([], [], color=LEV_COL[0.50], lw=1.2), plt.Line2D([], [], color=LEV_COL[0.80], lw=1.2),
                        plt.Line2D([], [], color=LEV_COL[0.95], lw=1.2),
                        plt.Line2D([], [], marker="o", color="black", ls="none", markersize=3)],
               labels=["Reference members", "Stage-2 samples", "50 %", "80 %", "95 %", "Reference endpoints"],
               loc="lower center", bbox_to_anchor=(0.845, 0.075), ncol=3, fontsize=6.5, frameon=False)

    # cross-panel arrows
    fig.patches.append(FancyArrowPatch((0.311, 0.79), (0.33, 0.79), transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=10, color="#d62728", lw=1.4))
    def routed_arrow(points, color, lw):
        """Orthogonal connector through the gaps between panels: straight segments, arrow head on the last one."""
        xs, ys = zip(*points)
        fig.add_artist(plt.Line2D(xs[:-1], ys[:-1], transform=fig.transFigure, color=color, lw=lw,
                                  solid_joinstyle="miter", solid_capstyle="butt"))
        fig.patches.append(FancyArrowPatch(points[-2], points[-1], transform=fig.transFigure, arrowstyle="-|>",
                                           mutation_scale=10, color=color, lw=lw, shrinkA=0, shrinkB=0))

    def to_fig(rect, x, y):  # panel-axes fraction -> figure fraction
        return rect[0] + rect[2] * x, rect[1] + rect[3] * y

    gap_bc = (rects["b"][0] + rects["b"][2] + rects["c"][0]) / 2
    gap_cd = (rects["c"][0] + rects["c"][2] + rects["d"][0]) / 2
    # (b) -> (c): from the right edge of the h_seq box, up the gap, into the cross-attention energy box
    p0 = to_fig(rects["b"], 0.93, 0.19)
    p3 = to_fig(rects["c"], 0.06, 0.82)
    routed_arrow([p0, (gap_bc, p0[1]), (gap_bc, p3[1]), p3], "#1e90ff", 1.3)
    # (c) -> (d): from the right edge of the stage-2 box, up the gap, into the forecast panel
    q0 = to_fig(rects["c"], 0.95, 0.165)
    q3 = (rects["d"][0] + 0.012, 0.50)
    routed_arrow([q0, (gap_cd, q0[1]), (gap_cd, q3[1]), q3], "#e8761f", 1.4)
    out = ev.OUT_DIR / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "Figure_1.png", dpi=300)
    print(out / "Figure_1.png", f"centroid offset {off:.2f} km; case {meta['case_id']} ({meta['object_category']})")


if __name__ == "__main__":
    main()
