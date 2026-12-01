"""Sphere figures of the trained networks in two flat styles (no lighting), in the frame of the flux axis.

usage: python plot_spheres_v2.py SRC OUT_STEM STYLE RUN_DIR [RUN_DIR ...]      STYLE = globe | moll
(run inside the directory holding the runs; SRC is the training script)

globe: orthographic disc of the hemisphere centred on the main wave, flat colours, light graticule of meridians
       and parallels about the flux axis (every 30 degrees), thin outline.
moll : Mollweide equal-area map of the whole sphere in longitude/latitude about the flux axis.
Rows u_0, u(T), v(T), |v(T)-u(T)|; one column per data set. u, v on [-1, 1] (RdBu_r), the error on a log scale.
"""
import json
import math
import os
import sys
import tempfile

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors

src_path, out, style = sys.argv[1], sys.argv[2], sys.argv[3]
runs = sys.argv[4:]
src = open(src_path).read()
cut = src.index("EVAL_GEN = torch.Generator")
TITLES = {"rarcomp": "Reverse\nsawtooth", "tilted": "Tilted\nsine", "riemann": "Banded\nRiemann data",
          "sine_band": "Banded\nsine", "sawtooth": "Sawtooth", "harmonic": "Spherical\nharmonics"}
VIEW = {"rarcomp": (0.5, 28.0), "tilted": (-0.35, 28.0), "riemann": (0.0, 14.0), "sine_band": (-0.35, 14.0),
        "sawtooth": (math.pi - 0.35, 28.0), "harmonic": (0.8, 30.0)}
U_CMAP = plt.get_cmap("RdBu_r")
U_NORM = colors.Normalize(-1.0, 1.0)
E_CMAP = plt.get_cmap("magma_r").copy()
E_CMAP.set_under("white")
E_NORM = colors.LogNorm(vmin=1e-2, vmax=1.0, clip=False)
INK, GRAT = "#222222", "#8a8f96"
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "font.size": 8.5, "text.color": INK,
                     "axes.unicode_minus": False})


def load(run):
    cfg = json.load(open(os.path.join(run, "config.json")))
    sys.argv = ["plot", "--case", cfg["case"], "--alpha", str(cfg["alpha"]), "--h", str(cfg["h"]), "--eta",
                str(cfg["eta"]), "--width", str(cfg["width"]), "--depth", str(cfg["depth"]), "--act",
                cfg.get("act", "relu"), "--nc", str(cfg["nc"]), "--out", os.path.join(tempfile.mkdtemp(), "d")]
    g = {"__name__": "plot", "__file__": src_path}
    exec(compile(src[:cut], src_path, "exec"), g)
    g["net"].load_state_dict(torch.load(os.path.join(run, "last.pt"), map_location=g["dev"], weights_only=False)["model"])
    g["net"].eval()
    return cfg, g


def frame(g):
    return tuple(g[k].double().cpu().numpy() for k in ("AXIS", "PV", "QV"))


def evaluate(g, pts, t):
    x = torch.tensor(pts.reshape(-1, 3), dtype=torch.float32, device=g["dev"])
    x = x / torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    with torch.no_grad():
        ue = g["u0"](x) if t == 0.0 else g["exact"](x, float(t))
        v = g["net"](x, torch.full((x.shape[0], 1), float(t), device=g["dev"]))
    return ue.double().cpu().numpy().reshape(pts.shape[:-1]), v.double().cpu().numpy().reshape(pts.shape[:-1])


def globe_grid(A, P, Q, case, npix=520):
    lon, lat = VIEW[case]
    la = math.radians(lat)
    c = math.cos(la) * (math.cos(lon) * P + math.sin(lon) * Q) + math.sin(la) * A
    up = A - (A @ c) * c
    up /= np.linalg.norm(up)
    right = np.cross(up, c)
    xs = (np.arange(npix) + 0.5) / npix * 2.0 - 1.0
    X, Y = np.meshgrid(xs, -xs)
    inside = X ** 2 + Y ** 2 < 1.0
    Z = np.sqrt(np.clip(1.0 - X ** 2 - Y ** 2, 0.0, None))
    pts = X[..., None] * right + Y[..., None] * up + Z[..., None] * c
    return pts, inside, (right, up, c)


def graticule(ax, A, P, Q, basis):
    right, up, c = basis
    s = np.linspace(-math.pi, math.pi, 721)
    lines = []
    for th in np.radians(np.arange(0, 360, 30)):
        phi = np.linspace(-math.pi / 2, math.pi / 2, 361)
        lines.append(np.cos(phi)[:, None] * (math.cos(th) * P + math.sin(th) * Q) + np.sin(phi)[:, None] * A)
    for phi in np.radians([-60, -30, 0, 30, 60]):
        lines.append(math.cos(phi) * (np.cos(s)[:, None] * P + np.sin(s)[:, None] * Q) + math.sin(phi) * A)
    for L in lines:
        x, y, z = L @ right, L @ up, L @ c
        x = np.where(z > 0, x, np.nan)
        ax.plot(x, np.where(z > 0, y, np.nan), color=GRAT, lw=0.25, alpha=0.7)


def draw_globe(ax, vals, inside, cmap, norm, A, P, Q, basis):
    rgba = cmap(norm(np.maximum(vals, 1e-12) if isinstance(norm, colors.LogNorm) else vals))
    rgba[..., 3] = inside
    ax.imshow(rgba, extent=(-1, 1, -1, 1), interpolation="antialiased")
    graticule(ax, A, P, Q, basis)
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, lw=0.6, color=INK))
    ax.set_xlim(-1.03, 1.03)
    ax.set_ylim(-1.03, 1.03)
    ax.set_aspect("equal")
    ax.axis("off")


def moll_grid(A, P, Q, case, nlon=721, nlat=361):
    lon0 = VIEW[case][0]
    lon = np.linspace(-math.pi, math.pi, nlon)
    lat = np.linspace(-math.pi / 2, math.pi / 2, nlat)
    LON, LAT = np.meshgrid(lon, lat)
    th = LON + lon0
    pts = (np.cos(LAT)[..., None] * (np.cos(th)[..., None] * P + np.sin(th)[..., None] * Q)
           + np.sin(LAT)[..., None] * A)
    return pts, LON, LAT


def draw_moll(ax, vals, LON, LAT, cmap, norm):
    data = np.maximum(vals, 1e-12) if isinstance(norm, colors.LogNorm) else vals
    ax.pcolormesh(LON, LAT, data, cmap=cmap, norm=norm, shading="auto", rasterized=True)
    ax.set_longitude_grid(30)
    ax.set_latitude_grid(30)
    ax.grid(True, color=GRAT, lw=0.25, alpha=0.7)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)
        sp.set_color(INK)


ncol = len(runs)
if style == "globe":
    fig, axes = plt.subplots(4, ncol, figsize=(6.6, 4.55), gridspec_kw={"wspace": 0.06, "hspace": 0.06})
    fig.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.02)
else:
    fig = plt.figure(figsize=(6.9, 2.95))
    axes = np.empty((4, ncol), dtype=object)
    for i in range(4):
        for j in range(ncol):
            axes[i, j] = fig.add_subplot(4, ncol, i * ncol + j + 1, projection="mollweide")
    fig.subplots_adjust(left=0.07, right=0.9, top=0.86, bottom=0.02, wspace=0.05, hspace=0.08)
stats = []
for j, run in enumerate(runs):
    cfg, g = load(run)
    case, T = cfg["case"], float(g["T"])
    A, P, Q = frame(g)
    if style == "globe":
        pts, inside, basis = globe_grid(A, P, Q, case)
        U0, _ = evaluate(g, pts, 0.0)
        UT, VT = evaluate(g, pts, T)
        for i, vals in enumerate((U0, UT, VT)):
            draw_globe(axes[i, j], vals, inside, U_CMAP, U_NORM, A, P, Q, basis)
        draw_globe(axes[3, j], np.abs(VT - UT), inside, E_CMAP, E_NORM, A, P, Q, basis)
    else:
        pts, LON, LAT = moll_grid(A, P, Q, case)
        U0, _ = evaluate(g, pts, 0.0)
        UT, VT = evaluate(g, pts, T)
        for i, vals in enumerate((U0, UT, VT)):
            draw_moll(axes[i, j], vals, LON, LAT, U_CMAP, U_NORM)
        draw_moll(axes[3, j], np.abs(VT - UT), LON, LAT, E_CMAP, E_NORM)
    axes[0, j].set_title(TITLES[case], fontsize=8.5, pad=4)
    stats.append({"case": case, "max_err": float(np.abs(VT - UT).max())})
for ax, lab in zip(axes[:, 0], ["$u_0$", "$u(T)$", "$v(T)$", "$|v-u|$"]):
    pos = ax.get_position()
    fig.text(pos.x0 - 0.008, 0.5 * (pos.y0 + pos.y1), lab, ha="right", va="center", fontsize=9)


def cbar(top, bot, mappable, ticks, labels, title, frac):
    x1 = top.get_position().x1
    y0, y1 = bot.get_position().y0, top.get_position().y1
    h = (y1 - y0) * frac
    cb = fig.colorbar(mappable, cax=fig.add_axes([x1 + 0.018, y0 + 0.5 * (y1 - y0 - h), 0.011, h]))
    cb.set_ticks(ticks)
    cb.set_ticklabels(labels)
    cb.ax.set_title(title, fontsize=8.5, pad=4)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=8, width=0.5, length=2.5)
    cb.ax.minorticks_off()


cbar(axes[0, -1], axes[2, -1], cm.ScalarMappable(U_NORM, U_CMAP), [-1, 0, 1], ["$-1$", "$0$", "$1$"], "$u,\\ v$", 0.78)
cbar(axes[3, -1], axes[3, -1], cm.ScalarMappable(E_NORM, E_CMAP), [1e-2, 1e-1, 1], ["$10^{-2}$", "$10^{-1}$", "$1$"],
     "error", 0.9)
fig.savefig(out + ".png", dpi=300)
fig.savefig(out + "_preview.jpg", dpi=110, pil_kwargs={"quality": 85})
fig.savefig(out + "_300.jpg", dpi=300, pil_kwargs={"quality": 92})
print(json.dumps(stats))
print("wrote", out + ".png")
