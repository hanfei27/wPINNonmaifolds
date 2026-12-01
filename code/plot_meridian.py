"""Differential rotation: trained networks for the meridian Riemann datum under omega(z) = 1 + z/2.

usage: python plot_meridian.py SRC OUT_STEM RUN0 [RUN1 ...]   (run inside the directory holding the runs)
SRC is layer_wpinn_s2_dr.py. RUN0 gives the profiles in panel (a); all runs give the shock positions in panel (b).
(a) u(T) and v(T) along the circles of height z = -3/4, 0, 3/4 about e3.
(b) shock position of v(T) against z, with the exact position theta = pi + omega(z) T / 2 (mod 2 pi).
Writes OUT_STEM.pdf and OUT_STEM.json; the json holds the shock positions and the largest deviation per run.
"""
import json
import math
import os
import sys
import tempfile

import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

src_path, out, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
src = open(src_path).read()
cut = src.index("EVAL_GEN = torch.Generator")
INK, INK2, GRID, REF = "#1f2328", "#57606a", "#e7e7e4", "#8c959f"
COL = ["#2a78d6", "#eb6834", "#1baf7a"]          # one colour per circle in (a); validated categorical palette
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8,
                     "axes.edgecolor": REF, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.labelcolor": INK2, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42})


def load(run):
    cfg = json.load(open(os.path.join(run, "config.json")))
    sys.argv = ["prof", "--case", cfg["case"], "--beta", str(cfg.get("beta", 0.0)), "--alpha", str(cfg["alpha"]),
                "--h", str(cfg["h"]), "--eta", str(cfg["eta"]), "--width", str(cfg["width"]), "--depth",
                str(cfg["depth"]), "--act", cfg.get("act", "relu"), "--nc", str(cfg["nc"]),
                "--out", os.path.join(tempfile.mkdtemp(), "d")]
    g = {"__name__": "prof", "__file__": src_path}
    exec(compile(src[:cut], src_path, "exec"), g)
    ck = torch.load(os.path.join(run, "last.pt"), map_location=g["dev"], weights_only=False)
    g["net"].load_state_dict(ck["model"])
    g["net"].eval()
    return cfg, g, ck["step"]


def circle(g, z, n):
    th = torch.linspace(-math.pi, math.pi, n, device=g["dev"], dtype=torch.float64)[1:].float()
    r = math.sqrt(1.0 - z * z)
    x = torch.stack([r * torch.cos(th), r * torch.sin(th), torch.full_like(th, z)], dim=-1)
    return th, x


@torch.no_grad()
def shock(g, z, T, beta, n=20001):
    """Crossing of v(T) through 1/2 nearest to the exact shock theta_s = -pi + omega T / 2 on the circle of height z."""
    th, x = circle(g, z, n)
    v = g["net"](x, torch.full((x.shape[0], 1), T, device=g["dev"])).double()
    ths = -math.pi + 0.5 * (1.0 + beta * z) * T
    win = (th > ths - 0.6) & (th < ths + 0.6)
    tw, vw = th[win].double(), v[win]
    s = torch.nonzero((vw[:-1] - 0.5) * (vw[1:] - 0.5) <= 0).squeeze(-1)
    if s.numel() == 0:
        return ths, float("nan")
    cand = tw[s] + (0.5 - vw[s]) * (tw[s + 1] - tw[s]) / (vw[s + 1] - vw[s])
    k = torch.argmin((cand - ths).abs())
    return ths, float(cand[k])


ZS = [round(-0.9 + 0.05 * k, 2) for k in range(37)]
res = {}
for run in runs:
    cfg, g, step = load(run)
    T, beta = g["T"], cfg.get("beta", 0.0)
    rows = [(z,) + shock(g, z, T, beta) for z in ZS]
    dev_max = max(abs(a - b) for _, a, b in rows)
    res[run] = {"step": step, "beta": beta, "z": ZS, "theta_exact": [a for _, a, _ in rows],
                "theta_net": [b for _, _, b in rows], "max_dev": dev_max}
    print(run, "step", step, "beta", beta, "max |theta_net - theta_exact| =", round(dev_max, 4), flush=True)
    if run == runs[0]:
        g0, cfg0 = g, cfg

fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.15), gridspec_kw={"width_ratios": [1.7, 1.0], "wspace": 0.3})
ax = axes[0]
T0, b0 = g0["T"], cfg0.get("beta", 0.0)
with torch.no_grad():
    for k, z in enumerate([-0.75, 0.0, 0.75]):
        th, x = circle(g0, z, 4001)
        tt = torch.full((x.shape[0], 1), T0, device=g0["dev"])
        u = g0["exact"](x, T0)
        v = g0["net"](x, tt)
        lab = {-0.75: r"$z=-3/4$", 0.0: r"$z=0$", 0.75: r"$z=3/4$"}[z]
        ax.plot(th.cpu(), u.cpu(), color=COL[k], lw=1.0, ls=(0, (3, 2)), alpha=0.9)
        ax.plot(th.cpu(), v.cpu(), color=COL[k], lw=1.2, label=lab)
ax.set_xlim(-math.pi, math.pi)
ax.set_xticks([-math.pi, -math.pi / 2, 0, math.pi / 2, math.pi])
ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
ax.set_ylim(-0.08, 1.12)
ax.set_xlabel(r"longitude $\theta$", labelpad=1)
ax.set_ylabel(r"value at $t=T$", fontsize=7.5)
from matplotlib.lines import Line2D
hs, ls_ = ax.get_legend_handles_labels()
hs += [Line2D([], [], color=INK2, lw=1.2), Line2D([], [], color=INK2, lw=1.0, ls=(0, (3, 2)))]
ls_ += ["network", "exact"]
ax.legend(hs, ls_, frameon=False, fontsize=6.6, labelcolor=INK, loc="center left", bbox_to_anchor=(0.14, 0.55),
          handlelength=2.0)
ax = axes[1]
zz = [z / 100.0 for z in range(-100, 101)]
ax.plot(zz, [-math.pi + 0.5 * (1.0 + b0 * z) * T0 for z in zz], color=INK2, lw=1.0, ls=(0, (3, 2)),
        label="exact")
same = [run for run in runs if res[run]["beta"] == b0]
for i, run in enumerate(same):
    ax.plot(res[run]["z"], res[run]["theta_net"], ls="none", marker="o", ms=2.6, mfc="none", mec=INK, mew=0.7,
            label="network" if i == 0 else None)
ax.set_xlabel(r"height $z$ of the circle", labelpad=1)
ax.set_ylabel(r"shock longitude at $t=T$", fontsize=7.5)
ax.legend(frameon=False, fontsize=6.6, labelcolor=INK, loc="upper left", handlelength=1.8)
for a, lab in zip(axes, "ab"):
    a.grid(True, color=GRID, lw=0.5)
    a.set_axisbelow(True)
    for sname in ("top", "right"):
        a.spines[sname].set_visible(False)
    a.tick_params(labelsize=6.8)
    a.text(0.0, 1.02, "(" + lab + ")", transform=a.transAxes, fontsize=8, color=INK, va="bottom")
fig.savefig(out + ".pdf", bbox_inches="tight")
json.dump(res, open(out + ".json", "w"), indent=1)
print("wrote", out + ".pdf")
