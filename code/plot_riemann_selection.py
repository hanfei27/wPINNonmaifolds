"""Entropy selection on the Riemann band: profiles at t = T along the circle of latitude 0 about the flux axis.

usage: python plot_riemann_selection.py SRC OUT_STEM KRUZKOV_RUN WEAK_RUN   (run inside the directory holding the runs)
Curves: entropy solution u(T), the network trained with the 41 Kruzkov levels and the network trained with the two
levels outside the data range (weak formulation), which reproduces the stationary weak solution u_0. Writes OUT_STEM.pdf and .json.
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

src_path, out, run_k, run_w = sys.argv[1:5]
src = open(src_path).read()
cut = src.index("EVAL_GEN = torch.Generator")
INK, INK2, GRID = "#1f2328", "#57606a", "#e7e7e4"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8c959f"
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8,
                     "axes.edgecolor": "#8c959f", "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.labelcolor": INK2, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42})


def load(run):
    cfg = json.load(open(os.path.join(run, "config.json")))
    sys.argv = ["prof", "--case", cfg["case"], "--alpha", str(cfg["alpha"]), "--h", str(cfg["h"]), "--eta",
                str(cfg["eta"]), "--width", str(cfg["width"]), "--depth", str(cfg["depth"]), "--act",
                cfg.get("act", "relu"), "--nc", str(cfg["nc"]), "--out", os.path.join(tempfile.mkdtemp(), "d")]
    g = {"__name__": "prof", "__file__": src_path}
    exec(compile(src[:cut], src_path, "exec"), g)
    g["net"].load_state_dict(torch.load(os.path.join(run, "last.pt"), map_location=g["dev"], weights_only=False)["model"])
    g["net"].eval()
    return cfg, g


with torch.no_grad():
    curves = {}
    for key, run in (("kruzkov", run_k), ("weak", run_w)):
        cfg, g = load(run)
        assert cfg["case"] == "riemann"
        T = float(g["T"])
        A, P, Qv = g["AXIS"], g["PV"], g["QV"]
        th = torch.linspace(-math.pi, math.pi, 2881, device=g["dev"])
        x = torch.cos(th)[:, None] * P + torch.sin(th)[:, None] * Qv
        x = x / torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        curves[key] = g["net"](x, torch.full((x.shape[0], 1), T, device=g["dev"])).cpu().tolist()
        curves["theta"] = th.cpu().tolist()
        curves["u"] = g["exact"](x, T).cpu().tolist()
        curves["u0"] = g["u0"](x).cpu().tolist()
json.dump(curves, open(out + ".json", "w"))
th = curves["theta"]
fig, ax = plt.subplots(figsize=(3.4, 1.9))
ax.plot(th, curves["u"], color=INK, lw=1.1, label="entropy solution $u(T)$")
ax.plot(th, curves["weak"], color=ORANGE, lw=1.0, ls=(0, (4, 2)), label="weak formulation")
ax.plot(th, curves["kruzkov"], color=BLUE, lw=1.0, ls=(0, (2, 1.5)), label=r"Kru$\check{\mathrm{z}}$kov levels")
ax.set_xlim(-math.pi, math.pi)
ax.set_xticks([-math.pi, -math.pi / 2, 0, math.pi / 2, math.pi])
ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "$0$", r"$\pi/2$", r"$\pi$"])
ax.set_xlabel(r"longitude $\theta$", labelpad=1)
ax.set_yticks([-1, 0, 1])
ax.grid(True, color=GRID, lw=0.5)
ax.set_axisbelow(True)
for sname in ("top", "right"):
    ax.spines[sname].set_visible(False)
ax.legend(loc="lower right", bbox_to_anchor=(1.02, 0.03), frameon=False, fontsize=6.6, labelcolor=INK, handlelength=2.4)
fig.savefig(out + ".pdf", bbox_inches="tight")
print("wrote", out + ".pdf", os.path.getsize(out + ".pdf"))
