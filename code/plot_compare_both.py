"""Figure 3 of Section 4.3: training progress on the tilted sine (top) and the Buckley-Leverett flux (bottom).

usage: python plot_compare_both.py TILTED_ROOT BL_ROOT OUT_STEM   (run next to compare_bl.py on B)
(a) space-time error of the current iterate and (b) training loss of each method against training time, tilted sine;
(c) space-time error against training time and (d) entropy solution and final networks on the circle x_3 = 0 at
t = T, Buckley-Leverett. Both roots hold run_ours, run_pinn, run_wpinn_lr1e-2, run_wpinn_lr1e-3 (log.jsonl; last.pt
in BL_ROOT).
"""
import json
import math
import os
import sys

import numpy as np

tilted_root, bl_root, out = sys.argv[1], sys.argv[2], sys.argv[3]
src = open("compare_bl.py").read()
src = src[:src.index("sol = Net(")].replace("os.makedirs(args.out, exist_ok=False)", "pass")
sys.argv = ["compare_bl.py", "--method", "pinn", "--out", "unused"]
g = {"__name__": "fig3"}
exec(compile(src, "compare_bl.py", "exec"), g)
torch, Net, exact, dev, T = g["torch"], g["Net"], g["exact"], g["dev"], g["T"]

import matplotlib
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, NullLocator
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = [("run_wpinn_lr1e-2", "wPINN, learning rate $10^{-2}$", "#eb6834", "-", 0.8, "tanh", False),
        ("run_wpinn_lr1e-3", "wPINN, learning rate $10^{-3}$", "#9c3c12", "-", 0.8, "tanh", False),
        ("run_pinn", "PINN", "#1baf7a", (0, (5, 1.5, 1, 1.5)), 1.1, "tanh", False),
        ("run_ours", "Algorithm 1", "#2a78d6", "-", 1.4, "relu", True)]
LEGEND_ORDER = ["run_ours", "run_pinn", "run_wpinn_lr1e-2", "run_wpinn_lr1e-3", "exact"]
INK, INK2, GRID, REF = "#1f2328", "#57606a", "#e7e7e4", "#9aa0a6"
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8,
                     "axes.edgecolor": "#8c959f", "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.labelcolor": INK2, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42})
plain = FuncFormatter(lambda v, _: ("%g" % v))


def logs(root, name):
    rows = [json.loads(line) for line in open(os.path.join(root, name, "log.jsonl")) if line.startswith("{")]
    return rows


def time_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(0.15, 80)
    ax.xaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 5, 10, 20, 50]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(plain)
    ax.set_xlabel("training time (min)", labelpad=1)


def error_axis(ax):
    ax.set_yscale("log")
    ax.set_ylim(0.4, 200)
    ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20, 50, 100]))
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("$\\mathcal{E}_{\\rm st}$ (%)", fontsize=7.5)


fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.6), gridspec_kw={"wspace": 0.3, "hspace": 0.55})
(a, b), (c, d) = axes
handles = {}
n = 4000
th = (torch.arange(n, device=dev, dtype=torch.float32) + 0.5) * (2 * math.pi / n)
x = torch.stack([torch.cos(th), torch.sin(th), torch.zeros_like(th)], -1)
thc = th.cpu().numpy()
handles["exact"] = d.plot(thc, exact(x, T).cpu().numpy(), color=REF, lw=2.6, solid_capstyle="butt",
                          label="entropy solution")[0]
for name, label, col, ls, lw, act, ours in RUNS:
    rows = logs(tilted_root, name)
    t = np.array([r["train_seconds"] for r in rows]) / 60.0
    e = 100.0 * np.array([r["E_st"] for r in rows])
    handles[name] = a.plot(t[t > 0], e[t > 0], color=col, ls=ls, lw=lw, label=label)[0]
    tl = np.array([r["train_seconds"] for r in rows if "loss" in r]) / 60.0
    lv = np.array([r["loss"] for r in rows if "loss" in r])
    b.plot(tl, lv, color=col, ls=ls, lw=lw)
    rows = logs(bl_root, name)
    t = np.array([r["train_seconds"] for r in rows]) / 60.0
    e = 100.0 * np.array([r["E_st"] for r in rows])
    c.plot(t[t > 0], e[t > 0], color=col, ls=ls, lw=lw)
    net = Net(128, 6, act, ours=ours).to(dev)
    net.load_state_dict(torch.load(os.path.join(bl_root, name, "last.pt"), map_location=dev))
    net.eval()
    with torch.no_grad():
        v = net(x, torch.full((n, 1), float(T), device=dev))
    d.plot(thc, v.cpu().numpy(), color=col, ls=ls, lw=lw)
    print(json.dumps({"run": name, "bl_final_E_st_%": round(float(e[-1]), 3)}))

for ax in (a, b, c):
    time_axis(ax)
error_axis(a)
error_axis(c)
b.set_yscale("log")
b.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
b.yaxis.set_major_formatter(plain)
b.yaxis.set_minor_formatter(NullFormatter())
b.set_ylabel("training loss", fontsize=7.5)
d.set_xlim(0, 2 * math.pi)
d.set_xticks([0, math.pi / 2, math.pi, 3 * math.pi / 2, 2 * math.pi])
d.set_xticklabels(["$0$", "$\\pi/2$", "$\\pi$", "$3\\pi/2$", "$2\\pi$"])
d.set_ylim(-0.1, 1.12)
d.set_xlabel("longitude $\\theta$", labelpad=1)
d.set_ylabel("value at $t=T$", fontsize=7.5)
for k, ax in enumerate((a, b, c, d)):
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for sname in ("top", "right"):
        ax.spines[sname].set_visible(False)
    ax.tick_params(labelsize=6.8)
    ax.text(0.02, 1.03, "(" + "abcd"[k] + ")", transform=ax.transAxes, fontsize=8, color=INK, va="bottom")
fig.text(0.5, 0.935, "tilted sine", ha="center", fontsize=8, color=INK2)
fig.text(0.5, 0.468, "Buckley-Leverett flux, hemisphere step", ha="center", fontsize=8, color=INK2)
fig.legend([handles[k] for k in LEGEND_ORDER], [handles[k].get_label() for k in LEGEND_ORDER], loc="lower center",
           bbox_to_anchor=(0.5, 0.955), ncol=5, frameon=False, fontsize=6.6, labelcolor=INK, handlelength=2.2,
           columnspacing=1.3)
fig.savefig(out + ".pdf", bbox_inches="tight")
fig.savefig(out + "_preview.png", dpi=110, bbox_inches="tight")
print("wrote", out + ".pdf")
