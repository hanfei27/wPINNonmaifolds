"""Sample-size figure: training on a fixed pool of n residual centres (tilted Burgers; sine band when available).

usage: python plot_sample_size.py SUMMARY_JSONL OUT_STEM
SUMMARY_JSONL holds one record per pool run (ss_<case>_n<N>) with gap_pool_viol, gap_fresh_viol and E_st.
Algorithm 1 references (fresh centres at every step, same seed): held-out violation and E_st.
(a) held-out minus pool violation against n, log-log, dashed slope -1; (b) pool and held-out violation, dotted
reference for Algorithm 1; (c) space-time error with the Algorithm 1 reference.
"""
import json
import sys

import numpy as np
import matplotlib
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

src, out = sys.argv[1], sys.argv[2]
REF = {"tilted": {"viol": 0.0871, "est": 0.67, "label": "Tilted sine"},
       "sine_band": {"viol": 0.1126, "est": 2.38, "label": "Banded sine"}}
COL = {"tilted": "#2a78d6", "sine_band": "#eb6834"}
MRK = {"tilted": "o", "sine_band": "s"}
INK, INK2, GRID = "#1f2328", "#57606a", "#e7e7e4"
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8,
                     "axes.edgecolor": "#8c959f", "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.labelcolor": INK2, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42})
rows = {}
for line in open(src):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    if not r.get("done") or "gap_fresh_viol" not in r:
        continue
    case = r["run"].split("_n")[0][3:]
    rows.setdefault(case, []).append((r["n_pool"], r["gap_pool_viol"], r["gap_fresh_viol"], 100 * r["E_st"]))
fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.0), gridspec_kw={"wspace": 0.42})
for case in [c for c in ("tilted", "sine_band") if c in rows]:
    rr = rows[case]
    rr.sort()
    n, pool, fresh, est = (np.array(c) for c in zip(*rr))
    c, m, lab = COL[case], MRK[case], REF[case]["label"]
    axes[0].loglog(n, fresh - pool, color=c, marker=m, ms=3.5, lw=1.0, label=lab)
    axes[1].loglog(n, fresh, color=c, marker=m, ms=3.5, lw=1.0)
    axes[1].loglog(n, pool, color=c, marker=m, ms=3.5, lw=1.0, ls=(0, (3, 2)), mfc="white")
    axes[1].axhline(REF[case]["viol"], color=c, lw=0.8, ls=":")
    axes[2].loglog(n, est, color=c, marker=m, ms=3.5, lw=1.0, label=lab)
    axes[2].axhline(REF[case]["est"], color=c, lw=0.8, ls=":")
    n0, g0 = n[0], (fresh - pool)[0]
    axes[0].loglog(n, g0 * n0 / n, color=INK2, lw=0.7, ls=(0, (4, 2)))
axes[0].set_ylabel("held-out $-$ pool violation", fontsize=7.5)
axes[1].set_ylabel("violation $\\mathbb{E}_\\nu\\ell_v$", fontsize=7.5)
axes[2].set_ylabel("$\\mathcal{E}_{\\rm st}$ (%)", fontsize=7.5)
for k, ax in enumerate(axes):
    ax.set_xlabel("number of centres $n$", labelpad=1)
    ax.grid(True, which="major", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for sname in ("top", "right"):
        ax.spines[sname].set_visible(False)
    ax.tick_params(labelsize=6.8)
    ax.text(0.02, 1.02, "(" + "abc"[k] + ")", transform=ax.transAxes, fontsize=8, color=INK, va="bottom")
plain = FuncFormatter(lambda v, _: ("%g" % v))
for ax, ticks in ((axes[1], [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2]), (axes[2], [0.5, 1, 2, 5, 10])):
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_locator(NullLocator())
axes[0].text(0.55, 0.62, "slope $-1$", transform=axes[0].transAxes, fontsize=7, color=INK2)
style = [Line2D([], [], color=INK2, lw=1.0, marker="o", ms=3.5, label="independent centres"),
         Line2D([], [], color=INK2, lw=1.0, ls=(0, (3, 2)), marker="o", ms=3.5, mfc="white", label="pool"),
         Line2D([], [], color=INK2, lw=0.8, ls=":", label="fresh centres")]
axes[1].legend(handles=style, frameon=False, fontsize=6.4, labelcolor=INK, loc="upper right",
               bbox_to_anchor=(1.02, 1.0), handlelength=2.4)
if len(rows) > 1:
    axes[0].legend(frameon=False, fontsize=6.4, labelcolor=INK, loc="lower left", handlelength=2.0)
fig.savefig(out + ".pdf", bbox_inches="tight")
print("wrote", out + ".pdf")
