"""h-scaling of the trained layer-objective networks from the delay-scan records of hscan.py.

Every point is the first initialization (seed 0) after N = 5x10^4 steps; the runs are selected by name, so later
records for the same (case, h) (other seeds, longer training, ablations) cannot replace them. The runs with
N = 2x10^5 steps at h = 0.0025 are drawn separately as open symbols in the top row.

Top row: E_st = E(0), the delay-only distance D(3h/2) = ||u(t) - u(t - 3h/2)|| of the entropy solution (no network), and
the floor min_d E(d), all space-time relative L1, against h. Bottom row: the minimizing delay d* / h against the median
3/2 of the layer measure mu.

usage: python plot_hscaling.py OUT_STEM hscan_r2r7.jsonl hscan_auto.jsonl   (writes OUT_STEM.pdf and OUT_STEM.png)
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out, files = sys.argv[1], sys.argv[2:]
CASES = [("tilted", "Tilted sine"), ("harmonic", "Spherical harmonics"), ("sawtooth", "Sawtooth"), ("sine_band", "Banded sine")]
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, REF = "#1f2328", "#57606a", "#e7e7e4", "#8c959f"

byrun = {}
for f in files:
    for line in open(f):
        r = json.loads(line)
        byrun[r["run"]] = r
SHORT = {(0.01, "tilted"): "r2_tilted", (0.01, "sine_band"): "r2_sine_band", (0.01, "harmonic"): "r3_harmonic",
         (0.01, "sawtooth"): "r3_sawtooth", (0.005, "tilted"): "r4_tilted_h005", (0.005, "sawtooth"): "r4_sawtooth_h005",
         (0.005, "sine_band"): "r4_sine_band_h005", (0.005, "harmonic"): "r5_harmonic_h005"}
for case, _ in CASES:
    SHORT[(0.0025, case)] = "r7_%s_h0025" % case
    for h, tag in ((0.015, "h015"), (0.02, "h02"), (0.03, "h03"), (0.04, "h04")):
        SHORT[(h, case)] = "r8_%s_%s" % (case, tag)
recs = {}
for (h, case), run in SHORT.items():
    r = byrun[run]
    assert abs(r["h"] - h) < 1e-12 and r["case"] == case, run
    recs[(case, h)] = r
LONG = {case: byrun["r9_%s_h0025_L" % case] for case, _ in CASES}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": REF, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.linewidth": 0.8, "pdf.fonttype": 42, "font.family": "serif",
                     "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                     "axes.unicode_minus": False})
fig, axes = plt.subplots(2, 4, figsize=(10.0, 4.9), sharex=True, gridspec_kw={"height_ratios": [1.75, 1.0]})
for j, (case, title) in enumerate(CASES):
    hs = sorted(h for c, h in recs if c == case)
    E = [100 * recs[(case, h)]["E"][0] for h in hs]
    D = [100 * recs[(case, h)]["D"][12] for h in hs]          # d grid is h k / 8, so k = 12 is d = 3h/2
    F = [100 * recs[(case, h)]["E_min"] for h in hs]
    R = [recs[(case, h)]["d_star"] / h for h in hs]
    ax = axes[0, j]
    ax.plot(hs, D, color=ORANGE, lw=1.5, ls=(0, (4, 2.5)), marker="o", ms=3.5, mfc="white", mew=1.2, zorder=2,
            label=r"$D(3h/2)=\|u(t)-u(t-3h/2)\|$, exact solution")
    ax.plot(hs, E, color=BLUE, lw=1.5, marker="o", ms=5, mec="white", mew=0.8, zorder=3,
            label=r"$\mathcal{E}_{\mathrm{st}}=\|v-u\|$, trained network")
    ax.plot(hs, F, color=GREEN, lw=1.5, marker="s", ms=4.5, mec="white", mew=0.8, zorder=3,
            label=r"$\|v(t)-u(t-d^\ast)\|$, delayed solution")
    L = LONG[case]
    ax.plot([0.0025], [100 * L["E"][0]], ls="none", marker="o", ms=5.5, mfc="white", mec=BLUE, mew=1.3, zorder=4,
            label=r"$N=2\times10^5$ at $h=0.0025$")
    ax.plot([0.0025], [100 * L["E_min"]], ls="none", marker="s", ms=5, mfc="white", mec=GREEN, mew=1.3, zorder=4)
    ax.set_title(title, color=INK, fontsize=10)
    ax.set_ylim(0, 1.12 * max(E))
    if j == 0:
        ax.set_ylabel("space-time relative $L_1$ error (%)")
        k = hs.index(0.03)
        ax.annotate(r"$\mathcal{E}_{\mathrm{st}}$", (hs[k], E[k]), xytext=(-5, 6), textcoords="offset points", ha="right",
                    va="bottom", color=INK, fontsize=9)
        ax.annotate(r"$D(3h/2)$", (hs[k], D[k]), xytext=(5, -6), textcoords="offset points", ha="left", va="top",
                    color=INK, fontsize=9)
        ax.annotate(r"$\|v(t)-u(t-d^\ast)\|$", (hs[-1], F[-1]), xytext=(0, 6), textcoords="offset points", ha="right", color=INK,
                    fontsize=9)
    ax2 = axes[1, j]
    ax2.axhline(1.5, color=REF, lw=1.0, ls=(0, (4, 2.5)), zorder=1)
    ax2.plot(hs, R, color=BLUE, lw=1.5, marker="o", ms=5, mec="white", mew=0.8, zorder=3)
    ax2.set_ylim(1.0, 2.0)
    ax2.set_xlabel("$h$")
    if j == 0:
        ax2.set_ylabel(r"delay $d^\ast/h$")
        ax2.annotate(r"median of $\mu$: $3/2$", (0.041, 1.5), xytext=(0, -11), textcoords="offset points", ha="right",
                     color=INK2, fontsize=8.5)
    for a in (ax, ax2):
        a.set_xlim(0, 0.0425)
        a.set_xticks([0, 0.01, 0.02, 0.03, 0.04])
        a.grid(True, color=GRID, lw=0.7)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
h, l = axes[0, 0].get_legend_handles_labels()
order = [1, 0, 2, 3]
fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=4, frameon=False, fontsize=9,
           bbox_to_anchor=(0.5, 1.0), labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.8, w_pad=1.0)
fig.savefig(out + ".pdf")
fig.savefig(out + ".png", dpi=200)
print("wrote", out + ".pdf", out + ".png")
