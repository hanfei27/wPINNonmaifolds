# Minimizing averaged local entropy violations on manifolds

Code for

> Hanfei Zhou and Lei Shi. *Minimizing averaged local entropy violations with neural networks for scalar
> conservation laws on manifolds: sharp L1 stability and convergence.*

This repository replaces the code of the earlier version of this work (arXiv:2505.19036).

A space–time ReLU network `v(x, t)` on the sphere, with the ambient coordinates of `x` and the time `t` as input, is
trained by minimizing the initial mismatch `I_h(v)` plus the positive Kružkov entropy violation integrated over the
centres of localized ReQU test functions. Each Adam step draws fresh test centres and initial points, and the local
entropy residuals are computed by Gauss rules on the support of each test. No test network is trained.

## Layout

```
code/      training, evaluation and plotting scripts
configs/   the arguments of every trained network of the paper, with the SHA-256 of the script that trained it
jobs/      commands.txt: the command line of every trained network and of the computations without training
```

## Requirements

Python 3.11 with PyTorch 2.5.1, NumPy and Matplotlib (`requirements.txt`). Every network was trained on one NVIDIA
RTX 4090; a run of 5×10^4 steps takes about an hour.

## Data sets

| `--case` | Data set in the paper |
|---|---|
| `rarcomp` | Reverse sawtooth |
| `tilted` | Tilted sine |
| `riemann` | Banded Riemann data |
| `sine_band` | Banded sine |
| `sawtooth` | Sawtooth |
| `harmonic` | Spherical harmonics |
| `meridian` with `--beta 0.5` (`layer_wpinn_s2_dr.py`) | Differential rotation (hemisphere step, κ = 1 + z/2) |
| `compare_bl.py` | Buckley–Leverett flux, hemisphere step |

## Scripts

| Script | Use in the paper |
|---|---|
| `layer_wpinn_s2.py` | Algorithm 1: Table 2, Figures 1 and 5 |
| `layer_wpinn_s2_dr.py` | Algorithm 1 under the differential rotation: Table 2, Figure 2 |
| `compare_s2.py`, `compare_bl.py` | Algorithm 1, the wPINN and the PINN on the tilted sine and the Buckley–Leverett flux: Figure 3 |
| `verify_bl_exact.py` | Buckley–Leverett entropy solution against a finite-volume solution |
| `layer_wpinn_s2_ablation.py` | Section 4.4: levels outside the data range (`--cgrid weak`), maximum over the sampled centres (`--objective uniform`), coarse Gauss rule, start from `u_0` (`--init stationary`): Table 3, Figure 4 |
| `certificate_example.py` | Table 4: explicit trial functions |
| `spatial_term.py` | Table 5: spatial term of the stability proof |
| `hscan.py` | errors against the delayed entropy solution `u(t - d)`: Figure 5, Table 6 |
| `diag_lag.py` | delayed errors of single runs (Section 4.6) |
| `layer_wpinn_s2_i0.py` | Table 6: initial error at `t = 0` (`--initial point`) |
| `layer_wpinn_s2_pool.py` | Figure 6: training on a fixed pool of `n` centres (`--pool n`) |
| `posthoc_eval_layer.py` | evaluation of final networks: `E_st`, `E_T`, `I_h`, `V_T` |
| `plot_*.py` | Figures 1–6 |

The scripts are the versions that trained the networks of the paper; the SHA-256 in each file of `configs/` identifies
the script of that run. Their docstrings use the numbering and names of an earlier draft: "layer objective" is the
loss `J_λ`, "uniform objective" the maximum over the centres, "Tilted Burgers" the tilted sine, "Riemann band" the
banded Riemann data, "meridian Riemann datum" the hemisphere step.

## Reproducing the results

Training: one line of `jobs/commands.txt` per network, run from the repository root. Each run writes
`runs/<run>/config.json`, `log.jsonl` (training and evaluation records) and `last.pt` (final network). Run names:
`r2_*`, `r3_*` are the seed-0 networks of Table 2, `r5_*_s1`, `r6_*_s1` seed 1, `r10_*_s2` seed 2, `r21_merdr_s*` the
differential rotation; `r4_*`, `r5_harmonic_h005`, `r7_*`, `r8_*` the cutoff widths of Figure 5 (`h = 0.01` is seed 0
of Table 2) and `r9_*_L` its runs with 2×10^5 steps; `ab_*` the runs of Section 4.4; `ss_*` the fixed pools of
Figure 6.

Evaluation, inside `runs/`:

```bash
python ../code/posthoc_eval_layer.py ../code/layer_wpinn_s2.py last.pt RUN [RUN ...] > posthoc.jsonl   # Tables 2, 3
python ../code/hscan.py ../code/layer_wpinn_s2.py RUN [RUN ...] > hscan.jsonl                          # Figure 5, Table 6
```

Table 2 gives the mean and sample standard deviation over the three seeds of `E_st` and `terminal_avg_rel` in
`posthoc.jsonl` (differential rotation: the last evaluation in `log.jsonl`).

Figures, from the repository root after training:

```bash
mkdir -p figures && cd runs
python ../code/plot_spheres_v2.py ../code/layer_wpinn_s2.py ../figures/spheres_globe globe \
    r2_rarcomp r2_tilted r2_riemann r2_sine_band r3_sawtooth r3_harmonic                   # Figure 1
python ../code/plot_meridian.py ../code/layer_wpinn_s2_dr.py ../figures/meridian_dr \
    r21_merdr_s0 r21_merdr_s1 r21_merdr_s2                                                  # Figure 2
python ../code/plot_riemann_selection.py ../code/layer_wpinn_s2.py ../figures/riemann_selection \
    r2_riemann ab_riemann_weak                                                              # Figure 4
cd ../code
python plot_compare_both.py ../runs/compare_tilted_sine ../runs/compare_buckley_leverett \
    ../figures/training_progress                                                            # Figure 3
cd ..
python code/plot_hscaling.py figures/hscaling HSCAN.jsonl [HSCAN.jsonl ...]                 # Figure 5
python code/plot_sample_size.py SUMMARY.jsonl figures/sample_size                           # Figure 6
```

`plot_hscaling.py` reads the output of `hscan.py` for the runs of Figure 5. `SUMMARY.jsonl` holds one line per
fixed-pool run with the keys `run`, `done`, `n_pool`, `gap_pool_viol` and `gap_fresh_viol` (from its `gap.json`) and
`E_st` (its final evaluation).
