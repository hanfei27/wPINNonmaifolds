"""Integrated versus uniform localized entropy violation on S^2.

Flux f(x,u) = (u^2/2) (a x x) with a = e_3; on every circle of constant colatitude psi
the law reduces to u_t + (u^2/2)_theta = 0 in the longitude theta.  Initial data u0 = 1 on
theta in (0,pi), 0 elsewhere; T = 1.  The entropy solution has a rarefaction fan at theta=0
and a shock theta = pi + t/2.

Every trial function below is piecewise smooth, its smooth parts solve the equation
exactly, and it is continuous across the fan edges.  Hence the Kruzkov residual against a
nonnegative test function xi reduces exactly to integrals over the discontinuity surfaces
theta = theta_k(t):

    R(v, xi, c) = sum_k e_k(c) * int_0^T int_0^pi xi(theta_k(t), psi, t) sin(psi) dpsi dt,
    e_k(c)      = -sigma_k [|v-c|] + [F(v,c)],   F(v,c) = sgn(v-c) (v^2-c^2)/2,

with [g] = g(v_plus) - g(v_minus) (v_plus on the side of larger theta) and sigma_k the
angular speed of the discontinuity.  The script evaluates, for the test family of
Definition 4 with tau = T,

    V_{lambda,T}(v)        = int_0^T int_{S^2} sup_c [R(v, Phi^{y,s}, c)]_+ dV(y) ds,
    T Vol L^+_{lambda,T}(v) = T * 4 pi * max_{y,s} sup_c [R(v, Phi^{y,s}, c)]_+,

by tensor Gauss-Legendre quadrature, and compares them with the exact terminal L1 error.
The maximum over centres is taken over the quadrature centres, so the uniform value is a
lower bound for the supremum.
"""
import json
import math
import sys

import numpy as np

T, H, ETA = 1.0, 0.03, 0.005
C_GRID = np.linspace(0.0, 1.0, 401)


def sigma2(r):
    return np.maximum(r, 0.0) ** 2


def zeta(r):
    return 2 * sigma2(r - 1) - 4 * sigma2(r - 1.5) + 2 * sigma2(r - 2)


def chi(s):
    return zeta(s / H) * zeta((T - s) / H)


def rho_eta(r):
    return (15.0 / 16.0) / ETA * sigma2(1 - (r / ETA) ** 2)


def kruzkov_flux(v, c):
    return np.sign(v - c) * (v * v - c * c) / 2


def jump_coefficient(v_minus, v_plus, speed):
    c = C_GRID
    du = np.abs(v_plus - c) - np.abs(v_minus - c)
    dF = kruzkov_flux(v_plus, c) - kruzkov_flux(v_minus, c)
    return -speed * du + dF


TRIALS = {
    # name: (list of (theta0, speed, v_minus, v_plus)), exact terminal L1 error at T=1
    "entropy solution": ([(math.pi, 0.5, 1.0, 0.0)], 0.0),
    "expansion shock": ([(0.0, 0.5, 0.0, 1.0), (math.pi, 0.5, 1.0, 0.0)], 0.5),
    "shock speed 0.45": ([(math.pi, 0.45, 1.0, 0.0)], 2 * 0.05),
    "shock speed 0.60": ([(math.pi, 0.60, 1.0, 0.0)], 2 * 0.10),
}


def gl(n, a, b):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def surface_integrals(theta_y, psi_y, s, alpha, discontinuities, nt=16, npsi=32):
    """I_k for a batch of centres (theta_y array) at fixed (psi_y, s)."""
    d_alpha = 2 * math.asin(min(1.0, alpha / 2))
    t, wt = gl(nt, s - ETA, s + ETA)
    temporal = chi((t + s) / 2) * rho_eta(t - s) * wt
    lo, hi = max(0.0, psi_y - 1.01 * d_alpha), min(math.pi, psi_y + 1.01 * d_alpha)
    psi, wpsi = gl(npsi, lo, hi)
    cK = 3.0 / (math.pi * alpha * alpha)
    out = []
    for theta0, speed, _, _ in discontinuities:
        theta_k = theta0 + speed * t                                   # (nt,)
        cos_d = (np.sin(psi)[None, None, :] * math.sin(psi_y)
                 * np.cos(theta_k[None, :, None] - theta_y[:, None, None])
                 + np.cos(psi)[None, None, :] * math.cos(psi_y))
        dist2 = 2 - 2 * cos_d
        K = cK * sigma2(1 - dist2 / alpha ** 2)
        weights = temporal[None, :, None] * (wpsi * np.sin(psi))[None, None, :]
        out.append((K * weights).sum(axis=(1, 2)))
    return out


def certificate(name, alpha, n_s=24, n_psi_y=64, n_theta=48):
    discontinuities, error = TRIALS[name]
    e = [jump_coefficient(vm, vp, sp) for _, sp, vm, vp in discontinuities]
    d_alpha = 2 * math.asin(min(1.0, alpha / 2))
    # centre times: the cutoff vanishes outside (h - eta, T - h + eta)
    segments = [(H - ETA, 2 * H + ETA), (2 * H + ETA, T - 2 * H - ETA), (T - 2 * H - ETA, T - H + ETA)]
    s_nodes, s_w = zip(*(gl(n_s, a, b) for a, b in segments))
    s_nodes, s_w = np.concatenate(s_nodes), np.concatenate(s_w)
    psi_y_nodes, psi_y_w = gl(n_psi_y, 0.0, math.pi)
    integral, peak = 0.0, 0.0
    for s, ws in zip(s_nodes, s_w):
        for psi_y, wpy in zip(psi_y_nodes, psi_y_w):
            sp = math.sin(psi_y)
            near_pole = sp <= math.sin(d_alpha)
            half = math.pi if near_pole else math.asin(min(1.0, math.sin(d_alpha) / sp)) + 0.6 * ETA + 1e-3
            centres = [(th0 + spd * s) % (2 * math.pi) for th0, spd, _, _ in discontinuities]
            gaps = [abs((a - b + math.pi) % (2 * math.pi) - math.pi) for i, a in enumerate(centres) for b in centres[i + 1:]]
            if half >= math.pi / 2 or any(g < 2 * half for g in gaps):
                windows = [(0.0, 2 * math.pi, 4 * n_theta)]
            else:
                windows = [(c - half, c + half, n_theta) for c in centres]
            for a, b, n in windows:
                th, wth = gl(n, a, b)
                I = surface_integrals(th, psi_y, s, alpha, discontinuities)
                R = sum(Ik[:, None] * ek[None, :] for Ik, ek in zip(I, e))
                local = np.maximum(R, 0.0).max(axis=1)
                integral += ws * wpy * sp * float((local * wth).sum())
                peak = max(peak, float(local.max()))
    return {"trial": name, "alpha": alpha, "terminal_L1_error": error,
            "integrated_violation": integral, "uniform_bound": T * 4 * math.pi * peak}


if __name__ == "__main__":
    alphas = [float(a) for a in sys.argv[1:]] or [0.3, 0.15, 0.075]
    rows = [certificate(name, alpha) for alpha in alphas for name in TRIALS]
    for r in rows:
        print(f"{r['trial']:18s} alpha={r['alpha']:<6} err={r['terminal_L1_error']:.4f} "
              f"V={r['integrated_violation']:.4f} uniform={r['uniform_bound']:.3f}", flush=True)
    json.dump(rows, open("certificate_results.json", "w"), indent=1)
