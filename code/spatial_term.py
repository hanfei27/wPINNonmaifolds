"""Spatial term B_lambda of the stability proof (Theorem 1, Step 3) for explicit fronts on the unit sphere.

Flux f(x,u) = (u^2/2) omega(x_3) e_3 x x with omega(z) = 1 + beta z (beta = 0: rigid rotation, a Killing field;
beta > 0: differential rotation, divergence-free but not Killing). Data u_0 = 1 on 0 < theta < pi, 0 otherwise (the
meridian Riemann datum of Section 4.1). On the circle of height z the entropy solution is the Burgers solution at
time omega(z) t: a fan theta/tau on (0, tau) and a shock of speed 1/2; the wrong-speed trial has shock speed sigma.

  B = int int chi_{h,T}((t+s)/2) rho_eta(t-s) int_x int_y Q(v(x,t), u(y,s)) [b(x).grad_x K + b(y).grad_y K] dy dx dt ds,
  Q(a,c) = sgn(a-c)(phi(a)-phi(c)),  K(x,y) = (3/pi) alpha^-2 (1-|x-y|^2/alpha^2)_+^2.

For b = omega e_3 x x the bracket equals k'(r)/r (omega(y_3)-omega(x_3)) e_3.(x x y), r = |x-y|, which vanishes
identically for beta = 0. Q(v(x,t),u(x,s)) is subtracted inside the y-integral (the bracket integrates to zero over
each cap, also for the symmetric discrete cap rule). On the unit sphere the cap area element is r dr dphi exactly.

usage: python spatial_term.py ALPHA SIGMA BETA NTHETA NZ NR NPHI NM NLAG [PROCS]
The z-chunks of the outer x-integral are summed in parallel processes.
"""
import math
import sys
import time
from multiprocessing import Pool

import numpy as np

H, ETA, T = 0.03, 0.005, 1.0


def sig2(x):
    return np.maximum(x, 0.0) ** 2


def zeta(r):
    return 2 * sig2(r - 1) - 4 * sig2(r - 1.5) + 2 * sig2(r - 2)


def front(theta, tau, sigma):
    """Fan theta/tau on (0, tau), state 1 up to the shock at pi + sigma tau, state 0 after (theta in [0, 2 pi))."""
    out = np.where((theta > 0) & (theta < tau), theta / np.maximum(tau, 1e-300), 0.0)
    return np.where((theta >= tau) & (theta < math.pi + sigma * tau), 1.0, out)


def Q(a, c):
    return np.sign(a - c) * 0.5 * (a * a - c * c)


def gauss(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


CFG = {}


def setup(alpha, sigma, beta, nth, nz, nr, nph, nm, nlag):
    c = dict(alpha=alpha, sigma=sigma, beta=beta)
    c["th"] = (np.arange(nth) + 0.5) * 2 * math.pi / nth
    c["wth"] = 2 * math.pi / nth
    c["zz"], c["wz"] = gauss(-1.0, 1.0, nz)
    rr, wr = gauss(0.0, alpha, nr)
    c["ph"] = (np.arange(nph) + 0.5) * 2 * math.pi / nph
    c["gam"] = 2 * np.arcsin(rr / 2)
    kprime_over_r = -(12.0 / (math.pi * alpha ** 4)) * (1 - rr ** 2 / alpha ** 2)
    c["capw"] = (wr * rr * kprime_over_r)[:, None] * (2 * math.pi / nph) * np.ones((1, nph))
    parts = [gauss(H, 2 * H, nm), gauss(2 * H, T - 2 * H, 2 * nm), gauss(T - 2 * H, T - H, nm)]
    mm = np.concatenate([q[0] for q in parts]); wm = np.concatenate([q[1] for q in parts])
    c["mm"], c["wm"] = mm, wm * zeta(mm / H) * zeta((T - mm) / H)
    ll, wl = gauss(-ETA, ETA, nlag)
    c["ll"], c["wl"] = ll, wl * (15 / 16) * np.maximum(1 - (ll / ETA) ** 2, 0) ** 2 / ETA
    return c


def init(cfg):
    CFG.update(cfg)


def chunk(zidx):
    c = CFG
    beta, sigma = c["beta"], c["sigma"]
    omega = lambda z: 1.0 + beta * z
    zc, wzc = c["zz"][zidx], c["wz"][zidx]
    TH, ZC = np.meshgrid(c["th"], zc, indexing="ij")
    rho = np.sqrt(np.maximum(1 - ZC ** 2, 0))
    x = np.stack([rho * np.cos(TH), rho * np.sin(TH), ZC], -1)
    east = np.stack([-np.sin(TH), np.cos(TH), 0 * TH], -1)
    north = np.stack([-ZC * np.cos(TH), -ZC * np.sin(TH), rho], -1)
    cg, sg = np.cos(c["gam"])[:, None], np.sin(c["gam"])[:, None]
    cp, sp = np.cos(c["ph"])[None, :], np.sin(c["ph"])[None, :]
    y = (x[:, :, None, None, :] * cg[..., None]
         + sg[..., None] * (cp[..., None] * east[:, :, None, None, :] + sp[..., None] * north[:, :, None, None, :]))
    thy = np.mod(np.arctan2(y[..., 1], y[..., 0]), 2 * math.pi)
    zy = y[..., 2]
    cross = x[:, :, None, None, 0] * y[..., 1] - x[:, :, None, None, 1] * y[..., 0]
    wgt = c["capw"][None, None] * beta * (zy - ZC[:, :, None, None]) * cross
    wx = c["wth"] * wzc[None, :]
    oy, ox = omega(zy), omega(ZC)
    total = 0.0
    for m, w_m in zip(c["mm"], c["wm"]):
        for l, w_l in zip(c["ll"], c["wl"]):
            t, s = m + l / 2, m - l / 2
            v = front(TH, ox * t, sigma)
            ux = front(TH, ox * s, 0.5)
            uy = front(thy, oy * s, 0.5)
            integrand = (Q(v[:, :, None, None], uy) - Q(v, ux)[:, :, None, None]) * wgt
            total += w_m * w_l * float((integrand.sum(axis=(2, 3)) * wx).sum())
    return total


def spatial_term(alpha, sigma, beta, nth, nz, nr, nph, nm, nlag, procs=1):
    cfg = setup(alpha, sigma, beta, nth, nz, nr, nph, nm, nlag)
    chunks = [np.arange(i, min(i + 2, nz)) for i in range(0, nz, 2)]
    if procs <= 1:
        init(cfg)
        return sum(chunk(z) for z in chunks)
    with Pool(procs, initializer=init, initargs=(cfg,)) as pool:
        return sum(pool.map(chunk, chunks))


if __name__ == "__main__":
    a = [float(v) for v in sys.argv[1:4]] + [int(v) for v in sys.argv[4:10]]
    procs = int(sys.argv[10]) if len(sys.argv) > 10 else 1
    t0 = time.time()
    b = spatial_term(*a, procs=procs)
    print(f"alpha={a[0]} sigma={a[1]} beta={a[2]} grid={a[3:]} B={b:.6e} B/alpha={b / a[0]:.6e} sec={time.time() - t0:.0f}",
          flush=True)
