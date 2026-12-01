"""Layer-objective wPINN on the unit sphere with the localized ReQU test family (sample-size version).

Identical to layer_wpinn_s2_ablation.py at the default arguments; adds the sample-size study:
  --pool N     draw N centres once; every step draws its --centres (with replacement) from these N, so training
               minimizes the empirical objective of one sample of N centres (initial pairs stay fresh);
  final line   {"gap_fresh_viol", "gap_pool_viol"}: the violation term A0 * mean(ls [R]_+) with the training
               quadrature on --gap-centres fresh centres and on the pool (population vs empirical violation);
  --eval-ckpt  load a checkpoint, print the same diagnostic and exit (used for runs with fresh centres).

This is the algorithm of Sections 3-4 of the AMO manuscript:
  trial      : fully connected ReLU network v(x,t), x in S^2 (ambient coordinates), output clipped to [-M,M];
  tests      : Phi^{y,s}_{lambda,tau}(x,t) = chi_{h,tau}((t+s)/2) rho_eta(t-s) K_alpha^ext(x,y)  (Definition 1);
  residual   : R(v,Phi,c) = int int ( -|v-c| d_t Phi - g(F~(v,c), grad Phi) ) dV dt  (Kruzkov pairs);
  objective  : J(v) = I_h(v) + V_lambda(v)            (integrated violation, Proposition 2)
               or I_h(v) + A_T sup [R]_+               (uniform objective, Theorem 3);
  initial    : I_h(v) = int ||v(q) - u_0||_1 dmu(q), q ~ mu = law of m + z/2 (Section 3.4);
  output     : averaged trace  v_hat_tau = int v(tau - q) dmu(q).
Each test residual is computed with a support-fitted Gauss rule (exact sphere-cap area element, nodes symmetric
about the time centre); the centre integral of V_lambda is sampled afresh at every step.

Flux f(x,u) = (u^2/2) b(x), b(x) = a x x for a unit axis a (geometry compatible: b is a Killing field). On every
circle around the axis the law reduces to u_t + (u^2/2)_theta = 0, which gives the exact solutions below.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn

p = argparse.ArgumentParser()
p.add_argument("--case", required=True, choices=["rarcomp", "tilted", "riemann", "sine_band", "sawtooth", "harmonic"])
p.add_argument("--objective", default="integrated", choices=["integrated", "uniform"])
p.add_argument("--alpha", type=float, default=0.2)
p.add_argument("--h", type=float, default=0.03)
p.add_argument("--eta", type=float, default=0.005)
p.add_argument("--width", type=int, default=128)
p.add_argument("--depth", type=int, default=6)
p.add_argument("--act", default="relu", choices=["relu", "tanh"])
p.add_argument("--centres", type=int, default=2048)
p.add_argument("--nr", type=int, default=6)
p.add_argument("--nphi", type=int, default=16)
p.add_argument("--nt", type=int, default=8)
p.add_argument("--nc", type=int, default=41)
p.add_argument("--n0", type=int, default=32768)
p.add_argument("--w0", type=float, default=1.0, help="weight of the initial-layer term (theory: 1)")
p.add_argument("--steps", type=int, default=100000)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--lr-min", type=float, default=1e-5)
p.add_argument("--pT", type=float, default=0.5, help="fraction of sampled centres with horizon tau = T")
p.add_argument("--eval-every", type=int, default=2000)
p.add_argument("--eval-centres", type=int, default=16384)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--cgrid", default="kruzkov", choices=["kruzkov", "weak"], help="weak: c outside the range only (weak form, no entropy)")
p.add_argument("--init", default="random", choices=["random", "expansion", "stationary"],
               help="expansion: pretrain on the non-entropic weak solution (rarcomp); stationary: pretrain on v(x,t) = u0(x)")
p.add_argument("--fixed-centres", action="store_true", help="ablation: draw the test centres once and reuse them at every step")
p.add_argument("--viol-power", type=float, default=1.0, help="ablation: penalize [R]_+^p instead of [R]_+ (theory: p = 1)")
p.add_argument("--pool", type=int, default=0, help="sample-size study: draw this many centres once and take every step's centres from them (0 = fresh centres)")
p.add_argument("--gap-centres", type=int, default=262144, help="fresh centres for the final sample-size diagnostic")
p.add_argument("--eval-ckpt", default="", help="load this checkpoint, print the sample-size diagnostic and exit")
p.add_argument("--pretrain-steps", type=int, default=3000)
p.add_argument("--hours", type=float, default=0.0, help="wall-clock cap in hours (0 = none)")
p.add_argument("--check-exact", action="store_true", help="print exact-solution diagnostics and exit")
p.add_argument("--out", required=True)
args = p.parse_args()

assert 0 < args.eta < args.h / 4, "need eta < h/4"
dev = torch.device("cuda")
torch.manual_seed(args.seed)
np.random.seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
os.makedirs(args.out, exist_ok=False)

ALPHA, H, ETA, M = args.alpha, args.h, args.eta, 1.0
E3 = torch.tensor([0.0, 0.0, 1.0], device=dev)
E1 = torch.tensor([1.0, 0.0, 0.0], device=dev)
E2 = torch.tensor([0.0, 1.0, 0.0], device=dev)
HARM_C1 = 0.5 * math.sqrt(15.0 / math.pi)
HARM_C3 = 0.75 * math.sqrt(35.0 / (2.0 * math.pi))
if args.case in ("tilted", "sawtooth"):
    AXIS = torch.tensor([1.0, 1.0, 1.0], device=dev) / math.sqrt(3.0)
    PV = torch.tensor([1.0, -1.0, 0.0], device=dev) / math.sqrt(2.0)
    QV = torch.tensor([1.0, 1.0, -2.0], device=dev) / math.sqrt(6.0)
else:
    AXIS, PV, QV = E3, E1, E2
T = 1.5 if args.case == "tilted" else 1.0
KAPPA = math.pi if args.case in ("sine_band", "sawtooth") else 1.0      # f(x,u) = kappa (u^2/2) a x x
CMIN, CMAX = {"rarcomp": (0.0, 1.0), "harmonic": (-0.84, 0.84)}.get(args.case, (-1.0, 1.0))
A0 = 4.0 * math.pi
C_EVAL = torch.linspace(CMIN, CMAX, args.nc, device=dev)   # Kruzkov levels; certificates always use these
C_GRID = C_EVAL if args.cgrid == "kruzkov" else torch.tensor([CMIN - 1.0, CMAX + 1.0], device=dev)


# ----------------------------------------------------------------------------------------------------------
# geometry, data and exact entropy solutions
# ----------------------------------------------------------------------------------------------------------
def velocity(x):
    return torch.cross(AXIS.expand_as(x), x, dim=-1)


def frame(x):
    """Distance r to the axis and longitude theta in (-pi, pi] around it (a x P = Q)."""
    r = torch.linalg.vector_norm(velocity(x), dim=-1)
    th = torch.atan2((x * QV).sum(-1), (x * PV).sum(-1))
    return r, th


def u0(x):
    r, th = frame(x)
    if args.case == "rarcomp":
        tp = torch.remainder(th, 2 * math.pi)
        return r * (1.0 - tp / (2 * math.pi))
    if args.case == "tilted":
        return -r * torch.sin(th)
    if args.case == "sawtooth":
        return r * th / math.pi
    if args.case == "harmonic":
        x1, x2, x3 = x.unbind(dim=1)
        return x2 * x3 * (HARM_C1 + HARM_C3 * (3.0 * x1 ** 2 - x2 ** 2))
    band = (x[:, 2].abs() <= 1.0 / math.sqrt(2.0)).to(x.dtype)
    if args.case == "sine_band":
        return -torch.sin(th) * band
    return torch.sign(th) * band


def exact(x, t):
    """Entropy solution; t is a tensor broadcastable to x[:, 0]."""
    r, th = frame(x)
    t = torch.as_tensor(t, dtype=x.dtype, device=x.device).expand_as(r)
    if args.case == "rarcomp":
        # per circle: u = r G(theta, r t), G = theta/s on (0,s), (2pi-theta)/(2pi-s) on (s,2pi)
        tp = torch.remainder(th, 2 * math.pi)
        s = r * t
        fan = tp / torch.clamp(s, min=1e-12)
        lin = (2 * math.pi - tp) / (2 * math.pi - s)
        return r * torch.where(tp < s, fan, lin)
    if args.case == "riemann":
        band = (x[:, 2].abs() <= 1.0 / math.sqrt(2.0)).to(x.dtype)
        val = torch.where(t > 0, torch.clamp(th / torch.clamp(t, min=1e-12), -1.0, 1.0), torch.sign(th))
        return val * band
    if args.case == "sawtooth":
        return r * th / (math.pi * (1.0 + r * t))
    if args.case == "harmonic":
        return hopf_lax(x, float(t.reshape(-1)[0]))
    amp = r
    if args.case == "sine_band":
        # per circle u_t + pi (u^2/2)_theta = 0 with data -sin(theta): u = W(theta, pi t)
        amp = torch.ones_like(r)
        t = math.pi * t
    # u = amp w, w = -sin(theta0), theta = theta0 - s sin(theta0), s = amp t; stationary shock at theta = 0
    s = amp * t
    a = th.abs()
    lo = torch.where(s > 1, torch.arccos(torch.clamp(1.0 / torch.clamp(s, min=1e-12), max=1.0)), torch.zeros_like(s))
    hi = torch.full_like(s, math.pi)
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        f = mid - s * torch.sin(mid) - a
        lo = torch.where(f < 0, mid, lo)
        hi = torch.where(f < 0, hi, mid)
    th0 = 0.5 * (lo + hi)
    val = torch.sign(th) * (-amp * torch.sin(th0))
    if args.case == "sine_band":
        val = val * (x[:, 2].abs() <= 1.0 / math.sqrt(2.0)).to(x.dtype)
    return val


def hopf_lax(x, t):
    """Exact entropy solution on every circle about e3 (kappa = 1) by the Hopf-Lax formula:
    u = (theta - y*)/t, y* = argmin_y U0(y) + (theta - y)^2/(2t), U0' = u0 along the circle."""
    if t <= 0:
        return u0(x)
    r, th = frame(x)
    r, th, z = r.double(), th.double(), x[:, 2].double()

    def U0(rr, zz, y):
        c = torch.cos(y)
        return rr * zz * (HARM_C1 * (1.0 - c) + HARM_C3 * rr ** 2 * (-(4.0 / 3.0) * c ** 3 + c + 1.0 / 3.0))

    L = t * 0.84 + 1e-3
    g1 = torch.linspace(-L, L, 2049, device=dev, dtype=torch.float64)
    dy = 2 * L / 2048
    g2 = torch.linspace(-2 * dy, 2 * dy, 257, device=dev, dtype=torch.float64)
    out = torch.empty_like(r)
    for i in range(0, r.shape[0], 4096):
        rr, zz, tt = r[i:i + 4096, None], z[i:i + 4096, None], th[i:i + 4096, None]
        y = tt + g1[None, :]
        k = (U0(rr, zz, y) + (tt - y) ** 2 / (2 * t)).argmin(dim=1)
        y = y.gather(1, k[:, None]) + g2[None, :]
        k = (U0(rr, zz, y) + (tt - y) ** 2 / (2 * t)).argmin(dim=1)
        out[i:i + 4096] = (tt[:, 0] - y.gather(1, k[:, None])[:, 0]) / t
    return out.float()


def expansion_solution(x, t):
    """Non-entropic weak solution of rarcomp: expansion shock from 0 to r moving at speed r/2."""
    r, th = frame(x)
    t = torch.as_tensor(t, dtype=x.dtype, device=x.device).expand_as(r)
    tp = torch.remainder(th, 2 * math.pi)
    s = r * t
    lin = (2 * math.pi - tp) / (2 * math.pi - s)
    return r * torch.where(tp < 0.5 * s, torch.zeros_like(tp), torch.where(tp < s, torch.ones_like(tp), lin))


def sphere_uniform(n, gen=None):
    z = torch.randn(n, 3, device=dev, generator=gen)
    return z / torch.linalg.vector_norm(z, dim=-1, keepdim=True)


# ----------------------------------------------------------------------------------------------------------
# network
# ----------------------------------------------------------------------------------------------------------
class Net(nn.Module):
    def __init__(self, width, depth, act):
        super().__init__()
        a = nn.ReLU if act == "relu" else nn.Tanh
        layers, d = [], 4
        for _ in range(depth):
            layers += [nn.Linear(d, width), a()]
            d = width
        last = nn.Linear(d, 1)
        nn.init.uniform_(last.weight, -1e-3, 1e-3)
        nn.init.zeros_(last.bias)
        layers.append(last)
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        z = torch.cat([x, 2.0 * t / T - 1.0], dim=-1)
        return torch.clamp(self.net(z).squeeze(-1), -M, M)


net = Net(args.width, args.depth, args.act).to(dev)
opt = torch.optim.Adam(net.parameters(), lr=args.lr)


def batched(x, t, chunk=1 << 20):
    out = [net(x[i:i + chunk], t[i:i + chunk]) for i in range(0, x.shape[0], chunk)]
    return torch.cat(out)


# ----------------------------------------------------------------------------------------------------------
# localized ReQU tests (Definition 1) and support-fitted quadrature
# ----------------------------------------------------------------------------------------------------------
def sq(r):
    return torch.clamp(r, min=0.0) ** 2


def zeta(r):
    r = torch.clamp(r, max=2.0)        # zeta = 1 for r >= 2; clamping avoids float32 cancellation of the squares
    return 2 * sq(r - 1) - 4 * sq(r - 1.5) + 2 * sq(r - 2)


def dzeta(r):
    r = torch.clamp(r, max=2.0)
    return 4 * torch.clamp(r - 1, min=0) - 8 * torch.clamp(r - 1.5, min=0) + 4 * torch.clamp(r - 2, min=0)


def chi(sp, tau):
    return zeta(sp / H) * zeta((tau - sp) / H)


def dchi(sp, tau):
    return (dzeta(sp / H) * zeta((tau - sp) / H) - zeta(sp / H) * dzeta((tau - sp) / H)) / H


def rho(r):
    return (15.0 / 16.0) / ETA * torch.clamp(1 - (r / ETA) ** 2, min=0) ** 2


def drho(r):
    return -(15.0 / 4.0) * r / ETA ** 3 * torch.clamp(1 - (r / ETA) ** 2, min=0)


def gauss(n, a, b):
    x, w = np.polynomial.legendre.leggauss(n)
    x = 0.5 * (b - a) * x + 0.5 * (b + a)
    w = 0.5 * (b - a) * w
    return torch.tensor(x, device=dev, dtype=torch.float32), torch.tensor(w, device=dev, dtype=torch.float32)


R_N, R_W = gauss(args.nr, 0.0, ALPHA ** 2 / 2)                    # r = 1 - x.y on the cap |x-y| <= alpha
PHI_N = 2 * math.pi * (torch.arange(args.nphi, device=dev) + 0.5) / args.nphi
PHI_W = 2 * math.pi / args.nphi
T_N, T_W = gauss(args.nt, -ETA, ETA)                                # t - s, symmetric about the time centre
SPACE_W = (R_W[:, None] * PHI_W).expand(args.nr, args.nphi).reshape(-1)  # exact area element dr dphi
Q_CAP = 1.0 - 2.0 * R_N / ALPHA ** 2                                # 1 - |x-y|^2/alpha^2
K_CAP = (3.0 / (math.pi * ALPHA ** 2)) * Q_CAP ** 2                 # c_2 alpha^-2 sigma_2(...), c_2 = 3/pi


def sample_centres(n, gen=None, tau_terminal=None):
    y = sphere_uniform(n, gen)
    u = torch.rand(n, 2, device=dev, generator=gen)
    if tau_terminal is None:
        tau = torch.where(u[:, 0] < args.pT, torch.full_like(u[:, 0], T), 4 * H + (T - 4 * H) * torch.rand(n, device=dev, generator=gen))
    else:
        tau = torch.full((n,), float(tau_terminal), device=dev)
    lo, hi = H - ETA / 2, tau - H + ETA / 2                           # tests vanish for s outside (lo, hi)
    s = lo + (hi - lo) * u[:, 1]
    return y, s, tau, (hi - lo)


def test_nodes(y, s, tau):
    """Nodes and weights of all tests: x (B,S,3), t (B,Tn), K-part arrays and time factors."""
    ref = torch.where((y[:, :1].abs() < 0.9), E1.expand_as(y), E2.expand_as(y))
    e1 = torch.cross(y, ref, dim=-1)
    e1 = e1 / torch.linalg.vector_norm(e1, dim=-1, keepdim=True)
    e2 = torch.cross(y, e1, dim=-1)
    rr = R_N[:, None].expand(args.nr, args.nphi).reshape(-1)
    ph = PHI_N[None, :].expand(args.nr, args.nphi).reshape(-1)
    rad = torch.sqrt(rr * (2 - rr))
    x = (1 - rr)[None, :, None] * y[:, None, :] + rad[None, :, None] * (
        torch.cos(ph)[None, :, None] * e1[:, None, :] + torch.sin(ph)[None, :, None] * e2[:, None, :])
    x = x / torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    K = K_CAP[:, None].expand(args.nr, args.nphi).reshape(-1)[None, :].expand(y.shape[0], -1)
    q = Q_CAP[:, None].expand(args.nr, args.nphi).reshape(-1)[None, :]
    bK = (12.0 / (math.pi * ALPHA ** 4)) * q * (velocity(x.reshape(-1, 3)).reshape(x.shape) * y[:, None, :]).sum(-1)
    t = s[:, None] + T_N[None, :]
    mid = 0.5 * (t + s[:, None])
    lag = T_N[None, :].expand_as(t)
    B = chi(mid, tau[:, None]) * rho(lag)
    dB = 0.5 * dchi(mid, tau[:, None]) * rho(lag) + chi(mid, tau[:, None]) * drho(lag)
    return x, t, K, bK, B, dB


def residuals(y, s, tau, grad=True, cgrid=None):
    """Max over the c grid of R(v, Phi^{y,s}_{lambda,tau}, c) for every centre, and the maximizing c."""
    x, t, K, bK, B, dB = test_nodes(y, s, tau)
    nb, ns, nt = x.shape[0], x.shape[1], t.shape[1]
    xx = x[:, :, None, :].expand(nb, ns, nt, 3).reshape(-1, 3)
    tt = t[:, None, :].expand(nb, ns, nt).reshape(-1, 1)
    with torch.set_grad_enabled(grad):
        v = batched(xx, tt).reshape(nb, ns, nt)
    w = SPACE_W[None, :, None] * T_W[None, None, :]
    a1 = (w * K[:, :, None] * dB[:, None, :])                      # weight of -|v-c|
    a2 = KAPPA * (w * bK[:, :, None] * B[:, None, :])              # weight of -|v-c| (v+c)/2
    with torch.no_grad():
        vd = v.detach()
        best = torch.full((nb,), -float("inf"), device=dev)
        cbest = torch.zeros(nb, device=dev)
        for c in (C_GRID if cgrid is None else cgrid):
            ab = (vd - c).abs()
            rc = -(ab * (a1 + a2 * 0.5 * (vd + c))).sum(dim=(1, 2))
            better = rc > best
            best = torch.where(better, rc, best)
            cbest = torch.where(better, c.expand_as(cbest), cbest)
    if not grad:
        return best, cbest
    c = cbest[:, None, None]
    r = -((v - c).abs() * (a1 + a2 * 0.5 * (v + c))).sum(dim=(1, 2))
    return r, cbest


# ----------------------------------------------------------------------------------------------------------
# initial layer mu and averaged traces
# ----------------------------------------------------------------------------------------------------------
beta33 = torch.distributions.Beta(torch.tensor(3.0, device=dev), torch.tensor(3.0, device=dev))


def sample_q(n):
    m = H * (1.0 + 0.5 * (torch.rand(n, device=dev) + torch.rand(n, device=dev)))   # density h^-1 zeta'(m/h)
    z = ETA * (2.0 * beta33.sample((n,)) - 1.0)                                     # density rho_eta
    return m + 0.5 * z


def mu_rule(nm=6, nz=8):
    m1, w1 = gauss(nm, H, 1.5 * H)
    m2, w2 = gauss(nm, 1.5 * H, 2 * H)
    m = torch.cat([m1, m2])
    wm = torch.cat([w1 * dzeta(m1 / H) / H, w2 * dzeta(m2 / H) / H])
    z, wz = gauss(nz, -ETA, ETA)
    wz = wz * rho(z)
    q = (m[:, None] + 0.5 * z[None, :]).reshape(-1)
    wq = (wm[:, None] * wz[None, :]).reshape(-1)
    return q, wq / wq.sum()


MU_Q, MU_W = mu_rule()


def initial_layer_loss(n):
    x = sphere_uniform(n)
    q = sample_q(n)[:, None]
    return A0 * (net(x, q) - u0(x)).abs().mean()


# ----------------------------------------------------------------------------------------------------------
# evaluation grid and metrics
# ----------------------------------------------------------------------------------------------------------
def sphere_grid(nz=64, nl=128):
    z, wz = gauss(nz, -1.0, 1.0)
    lon = 2 * math.pi * (torch.arange(nl, device=dev) + 0.5) / nl
    zz = z[:, None].expand(nz, nl).reshape(-1)
    ll = lon[None, :].expand(nz, nl).reshape(-1)
    rr = torch.sqrt(torch.clamp(1 - zz ** 2, min=0))
    x = torch.stack([rr * torch.cos(ll), rr * torch.sin(ll), zz], dim=-1)
    w = (wz[:, None] * (2 * math.pi / nl)).expand(nz, nl).reshape(-1)
    return x, w


GX, GW = sphere_grid(128, 256)
TG, TW = gauss(24, 0.0, T)
EXACT_TG = torch.stack([exact(GX, float(tk)) for tk in TG])
EXACT_T = exact(GX, T)
if args.check_exact:
    u0g = u0(GX)
    print(json.dumps(dict(case=args.case, T=T,
        max_abs_u0=float(u0g.abs().max()), max_abs_uT=float(EXACT_T.abs().max()),
        mass_t=[round(float((GW * EXACT_TG[k]).sum()), 6) for k in range(0, len(TG), 4)],
        mass_0=float((GW * u0g).sum()), mass_T=float((GW * EXACT_T).sum()),
        L1_u0_vs_exact_first_node=float((GW * (u0g - EXACT_TG[0]).abs()).sum()),
        t_first_node=float(TG[0]), norm_uT=float((GW * EXACT_T.abs()).sum()))))
    raise SystemExit(0)
EVAL_GEN = torch.Generator(device=dev)
EVAL_GEN.manual_seed(12345)
EVAL_CENTRES = sample_centres(args.eval_centres, EVAL_GEN, tau_terminal=T)


@torch.no_grad()
def evaluate():
    net.eval()
    out = {}
    num = den = 0.0
    for k, (tk, wk) in enumerate(zip(TG, TW)):
        tt = torch.full((GX.shape[0], 1), float(tk), device=dev)
        v = net(GX, tt)
        u = EXACT_TG[k]
        num += float(wk) * float((GW * (v - u).abs()).sum())
        den += float(wk) * float((GW * u.abs()).sum())
    out["E_st"] = num / den
    uT = EXACT_T
    nT = float((GW * uT.abs()).sum())
    vT = net(GX, torch.full((GX.shape[0], 1), T, device=dev))
    out["terminal_raw_abs"] = float((GW * (vT - uT).abs()).sum())
    out["terminal_raw_rel"] = out["terminal_raw_abs"] / nT
    vhat = torch.zeros_like(uT)
    ih = torch.zeros_like(uT)
    u0g = u0(GX)
    for q, wq in zip(MU_Q, MU_W):
        vhat += wq * net(GX, torch.full((GX.shape[0], 1), T - float(q), device=dev))
        ih += wq * (net(GX, torch.full((GX.shape[0], 1), float(q), device=dev)) - u0g).abs()
    out["terminal_avg_abs"] = float((GW * (vhat - uT).abs()).sum())
    out["terminal_avg_rel"] = out["terminal_avg_abs"] / nT
    out["I_h"] = float((GW * ih).sum())
    y, s, tau, ls = EVAL_CENTRES
    vals = []
    for i in range(0, y.shape[0], 1024):
        r, _ = residuals(y[i:i + 1024], s[i:i + 1024], tau[i:i + 1024], grad=False, cgrid=C_EVAL)
        vals.append(r)
    r = torch.cat(vals)
    out["V_T"] = float(A0 * (ls * torch.clamp(r, min=0)).mean())       # integrated violation, horizon T
    out["uniform_T"] = float(A0 * T * torch.clamp(r, min=0).max())    # A_T times sampled sup
    out["certificate_T"] = out["I_h"] + out["V_T"]
    net.train()
    return out


# ----------------------------------------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------------------------------------
cfg = vars(args).copy()
import hashlib
cfg.update(T=T, CMIN=CMIN, CMAX=CMAX, M=M, KAPPA=KAPPA, nodes_per_test=args.nr * args.nphi * args.nt,
           script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest())
json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=1)
log = open(os.path.join(args.out, "log.jsonl"), "w")
if args.init != "random":
    assert args.init == "stationary" or args.case == "rarcomp"
    target = expansion_solution if args.init == "expansion" else (lambda x, t: u0(x))
    popt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for k in range(args.pretrain_steps):
        xs = sphere_uniform(65536)
        ts = T * torch.rand(65536, 1, device=dev)
        lp = (net(xs, ts) - target(xs, ts[:, 0])).abs().mean()
        popt.zero_grad(set_to_none=True)
        lp.backward()
        popt.step()
    with torch.no_grad():
        xs = sphere_uniform(65536)
        ts = T * torch.rand(65536, 1, device=dev)
        print(json.dumps(dict(pretrain_L1_to_target=float((net(xs, ts) - target(xs, ts[:, 0])).abs().mean()))), flush=True)
FIXED_CENTRES = sample_centres(args.centres) if args.fixed_centres else None
POOL = sample_centres(args.pool) if args.pool > 0 else None
GAP_GEN = torch.Generator(device=dev)
GAP_GEN.manual_seed(20261127)


def violation_mean(cent, chunk=2048):
    """A0 * mean over the given centres of ls * max_c [R]_+, training quadrature and training levels."""
    y, s, tau, ls = cent
    tot = 0.0
    for i in range(0, y.shape[0], chunk):
        r, _ = residuals(y[i:i + chunk], s[i:i + chunk], tau[i:i + chunk], grad=False)
        tot += float((ls[i:i + chunk] * torch.clamp(r, min=0)).sum())
    return A0 * tot / y.shape[0]


def gap_report():
    net.eval()
    out = dict(gap_fresh_viol=violation_mean(sample_centres(args.gap_centres, gen=GAP_GEN)), n_fresh=args.gap_centres)
    cent = POOL if POOL is not None else FIXED_CENTRES
    if cent is not None:
        out.update(gap_pool_viol=violation_mean(cent), n_pool=int(cent[0].shape[0]))
    print(json.dumps(out), flush=True)
    json.dump(out, open(os.path.join(args.out, "gap.json"), "w"))


if args.eval_ckpt:
    net.load_state_dict(torch.load(args.eval_ckpt, map_location=dev, weights_only=False)["model"])
    gap_report()
    sys.exit(0)
t_start = time.time()
best_cert = float("inf")
for step in range(args.steps + 1):
    if step % args.eval_every == 0 or step == args.steps:
        ev = evaluate()
        ev.update(step=step, seconds=time.time() - t_start, lr=opt.param_groups[0]["lr"])
        log.write(json.dumps(ev) + "\n")
        log.flush()
        print(json.dumps(ev), flush=True)
        torch.save({"model": net.state_dict(), "step": step, "config": cfg}, os.path.join(args.out, "last.pt"))
        if ev["certificate_T"] < best_cert:
            best_cert = ev["certificate_T"]
            torch.save({"model": net.state_dict(), "step": step, "config": cfg, "eval": ev}, os.path.join(args.out, "best_cert.pt"))
    if step == args.steps or (args.hours > 0 and time.time() - t_start > 3600 * args.hours):
        break
    lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * step / args.steps))
    for g in opt.param_groups:
        g["lr"] = lr
    if POOL is not None:
        idx = torch.randint(0, args.pool, (args.centres,), device=dev)
        y, s, tau, ls = POOL[0][idx], POOL[1][idx], POOL[2][idx], POOL[3][idx]
    else:
        y, s, tau, ls = FIXED_CENTRES if args.fixed_centres else sample_centres(args.centres)
    r, _ = residuals(y, s, tau, grad=True)
    pos = torch.clamp(r, min=0) ** args.viol_power
    if args.objective == "integrated":
        viol = A0 * (ls * pos).mean()
    else:
        viol = A0 * T * pos.max()
    ini = initial_layer_loss(args.n0)
    loss = args.w0 * ini + viol
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if step % 200 == 0:
        print(json.dumps(dict(step=step, loss=float(loss), I_h_mc=float(ini), viol_mc=float(viol), lr=lr,
                              seconds=round(time.time() - t_start, 1))), flush=True)
log.close()
gap_report()
print("DONE", flush=True)
