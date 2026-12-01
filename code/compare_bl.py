"""Training progress on a Buckley-Leverett case on S^2: Algorithm 1, the original wPINN, and a PINN.

Same script as compare_s2.py (tilted Burgers) except for the case and the flux; everything else is unchanged.
  case    : f(x,u) = phi(u) e_3 x x on S^2 with the Buckley-Leverett flux phi(u) = u^2 / (u^2 + (1-u)^2), non-convex,
            u_0 = 1 on 0 < theta < pi, 0 otherwise (theta the longitude about e_3), T = 1. On every circle about e_3,
            u_t + (phi(u))_theta = 0. The jump 0 -> 1 at theta = 0 opens a rarefaction 0 -> u** = 1 - 1/sqrt(2) followed
            by a shock to 1; the jump 1 -> 0 at theta = pi a rarefaction 1 -> u* = 1/sqrt(2) followed by a shock to 0.
            Both shocks move with phi'(u*) = phi(u*)/u* = (1+sqrt(2))/2 (Welge tangent); they do not interact for t < 2.6.
  metrics : relative space-time L1 error E_st (128 x 256 Gauss nodes on S^2, 24 in time), relative terminal error,
            and the certificate I_h + V_T of Section 3 (16384 fixed centres, horizon T), all on the current iterate;
  clock   : training time only (CUDA-synchronized); evaluation is excluded.

Methods (as in compare_s2.py, with phi in place of u^2/2)
  ours  : Algorithm 1: integrated positive localized Kruzkov violation over 2048 fresh centres per step plus the averaged
          initial mismatch, levels 41 points of [0,1]; ReLU 6 x 128 clipped to [-1,1]; Adam, cosine 1e-3 -> 1e-5.
  wpinn : adaptive_wpinn.py (arm "fixed") with R(v,phi,c) = mean[ s(v-c) (v_t phi - (b.grad phi) (phi(v)-phi(c))) ],
          levels in [0,1] with spacing 0.01; all other settings as in compare_s2.py.
  pinn  : strong residual v_t + phi'(v) (b.grad v) at fresh collocation points plus the initial MSE with weight 10;
          tanh 6 x 128; Adam, cosine 1e-3 -> 1e-5.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import time

import numpy as np
import torch
from torch import nn

p = argparse.ArgumentParser()
p.add_argument("--method", required=True, choices=["ours", "wpinn", "pinn"])
p.add_argument("--minutes", type=float, default=80.0, help="training-time budget")
p.add_argument("--steps", type=int, default=50000, help="schedule length: steps (ours, pinn) or epochs E (wpinn)")
p.add_argument("--lr", type=float, default=None, help="default: 1e-3 (ours, pinn), 1e-2 (wpinn, as in the original)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--n-coll", type=int, default=65536)
p.add_argument("--n0", type=int, default=32768)
p.add_argument("--smoke", type=int, default=0, help="if > 0: stop after this many steps")
p.add_argument("--out", required=True)
args = p.parse_args()
lr = args.lr or (1e-2 if args.method == "wpinn" else 1e-3)

dev = torch.device("cuda")
torch.manual_seed(args.seed)
np.random.seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
os.makedirs(args.out, exist_ok=False)

# ------------------------------------------------------------------------------------------------------------
# case "Buckley-Leverett"
# ------------------------------------------------------------------------------------------------------------
T, M, A0 = 1.0, 1.0, 4.0 * math.pi
E1 = torch.tensor([1.0, 0.0, 0.0], device=dev)
E2 = torch.tensor([0.0, 1.0, 0.0], device=dev)
AXIS = torch.tensor([0.0, 0.0, 1.0], device=dev)
C_GRID = torch.linspace(0.0, 1.0, 41, device=dev)           # Kruzkov levels of Algorithm 1 and of the certificate
U_STAR = 1.0 / math.sqrt(2.0)                                # Welge tangent point of the concave branch
U_STAR2 = 1.0 - U_STAR                                       # tangent point of the convex branch
S_SHOCK = 0.5 * (1.0 + math.sqrt(2.0))                       # phi'(u*) = phi(u*)/u*


def PHI(u):
    return u ** 2 / (u ** 2 + (1.0 - u) ** 2)


def DPHI(u):
    return 2.0 * u * (1.0 - u) / (u ** 2 + (1.0 - u) ** 2) ** 2


def velocity(x):
    return torch.cross(AXIS.expand_as(x), x, dim=-1)


def longitude(x):
    """theta in [0, 2 pi) about e_3."""
    return torch.remainder(torch.atan2(x[..., 1], x[..., 0]), 2 * math.pi)


def u0(x):
    th = longitude(x)
    return ((th > 0) & (th < math.pi)).to(x.dtype)


def dphi_inverse(xi, lo, hi, increasing):
    """u in [lo, hi] with phi'(u) = xi, phi' monotone on [lo, hi]."""
    a = torch.full_like(xi, lo)
    b = torch.full_like(xi, hi)
    for _ in range(64):
        m = 0.5 * (a + b)
        below = (DPHI(m) < xi) if increasing else (DPHI(m) > xi)
        a = torch.where(below, m, a)
        b = torch.where(below, b, m)
    return 0.5 * (a + b)


def exact(x, t):
    th = longitude(x)
    t = max(float(t), 1e-12)
    xa = th / t                                              # wave from theta = 0: 0 -> 1
    ua = torch.where(xa < S_SHOCK, dphi_inverse(torch.clamp(xa, max=S_SHOCK), 0.0, U_STAR2, True), torch.ones_like(th))
    xb = (th - math.pi) / t                                  # wave from theta = pi: 1 -> 0
    ub = torch.where(xb < S_SHOCK, dphi_inverse(torch.clamp(xb, min=0.0, max=S_SHOCK), U_STAR, 1.0, False), torch.zeros_like(th))
    return torch.where(th < math.pi, ua, ub)


def sphere_uniform(n, gen=None):
    z = torch.randn(n, 3, device=dev, generator=gen)
    return z / torch.linalg.vector_norm(z, dim=-1, keepdim=True)


def gauss(n, a, b):
    x, w = np.polynomial.legendre.leggauss(n)
    x = 0.5 * (b - a) * x + 0.5 * (b + a)
    w = 0.5 * (b - a) * w
    return torch.tensor(x, device=dev, dtype=torch.float32), torch.tensor(w, device=dev, dtype=torch.float32)


class Net(nn.Module):
    """Input (x, 2t/T - 1); ours: ReLU, small last layer, output clipped to [-M, M] (as in layer_wpinn_s2_dr.py)."""

    def __init__(self, width, depth, act, ours):
        super().__init__()
        a = nn.ReLU if act == "relu" else nn.Tanh
        layers, d = [], 4
        for _ in range(depth):
            layers += [nn.Linear(d, width), a()]
            d = width
        last = nn.Linear(d, 1)
        if ours:
            nn.init.uniform_(last.weight, -1e-3, 1e-3)
            nn.init.zeros_(last.bias)
        layers.append(last)
        self.net = nn.Sequential(*layers)
        self.clip = ours

    def forward(self, x, t):
        out = self.net(torch.cat([x, 2.0 * t / T - 1.0], dim=-1)).squeeze(-1)
        return torch.clamp(out, -M, M) if self.clip else out


def batched(net, x, t, chunk=1 << 20):
    return torch.cat([net(x[i:i + chunk], t[i:i + chunk]) for i in range(0, x.shape[0], chunk)])


# ------------------------------------------------------------------------------------------------------------
# localized tests, initial layer (copied from layer_wpinn_s2_dr.py; alpha, h, eta, quadrature of r2_tilted)
# ------------------------------------------------------------------------------------------------------------
ALPHA, H, ETA = 0.1, 0.01, 0.002
NR, NPHI, NT, CENTRES, PT = 8, 24, 4, 2048, 0.5


def sq(r):
    return torch.clamp(r, min=0.0) ** 2


def zeta(r):
    r = torch.clamp(r, max=2.0)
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


R_N, R_W = gauss(NR, 0.0, ALPHA ** 2 / 2)
PHI_N = 2 * math.pi * (torch.arange(NPHI, device=dev) + 0.5) / NPHI
PHI_W = 2 * math.pi / NPHI
T_N, T_W = gauss(NT, -ETA, ETA)
SPACE_W = (R_W[:, None] * PHI_W).expand(NR, NPHI).reshape(-1)
Q_CAP = 1.0 - 2.0 * R_N / ALPHA ** 2
K_CAP = (3.0 / (math.pi * ALPHA ** 2)) * Q_CAP ** 2


def sample_centres(n, gen=None, tau_terminal=None):
    y = sphere_uniform(n, gen)
    u = torch.rand(n, 2, device=dev, generator=gen)
    if tau_terminal is None:
        tau = torch.where(u[:, 0] < PT, torch.full_like(u[:, 0], T), 4 * H + (T - 4 * H) * torch.rand(n, device=dev, generator=gen))
    else:
        tau = torch.full((n,), float(tau_terminal), device=dev)
    lo, hi = H - ETA / 2, tau - H + ETA / 2
    s = lo + (hi - lo) * u[:, 1]
    return y, s, tau, (hi - lo)


def test_nodes(y, s, tau):
    ref = torch.where((y[:, :1].abs() < 0.9), E1.expand_as(y), E2.expand_as(y))
    e1 = torch.cross(y, ref, dim=-1)
    e1 = e1 / torch.linalg.vector_norm(e1, dim=-1, keepdim=True)
    e2 = torch.cross(y, e1, dim=-1)
    rr = R_N[:, None].expand(NR, NPHI).reshape(-1)
    ph = PHI_N[None, :].expand(NR, NPHI).reshape(-1)
    rad = torch.sqrt(rr * (2 - rr))
    x = (1 - rr)[None, :, None] * y[:, None, :] + rad[None, :, None] * (
        torch.cos(ph)[None, :, None] * e1[:, None, :] + torch.sin(ph)[None, :, None] * e2[:, None, :])
    x = x / torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    K = K_CAP[:, None].expand(NR, NPHI).reshape(-1)[None, :].expand(y.shape[0], -1)
    q = Q_CAP[:, None].expand(NR, NPHI).reshape(-1)[None, :]
    bK = (12.0 / (math.pi * ALPHA ** 4)) * q * (velocity(x.reshape(-1, 3)).reshape(x.shape) * y[:, None, :]).sum(-1)
    t = s[:, None] + T_N[None, :]
    mid = 0.5 * (t + s[:, None])
    lag = T_N[None, :].expand_as(t)
    B = chi(mid, tau[:, None]) * rho(lag)
    dB = 0.5 * dchi(mid, tau[:, None]) * rho(lag) + chi(mid, tau[:, None]) * drho(lag)
    return x, t, K, bK, B, dB


def residuals(net, y, s, tau, grad=True):
    """R(v, Phi^{y,s}_{lambda,tau}, c) at the maximizing level of C_GRID, for every centre."""
    x, t, K, bK, B, dB = test_nodes(y, s, tau)
    nb, ns, nt = x.shape[0], x.shape[1], t.shape[1]
    xx = x[:, :, None, :].expand(nb, ns, nt, 3).reshape(-1, 3)
    tt = t[:, None, :].expand(nb, ns, nt).reshape(-1, 1)
    with torch.set_grad_enabled(grad):
        v = batched(net, xx, tt).reshape(nb, ns, nt)
    w = SPACE_W[None, :, None] * T_W[None, None, :]
    a1 = (w * K[:, :, None] * dB[:, None, :])
    a2 = w * bK[:, :, None] * B[:, None, :]
    with torch.no_grad():
        vd = v.detach()
        best = torch.full((nb,), -float("inf"), device=dev)
        cbest = torch.zeros(nb, device=dev)
        for c in C_GRID:
            ab = (vd - c).abs()
            rc = -(ab * a1 + torch.sign(vd - c) * (PHI(vd) - PHI(c)) * a2).sum(dim=(1, 2))
            better = rc > best
            best = torch.where(better, rc, best)
            cbest = torch.where(better, c.expand_as(cbest), cbest)
    if not grad:
        return best
    c = cbest[:, None, None]
    return -((v - c).abs() * a1 + torch.sign(v - c) * (PHI(v) - PHI(c)) * a2).sum(dim=(1, 2))


beta33 = torch.distributions.Beta(torch.tensor(3.0, device=dev), torch.tensor(3.0, device=dev))


def sample_q(n):
    m = H * (1.0 + 0.5 * (torch.rand(n, device=dev) + torch.rand(n, device=dev)))
    z = ETA * (2.0 * beta33.sample((n,)) - 1.0)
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


# ------------------------------------------------------------------------------------------------------------
# evaluation (identical for all methods; as in layer_wpinn_s2_dr.py)
# ------------------------------------------------------------------------------------------------------------
def sphere_grid(nz, nl):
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
U0G = u0(GX)
EVAL_GEN = torch.Generator(device=dev)
EVAL_GEN.manual_seed(12345)
EVAL_CENTRES = sample_centres(16384, EVAL_GEN, tau_terminal=T)


def full(tk):
    return torch.full((GX.shape[0], 1), float(tk), device=dev)


@torch.no_grad()
def evaluate(net):
    num = den = 0.0
    for k, (tk, wk) in enumerate(zip(TG, TW)):
        u = EXACT_TG[k]
        num += float(wk) * float((GW * (net(GX, full(tk)) - u).abs()).sum())
        den += float(wk) * float((GW * u.abs()).sum())
    out = dict(E_st=num / den)
    out["terminal_rel"] = float((GW * (net(GX, full(T)) - EXACT_T).abs()).sum()) / float((GW * EXACT_T.abs()).sum())
    ih = torch.zeros_like(U0G)
    for q, wq in zip(MU_Q, MU_W):
        ih += wq * (net(GX, full(q)) - U0G).abs()
    out["I_h"] = float((GW * ih).sum())
    y, s, tau, ls = EVAL_CENTRES
    r = torch.cat([residuals(net, y[i:i + 1024], s[i:i + 1024], tau[i:i + 1024], grad=False) for i in range(0, y.shape[0], 1024)])
    out["V_T"] = float(A0 * (ls * torch.clamp(r, min=0)).mean())
    out["certificate_T"] = out["I_h"] + out["V_T"]
    return out


# ------------------------------------------------------------------------------------------------------------
# methods
# ------------------------------------------------------------------------------------------------------------
sol = Net(128, 6, "relu" if args.method == "ours" else "tanh", ours=(args.method == "ours")).to(dev)
opt = torch.optim.Adam(sol.parameters(), lr=lr, amsgrad=(args.method == "wpinn"))


def cosine(step):
    return 1e-5 + 0.5 * (lr - 1e-5) * (1 + math.cos(math.pi * min(step, args.steps) / args.steps))


def step_ours(step):
    for g in opt.param_groups:
        g["lr"] = cosine(step)
    y, s, tau, ls = sample_centres(CENTRES)
    viol = A0 * (ls * torch.clamp(residuals(sol, y, s, tau), min=0)).mean()
    xq = sphere_uniform(args.n0)
    ini = A0 * (sol(xq, sample_q(args.n0)[:, None]) - u0(xq)).abs().mean()
    loss = ini + viol
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return torch.stack([loss, ini, viol]).detach()


def step_pinn(step):
    for g in opt.param_groups:
        g["lr"] = cosine(step)
    x = sphere_uniform(args.n_coll).requires_grad_(True)
    t = (T * torch.rand(args.n_coll, 1, device=dev)).requires_grad_(True)
    u = sol(x, t)
    gx, gt = torch.autograd.grad(u, (x, t), torch.ones_like(u), create_graph=True)
    res = (gt[:, 0] + DPHI(u) * (gx * velocity(x.detach())).sum(-1)).pow(2).mean()
    xq = sphere_uniform(args.n0)
    data = (sol(xq, torch.zeros(args.n0, 1, device=dev)) - u0(xq)).pow(2).mean()
    loss = res + 10 * data
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return torch.stack([loss, data, res]).detach()


if args.method == "wpinn":
    test = Net(10, 2, "tanh", ours=False).to(dev)
    opt_t = torch.optim.Adam(test.parameters(), lr=0.015, amsgrad=True)
    decay = lambda e: 1.0 / (1.0 + e / args.steps)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, decay)
    sch_t = torch.optim.lr_scheduler.LambdaLR(opt_t, decay)
    reset_every = max(1, int(0.025 * args.steps))
    C_W = torch.linspace(0.0, 1.0, 101, device=dev)
    XC, TC = sphere_uniform(args.n_coll), T * torch.rand(args.n_coll, 1, device=dev)
    BC = velocity(XC)
    XI = sphere_uniform(args.n0)
    UI, TI = u0(XI), torch.zeros(args.n0, 1, device=dev)
    wp = dict(best=float("inf"), state=None)


def soft_sign(z):
    return 2 * torch.sigmoid(z / 0.01) - 1


def test_function(need_graph):
    xg = XC.clone().requires_grad_(True)
    phi = test(xg, TC) ** 2
    g = torch.autograd.grad(phi, xg, torch.ones_like(phi), create_graph=need_graph)[0]
    gtan = g - (g * XC).sum(-1, keepdim=True) * XC
    return phi, (gtan * BC).sum(-1), (phi ** 2 + (gtan ** 2).sum(-1)).mean()


def step_wpinn(step):
    if step and step % reset_every == 0:
        for mod in test.modules():
            if isinstance(mod, nn.Linear):
                mod.reset_parameters()
        opt_t.state.clear()
    tc = TC.clone().requires_grad_(True)
    u = sol(XC, tc)
    ut = torch.autograd.grad(u, tc, torch.ones_like(u), create_graph=True)[0][:, 0]
    s = soft_sign(u.detach()[:, None] - C_W[None, :])
    G1 = s * ut.detach()[:, None]
    G2 = s * (PHI(u.detach()[:, None]) - PHI(C_W[None, :]))
    for _ in range(6):
        opt_t.zero_grad(set_to_none=True)
        phi, bphi, norm = test_function(True)
        R = (phi @ G1 - bphi @ G2) / phi.shape[0]
        lp = 100 * (torch.relu(R) + 1e-12).max() ** 2 / norm
        (-torch.log(lp)).backward()
        opt_t.step()
    phi, bphi, norm = (z.detach() for z in test_function(False))
    s = soft_sign(u[:, None] - C_W[None, :])
    R = (s * (ut[:, None] * phi[:, None] - bphi[:, None] * (PHI(u[:, None]) - PHI(C_W[None, :])))).mean(0)
    worst = (torch.relu(R) + 1e-12).max()
    lp = 100 * worst ** 2 / norm
    data = (sol(XI, TI) - UI).pow(2).mean()
    loss = 10 * data + lp
    opt.zero_grad(set_to_none=True)
    loss.backward()
    value = float(loss)
    if math.isfinite(value) and value < wp["best"]:
        wp["best"], wp["state"] = value, {k: v.detach().clone() for k, v in sol.state_dict().items()}
    opt.step()
    sch.step()
    sch_t.step()
    return torch.stack([loss.detach(), data.detach(), lp.detach(), worst.detach()])


STEP = dict(ours=step_ours, pinn=step_pinn, wpinn=step_wpinn)[args.method]
PARTS = dict(ours=["loss", "I_h_mc", "viol_mc"], pinn=["loss", "data", "residual"],
             wpinn=["loss", "data", "loss_pde", "worst_violation"])[args.method]

# ------------------------------------------------------------------------------------------------------------
# training loop with a time-based evaluation schedule
# ------------------------------------------------------------------------------------------------------------
cfg = vars(args).copy()
cfg.update(lr=lr, T=T, alpha=ALPHA, h=H, eta=ETA, centres=CENTRES, nodes_per_test=NR * NPHI * NT,
           script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(), torch=torch.__version__,
           gpu=torch.cuda.get_device_name(0))
json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=1)
log = open(os.path.join(args.out, "log.jsonl"), "w")


def gap(ts):
    return 10.0 if ts < 120 else 30.0 if ts < 600 else 120.0 if ts < 1800 else 300.0


budget = 60.0 * args.minutes
train_s, step, next_eval, wall0 = 0.0, 0, 0.0, time.time()
acc, n_acc = torch.zeros(len(PARTS), device=dev), 0
while True:
    done = train_s >= budget or step >= args.steps or (args.smoke and step >= args.smoke)
    if train_s >= next_eval or done:
        rec = dict(method=args.method, step=step, train_seconds=round(train_s, 2), wall_seconds=round(time.time() - wall0, 1))
        rec.update(evaluate(sol))
        if n_acc:
            rec.update(zip(PARTS, (acc / n_acc).tolist()))
            acc.zero_()
            n_acc = 0
        if args.method == "wpinn" and wp["state"] is not None:
            sel = copy.deepcopy(sol)
            sel.load_state_dict(wp["state"])
            ev = evaluate(sel)
            rec.update(selected_loss=wp["best"], selected_E_st=ev["E_st"], selected_terminal_rel=ev["terminal_rel"])
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        next_eval = train_s + gap(train_s)
        if done or not math.isfinite(rec["E_st"]):
            break
    torch.cuda.synchronize()
    t0 = time.time()
    acc += STEP(step)
    n_acc += 1
    torch.cuda.synchronize()
    train_s += time.time() - t0
    step += 1
log.close()
torch.save(sol.state_dict(), os.path.join(args.out, "last.pt"))
if args.method == "wpinn" and wp["state"] is not None:
    torch.save(wp["state"], os.path.join(args.out, "selected.pt"))
print("DONE", flush=True)
