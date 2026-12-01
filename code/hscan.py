"""Delay scan for trained layer-objective runs (h-scaling of the bias).

For every run: the space-time relative L1 error E(d) of v against the delayed entropy solution u(t - d), and the
space-time relative L1 distance D(d) between u(t) and u(t - d), for d = 0, h/8, ..., 4h (u(t - d) = u_0 for t <= d).
E(0) is E_st. The minimizing delay d* is refined by a parabola through the three smallest grid values.
Once per case: the first shock time and the number of shocks per circle at t = T for the harmonic data.

usage: python hscan.py SRC RUN_DIR [RUN_DIR ...]   (run inside the directory that holds the run directories)
"""
import json
import math
import os
import sys
import tempfile

import torch

src_path, run_dirs = sys.argv[1], sys.argv[2:]
src = open(src_path).read()
cut = src.index("EVAL_GEN = torch.Generator")
for run_dir in run_dirs:
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    sys.argv = ["hscan", "--case", cfg["case"], "--alpha", str(cfg["alpha"]), "--h", str(cfg["h"]), "--eta", str(cfg["eta"]),
                "--width", str(cfg["width"]), "--depth", str(cfg["depth"]), "--act", cfg.get("act", "relu"), "--nc", str(cfg["nc"]),
                "--out", os.path.join(tempfile.mkdtemp(), "d")]
    g = {"__name__": "hscan", "__file__": src_path}
    exec(compile(src[:cut], src_path, "exec"), g)
    dev, GX, GW, TG, TW, T, exact, u0 = g["dev"], g["GX"], g["GW"], g["TG"], g["TW"], g["T"], g["exact"], g["u0"]
    net = g["net"]
    net.load_state_dict(torch.load(os.path.join(run_dir, "last.pt"), map_location=dev)["model"])
    net.eval()
    h = cfg["h"]
    ds = [h * k / 8 for k in range(33)]
    out = {"run": os.path.basename(run_dir.rstrip("/")), "case": cfg["case"], "h": h, "eta": cfg["eta"], "T": T, "d": ds}
    with torch.no_grad():
        U = g["EXACT_TG"]
        V = [net(GX, torch.full((GX.shape[0], 1), float(tk), device=dev)) for tk in TG]
        u0g = u0(GX)
        den = sum(float(wk) * float((GW * U[k].abs()).sum()) for k, wk in enumerate(TW))
        E, D = [], []
        for d in ds:
            ne = nd = 0.0
            for k, (tk, wk) in enumerate(zip(TG, TW)):
                ts = float(tk) - d
                ud = u0g if ts <= 0 else exact(GX, ts)
                ne += float(wk) * float((GW * (V[k] - ud).abs()).sum())
                nd += float(wk) * float((GW * (U[k] - ud).abs()).sum())
            E.append(ne / den)
            D.append(nd / den)
        out["E"], out["D"] = E, D
        k = min(range(1, 32), key=lambda i: E[i]) if min(E[1:32]) < E[0] else 0
        if 0 < k < 32:
            e0, e1, e2 = E[k - 1], E[k], E[k + 1]
            den2 = e0 - 2 * e1 + e2
            shift = 0.5 * (e0 - e2) / den2 if den2 > 0 else 0.0
            out["d_star"] = ds[k] + shift * h / 8
            out["E_min"] = e1 - 0.25 * (e0 - e2) * shift
        else:
            out["d_star"], out["E_min"] = ds[k], E[k]
        if cfg["case"] == "harmonic":
            # u0 = z r (c1 sin th + c3 r^2 sin 3th) on circles about e3; Burgers breaking time 1 / max(-d_th u0)
            zz = torch.linspace(-1, 1, 2001, device=dev, dtype=torch.float64)[:, None]
            th = torch.linspace(-math.pi, math.pi, 4001, device=dev, dtype=torch.float64)[None, :]
            rr = torch.sqrt(torch.clamp(1 - zz ** 2, min=0))
            dth = zz * rr * (g["HARM_C1"] * torch.cos(th) + 3 * g["HARM_C3"] * rr ** 2 * torch.cos(3 * th))
            out["harmonic_first_shock_time"] = float(1.0 / (-dth).max())
            uT = g["EXACT_T"].reshape(128, 256)
            jumps = (torch.roll(uT, -1, dims=1) - uT) < -0.1          # compressive jumps along each latitude ring
            zr = GX[:, 2].reshape(128, 256)[:, 0]
            cnt = jumps.sum(dim=1)[zr.abs() < 0.95]
            out["harmonic_shocks_per_circle_T"] = {"max": int(cnt.max()), "mean": round(float(cnt.float().mean()), 2)}
    print(json.dumps(out), flush=True)
