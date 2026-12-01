"""Diagnostics for a trained layer-objective run: certificate terms of the exact solution and the
error of v(t) against the exact solution at shifted times u(t - d).

usage: python diag_lag.py SRC RUN_DIR [RUN_DIR ...]   (run inside the directory that holds the run directories)
"""
import json
import os
import sys
import tempfile

import torch

src_path, run_dirs = sys.argv[1], sys.argv[2:]
src = open(src_path).read()
cut = src.index("EVAL_GEN = torch.Generator")
for run_dir in run_dirs:
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    sys.argv = ["diag", "--case", cfg["case"], "--alpha", str(cfg["alpha"]), "--h", str(cfg["h"]), "--eta", str(cfg["eta"]),
                "--width", str(cfg["width"]), "--depth", str(cfg["depth"]), "--act", cfg.get("act", "relu"), "--nc", str(cfg["nc"]),
                "--out", os.path.join(tempfile.mkdtemp(), "d")]
    g = {"__name__": "diag", "__file__": src_path}
    exec(compile(src[:cut], src_path, "exec"), g)
    dev, GX, GW, T, exact, u0 = g["dev"], g["GX"], g["GW"], g["T"], g["exact"], g["u0"]
    net = g["net"]
    net.load_state_dict(torch.load(os.path.join(run_dir, "last.pt"), map_location=dev)["model"])
    net.eval()
    out = {"run": os.path.basename(run_dir.rstrip("/")), "case": cfg["case"]}
    with torch.no_grad():
        u0g = u0(GX)
        out["I_h_exact"] = sum(float(w) * float((GW * (exact(GX, float(q)) - u0g).abs()).sum())
                               for q, w in zip(g["MU_Q"], g["MU_W"]))
        out["norm_uT"] = float((GW * exact(GX, T).abs()).sum())
        lag = {}
        for frac in (0.25, 0.5, 0.75, 1.0):
            t = frac * T
            v = net(GX, torch.full((GX.shape[0], 1), t, device=dev))
            nrm = float((GW * exact(GX, t).abs()).sum())
            lag[frac] = {round(d, 5): round(float((GW * (v - exact(GX, max(t - d, 1e-6))).abs()).sum()) / nrm, 5)
                         for d in [k * cfg["h"] for k in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)]}
        out["rel_err_vs_lag"] = lag
        if cfg["case"] != "harmonic":
            g["net"] = lambda x, t: exact(x, t[:, 0])
            gen = torch.Generator(device=dev)
            gen.manual_seed(12345)
            y, s, tau, ls = g["sample_centres"](16384, gen, tau_terminal=T)
            r = torch.cat([g["residuals"](y[i:i + 1024], s[i:i + 1024], tau[i:i + 1024], grad=False, cgrid=g["C_EVAL"])[0]
                           for i in range(0, 16384, 1024)])
            out["V_T_exact"] = float(g["A0"] * (ls * torch.clamp(r, min=0)).mean())
    print(json.dumps(out), flush=True)
