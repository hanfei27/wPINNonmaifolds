"""Post-hoc evaluation of saved layer-objective networks with a fine quadrature for the certificate.

usage: python posthoc_eval_layer.py SRC CKPT RUN_DIR [RUN_DIR ...]   (CKPT = best_cert.pt or last.pt)
SRC is the training script; its definitions are executed with the run's scales and the quadrature below,
so every network is evaluated with the same (current) code, grid and test-function quadrature.
"""
import json
import os
import sys
import tempfile

import torch

FINE = dict(nr=16, nphi=48, nt=8)
src_path, ckpt_name, run_dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
src = open(src_path).read()
cut = src.index("cfg = vars(args).copy()")
for run_dir in run_dirs:
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    sys.argv = ["posthoc", "--case", cfg["case"], "--alpha", str(cfg["alpha"]), "--h", str(cfg["h"]), "--eta", str(cfg["eta"]),
                "--width", str(cfg["width"]), "--depth", str(cfg["depth"]), "--act", cfg.get("act", "relu"), "--nc", str(cfg["nc"]),
                "--nr", str(FINE["nr"]), "--nphi", str(FINE["nphi"]), "--nt", str(FINE["nt"]), "--eval-centres", "16384",
                "--out", os.path.join(tempfile.mkdtemp(), "d")]
    g = {"__name__": "posthoc", "__file__": src_path}
    exec(compile(src[:cut], src_path, "exec"), g)
    ck = torch.load(os.path.join(run_dir, ckpt_name), map_location=g["dev"], weights_only=False)
    g["net"].load_state_dict(ck["model"])
    ev = g["evaluate"]()
    ev = {k: round(v, 6) for k, v in ev.items()}
    print(json.dumps(dict(run=os.path.basename(run_dir.rstrip("/")), ckpt=ckpt_name, step=ck["step"], case=cfg["case"],
                          alpha=cfg["alpha"], h=cfg["h"], eta=cfg["eta"], quad="x".join(str(FINE[k]) for k in ("nr", "nphi", "nt")),
                          **ev)), flush=True)
