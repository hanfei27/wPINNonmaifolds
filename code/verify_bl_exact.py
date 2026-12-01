"""Check exact() of compare_bl.py against a fine finite-volume solution (run next to compare_bl.py on B).

On every circle about e_3 the equation is u_t + (phi(u))_theta = 0 with periodic theta. Since phi' >= 0 on [0, 1],
the Godunov flux is the upwind flux phi(u_left), and the scheme keeps u in [0, 1]. N cells, CFL 0.45 / max phi'.
Prints the mean absolute difference to exact() at the cell centres on two circles (r = 1 and r = 1/2) and the
conserved integral of u over a circle.
"""
import json
import math
import sys

src = open("compare_bl.py").read()
src = src[:src.index("sol = Net(")].replace("os.makedirs(args.out, exist_ok=False)", "pass")
sys.argv = ["compare_bl.py", "--method", "pinn", "--out", "unused"]
g = {"__name__": "verify"}
exec(compile(src, "compare_bl.py", "exec"), g)
torch, exact, PHI = g["torch"], g["exact"], g["PHI"]
dev = torch.device("cuda")

N = 1 << 16
dth = 2 * math.pi / N
th = (torch.arange(N, device=dev, dtype=torch.float64) + 0.5) * dth
u = ((th > 0) & (th < math.pi)).to(torch.float64)
dt = 0.45 * dth / 2.0                                       # max phi' = 2 at u = 1/2
checkpoints = [0.25, 0.5, 1.0]
t, k = 0.0, 0
out = []
while k < len(checkpoints):
    step = min(dt, checkpoints[k] - t)
    f = PHI(u)
    u = u - (step / dth) * (f - torch.roll(f, 1))
    t += step
    if abs(t - checkpoints[k]) < 1e-12:
        rec = {"t": checkpoints[k], "fv_min": float(u.min()), "fv_max": float(u.max()),
               "fv_integral": float(u.sum() * dth)}
        for r in (1.0, 0.5):
            x = torch.stack([r * torch.cos(th), r * torch.sin(th), torch.full_like(th, math.sqrt(1 - r * r))], -1).float()
            ue = exact(x, t).double()
            rec[f"L1_mean_r{r}"] = float((ue - u).abs().mean())
            rec[f"exact_integral_r{r}"] = float(ue.sum() * dth)
        out.append(rec)
        print(json.dumps(rec), flush=True)
        k += 1
