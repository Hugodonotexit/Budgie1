"""Fused KDA kernels vs the fp64 hand-written path (kda_manual.KDAChunks in fp64 on the GPU, == kda_reference), with
the production path (KDAChunks, fp32 / BUDGIE_BRANCH_MM products) for reference: prints "<name> <fused err> <manual err>"
(max abs error / max abs of the fp64 value) for O, S, dq, dk, dv, dlam, dbeta, dS0, then PASS if every fused error is below
1e-3: the live Gated DeltaNet path's level (its fp16-operand errors vs fp64 were up to 9.6e-4, preflight_kda.py); the
manual KDA path runs the decayed q.k / k.k products in fp32, so its own errors are smaller than any fp16-operand path's. Raw fp16 q, k, v, per-channel decays up to 0.6/token (2x the largest measured),
document starts inside chunks, a carried state. Then times fused vs manual fwd+bwd at the stage-4 shape (--no-time skips).
PKG = the directory holding the budgie package (default: the installed one)."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("AIENV_SITE"):
    sys.path.insert(0, os.environ["AIENV_SITE"])
if os.environ.get("PKG"):                                   # else the installed budgie (pip install -e .)
    sys.path.insert(0, os.environ["PKG"])
sys.path.insert(0, HERE)
os.environ.setdefault("BUDGIE_BRANCH_MM", "fp16")
import torch
from budgie import kda_manual
from budgie.retention import document_positions
import fused

dev = "cuda"
print("gpu", torch.cuda.get_device_name(), "| BUDGIE_BRANCH_MM", os.environ.get("BUDGIE_BRANCH_MM"))


def inputs(B, n, H, starts, seed=0, lam_lo=-12.0, lam_hi=-0.5, carried=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    L, d = 128, 128
    q = (torch.randn(B, n, L, H, d, generator=g) * 2).half().to(dev)
    k = (torch.randn(B, n, L, H, d, generator=g) * 2).half().to(dev)
    v = torch.randn(B, n, L, H, d, generator=g).half().to(dev)
    lam = torch.exp(torch.empty(B, n, L, H, d).uniform_(lam_lo, lam_hi, generator=g)).to(dev)
    beta = torch.sigmoid(torch.randn(B, n, L, H, generator=g)).to(dev)
    is_bos = torch.zeros(B, n * L, dtype=torch.bool)
    for b, t in starts:
        is_bos[b, t] = True
    dp = (document_positions(is_bos) + carried * (~is_bos.cumsum(1).bool())).reshape(B, n, L).to(dev)   # carried: the row starts inside a document
    S0 = (torch.randn(B, H, d, d, generator=g) * 0.3).to(dev)
    gO = torch.randn(B, n * L, H, d, generator=g).to(dev)
    gS = torch.randn(B, H, d, d, generator=g).to(dev)
    return q, k, v, dp, lam, beta, S0, gO, gS


def run(fn, args, dtype, eps=1e-6):
    q, k, v, dp, lam, beta, S0, gO, gS = args
    if dtype == torch.float64:
        xs = [q.double(), k.double(), v.double(), lam.double(), beta.double(), S0.double()]
    else:
        xs = [q, k, v, lam, beta, S0]
    xs = [x.detach().clone().requires_grad_() for x in xs]
    o, S = fn(xs[0], xs[1], xs[2], dp, xs[3], xs[4], xs[5], eps)
    ((o.double() * gO.double()).sum() + (S.double() * gS.double()).sum()).backward()
    return [o.detach().double(), S.detach().double()] + [x.grad.double() for x in xs]


names = ["O", "S", "dq", "dk", "dv", "dlam", "dbeta", "dS0"]
ok = True
for case, (B, n, H, starts, lo, hi, carried) in {
        "docs, row 1 continues a document (S0 used)": (2, 4, 3, [(0, 0), (0, 200), (0, 333), (1, 77), (1, 128), (1, 400)], -12.0, -0.5, 50),
        "fast decays (up to 1.25/token, the cap)": (1, 3, 2, [(0, 5)], -3.0, 0.22, 0),
        "no document start, continued (S0 used)": (1, 3, 2, [], -12.0, -0.5, 50)}.items():
    args = inputs(B, n, H, starts, lam_lo=lo, lam_hi=hi, carried=carried)
    args = args[:4] + (args[4].clamp(max=1.25),) + args[5:]
    ref = run(kda_manual.KDAChunks.apply, args, torch.float64)
    man = run(kda_manual.KDAChunks.apply, args, torch.float32)
    fus = run(fused.FusedKDAChunks.apply, args, torch.float32)
    print(f"-- {case}")
    for nm, a, m, r in zip(names, fus, man, ref):
        den = r.abs().max().item() + 1e-30
        ef, em = (a - r).abs().max().item() / den, (m - r).abs().max().item() / den
        good = ef == ef and ef < 1e-3
        ok &= good
        print(f"{nm} {ef:.3e} {em:.3e}{'' if good else '  <-- FAIL'}")
print("PASS" if ok else "FAIL")

if "--no-time" not in sys.argv:
    B, n, H = 1, 32, 32
    args = inputs(B, n, H, [(0, 0), (0, 1500)])
    q, k, v, dp, lam, beta, S0, gO, gS = args
    xs = [x.detach().clone().requires_grad_() for x in (q, k, v, lam, beta)]
    for nm, fn in (("manual", kda_manual.KDAChunks.apply), ("fused", fused.FusedKDAChunks.apply)):
        def step():
            o, S = fn(xs[0], xs[1], xs[2], dp, xs[3], xs[4], torch.zeros_like(S0), 1e-6)
            (o * gO).sum().backward()
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            step()
        torch.cuda.synchronize()
        print(f"{nm}: recurrence fwd+bwd {(time.perf_counter() - t0) / 10 * 1e3:.1f} ms (B 1, T 4096, 32 heads)")

# the fused gate (FusedKDAGate): lam = min(lam_h softplus(xh + aup) / ln 2, cap) from its parts, vs the fp64 path on the
# same lam computed by torch; gradients of xh and aup included
import math
import torch.nn.functional as F
from budgie.retention import KDA_LAM_MAX
B, n, H = 2, 3, 3
q, k, v, dp, _, beta, S0, gO, gS = inputs(B, n, H, [(0, 0), (0, 200), (1, 77)], carried=50)
gen = torch.Generator(device="cpu").manual_seed(7)
xh = (torch.randn(B, n * 128, H, generator=gen) * 2 - 4).to(dev)
aup = (torch.randn(B, n * 128, H, 128, generator=gen) * 2).half().to(dev)
lam_h = torch.tensor([0.9, 0.05, 1e-4])[:H].to(dev)                     # one head reaching the cap
xh[0, :40, 0] = 25.0                                                      # past softplus' threshold
outs = {}
for nm, dtype in (("ref", torch.float64), ("man", torch.float32), ("fus", None)):
    xs = [t.detach().clone().double().requires_grad_() if dtype == torch.float64 else t.detach().clone().requires_grad_()
          for t in (q, k, v, xh, aup, beta, S0)]
    qq, kk, vv, xx, aa, bb, ss = xs
    if nm == "fus":
        o, S = fused.FusedKDAGate.apply(qq, kk, vv, dp, xx, aa, lam_h, bb, ss, 1e-6, KDA_LAM_MAX)
    else:
        lam = lam_h.to(xx.dtype)[:, None] * F.softplus(xx[..., None] + aa.to(xx.dtype)) / math.log(2)
        lam = lam.clamp(max=KDA_LAM_MAX).reshape(B, n, 128, H, 128)
        o, S = kda_manual.KDAChunks.apply(qq, kk, vv, dp, lam, bb, ss, 1e-6)
    ((o.double() * gO.double()).sum() + (S.double() * gS.double()).sum()).backward()
    outs[nm] = [o.detach().double(), S.detach().double()] + [x.grad.double() for x in xs]
print("-- fused gate (FusedKDAGate)")
gok = True
for nm, a, m, r in zip(["O", "S", "dq", "dk", "dv", "dxh", "daup", "dbeta", "dS0"], outs["fus"], outs["man"], outs["ref"]):
    den = r.abs().max().item() + 1e-30
    ef, em = (a - r).abs().max().item() / den, (m - r).abs().max().item() / den
    good = ef == ef and ef < 1e-3
    gok &= good
    print(f"{nm} {ef:.3e} {em:.3e}{'' if good else '  <-- FAIL'}")
print("GATE PASS" if gok else "GATE FAIL")
