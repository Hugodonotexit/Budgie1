"""Fused chunk path (fused.FusedChunks: fwd + out kernels, Triton scans, bwd_pre + bwd_post kernels) vs the production
path (gated_delta_manual.GatedDeltaChunks with BUDGIE_BRANCH_MM=fp16, INV, Triton scan), both against GatedDeltaChunks
in fp64 (plain matmuls, solves, loop scan) on the same raw fp16 inputs, at the stage-4 shape. Reports max |error| /
max |reference| for the outputs and every gradient, then fwd+bwd times.
    PKG=<repo with budgie> python fused/gdn/test_bwd.py [--T 4096] [--H 32]"""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("PKG"):                                   # else the installed budgie (pip install -e .)
    sys.path.insert(0, os.environ["PKG"])
sys.path.insert(0, HERE)
import torch
from budgie import retention as R
from budgie import gated_delta_manual as G
import fused

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, default=4096)
ap.add_argument("--H", type=int, default=32)
ap.add_argument("--iters", type=int, default=10)
ap.add_argument("--no-time", action="store_true")
a = ap.parse_args()
dev = torch.device("cuda")
torch.manual_seed(0)
B, T, H, D, L, eps = 1, a.T, a.H, 128, 128, 1e-6
n = T // L
qr = (torch.randn(B, T, H, D, device=dev) * 0.7).half()
kr = (torch.randn(B, T, H, D, device=dev) * 0.7).half()
vr = (torch.randn(B, T, H, D, device=dev) * 0.5).half()
lam = torch.rand(B, T, H, device=dev) * 0.05 + 1e-3
beta = torch.sigmoid(torch.randn(B, T, H, device=dev))
S0 = torch.randn(B, H, D, D, device=dev) * 0.1
is_bos = torch.zeros(B, T, dtype=torch.bool, device=dev)
is_bos[0, torch.randperm(T - 1, device=dev)[:3] + 1] = True
is_bos[0, 300] = True; is_bos[0, 383] = True
dp = R.document_positions(is_bos, prev=torch.tensor([37], device=dev)).reshape(B, n, L)   # row continues a document: S0 matters
wO = torch.randn(B, T, H, D, device=dev)
wS = torch.randn(B, H, D, D, device=dev)
names = ["q", "k", "v", "lam", "beta", "S0"]


def run(fn, dtype, prepare):
    leaves = [qr.clone(), kr.clone(), vr.clone(), lam.clone(), beta.clone(), S0.clone()]
    leaves = [x.to(dtype) if dtype is not None else x for x in leaves]
    for x in leaves:
        x.requires_grad_(True)
    q, k, v, lm, bt, s0 = leaves
    v5 = lambda t: t.reshape(B, n, L, H, D)
    v4 = lambda t: t.reshape(B, n, L, H)
    O, S = fn(v5(q), v5(k), v5(v), dp, prepare(v4(lm)), prepare(v4(bt)), s0, eps)
    loss = (O.double() * wO.reshape(O.shape).double()).sum() + (S.double() * wS.double()).sum()
    loss.backward()
    return O.detach(), S.detach(), [x.grad for x in leaves]


# fp64 reference
R.CHUNK_MM_DTYPE, G.INVERSE, G.SCAN_TRITON = None, False, False
ref = run(G.GatedDeltaChunks.apply, torch.float64, lambda t: t)
# production: fp16 matmul operands, explicit inverse, Triton scans (uncompiled here; compile does not change the maths)
R.CHUNK_MM_DTYPE, G.INVERSE, G.SCAN_TRITON = torch.float16, True, True
cur = run(G.GatedDeltaChunks.apply, None, lambda t: t)
fus = run(fused.FusedChunks.apply, None, lambda t: t)
torch.cuda.synchronize()
print(f"T {T} H {H} | rel. max error vs fp64:  {'fused':>10s} {'production':>12s}")
for nm, r, c, f in [("O", ref[0], cur[0], fus[0]), ("S", ref[1], cur[1], fus[1])] + \
        [("d" + nm, r, c, f) for nm, r, c, f in zip(names, ref[2], cur[2], fus[2])]:
    sc = r.abs().max().item() or 1.0                                # all-zero reference: absolute error
    ef = (f.double() - r).abs().max().item() / sc
    ec = (c.double() - r).abs().max().item() / sc
    flag = "  <-- worse" if ef > 2 * ec + 1e-6 else ""
    print(f"  {nm:6s} {ef:28.2e} {ec:12.2e}{flag}")

if not a.no_time:
    def bench(fn):
        leaves = [x.clone().requires_grad_(True) for x in (qr, kr, vr, lam, beta, S0)]
        q, k, v, lm, bt, s0 = leaves
        v5 = lambda t: t.reshape(B, n, L, H, D)
        def step():
            O, S = fn(v5(q), v5(k), v5(v), dp, lm.reshape(B, n, L, H), bt.reshape(B, n, L, H), s0, eps)
            (O.square().mean() + S.square().mean()).backward()
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(a.iters):
            step()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / a.iters * 1e3, torch.cuda.max_memory_allocated() / 2**30
    tf, mf = bench(fused.FusedChunks.apply)
    R.CHUNK_COMPILE = True
    tc, mc = bench(G.GatedDeltaChunks.apply)
    print(f"fwd+bwd: fused {tf:.1f} ms (peak {mf:.2f} GiB) | production compiled {tc:.1f} ms (peak {mc:.2f} GiB)")
