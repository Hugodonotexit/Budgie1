"""Fused forward kernels (gdn_fused fwd + out) vs gated_delta_manual's forward, at the stage-4 shape on one GPU.

Reference: _fwd_a in fp64 (plain matmuls, triangular solve) on the same raw fp16 inputs. Compared against it: the fused
kernel and the current production path (_fwd_a with fp16 matmul operands, BUDGIE_BRANCH_MM=fp16). Reports, per output,
max |error| / max |reference|. Then the whole forward (chunk terms -> state scan -> outputs) both ways, and timings.
    PKG=<repo with budgie> python fused/gdn/test_fwd.py [--T 4096] [--docs 3]"""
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
ap.add_argument("--docs", type=int, default=3)
ap.add_argument("--iters", type=int, default=10)
a = ap.parse_args()
dev = torch.device("cuda")
ops = fused.load()
torch.manual_seed(0)
B, T, H, D, L, eps = 1, a.T, a.H, 128, 128, 1e-6
n = T // L
qr = (torch.randn(B, T, H, D, device=dev) * 0.7).half()
kr = (torch.randn(B, T, H, D, device=dev) * 0.7).half()
vr = (torch.randn(B, T, H, D, device=dev) * 0.5).half()
lam = torch.rand(B, T, H, device=dev) * 0.05 + 1e-3                 # per-token log decay, half-lives ~14..700 tokens
beta = torch.sigmoid(torch.randn(B, T, H, device=dev))
is_bos = torch.zeros(B, T, dtype=torch.bool, device=dev)
is_bos[0, torch.randperm(T - 1, device=dev)[:a.docs] + 1] = True
is_bos[0, 300] = True; is_bos[0, 383] = True                       # two starts inside one chunk
dp = R.document_positions(is_bos)
v5 = lambda t, d=D: t.reshape(B, n, L, H, d)
v4 = lambda t: t.reshape(B, n, L, H)
args = (v5(qr), v5(kr), v5(vr), dp.reshape(B, n, L), v4(lam), v4(beta))

# fp64 reference and the current fp16-matmul path, both through _fwd_a (uncompiled), solve (no explicit inverse)
G.INVERSE = False
R.CHUNK_MM_DTYPE = None
ref = G._fwd_a(*[x.double() if x.is_floating_point() else x for x in args], eps)
R.CHUNK_MM_DTYPE = torch.float16
cur = G._fwd_a(*[x.float() if x.is_floating_point() and x.dtype != torch.float16 else x for x in args], eps)
X, Oi, Qe, M, N = ops.fwd(*args, eps)
torch.cuda.synchronize()
names = ["O_intra", "Q_eff", "M", "N", "X"]
print(f"T {T} H {H} chunks {n} | docs starts {is_bos.sum().item()}")
print(f"{'output':8s} {'fused vs fp64':>14s} {'current vs fp64':>16s}")
for nm, r, c, f in zip(names, ref, cur, (Oi, Qe, M, N, X)):
    scale = r.abs().max().item()
    ef = (f.double() - r).abs().max().item() / scale
    ec = (c.double() - r).abs().max().item() / scale
    print(f"{nm:8s} {ef:14.2e} {ec:16.2e}")

# whole forward: terms -> scan -> outputs
S0 = torch.zeros(B, H, D, D, device=dev)
def fused_forward():
    X, Oi, Qe, M, N = ops.fwd(*args, eps)
    prev, S = G._scan(M, N, S0, reverse=False)
    return ops.out(Oi, Qe, prev.contiguous()), S
def current_forward():
    with torch.no_grad():
        return G.GatedDeltaChunks.apply(*args[:3], args[3], args[4], args[5], S0, eps)
R.CHUNK_MM_DTYPE, scan = None, G.SCAN_TRITON
G.SCAN_TRITON = False                                               # the Triton scan is fp32-only
with torch.no_grad():
    O64, S64 = G.GatedDeltaChunks.apply(*[x.double() if x.is_floating_point() else x for x in args], S0.double(), eps)
R.CHUNK_MM_DTYPE, G.SCAN_TRITON = torch.float16, scan
Of, Sf = fused_forward()
Oc, Sc = current_forward()
for nm, f, c, r in (("O", Of, Oc, O64), ("S", Sf, Sc, S64)):
    scale = r.abs().max().item()
    print(f"{nm:8s} {(f.double() - r).abs().max().item() / scale:14.2e} {(c.double() - r).abs().max().item() / scale:16.2e}   (whole forward)")


def timeit(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(a.iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / a.iters * 1e3


print(f"forward time: fused {timeit(fused_forward):.2f} ms | current (uncompiled) {timeit(current_forward):.2f} ms")
print(f"  fused terms kernel alone {timeit(lambda: ops.fwd(*args, eps)):.2f} ms")
R.CHUNK_COMPILE = True                                              # production: the chunk pieces through torch.compile
print(f"current forward, compiled (as in training): {timeit(current_forward):.2f} ms")
