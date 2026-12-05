"""Build / load the fused KDA chunk kernels (kda_fused.cu) and the autograd Function around them.

Optional (BUDGIE_BRANCH_FUSED=1, see fused/README.md). Needs nvcc matching PyTorch's CUDA major version and a GPU of
compute capability 7.0+ (WMMA fp16). The first load() builds build/kda_fused.so with torch.utils.cpp_extension if it is
missing (a few minutes); or build it ahead of time, e.g. without a GPU for the V100 and the RTX 30 series:
    TORCH_CUDA_ARCH_LIST="7.0;8.6" python fused/kda/fused.py build
BUDGIE_FUSED_CXX picks nvcc's host compiler (-ccbin, e.g. g++-12 when the default gcc is newer than nvcc supports);
KDA_FUSED_SO points load() at another build of the library."""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
SO = os.environ.get("KDA_FUSED_SO", os.path.join(BUILD, "kda_fused.so"))
_loaded = False


def build(verbose=True, prof=False):
    """prof: -DKDA_PROF into build_prof/ (per-phase clock64 sums of bwd_post, torch.ops.kda_fused.prof_read())."""
    from torch.utils.cpp_extension import load
    bdir = os.path.join(HERE, "build_prof") if prof else BUILD
    os.makedirs(bdir, exist_ok=True)
    cxx = os.environ.get("BUDGIE_FUSED_CXX")
    host = ["-ccbin", cxx] if cxx else []
    load(name="kda_fused", sources=[os.path.join(HERE, "kda_fused.cu")], build_directory=bdir,
         extra_cuda_cflags=["-O3", "-lineinfo"] + host + (["-DKDA_PROF"] if prof else []),
         extra_cflags=["-O3"],
         is_python_module=False, verbose=verbose)


def load():
    global _loaded
    if not _loaded:
        if not os.path.exists(SO):
            build(verbose=False)
        torch.ops.load_library(SO)
        _loaded = True
    return torch.ops.kda_fused


def ok(q, k, v, dp, lam, beta):
    """The kernels' preconditions: q, k, v [B, n, 128, H, 128] fp16 on CUDA, last dim contiguous, 16-byte aligned rows;
    lam [B, n, 128, H, 128] fp32, beta [B, n, 128, H] fp32, dp int64."""
    for x in (q, k, v):
        if not (x.is_cuda and x.dtype == torch.float16 and x.dim() == 5 and x.shape[2] == 128 and x.shape[4] == 128
                and x.stride(4) == 1 and x.data_ptr() % 16 == 0 and all(st % 8 == 0 for st in x.stride()[:4])):
            return False
    return (dp.dtype == torch.int64 and (lam is None or (lam.dtype == torch.float32 and lam.shape == q.shape))
            and beta.dtype == torch.float32)


def _forward(ops, q, k, v, dp, g, beta, S, eps):
    from budgie import gated_delta_manual as G
    X, Oi, Qe, M, N = ops.fwd(q, k, v, dp, g, beta, eps)
    prev, S = G._scan(M, N, S.contiguous(), reverse=False)
    prev = prev.contiguous()
    return ops.out(Oi, Qe, prev), S, X, prev, Qe


def _backward(ops, q, k, v, dp, g, beta, X, prev, Qe, dO, dS, eps):
    """-> dq, dk, dv, dg, dbeta, dS0"""
    from budgie import gated_delta_manual as G
    B, n, L, H, d = q.shape
    dS = torch.zeros_like(prev[:, 0]) if dS is None else dS.float().contiguous()
    dO = dO.float().reshape(B, n, L, H, d)
    if dO.stride(-1) != 1:
        dO = dO.contiguous()
    M, QdO = ops.bwd_pre(Qe, dO, q, k, dp, g, beta, X, eps)
    dSn, dS0 = G._scan(M, QdO, dS, reverse=True)
    del M, QdO
    dSn = dSn.contiguous()
    dM = torch.matmul(dSn, prev.transpose(-1, -2)).contiguous()
    slots = torch.cuda.get_device_properties(q.device).multi_processor_count
    dq, dk, dv, dg, dbeta = ops.bwd_post(q, k, v, dp, g, beta, X, prev, dSn, dM, dO, eps, slots)
    return dq, dk, dv, dg, dbeta, dS0


class FusedKDAChunks(torch.autograd.Function):
    """kda_manual.KDAChunks on the fused kernels: raw fp16 q, k, v [B, n, 128, H, 128], dp [B, n, L] int64,
    lam [B, n, L, H, 128] fp32 (capped), beta [B, n, L, H] fp32, S [B, H, 128, 128] fp32, eps. g = -cumsum(lam) over the
    chunk is computed here (torch) and saved instead of lam; dlam = -reverse cumsum of the kernel's dg."""

    @staticmethod
    def forward(ctx, q, k, v, dp, lam, beta, S, eps):
        ops = load()
        g = (-lam).cumsum(2).contiguous()
        O, S, X, prev, Qe = _forward(ops, q, k, v, dp, g, beta, S, eps)
        ctx.eps = eps
        ctx.save_for_backward(q, k, v, dp, g, beta, X, prev, Qe)
        return O, S

    @staticmethod
    def backward(ctx, dO, dS):
        ops = load()
        q, k, v, dp, g, beta, X, prev, Qe = ctx.saved_tensors
        dq, dk, dv, dg, dbeta, dS0 = _backward(ops, q, k, v, dp, g, beta, X, prev, Qe, dO, dS, ctx.eps)
        dlam = -dg.flip(2).cumsum(2).flip(2)
        return dq, dk, dv, None, dlam, dbeta, dS0, None


class FusedKDAGate(torch.autograd.Function):
    """FusedKDAChunks from the decay's inputs (kda_manual.KDAGate), the gate fused too: lam = min(lam_h softplus(xh +
    aup) / ln 2, cap) and g = -cumsum(lam) per chunk in one kernel (gate_fwd), and its backward (reverse cumsum, clamp,
    softplus) straight into the gradients of aup (fp16) and xh (summed over the channels) (gate_bwd). Saves xh, aup
    instead of g and the elementwise ops' tensors; g is recomputed for the backward. q, k, v [B, n, 128, H, 128] fp16
    raw, dp [B, n, L], xh [B, T, H] fp32, aup [B, T, H, 128] fp16, lam_h [H] fp32, beta [B, n, L, H] fp32."""

    @staticmethod
    def forward(ctx, q, k, v, dp, xh, aup, lam_h, beta, S, eps, cap):
        ops = load()
        g = ops.gate_fwd(xh, aup, lam_h, cap)
        O, S, X, prev, Qe = _forward(ops, q, k, v, dp, g, beta, S, eps)
        del g
        ctx.eps, ctx.cap = eps, cap
        ctx.save_for_backward(q, k, v, dp, xh, aup, lam_h, beta, X, prev, Qe)
        return O, S

    @staticmethod
    def backward(ctx, dO, dS):
        ops = load()
        q, k, v, dp, xh, aup, lam_h, beta, X, prev, Qe = ctx.saved_tensors
        g = ops.gate_fwd(xh, aup, lam_h, ctx.cap)
        dq, dk, dv, dg, dbeta, dS0 = _backward(ops, q, k, v, dp, g, beta, X, prev, Qe, dO, dS, ctx.eps)
        del g
        daup, dxh = ops.gate_bwd(dg, xh, aup, lam_h, ctx.cap)
        return dq, dk, dv, None, dxh, daup, None, dbeta, dS0, None, None


def gate_ok(xh, aup, lam_h):
    return (xh.is_cuda and xh.dtype == torch.float32 and aup.dtype == torch.float16 and aup.dim() == 4
            and aup.shape[-1] == 128 and aup.stride(-1) == 1 and lam_h.dtype == torch.float32 and xh.shape[1] % 128 == 0)


if __name__ == "__main__" and sys.argv[1:2] == ["build"]:
    build(prof=sys.argv[2:] == ["prof"])
    print("built")
