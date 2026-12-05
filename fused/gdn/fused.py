"""Build / load the fused Gated DeltaNet chunk kernels (gdn_fused.cu) and the autograd Function around them.

Optional (BUDGIE_BRANCH_FUSED=1, see fused/README.md). Needs nvcc matching PyTorch's CUDA major version and a GPU of
compute capability 7.0+ (WMMA fp16). The first load() builds build/gdn_fused.so with torch.utils.cpp_extension if it is
missing (a few minutes); or build it ahead of time, e.g. without a GPU for the V100 and the RTX 30 series:
    TORCH_CUDA_ARCH_LIST="7.0;8.6" python fused/gdn/fused.py build
BUDGIE_FUSED_CXX picks nvcc's host compiler (-ccbin, e.g. g++-12 when the default gcc is newer than nvcc supports);
GDN_FUSED_SO points load() at another build of the library."""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
SO = os.environ.get("GDN_FUSED_SO", os.path.join(BUILD, "gdn_fused.so"))   # build_prof/gdn_fused.so: GDN_PROF build
_loaded = False


def build(verbose=True, prof=False):
    """prof: -DGDN_PROF into build_prof/ (per-phase clock64 sums of bwd_post, torch.ops.gdn_fused.prof_read())."""
    from torch.utils.cpp_extension import load
    bdir = os.path.join(HERE, "build_prof") if prof else BUILD
    os.makedirs(bdir, exist_ok=True)
    cxx = os.environ.get("BUDGIE_FUSED_CXX")
    host = ["-ccbin", cxx] if cxx else []
    load(name="gdn_fused", sources=[os.path.join(HERE, "gdn_fused.cu")], build_directory=bdir,
         extra_cuda_cflags=["-O3", "-lineinfo"] + host + (["-DGDN_PROF"] if prof else []), extra_cflags=["-O3"],
         is_python_module=False, verbose=verbose)


def load():
    global _loaded
    if not _loaded:
        if not os.path.exists(SO):
            build(verbose=False)
        torch.ops.load_library(SO)
        _loaded = True
    return torch.ops.gdn_fused


class FusedChunks(torch.autograd.Function):
    """GatedDeltaChunks (gated_delta_manual) on the fused kernels: raw fp16 q, k, v [B, n, 128, H, 128], dp [B, n, L]
    int64, lam, beta [B, n, L, H] fp32, S [B, H, 128, 128] fp32, eps. Saves q, k, v, dp, lam, beta, X, the states and
    Q_eff (fp16): no explicit inverse (-64 MB per stage-4 call vs BUDGIE_BRANCH_INV), Q_eff fp16 (+32 MB)."""

    @staticmethod
    def forward(ctx, q, k, v, dp, lam, beta, S, eps):
        from budgie import gated_delta_manual as G
        ops = load()
        X, Oi, Qe, M, N = ops.fwd(q, k, v, dp, lam, beta, eps)
        prev, S = G._scan(M, N, S.contiguous(), reverse=False)
        prev = prev.contiguous()
        O = ops.out(Oi, Qe, prev)
        ctx.eps = eps
        ctx.save_for_backward(q, k, v, dp, lam, beta, X, prev, Qe)
        return O, S

    @staticmethod
    def backward(ctx, dO, dS):
        from budgie import gated_delta_manual as G
        ops = load()
        q, k, v, dp, lam, beta, X, prev, Qe = ctx.saved_tensors
        B, n, L, H, d = q.shape
        dS = torch.zeros_like(prev[:, 0]) if dS is None else dS.float().contiguous()
        dO = dO.float().reshape(B, n, L, H, d)
        if dO.stride(-1) != 1:
            dO = dO.contiguous()
        M, QdO = ops.bwd_pre(Qe, dO, q, k, dp, lam, beta, X, ctx.eps)
        dSn, dS0 = G._scan(M, QdO, dS, reverse=True)
        del M, QdO
        dSn = dSn.contiguous()
        dM = torch.matmul(dSn, prev.transpose(-1, -2)).contiguous()       # fp32, as gated_delta_manual
        slots = torch.cuda.get_device_properties(q.device).multi_processor_count
        dq, dk, dv, dlam, dbeta = ops.bwd_post(q, k, v, dp, lam, beta, X, prev, dSn, dM, dO, ctx.eps, slots)
        return dq, dk, dv, None, dlam, dbeta, dS0, None


if __name__ == "__main__" and sys.argv[1:2] == ["build"]:
    build(prof=sys.argv[2:] == ["prof"])
    print("built")
