"""Sequential matrix recurrence (2026-12-04, gdn_v100 step 2; first draft by the local agent, Inkling 2 Mini) ("state scan") replacing a Python loop of 32 small torch.baddbmm calls.

Semantics (fp32 everywhere):
  Inputs: M [B, n, H, K, K] fp32 contiguous; N [B, n, H, K, V] fp32 contiguous;
          S0 [B, H, K, V] fp32 contiguous.
  reverse / transpose: bools.
  order = range(n) if not reverse else range(n-1, -1, -1)
  S = S0
  for c in order:
      states[:, c] = S                                   # state BEFORE chunk c's update
      Mc = M[:, c].transpose(-1, -2) if transpose else M[:, c]
      S = Mc @ S + N[:, c]                               # [K,K] @ [K,V] per (b, h)
  return states [B, n, H, K, V], S [B, H, K, V]
"""

import math
import time

import torch
import triton
import triton.language as tl


def state_scan_ref(M, N, S0, reverse=False, transpose=False):
    """Plain PyTorch loop (flattened (B*H) batches, torch.baddbmm)."""
    B, n, H, K, K2 = M.shape
    V = N.shape[-1]
    order = range(n) if not reverse else range(n - 1, -1, -1)

    states = torch.empty(B, n, H, K, V, device=M.device, dtype=M.dtype)
    Mc_chunks = M.unbind(1)   # list of [B, H, K, K]
    Nc_chunks = N.unbind(1)   # list of [B, H, K, V]
    S = S0
    for c in order:
        states[:, c] = S
        Mc = Mc_chunks[c].transpose(-1, -2) if transpose else Mc_chunks[c]
        Mcf = Mc.reshape(B * H, K, K)
        Ncf = Nc_chunks[c].reshape(B * H, K, V)
        Sf = S.reshape(B * H, K, V)
        S = torch.baddbmm(Ncf, Mcf, Sf).reshape(B, H, K, V)
    return states, S


@triton.jit
def _state_scan_kernel(
    M_ptr, N_ptr, S0_ptr, States_ptr, S_ptr,
    B, n, H,
    K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr, BK: tl.constexpr,
    REVERSE: tl.constexpr, TRANSPOSE: tl.constexpr,
):
    # 2026-12-04 (fixed from the local agent's draft): a full [K, K] fp32 tile in one tl.dot needs ~144 KB of shared
    # memory (> 96 KB on the V100, 99 KB on the 3060). The state is written to `states` anyway, so each chunk reads it
    # back in [BK, BV] slices (after a barrier, same program) and accumulates Mc[:, kb] @ S[kb, :] over K / BK blocks.
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    offs_k = tl.arange(0, K)
    offs_bk = tl.arange(0, BK)
    v_cols = pid_v * BV + tl.arange(0, BV)

    s0_base = (b * H + h).to(tl.int64) * (K * V)
    S = tl.load(S0_ptr + s0_base + offs_k[:, None] * V + v_cols[None, :])

    for i in range(0, n):
        if REVERSE:
            c = n - 1 - i
        else:
            c = i
        chunk_base = ((b * n + c) * H + h).to(tl.int64)
        st_base = States_ptr + chunk_base * (K * V)
        tl.store(st_base + offs_k[:, None] * V + v_cols[None, :], S)      # state BEFORE chunk c's update
        tl.debug_barrier()                                                 # visible to the whole program before re-reading
        acc = tl.load(N_ptr + chunk_base * (K * V) + offs_k[:, None] * V + v_cols[None, :])
        m_base = M_ptr + chunk_base * (K * K)
        for kb in range(0, K, BK):
            s_blk = tl.load(st_base + (kb + offs_bk)[:, None] * V + v_cols[None, :])              # [BK, BV]
            if TRANSPOSE:
                m_blk = tl.trans(tl.load(m_base + (kb + offs_bk)[:, None] * K + offs_k[None, :]))  # (M^T)[:, kb] = M[kb, :]^T
            else:
                m_blk = tl.load(m_base + offs_k[:, None] * K + (kb + offs_bk)[None, :])             # M[:, kb], [K, BK]
            acc = tl.dot(m_blk, s_blk, acc, input_precision="ieee")
        S = acc
        tl.debug_barrier()                                                 # all reads of states[c] done before the next store

    tl.store(S_ptr + s0_base + offs_k[:, None] * V + v_cols[None, :], S)


def state_scan(M, N, S0, reverse=False, transpose=False, BV=32, BK=32):
    B, n, H, K, K2 = M.shape
    V = N.shape[-1]

    assert K2 == K, f"M must be [B, n, H, K, K], got {M.shape}"
    assert N.shape[0] == B and N.shape[1] == n and N.shape[2] == H and N.shape[3] == K
    assert S0.shape == (B, H, K, V)

    assert M.is_cuda and N.is_cuda and S0.is_cuda, "inputs must be on CUDA"
    assert M.is_contiguous() and N.is_contiguous() and S0.is_contiguous(), "inputs must be contiguous"
    assert M.dtype == torch.float32 and N.dtype == torch.float32 and S0.dtype == torch.float32, "inputs must be fp32"

    assert K >= 16 and V >= 16, "K and V must be >= 16 (tl.dot)"
    assert (K & (K - 1)) == 0, f"K must be a power of two, got {K}"
    assert (V & (V - 1)) == 0, f"V must be a power of two, got {V}"
    assert BV > 0 and (BV & (BV - 1)) == 0, f"BV must be a power of two, got {BV}"
    assert V % BV == 0, f"V ({V}) must be divisible by BV ({BV})"

    states = torch.empty(B, n, H, K, V, device=M.device, dtype=torch.float32)
    S = torch.empty(B, H, K, V, device=M.device, dtype=torch.float32)

    grid = (B * H, V // BV)
    _state_scan_kernel[grid](
        M, N, S0, states, S,
        B, n, H,
        K=K, V=V, BV=BV, BK=BK,
        REVERSE=reverse, TRANSPOSE=transpose,
        num_warps=8,
    )
    return states, S


if __name__ == "__main__":
    torch.manual_seed(0)

    B, n, H, K, V = 1, 32, 32, 128, 128

    M = torch.randn(B, n, H, K, K, device="cuda") * (0.1 / math.sqrt(K)) \
        + 0.9 * torch.eye(K, device="cuda")
    N = torch.randn(B, n, H, K, V, device="cuda")
    S0 = torch.randn(B, H, K, V, device="cuda")

    def timed(fn, warmup=3, iters=20):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters * 1000.0  # ms

    for reverse in (False, True):
        for transpose in (False, True):
            ref_states, ref_S = state_scan_ref(M, N, S0, reverse, transpose)
            tri_states, tri_S = state_scan(M, N, S0, reverse, transpose)

            states_diff = torch.max(torch.abs(ref_states - tri_states)).item()
            S_diff = torch.max(torch.abs(ref_S - tri_S)).item()

            ref_ms = timed(lambda: state_scan_ref(M, N, S0, reverse, transpose))
            tri_ms = timed(lambda: state_scan(M, N, S0, reverse, transpose))

            print(f"reverse={reverse!s:>5} transpose={transpose!s:>5} | "
                  f"states max abs diff: {states_diff:.3e} | "
                  f"S max abs diff: {S_diff:.3e} | "
                  f"ref: {ref_ms:.3f} ms/call | triton: {tri_ms:.3f} ms/call")
