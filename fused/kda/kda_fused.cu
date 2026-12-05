// Fused KDA chunk kernels for the V100 (2026-12-05): the KDA (per-channel decay) counterpart of
// fused/gdn/gdn_fused.cu, same task layout (one 8-warp block per (batch row, chunk, head), L = dk = dv = 128,
// WMMA fp16 operands with fp32 accumulation, triangular solves fp32 on the CUDA cores). Math: budgie/kda_manual.py
// on the raw-projection path (eps given); q, k = normalize(raw) (fp32), v = raw.float(), g = -cumsum(lam) per channel
// (computed by the caller: torch cumsum, an input here), E: j <= i in the same document:
//   KK_ij = sum_c k_ic k_jc e^{g_ic - g_jc}, QK likewise with q_i;  A = tril_{-1}(E o beta_i KK), P = E o QK
//   X = [Uv | W] = (I + A)^{-1} [beta v | beta gam o k],  gam = cont e^g;  Q_eff = gam o q - P W,  O_intra = P Uv
//   Kt = inl e^{g_L - g} o k;  N = Kt^T Uv;  M = Diag(a) - Kt^T W,  a = cont_L e^{g_L}
// The per-channel decay inside KK / QK does not factor out of the dot product. It is folded into the operands per
// 16-token sub-block, so that no fp16 factor exceeds 1: for row block I (first row b) and an earlier column block,
//   e^{g_i - g_j} = e^{g_i - g_b} (<= 1, row operand) * e^{g_b - g_j} (<= 1, column operand, depends on I),
// and the diagonal 16 x 16 blocks run in fp32 on the CUDA cores (factors e^{g_b - g_j} >= 1 there, up to
// e^{16 KDA_LAM_MAX}). The backward's KK / QK products (dq, dk and dg = q o dq_P + k o dk_row - k o dk_col) use the
// same split, with the column-side reference at the last row of the column block.
//   fwd       q, k, v raw [B, n, L, H, d] fp16, dp [B, n, L] int64, g [B, n, L, H, d] fp32, beta [B, n, L, H] fp32
//             -> X [B, n, H, L, 2d], O_intra [B, n, H, L, d] fp32, Q_eff [.., L, d] fp16, M, N [.., d, d] fp32
//   out       as gdn_fused
//   bwd_pre   Q_eff, dO, q, k, dp, g, beta, X -> M, Q_eff^T dO
//   bwd_post  -> dq, dk, dv (fp16, raw layout), dg [B, n, L, H, d] fp32 (dlam = -reverse cumsum, by the caller), dbeta
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

namespace {

constexpr int L = 128;
constexpr int D = 128;
constexpr int NW = 8;
constexpr int NT = NW * 32;
constexpr int LDH = D + 8;
constexpr int NB = L / 16;
constexpr int DP = D + 1;    // padded fp32 rows of the diagonal-block arrays

using FragA = wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>;
using FragAT = wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major>;
using FragB = wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major>;
using FragBT = wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major>;
using Acc = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;

struct S4 { long long b, n, l, h; };

struct Task {
  int b, ci, h, id;
  __device__ Task(int t, int nc, int H) : b(t / (H * nc)), ci((t / H) % nc), h(t % H), id(t) {}
};

template <bool AT, bool BT>
__device__ __forceinline__ void mma_k(Acc& acc, const __half* a, const __half* b, int ti, int tj, int k0, int k1) {
  for (int kk = k0; kk < k1; ++kk) {
    typename std::conditional<AT, FragAT, FragA>::type fa;
    typename std::conditional<BT, FragBT, FragB>::type fb;
    if (AT) wmma::load_matrix_sync(fa, a + (kk * 16) * LDH + ti * 16, LDH);
    else wmma::load_matrix_sync(fa, a + (ti * 16) * LDH + kk * 16, LDH);
    if (BT) wmma::load_matrix_sync(fb, b + (tj * 16) * LDH + kk * 16, LDH);
    else wmma::load_matrix_sync(fb, b + (kk * 16) * LDH + tj * 16, LDH);
    wmma::mma_sync(acc, fa, fb, acc);
  }
}

__device__ __forceinline__ float warp_sum(float x) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}

struct Scal {
  float bet[L], denq[L], denk[L], cont[L], inl[L];
  int dp[L];
};

__device__ __forceinline__ bool same_doc(const Scal& s, int i, int j) {
  const int lag = i - j;
  return lag >= 0 && lag < s.dp[i];
}

__device__ void load_scal(Scal& s, const Task& t, const float* beta, S4 bs, const long long* dp, S4 ds) {
  const int tid = threadIdx.x;
  if (tid < L) {
    s.bet[tid] = beta[t.b * bs.b + t.ci * bs.n + tid * bs.l + t.h * bs.h];
    s.dp[tid] = (int)dp[t.b * ds.b + t.ci * ds.n + tid * ds.l];
  }
  __syncthreads();
  if (tid < L) {
    s.cont[tid] = s.dp[tid] > tid + 1 ? 1.f : 0.f;
    s.inl[tid] = (L - 1 - tid) < s.dp[L - 1] ? 1.f : 0.f;
  }
}

__device__ void norms(Scal& s, const __half* q0, long long ql, const __half* k0, long long kl, float eps) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int row = warp; row < L; row += NW) {
    float sq = 0.f, sk = 0.f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float xq = __half2float(q0[row * ql + lane * 4 + e]), xk = __half2float(k0[row * kl + lane * 4 + e]);
      sq += xq * xq;
      sk += xk * xk;
    }
    const float dq = fmaxf(sqrtf(warp_sum(sq)), eps), dk = fmaxf(sqrtf(warp_sum(sk)), eps);
    if (lane == 0) { s.denq[row] = dq; s.denk[row] = dk; }
  }
}

__device__ __forceinline__ void ldg8(const float* p, float x[8]) {
  const float4 a = __ldg(reinterpret_cast<const float4*>(p)), b = __ldg(reinterpret_cast<const float4*>(p) + 1);
  x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w; x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
}
__device__ __forceinline__ void ldr8(const __half* p, float x[8]) {
  const uint4 u = __ldg(reinterpret_cast<const uint4*>(p));
  const __half2* h = reinterpret_cast<const __half2*>(&u);
  #pragma unroll
  for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(h[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
}
__device__ __forceinline__ float4 ld4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ void ld8(const float* p, float x[8]) {
  const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
  x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w; x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
}
__device__ __forceinline__ void st8(float* p, const float x[8]) {
  reinterpret_cast<float4*>(p)[0] = make_float4(x[0], x[1], x[2], x[3]);
  reinterpret_cast<float4*>(p)[1] = make_float4(x[4], x[5], x[6], x[7]);
}
__device__ __forceinline__ void st8h(__half* p, const float x[8]) {
  uint4 u;
  __half2* h = reinterpret_cast<__half2*>(&u);
  #pragma unroll
  for (int e = 0; e < 4; ++e) h[e] = __floats2half2_rn(x[2 * e], x[2 * e + 1]);
  *reinterpret_cast<uint4*>(p) = u;
}
__device__ __forceinline__ void ldh8(const __half* p, float x[8]) {
  const uint4 u = *reinterpret_cast<const uint4*>(p);
  const __half2* h = reinterpret_cast<const __half2*>(&u);
  #pragma unroll
  for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(h[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
}
__device__ __forceinline__ void ldh4(const __half* p, float out[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
}

// for every (row in [r0, r1), 8-channel group c0) of the block: f(row, c0)
template <class F>
__device__ __forceinline__ void rows8(int r0, int r1, F f) {
  for (int e = threadIdx.x; e < (r1 - r0) * 16; e += NT) f(r0 + (e >> 4), (e & 15) * 8);
}

// fp16 tile rows [r0, r1) <- rowmul(row) * xhat[row][c] * e^{sgn (g[row][c] - g[ref][c])}   (xhat = raw / den)
template <class RowMul>
__device__ __forceinline__ void dec_tile(__half* dst, int r0, int r1, const __half* x, long long xl, const float* den,
                                         const float* g, long long gl, int ref, float sgn, RowMul mul) {
  rows8(r0, r1, [&](int row, int c0) {
    float xv[8], gv[8], gr[8], o[8];
    ldr8(x + row * xl + c0, xv);
    ldg8(g + row * gl + c0, gv);
    ldg8(g + ref * gl + c0, gr);
    const float f = mul(row) / den[row];
    #pragma unroll
    for (int e = 0; e < 8; ++e) o[e] = f * xv[e] * __expf(sgn * (gv[e] - gr[e]));
    st8h(dst + row * LDH + c0, o);
  });
}
struct One { __device__ float operator()(int) const { return 1.f; } };
struct Neg { __device__ float operator()(int) const { return -1.f; } };

// fp32 [16][DP] rows of the diagonal block starting at b0 <- xhat[b0 + r][c] * e^{sgn (g[b0 + r][c] - g[ref][c])}
__device__ __forceinline__ void dec_diag(float (*dst)[DP], int b0, const __half* x, long long xl, const float* den,
                                         const float* g, long long gl, int ref, float sgn) {
  rows8(b0, b0 + 16, [&](int row, int c0) {
    float xv[8], gv[8], gr[8];
    ldr8(x + row * xl + c0, xv);
    ldg8(g + row * gl + c0, gv);
    ldg8(g + ref * gl + c0, gr);
    const float f = 1.f / den[row];
    #pragma unroll
    for (int e = 0; e < 8; ++e) dst[row - b0][c0 + e] = f * xv[e] * __expf(sgn * (gv[e] - gr[e]));
  });
}

template <class RowMul>
__device__ __forceinline__ void tile_f32(__half* dst, const float* __restrict__ src, long long ld, RowMul mul) {
  #pragma unroll
  for (int h = 0; h < 16; h += 8) {
    float4 v[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      const int c = threadIdx.x + NT * (h + m), r = c >> 5, cc = (c & 31) * 4;
      v[m] = *reinterpret_cast<const float4*>(src + r * ld + cc);
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      const int c = threadIdx.x + NT * (h + m), r = c >> 5, cc = (c & 31) * 4;
      const float f = mul(r);
      __half2* d = reinterpret_cast<__half2*>(dst + r * LDH + cc);
      d[0] = __floats2half2_rn(f * v[m].x, f * v[m].y);
      d[1] = __floats2half2_rn(f * v[m].z, f * v[m].w);
    }
  }
}
__device__ __forceinline__ void tile_f32(__half* dst, const float* __restrict__ src, long long ld) {
  tile_f32(dst, src, ld, One());
}
__device__ __forceinline__ void tile_h16(__half* dst, const __half* __restrict__ src, long long ld) {
  uint4 v[8];
  #pragma unroll
  for (int m = 0; m < 8; ++m) {
    const int c = threadIdx.x + NT * m, r = c >> 4, cc = (c & 15) * 8;
    v[m] = *reinterpret_cast<const uint4*>(src + r * ld + cc);
  }
  #pragma unroll
  for (int m = 0; m < 8; ++m) {
    const int c = threadIdx.x + NT * m, r = c >> 4, cc = (c & 15) * 8;
    *reinterpret_cast<uint4*>(dst + r * LDH + cc) = v[m];
  }
}

// ===================================================================================================== KK / QK strips
// Strip bi (rows b0 .. b0 + 15) of KK (masked j < i, same document) and QK (masked j <= i, same document), all
// columns: emit8(i, j0, kk[8], qk[8]) for the 8 columns j0.. of each lane's row (tiles left of the diagonal, and zeros
// right of it), emit1(i, j, kk, qk) for the diagonal block. Leaves the strip operands in `st`; the caller syncs.
struct Strip {
  alignas(32) __half ks[16 * LDH];     // k_i e^{g_i - g_b}, rows of the strip
  alignas(32) __half qs[16 * LDH];     // q_i e^{g_i - g_b}
  alignas(32) __half bk[L * LDH];      // k_j e^{g_b - g_j}, rows j < b
  float uk[16][DP], uq[16][DP], dk[16][DP];   // fp32 diagonal block: k e^{g - g_b}, q e^{g - g_b}, k e^{g_b - g}
};

template <class E8, class E1>
__device__ void strip_kkqk(Strip& st, const Scal& s, float* sc, int bi, const __half* q0, long long ql,
                           const __half* k0, long long kl, const float* g0, long long gl, E8 emit8, E1 emit1) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, b0 = bi * 16;
  rows8(b0, b0 + 16, [&](int row, int c0) {
    float xk[8], xq[8], gv[8], gb[8], hk[8], hq[8];
    ldr8(k0 + row * kl + c0, xk);
    ldr8(q0 + row * ql + c0, xq);
    ldg8(g0 + row * gl + c0, gv);
    ldg8(g0 + b0 * gl + c0, gb);
    const float fk = 1.f / s.denk[row], fq = 1.f / s.denq[row];
    const int r = row - b0;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float d = gv[e] - gb[e], up = __expf(d), dn = __expf(-d), kh = xk[e] * fk, qh = xq[e] * fq;
      hk[e] = kh * up; hq[e] = qh * up;
      st.uk[r][c0 + e] = hk[e]; st.uq[r][c0 + e] = hq[e]; st.dk[r][c0 + e] = kh * dn;
    }
    st8h(st.ks + r * LDH + c0, hk);
    st8h(st.qs + r * LDH + c0, hq);
  });
  dec_tile(st.bk, 0, b0, k0, kl, s.denk, g0, gl, b0, -1.f, One());   // k_j e^{-(g_j - g_b)}
  __syncthreads();
  const int bj = warp, er = lane >> 1, ec = (lane & 1) * 8, i = b0 + er, j0 = bj * 16 + ec;
  if (bj < bi) {
    float kk[8], qk[8];
    Acc acc;
    wmma::fill_fragment(acc, 0.f);
    mma_k<false, true>(acc, st.ks, st.bk, 0, bj, 0, NB);
    wmma::store_matrix_sync(sc, acc, 16, wmma::mem_row_major);
    __syncwarp();
    #pragma unroll
    for (int e = 0; e < 8; ++e) kk[e] = same_doc(s, i, j0 + e) ? sc[er * 16 + ec + e] : 0.f;
    __syncwarp();
    wmma::fill_fragment(acc, 0.f);
    mma_k<false, true>(acc, st.qs, st.bk, 0, bj, 0, NB);
    wmma::store_matrix_sync(sc, acc, 16, wmma::mem_row_major);
    __syncwarp();
    #pragma unroll
    for (int e = 0; e < 8; ++e) qk[e] = same_doc(s, i, j0 + e) ? sc[er * 16 + ec + e] : 0.f;
    __syncwarp();
    emit8(i, j0, kk, qk);
  } else if (bj > bi) {
    const float z[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    emit8(i, j0, z, z);
  }
  {                                                  // the diagonal block, fp32, two entries per thread
    const int ir = tid >> 4, jr = tid & 15, ii = b0 + ir, jj = b0 + jr;
    float kk = 0.f, qk = 0.f;
    #pragma unroll 8
    for (int c = 0; c < D; ++c) {
      const float d = st.dk[jr][c];
      kk = fmaf(st.uk[ir][c], d, kk);
      qk = fmaf(st.uq[ir][c], d, qk);
    }
    const bool sd = same_doc(s, ii, jj);
    emit1(ii, jj, (sd && jj < ii) ? kk : 0.f, sd ? qk : 0.f);
  }
}

// ===================================================================================================== forward
struct Tiles {
  alignas(32) __half r1[L * LDH];
  alignas(32) __half r2[L * LDH];
};
struct FwdSmem {
  Scal s;
  alignas(32) float astrip[16][L];
  alignas(32) float scratch[NW][256];
  union { Strip st; Tiles t; } u;
};

__global__ void __launch_bounds__(NT, 1)
kda_fwd_kernel(const __half* __restrict__ qr, S4 qs, const __half* __restrict__ kr, S4 ks,
               const __half* __restrict__ vr, S4 vs, const long long* __restrict__ dp, S4 ds,
               const float* __restrict__ g, S4 gs, const float* __restrict__ beta, S4 bs,
               int nc, int H, float eps,
               float* __restrict__ X, float* __restrict__ Oi, __half* __restrict__ Qe,
               float* __restrict__ Mo, float* __restrict__ No, __half* __restrict__ Pscr) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  FwdSmem& sm = *reinterpret_cast<FwdSmem*>(smem_raw);
  Scal& s = sm.s;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const Task t(blockIdx.x, nc, H);
  const __half* q0 = qr + t.b * qs.b + t.ci * qs.n + t.h * qs.h;
  const __half* k0 = kr + t.b * ks.b + t.ci * ks.n + t.h * ks.h;
  const __half* v0 = vr + t.b * vs.b + t.ci * vs.n + t.h * vs.h;
  const float* g0 = g + t.b * gs.b + t.ci * gs.n + t.h * gs.h;
  const long long gl = gs.l;
  float* Xb = X + (long long)t.id * L * 2 * D;
  float* Oib = Oi + (long long)t.id * L * D;
  __half* Qeb = Qe + (long long)t.id * L * D;
  float* Mb = Mo + (long long)t.id * D * D;
  float* Nb = No + (long long)t.id * D * D;
  __half* Pb = Pscr + (long long)t.id * L * L;

  load_scal(s, t, beta, bs, dp, ds);
  norms(s, q0, qs.l, k0, ks.l, eps);
  __syncthreads();

  float* sc = sm.scratch[warp];
  const int col = tid;
  for (int bi = 0; bi < NB; ++bi) {
    const int b0 = bi * 16;
    strip_kkqk(sm.u.st, s, sc, bi, q0, qs.l, k0, ks.l, g0, gl,
      [&](int i, int j0, const float* kk, const float* qk) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) sm.astrip[i - b0][j0 + e] = s.bet[i] * kk[e];
        st8h(Pb + i * L + j0, qk);
      },
      [&](int i, int j, float kk, float qk) {
        sm.astrip[i - b0][j] = s.bet[i] * kk;
        Pb[i * L + j] = __float2half_rn(qk);
      });
    __syncthreads();
    float acc[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int i = b0 + r;
      if (col < D) acc[r] = s.bet[i] * __half2float(v0[i * vs.l + col]);
      else {
        const int c = col - D;
        acc[r] = (s.bet[i] * s.cont[i] * __expf(g0[i * gl + c])) * (__half2float(k0[i * ks.l + c]) / s.denk[i]);
      }
    }
    #pragma unroll 8
    for (int j = 0; j < b0; ++j) {
      const float xj = Xb[j * 2 * D + col];
      #pragma unroll
      for (int r = 0; r < 16; ++r) acc[r] = fmaf(-sm.astrip[r][j], xj, acc[r]);
    }
    #pragma unroll
    for (int r = 1; r < 16; ++r) {
      #pragma unroll
      for (int u = 0; u < r; ++u) acc[r] = fmaf(-sm.astrip[r][b0 + u], acc[u], acc[r]);
    }
    #pragma unroll
    for (int r = 0; r < 16; ++r) Xb[(b0 + r) * 2 * D + col] = acc[r];
    __syncthreads();
  }

  // Q_eff = gam o q - P W
  tile_h16(sm.u.t.r1, Pb, L);
  tile_f32(sm.u.t.r2, Xb + D, 2 * D);
  __syncthreads();
  for (int u = warp; u < NB * NB; u += NW) {
    const int ti = u / NB, tj = u % NB;
    Acc acc;
    wmma::fill_fragment(acc, 0.f);
    mma_k<false, false>(acc, sm.u.t.r1, sm.u.t.r2, ti, tj, 0, ti + 1);
    wmma::store_matrix_sync(sc, acc, 16, wmma::mem_row_major);
    __syncwarp();
    {
      const int er = lane >> 1, ec = (lane & 1) * 8, i = ti * 16 + er, j0 = tj * 16 + ec;
      float x[8], gv[8];
      ldr8(q0 + i * qs.l + j0, x);
      ldg8(g0 + i * gl + j0, gv);
      const float cq = s.cont[i] / s.denq[i];
      #pragma unroll
      for (int e = 0; e < 8; ++e) x[e] = cq * __expf(gv[e]) * x[e] - sc[er * 16 + ec + e];
      st8h(Qeb + i * D + j0, x);
    }
    __syncwarp();
  }
  __syncthreads();
  tile_f32(sm.u.t.r2, Xb, 2 * D);                                               // Uv
  __syncthreads();
  for (int u = warp; u < NB * NB; u += NW) {
    const int ti = u / NB, tj = u % NB;
    Acc acc;
    wmma::fill_fragment(acc, 0.f);
    mma_k<false, false>(acc, sm.u.t.r1, sm.u.t.r2, ti, tj, 0, ti + 1);
    wmma::store_matrix_sync(Oib + (ti * 16) * D + tj * 16, acc, D, wmma::mem_row_major);
  }
  __syncthreads();
  dec_tile(sm.u.t.r1, 0, L, k0, ks.l, s.denk, g0, gl, L - 1, -1.f, [&](int r) { return s.inl[r]; });   // Kt
  __syncthreads();
  for (int u = warp; u < NB * NB; u += NW) {
    const int ti = u / NB, tj = u % NB;
    Acc acc;
    wmma::fill_fragment(acc, 0.f);
    mma_k<true, false>(acc, sm.u.t.r1, sm.u.t.r2, ti, tj, 0, NB);
    wmma::store_matrix_sync(Nb + (ti * 16) * D + tj * 16, acc, D, wmma::mem_row_major);
  }
  __syncthreads();
  tile_f32(sm.u.t.r2, Xb + D, 2 * D);                                           // W
  __syncthreads();
  const float aL = s.cont[L - 1];
  for (int u = warp; u < NB * NB; u += NW) {
    const int ti = u / NB, tj = u % NB;
    Acc acc;
    wmma::fill_fragment(acc, 0.f);
    mma_k<true, false>(acc, sm.u.t.r1, sm.u.t.r2, ti, tj, 0, NB);
    wmma::store_matrix_sync(sc, acc, 16, wmma::mem_row_major);
    __syncwarp();
    {
      const int er = lane >> 1, ec = (lane & 1) * 8, i = ti * 16 + er, j0 = tj * 16 + ec;
      float x[8];
      #pragma unroll
      for (int e = 0; e < 8; ++e) x[e] = (i == j0 + e ? aL * __expf(g0[(L - 1) * gl + i]) : 0.f) - sc[er * 16 + ec + e];
      st8(Mb + i * D + j0, x);
    }
    __syncwarp();
  }
}

// ===================================================================================================== out
struct OutSmem {
  alignas(32) __half qe[L * LDH];
  alignas(32) __half st[D * LDH];
};

__global__ void __launch_bounds__(NT, 1)
kda_out_kernel(const float* __restrict__ Oi, const __half* __restrict__ Qe, const float* __restrict__ prev,
               int nc, int H, float* __restrict__ O) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  OutSmem& sm = *reinterpret_cast<OutSmem*>(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5;
  const Task t(blockIdx.x, nc, H);
  const __half* Qeb = Qe + (long long)t.id * L * D;
  const float* Pv = prev + (long long)t.id * D * D;
  const float* Oib = Oi + (long long)t.id * L * D;
  tile_h16(sm.qe, Qeb, D);
  tile_f32(sm.st, Pv, D);
  __syncthreads();
  const long long row = (long long)H * D;
  float* Ob = O + ((long long)t.b * nc * L + (long long)t.ci * L) * row + (long long)t.h * D;
  for (int u = warp; u < NB * NB; u += NW) {
    const int ti = u / NB, tj = u % NB;
    Acc acc;
    wmma::load_matrix_sync(acc, Oib + (ti * 16) * D + tj * 16, D, wmma::mem_row_major);
    mma_k<false, false>(acc, sm.qe, sm.st, ti, tj, 0, NB);
    wmma::store_matrix_sync(Ob + (ti * 16) * row + tj * 16, acc, (unsigned)row, wmma::mem_row_major);
  }
}

// ===================================================================================================== bwd_pre
struct PreSmem {
  Scal s;
  alignas(32) float scratch[NW][256];
  Tiles t;
};

__global__ void __launch_bounds__(NT, 1)
kda_bwd_pre_kernel(const __half* __restrict__ Qe, const float* __restrict__ dO, S4 os,
                   const __half* __restrict__ qr, S4 qs, const __half* __restrict__ kr, S4 ks,
                   const long long* __restrict__ dp, S4 ds, const float* __restrict__ g, S4 gs,
                   const float* __restrict__ beta, S4 bs, const float* __restrict__ X,
                   int nc, int H, float eps, float* __restrict__ Mo, float* __restrict__ QdO) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  PreSmem& sm = *reinterpret_cast<PreSmem*>(smem_raw);
  Scal& s = sm.s;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const Task t(blockIdx.x, nc, H);
  const __half* q0 = qr + t.b * qs.b + t.ci * qs.n + t.h * qs.h;
  const __half* k0 = kr + t.b * ks.b + t.ci * ks.n + t.h * ks.h;
  const float* g0 = g + t.b * gs.b + t.ci * gs.n + t.h * gs.h;
  const long long gl = gs.l;
  const float* o0 = dO + t.b * os.b + t.ci * os.n + t.h * os.h;
  const __half* Qeb = Qe + (long long)t.id * L * D;
  const float* Xb = X + (long long)t.id * L * 2 * D;
  float* Mb = Mo + (long long)t.id * D * D;
  float* Qb = QdO + (long long)t.id * D * D;
  float* sc = sm.scratch[warp];

  load_scal(s, t, beta, bs, dp, ds);
  norms(s, q0, qs.l, k0, ks.l, eps);
  tile_h16(sm.t.r1, Qeb, D);
  tile_f32(sm.t.r2, o0, os.l);
  __syncthreads();
  for (int u = warp; u < NB * NB; u += NW) {
    const int ti = u / NB, tj = u % NB;
    Acc acc;
    wmma::fill_fragment(acc, 0.f);
    mma_k<true, false>(acc, sm.t.r1, sm.t.r2, ti, tj, 0, NB);
    wmma::store_matrix_sync(Qb + (ti * 16) * D + tj * 16, acc, D, wmma::mem_row_major);
  }
  __syncthreads();
  dec_tile(sm.t.r1, 0, L, k0, ks.l, s.denk, g0, gl, L - 1, -1.f, [&](int r) { return s.inl[r]; });   // Kt
  tile_f32(sm.t.r2, Xb + D, 2 * D);                                             // W
  __syncthreads();
  const float aL = s.cont[L - 1];
  for (int u = warp; u < NB * NB; u += NW) {
    const int ti = u / NB, tj = u % NB;
    Acc acc;
    wmma::fill_fragment(acc, 0.f);
    mma_k<true, false>(acc, sm.t.r1, sm.t.r2, ti, tj, 0, NB);
    wmma::store_matrix_sync(sc, acc, 16, wmma::mem_row_major);
    __syncwarp();
    {
      const int er = lane >> 1, ec = (lane & 1) * 8, i = ti * 16 + er, j0 = tj * 16 + ec;
      float x[8];
      #pragma unroll
      for (int e = 0; e < 8; ++e) x[e] = (i == j0 + e ? aL * __expf(g0[(L - 1) * gl + i]) : 0.f) - sc[er * 16 + ec + e];
      st8(Mb + i * D + j0, x);
    }
    __syncwarp();
  }
}

// ===================================================================================================== bwd_post
struct PassSmem {                       // the dq / dk / dg passes: X (dQK or dKK) fp16, the decayed operand, fp32 diagonal
  alignas(32) __half r1[L * LDH];
  alignas(32) __half r2[L * LDH];
  float dd[16][DP];
};
struct PostSmem {
  Scal s;
  float dbet[L];
  alignas(32) float scratch[NW][256];
  union { Strip st; PassSmem p; } u;
};

#ifdef KDA_PROF
__device__ unsigned long long g_prof[16];
#define PROF_MARK(i) do { if (threadIdx.x == 0) { const long long _t = clock64(); \
  if ((i) > 0) atomicAdd(&g_prof[(i) - 1], (unsigned long long)(_t - _pt)); _pt = _t; } } while (0)
#else
#define PROF_MARK(i) do {} while (0)
#endif

// per-slot scratch (floats): P, KK, dKK [L, L] fp32; dQK [L, L] fp16; dQe/dq, dKt/dk [L, D]; dX/dR [L, 2D]
constexpr long long SLOT = 3LL * L * L + (L * L) / 2 + 2LL * L * D + 2LL * L * D;

// One of the four dq / dk / dg passes over the KK / QK products' gradients. X = dQK or dKK (fp16 in p.r1), x = q or k:
//   ROW (rows i of block I, columns j <= i):  val_i = sum_j X_ij k_j e^{g_i - g_j} -> out[i] += val, dg[i] += xr_i o val
//       (xr = q for dQK: the dq part; k for dKK: the row part of dk)
//   COL (columns j of block J, rows i >= j):  val_j = sum_i X_ij x_i e^{g_i - g_j} -> out[j] += val, dg[j] -= k_j o val
template <bool COL>
__device__ void kk_pass(PassSmem& p, const Scal& s, float* sc, const __half* x0, long long xl, const float* xden,
                        const __half* k0, long long kl, const float* g0, long long gl,
                        const __half* xr0, long long xrl, const float* xrden, float* out, float* dg, long long dgl) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  for (int bb = 0; bb < NB; ++bb) {
    const int b0 = bb * 16, ref = COL ? b0 + 15 : b0;
    __syncthreads();                                 // the previous block is done with r2 / dd
    if (COL) {
      dec_tile(p.r2, b0 + 16, L, x0, xl, xden, g0, gl, ref, 1.f, One());       // x_i e^{g_i - g_e}, i after the block
      dec_diag(p.dd, b0, x0, xl, xden, g0, gl, ref, 1.f);                       // x_i e^{g_i - g_e} (>= 1), i in the block
    } else {
      dec_tile(p.r2, 0, b0, k0, kl, s.denk, g0, gl, ref, -1.f, One());         // k_j e^{g_b - g_j}, j before the block
      dec_diag(p.dd, b0, k0, kl, s.denk, g0, gl, ref, -1.f);                    // k_j e^{g_b - g_j} (>= 1), j in the block
    }
    __syncthreads();
    const int tc = warp;
    Acc acc;
    wmma::fill_fragment(acc, 0.f);
    if (COL) mma_k<true, false>(acc, p.r1, p.r2, bb, tc, bb + 1, NB);
    else mma_k<false, false>(acc, p.r1, p.r2, bb, tc, 0, bb);
    wmma::store_matrix_sync(sc, acc, 16, wmma::mem_row_major);
    __syncwarp();
    const int er = lane >> 1, ec = (lane & 1) * 8, row = b0 + er, c0 = tc * 16 + ec;
    float v[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = sc[er * 16 + ec + e];
    #pragma unroll 4
    for (int r = 0; r < 16; ++r) {
      const float xv = COL ? __half2float(p.r1[(b0 + r) * LDH + row]) : __half2float(p.r1[row * LDH + b0 + r]);
      #pragma unroll
      for (int e = 0; e < 8; ++e) v[e] = fmaf(xv, p.dd[r][c0 + e], v[e]);
    }
    float gv[8], gr[8], o[8], d[8], xr[8];
    ldg8(g0 + row * gl + c0, gv);
    ldg8(g0 + ref * gl + c0, gr);
    ld8(out + row * D + c0, o);
    ld8(dg + row * dgl + c0, d);
    if (COL) ldr8(k0 + row * kl + c0, xr); else ldr8(xr0 + row * xrl + c0, xr);
    const float fr = 1.f / (COL ? s.denk[row] : xrden[row]);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float val = v[e] * __expf(COL ? gr[e] - gv[e] : gv[e] - gr[e]);
      o[e] += val;
      d[e] += (COL ? -1.f : 1.f) * fr * xr[e] * val;
    }
    st8(out + row * D + c0, o);
    st8(dg + row * dgl + c0, d);
  }
}

__global__ void __launch_bounds__(NT, 1)
kda_bwd_post_kernel(const __half* __restrict__ qr, S4 qs, const __half* __restrict__ kr, S4 ks,
                    const __half* __restrict__ vr, S4 vs, const long long* __restrict__ dp, S4 ds,
                    const float* __restrict__ g, S4 gs, const float* __restrict__ beta, S4 bs,
                    const float* __restrict__ X, const float* __restrict__ prev, const float* __restrict__ dSn,
                    const float* __restrict__ dMg, const float* __restrict__ dO, S4 os,
                    int ntask, int nc, int H, float eps, float* __restrict__ pool,
                    __half* __restrict__ dq, __half* __restrict__ dk, __half* __restrict__ dv, S4 qgs,
                    float* __restrict__ dgo, S4 dgs, float* __restrict__ dbeta, S4 b4) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  PostSmem& sm = *reinterpret_cast<PostSmem*>(smem_raw);
  Scal& s = sm.s;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float* sc = sm.scratch[warp];
  float* Pg = pool + (long long)blockIdx.x * SLOT;
  float* KKg = Pg + L * L;
  float* dKKg = KKg + L * L;
  __half* dQK = reinterpret_cast<__half*>(dKKg + L * L);
  float* dQe = dKKg + L * L + (L * L) / 2;           // dQ_eff, then dq (before the normalize backward)
  float* dKt = dQe + L * D;                          // dKt, then dk
  float* dX = dKt + L * D;                           // [dUv | dW], then dR in place

#ifdef KDA_PROF
  long long _pt = 0;
#endif
  for (int task = blockIdx.x; task < ntask; task += gridDim.x) {
    PROF_MARK(0);
    const Task t(task, nc, H);
    const __half* q0 = qr + t.b * qs.b + t.ci * qs.n + t.h * qs.h;
    const __half* k0 = kr + t.b * ks.b + t.ci * ks.n + t.h * ks.h;
    const __half* v0 = vr + t.b * vs.b + t.ci * vs.n + t.h * vs.h;
    const float* g0 = g + t.b * gs.b + t.ci * gs.n + t.h * gs.h;
    const long long gl = gs.l;
    float* dg0 = dgo + t.b * dgs.b + t.ci * dgs.n + t.h * dgs.h;
    const long long dgl = dgs.l;
    const float* o0 = dO + t.b * os.b + t.ci * os.n + t.h * os.h;
    const float* Xb = X + (long long)t.id * L * 2 * D;
    const float* Sb = prev + (long long)t.id * D * D;
    const float* dSb = dSn + (long long)t.id * D * D;
    const float* dMb = dMg + (long long)t.id * D * D;

    __syncthreads();
    load_scal(s, t, beta, bs, dp, ds);
    norms(s, q0, qs.l, k0, ks.l, eps);
    if (tid < L) sm.dbet[tid] = 0.f;
    __syncthreads();

    PROF_MARK(1);
    // (1) KK, P (masked, fp32) by strips
    for (int bi = 0; bi < NB; ++bi) {
      __syncthreads();
      strip_kkqk(sm.u.st, s, sc, bi, q0, qs.l, k0, ks.l, g0, gl,
        [&](int i, int j0, const float* kk, const float* qk) { st8(KKg + i * L + j0, kk); st8(Pg + i * L + j0, qk); },
        [&](int i, int j, float kk, float qk) { KKg[i * L + j] = kk; Pg[i * L + j] = qk; });
    }
    __syncthreads();
    PassSmem& p = sm.u.p;

    PROF_MARK(2);
    // (2) dQ_eff = dO S^T; dg = gam o dQ_eff o q (first write of dg)
    tile_f32(p.r1, o0, os.l);
    tile_f32(p.r2, Sb, D);
    __syncthreads();
    for (int u = warp; u < NB * NB; u += NW) {
      const int ti = u / NB, tj = u % NB;
      Acc acc;
      wmma::fill_fragment(acc, 0.f);
      mma_k<false, true>(acc, p.r1, p.r2, ti, tj, 0, NB);
      wmma::store_matrix_sync(dQe + (ti * 16) * D + tj * 16, acc, D, wmma::mem_row_major);
    }
    __syncthreads();
    rows8(0, L, [&](int row, int c0) {
      float a[8], xq[8], gv[8], o[8];
      ld8(dQe + row * D + c0, a);
      ldr8(q0 + row * qs.l + c0, xq);
      ldg8(g0 + row * gl + c0, gv);
      const float f = s.cont[row] / s.denq[row];
      #pragma unroll
      for (int e = 0; e < 8; ++e) o[e] = f * __expf(gv[e]) * a[e] * xq[e];
      st8(dg0 + row * dgl + c0, o);
    });

    PROF_MARK(3);
    // (3) dKt = Uv dSn^T - W dM^T; dg -= dKt o Kt, and row L-1 += sum_j dKt o Kt + diag(dM) o a
    {
      Acc acc[NB];
      tile_f32(p.r1, Xb, 2 * D);
      tile_f32(p.r2, dSb, D);
      __syncthreads();
      #pragma unroll
      for (int m = 0; m < NB; ++m) {
        const int u = warp + NW * m, ti = u / NB, tj = u % NB;
        wmma::fill_fragment(acc[m], 0.f);
        mma_k<false, true>(acc[m], p.r1, p.r2, ti, tj, 0, NB);
      }
      __syncthreads();
      tile_f32(p.r1, Xb + D, 2 * D, Neg());
      tile_f32(p.r2, dMb, D);
      __syncthreads();
      #pragma unroll
      for (int m = 0; m < NB; ++m) {
        const int u = warp + NW * m, ti = u / NB, tj = u % NB;
        mma_k<false, true>(acc[m], p.r1, p.r2, ti, tj, 0, NB);
        wmma::store_matrix_sync(dKt + (ti * 16) * D + tj * 16, acc[m], D, wmma::mem_row_major);
      }
    }
    __syncthreads();
    {                                                // e = dKt o Kt: dg -= e; column sums (over the rows) into row L-1
      float* part = &sm.scratch[0][0];               // [16 row groups][D] partial column sums
      const int c0 = (tid & 15) * 8;
      float colsum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, gL[8];
      ldg8(g0 + (L - 1) * gl + c0, gL);
      for (int row = tid >> 4; row < L; row += NT / 16) {
        float a[8], xk[8], gv[8], d[8];
        ld8(dKt + row * D + c0, a);
        ldr8(k0 + row * ks.l + c0, xk);
        ldg8(g0 + row * gl + c0, gv);
        ld8(dg0 + row * dgl + c0, d);
        const float f = s.inl[row] / s.denk[row];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float x = a[e] * f * xk[e] * __expf(gL[e] - gv[e]);
          d[e] -= x;
          colsum[e] += x;
        }
        st8(dg0 + row * dgl + c0, d);
      }
      #pragma unroll
      for (int e = 0; e < 8; ++e) part[(tid >> 4) * D + c0 + e] = colsum[e];
      __syncthreads();
      if (tid < D) {
        float sum = 0.f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) sum += part[r * D + tid];
        dg0[(L - 1) * dgl + tid] += sum + dMb[tid * D + tid] * s.cont[L - 1] * __expf(g0[(L - 1) * gl + tid]);
      }
    }
    __syncthreads();

    PROF_MARK(4);
    // (4) dUv = P^T dO + Kt dSn,  dW = -(P^T dQ_eff + Kt dM)   -> dX
    tile_f32(p.r1, Pg, L);
    tile_f32(p.r2, o0, os.l);
    __syncthreads();
    {
      Acc acc[NB];
      #pragma unroll
      for (int m = 0; m < NB; ++m) {
        const int u = warp + NW * m, ti = u / NB, tj = u % NB;
        wmma::fill_fragment(acc[m], 0.f);
        mma_k<true, false>(acc[m], p.r1, p.r2, ti, tj, ti, NB);
      }
      __syncthreads();
      dec_tile(p.r1, 0, L, k0, ks.l, s.denk, g0, gl, L - 1, -1.f, [&](int r) { return s.inl[r]; });   // Kt
      tile_f32(p.r2, dSb, D);
      __syncthreads();
      #pragma unroll
      for (int m = 0; m < NB; ++m) {
        const int u = warp + NW * m, ti = u / NB, tj = u % NB;
        mma_k<false, false>(acc[m], p.r1, p.r2, ti, tj, 0, NB);
        wmma::store_matrix_sync(dX + (ti * 16) * 2 * D + tj * 16, acc[m], 2 * D, wmma::mem_row_major);
      }
      __syncthreads();
      tile_f32(p.r2, dMb, D);
      __syncthreads();
      #pragma unroll
      for (int m = 0; m < NB; ++m) {
        const int u = warp + NW * m, ti = u / NB, tj = u % NB;
        wmma::fill_fragment(acc[m], 0.f);
        mma_k<false, false>(acc[m], p.r1, p.r2, ti, tj, 0, NB);
      }
      __syncthreads();
      tile_f32(p.r1, Pg, L);
      tile_f32(p.r2, dQe, D);
      __syncthreads();
      #pragma unroll
      for (int m = 0; m < NB; ++m) {
        const int u = warp + NW * m, ti = u / NB, tj = u % NB;
        mma_k<true, false>(acc[m], p.r1, p.r2, ti, tj, ti, NB);
        #pragma unroll
        for (int e = 0; e < acc[m].num_elements; ++e) acc[m].x[e] = -acc[m].x[e];
        wmma::store_matrix_sync(dX + (ti * 16) * 2 * D + D + tj * 16, acc[m], 2 * D, wmma::mem_row_major);
      }
    }
    __syncthreads();

    PROF_MARK(5);
    // (5) dP = dO Uv^T - dQ_eff W^T (lower tiles) -> dQK = E o dP (fp16), zero upper tiles
    tile_f32(p.r1, o0, os.l);
    tile_f32(p.r2, Xb, 2 * D);
    __syncthreads();
    {
      Acc acc[5];
      int tis[5], tjs[5], cnt = 0;
      for (int u = warp; u < NB * (NB + 1) / 2; u += NW) {
        int ti = 0;
        while ((ti + 1) * (ti + 2) / 2 <= u) ++ti;
        tis[cnt] = ti; tjs[cnt] = u - ti * (ti + 1) / 2; ++cnt;
      }
      #pragma unroll
      for (int m = 0; m < 5; ++m) if (m < cnt) {
        wmma::fill_fragment(acc[m], 0.f);
        mma_k<false, true>(acc[m], p.r1, p.r2, tis[m], tjs[m], 0, NB);
      }
      __syncthreads();
      tile_f32(p.r1, dQe, D, Neg());
      tile_f32(p.r2, Xb + D, 2 * D);
      __syncthreads();
      #pragma unroll
      for (int m = 0; m < 5; ++m) if (m < cnt) {
        mma_k<false, true>(acc[m], p.r1, p.r2, tis[m], tjs[m], 0, NB);
        wmma::store_matrix_sync(sc, acc[m], 16, wmma::mem_row_major);
        __syncwarp();
        const int er = lane >> 1, ec = (lane & 1) * 8, i = tis[m] * 16 + er, j0 = tjs[m] * 16 + ec;
        float x[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) x[e] = same_doc(s, i, j0 + e) ? sc[er * 16 + ec + e] : 0.f;
        st8h(dQK + i * L + j0, x);
        __syncwarp();
      }
      for (int u = warp; u < NB * NB; u += NW) {
        const int ti = u / NB, tj = u % NB;
        if (tj > ti) *reinterpret_cast<uint4*>(dQK + (ti * 16 + (lane >> 1)) * L + tj * 16 + (lane & 1) * 8) = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    PROF_MARK(6);
    // (6) dR = (I + A)^{-T} dX (A_ji = beta_j KK_ji, j > i), fp32 back substitution per 16-row strip
    {
      float* ast = reinterpret_cast<float*>(p.r1);
      const int col = tid;
      for (int bi = NB - 1; bi >= 0; --bi) {
        __syncthreads();
        for (int e = tid; e < L * 16; e += NT) {
          const int j = e >> 4, r = e & 15, i = bi * 16 + r;
          ast[e] = j > i ? s.bet[j] * KKg[j * L + i] : 0.f;
        }
        __syncthreads();
        float acc[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) acc[r] = dX[(bi * 16 + r) * 2 * D + col];
        #pragma unroll 8
        for (int j = bi * 16 + 16; j < L; ++j) {
          const float xj = dX[j * 2 * D + col];
          #pragma unroll
          for (int r = 0; r < 16; ++r) acc[r] = fmaf(-ast[j * 16 + r], xj, acc[r]);
        }
        #pragma unroll
        for (int r = 14; r >= 0; --r) {
          #pragma unroll
          for (int u = r + 1; u < 16; ++u) acc[r] = fmaf(-ast[(bi * 16 + u) * 16 + r], acc[u], acc[r]);
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) dX[(bi * 16 + r) * 2 * D + col] = acc[r];
      }
    }
    __syncthreads();
    // row pass: dv = beta dRv; dbet = dRv . v + (gam o dRw) . k; dg += beta gam o dRw o k
    for (int r0 = warp; r0 < L; r0 += 4 * NW) {
      float4 gv4[4], gw4[4]; float xk[4][4], xv[4][4];
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int row = r0 + u * NW;
        gv4[u] = ld4(dX + row * 2 * D + lane * 4); gw4[u] = ld4(dX + row * 2 * D + D + lane * 4);
        ldh4(k0 + row * ks.l + lane * 4, xk[u]); ldh4(v0 + row * vs.l + lane * 4, xv[u]);
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int row = r0 + u * NW;
        const float dn = s.denk[row], bt = s.bet[row], ct = s.cont[row];
        const float dRv[4] = {gv4[u].x, gv4[u].y, gv4[u].z, gv4[u].w}, dRw[4] = {gw4[u].x, gw4[u].y, gw4[u].z, gw4[u].w};
        const float4 g4 = __ldg(reinterpret_cast<const float4*>(g0 + row * gl + lane * 4));
        const float gg[4] = {g4.x, g4.y, g4.z, g4.w};
        float* dgp = dg0 + row * dgl + lane * 4;
        float pw = 0.f, pv = 0.f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float t_ = ct * __expf(gg[e]) * dRw[e] * (xk[u][e] / dn);      // gam dRw k
          pw += t_; pv += dRv[e] * xv[u][e];
          dgp[e] += bt * t_;
        }
        __half* o = dv + t.b * qgs.b + t.ci * qgs.n + row * qgs.l + t.h * qgs.h + lane * 4;
        reinterpret_cast<__half2*>(o)[0] = __floats2half2_rn(bt * dRv[0], bt * dRv[1]);
        reinterpret_cast<__half2*>(o)[1] = __floats2half2_rn(bt * dRv[2], bt * dRv[3]);
        pw = warp_sum(pw); pv = warp_sum(pv);
        if (lane == 0) sm.dbet[row] = pv + pw;
      }
    }
    __syncthreads();

    PROF_MARK(7);
    // (7) dA = -tril_{-1}(dR X^T) (fp32, tiled); dbeta += dA KK; dKK = E o beta dA
    {
      constexpr int KC = 32, PADK = KC + 1;
      float* ta = reinterpret_cast<float*>(p.r1);
      float* tb = ta + L * PADK;
      float* pb = tb + L * PADK;
      const int ty = tid >> 4, tx = tid & 15;
      float acc[8][8];
      #pragma unroll
      for (int m = 0; m < 8; ++m)
        #pragma unroll
        for (int n = 0; n < 8; ++n) acc[m][n] = 0.f;
      for (int k0_ = 0; k0_ < 2 * D; k0_ += KC) {
        __syncthreads();
        float4 va[4], vb[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int c = tid + NT * m, r = c >> 3, cc = (c & 7) * 4;
          va[m] = ld4(dX + r * 2 * D + k0_ + cc);
          vb[m] = ld4(Xb + r * 2 * D + k0_ + cc);
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int c = tid + NT * m, r = c >> 3, cc = (c & 7) * 4;
          float* pa = ta + r * PADK + cc;
          float* pb2 = tb + r * PADK + cc;
          pa[0] = va[m].x; pa[1] = va[m].y; pa[2] = va[m].z; pa[3] = va[m].w;
          pb2[0] = vb[m].x; pb2[1] = vb[m].y; pb2[2] = vb[m].z; pb2[3] = vb[m].w;
        }
        __syncthreads();
        if (tx <= ty) {
          for (int kk = 0; kk < KC; ++kk) {
            float av[8], bv[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) { av[m] = ta[(ty * 8 + m) * PADK + kk]; bv[m] = tb[(tx * 8 + m) * PADK + kk]; }
            #pragma unroll
            for (int m = 0; m < 8; ++m)
              #pragma unroll
              for (int n = 0; n < 8; ++n) acc[m][n] = fmaf(av[m], bv[n], acc[m][n]);
          }
        }
      }
      __syncthreads();
      float rowb[8];
      #pragma unroll
      for (int m = 0; m < 8; ++m) rowb[m] = 0.f;
      #pragma unroll
      for (int m = 0; m < 8; ++m) {
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
          const int i = ty * 8 + m, j = tx * 8 + n;
          float gk = 0.f;
          if (j < i && same_doc(s, i, j)) {
            const float dA = -acc[m][n];
            rowb[m] += dA * KKg[i * L + j];
            gk = dA * s.bet[i];
          }
          dKKg[i * L + j] = gk;
        }
      }
      #pragma unroll
      for (int m = 0; m < 8; ++m) pb[(ty * 8 + m) * 16 + tx] = rowb[m];
      __syncthreads();
      if (tid < L) {
        float b = 0.f;
        for (int x = 0; x < 16; ++x) b += pb[tid * 16 + x];
        sm.dbet[tid] += b;
      }
    }
    __syncthreads();

    PROF_MARK(8);
    // (8) dq = gam o dQ_eff + [dQK rows],  dk = beta gam o dRw + ek o dKt + [dKK rows] + [dKK cols] + [dQK cols]
    rows8(0, L, [&](int row, int c0) {
      float a[8], kt[8], w[8], gv[8], gL[8], xk[8];
      ld8(dQe + row * D + c0, a);
      ld8(dKt + row * D + c0, kt);
      ld8(dX + row * 2 * D + D + c0, w);
      ldg8(g0 + row * gl + c0, gv);
      ldg8(g0 + (L - 1) * gl + c0, gL);
      const float ct = s.cont[row], bt = s.bet[row], il = s.inl[row];
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float gam = ct * __expf(gv[e]);
        a[e] = gam * a[e];
        kt[e] = bt * gam * w[e] + il * __expf(gL[e] - gv[e]) * kt[e];
      }
      st8(dQe + row * D + c0, a);
      st8(dKt + row * D + c0, kt);
      (void)xk;
    });
    PROF_MARK(9);
    tile_h16(p.r1, dQK, L);
    kk_pass<false>(p, s, sc, nullptr, 0, nullptr, k0, ks.l, g0, gl, q0, qs.l, s.denq, dQe, dg0, dgl);   // dq, q o
    kk_pass<true>(p, s, sc, q0, qs.l, s.denq, k0, ks.l, g0, gl, nullptr, 0, nullptr, dKt, dg0, dgl);    // dk, -k o
    __syncthreads();
    PROF_MARK(10);
    tile_f32(p.r1, dKKg, L);
    kk_pass<false>(p, s, sc, nullptr, 0, nullptr, k0, ks.l, g0, gl, k0, ks.l, s.denk, dKt, dg0, dgl);   // dk, k o
    kk_pass<true>(p, s, sc, k0, ks.l, s.denk, k0, ks.l, g0, gl, nullptr, 0, nullptr, dKt, dg0, dgl);    // dk, -k o
    __syncthreads();

    PROF_MARK(11);
    // (9) normalize backward of q, k rows (fp16 out); dbeta
    for (int r0 = warp; r0 < L; r0 += 4 * NW) {
      float4 gq4[4], gk4[4]; float xq[4][4], xk[4][4];
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int row = r0 + u * NW;
        gq4[u] = ld4(dQe + row * D + lane * 4); gk4[u] = ld4(dKt + row * D + lane * 4);
        ldh4(q0 + row * qs.l + lane * 4, xq[u]); ldh4(k0 + row * ks.l + lane * 4, xk[u]);
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int row = r0 + u * NW;
        const float nq = s.denq[row], nk = s.denk[row];
        const float gq[4] = {gq4[u].x, gq4[u].y, gq4[u].z, gq4[u].w}, gk[4] = {gk4[u].x, gk4[u].y, gk4[u].z, gk4[u].w};
        float yq[4], yk[4], sq = 0.f, sk = 0.f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) { yq[e] = xq[u][e] / nq; yk[e] = xk[u][e] / nk; sq += yq[e] * gq[e]; sk += yk[e] * gk[e]; }
        sq = warp_sum(sq); sk = warp_sum(sk);
        float oq[4], ok[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          oq[e] = nq > eps ? (gq[e] - yq[e] * sq) / nq : gq[e] / eps;
          ok[e] = nk > eps ? (gk[e] - yk[e] * sk) / nk : gk[e] / eps;
        }
        const long long o = t.b * qgs.b + t.ci * qgs.n + row * qgs.l + t.h * qgs.h + lane * 4;
        reinterpret_cast<__half2*>(dq + o)[0] = __floats2half2_rn(oq[0], oq[1]);
        reinterpret_cast<__half2*>(dq + o)[1] = __floats2half2_rn(oq[2], oq[3]);
        reinterpret_cast<__half2*>(dk + o)[0] = __floats2half2_rn(ok[0], ok[1]);
        reinterpret_cast<__half2*>(dk + o)[1] = __floats2half2_rn(ok[2], ok[3]);
      }
    }
    PROF_MARK(12);
    if (tid < L) dbeta[t.b * b4.b + t.ci * b4.n + tid * b4.l + t.h * b4.h] = sm.dbet[tid];
    __syncthreads();
  }
}

// ===================================================================================================== gate
// lam = min(lam_h softplus(xh + aup) / ln 2, cap) per (token, head, channel); g = -cumsum(lam) within each 128-token
// chunk. One block per (batch row, chunk, head), one thread per channel. xh [B, T, H] fp32 (a_proj(u) + dt_bias),
// aup [B, T, H, D] fp16 (a_up(a_down(u))), lam_h [H] fp32. softplus as torch's (beta 1, threshold 20).
__device__ __forceinline__ float softplus20(float x) { return x > 20.f ? x : log1pf(__expf(x)); }

__global__ void __launch_bounds__(D)
kda_gate_fwd_kernel(const float* __restrict__ xh, S4 xs, const __half* __restrict__ aup, S4 as,
                    const float* __restrict__ lam_h, float cap, int nc, int H, float* __restrict__ g, S4 gs) {
  const Task t(blockIdx.x, nc, H);
  const int c = threadIdx.x;
  const float lh = lam_h[t.h] * 1.4426950408889634f;                // / ln 2
  const float* x0 = xh + t.b * xs.b + (long long)t.ci * L * xs.n + t.h * xs.l;      // xs: (b, t, h) strides
  const __half* a0 = aup + t.b * as.b + (long long)t.ci * L * as.n + t.h * as.l + c;
  float* g0 = g + t.b * gs.b + t.ci * gs.n + t.h * gs.h + c;
  float acc = 0.f;
  #pragma unroll 8
  for (int i = 0; i < L; ++i) {
    const float x = __ldg(x0 + i * xs.n) + __half2float(a0[i * as.n]);
    acc -= fminf(lh * softplus20(x), cap);
    g0[i * gs.l] = acc;
  }
}

// dlam = -(reverse cumsum of dg) within the chunk; dx = dlam lam_h / ln 2 softplus'(x) [lam <= cap]
//   -> daup [B, T, H, D] fp16, dxh [B, T, H] fp32 (dx summed over the channels)
__global__ void __launch_bounds__(D)
kda_gate_bwd_kernel(const float* __restrict__ dg, S4 dgs, const float* __restrict__ xh, S4 xs,
                    const __half* __restrict__ aup, S4 as, const float* __restrict__ lam_h, float cap, int nc, int H,
                    __half* __restrict__ daup, S4 das, float* __restrict__ dxh, S4 dxs) {
  __shared__ float part[L][D / 32];
  const Task t(blockIdx.x, nc, H);
  const int c = threadIdx.x, warp = c >> 5, lane = c & 31;
  const float lh = lam_h[t.h] * 1.4426950408889634f;
  const float* x0 = xh + t.b * xs.b + (long long)t.ci * L * xs.n + t.h * xs.l;
  const __half* a0 = aup + t.b * as.b + (long long)t.ci * L * as.n + t.h * as.l + c;
  const float* d0 = dg + t.b * dgs.b + t.ci * dgs.n + t.h * dgs.h + c;
  __half* o0 = daup + t.b * das.b + (long long)t.ci * L * das.n + t.h * das.l + c;
  float acc = 0.f;
  #pragma unroll 4
  for (int i = L - 1; i >= 0; --i) {
    acc += d0[i * dgs.l];
    const float x = __ldg(x0 + i * xs.n) + __half2float(a0[i * as.n]);
    float dx = 0.f;
    if (lh * softplus20(x) <= cap) dx = -acc * lh * (x > 20.f ? 1.f : 1.f / (1.f + __expf(-x)));
    o0[i * das.n] = __float2half_rn(dx);
    const float sw = warp_sum(dx);
    if (lane == 0) part[i][warp] = sw;
  }
  __syncthreads();
  float s = 0.f;
  #pragma unroll
  for (int w = 0; w < D / 32; ++w) s += part[c][w];
  dxh[t.b * dxs.b + ((long long)t.ci * L + c) * dxs.n + t.h * dxs.l] = s;
}

// ===================================================================================================== host side
S4 st4(const torch::Tensor& t) { return {t.stride(0), t.stride(1), t.stride(2), t.dim() > 3 ? t.stride(3) : 0}; }

void check_raw(const torch::Tensor& q) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 5 && q.size(2) == L && q.size(4) == D, "expected [B, n, 128, H, 128] on CUDA");
  TORCH_CHECK(q.stride(4) == 1, "last dim must be contiguous");
}

template <class K>
void set_smem(K kernel, int bytes) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes); }

#define H16(t) reinterpret_cast<const __half*>((t).data_ptr<at::Half>())

std::vector<torch::Tensor> kda_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor dp,
                                   torch::Tensor g, torch::Tensor beta, double eps) {
  check_raw(q); check_raw(k); check_raw(v); check_raw(g);
  TORCH_CHECK(q.scalar_type() == torch::kHalf && k.scalar_type() == torch::kHalf && v.scalar_type() == torch::kHalf, "q, k, v must be fp16");
  TORCH_CHECK(g.scalar_type() == torch::kFloat && beta.scalar_type() == torch::kFloat, "g, beta must be fp32");
  TORCH_CHECK(dp.scalar_type() == torch::kLong && dp.dim() == 3, "dp must be int64 [B, n, L]");
  const int B = q.size(0), nc = q.size(1), H = q.size(3);
  auto f32 = q.options().dtype(torch::kFloat);
  auto X = torch::empty({B, nc, H, L, 2 * D}, f32);
  auto Oi = torch::empty({B, nc, H, L, D}, f32);
  auto Qe = torch::empty({B, nc, H, L, D}, q.options());
  auto M = torch::empty({B, nc, H, D, D}, f32);
  auto N = torch::empty({B, nc, H, D, D}, f32);
  auto P = torch::empty({B, nc, H, L, L}, q.options());
  set_smem(kda_fwd_kernel, sizeof(FwdSmem));
  kda_fwd_kernel<<<B * nc * H, NT, sizeof(FwdSmem), at::cuda::getCurrentCUDAStream()>>>(
      H16(q), st4(q), H16(k), st4(k), H16(v), st4(v),
      reinterpret_cast<const long long*>(dp.data_ptr<int64_t>()), st4(dp),
      g.data_ptr<float>(), st4(g), beta.data_ptr<float>(), st4(beta), nc, H, (float)eps,
      X.data_ptr<float>(), Oi.data_ptr<float>(), reinterpret_cast<__half*>(Qe.data_ptr<at::Half>()),
      M.data_ptr<float>(), N.data_ptr<float>(), reinterpret_cast<__half*>(P.data_ptr<at::Half>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {X, Oi, Qe, M, N};
}

torch::Tensor kda_out(torch::Tensor Oi, torch::Tensor Qe, torch::Tensor prev) {
  TORCH_CHECK(Oi.is_contiguous() && Qe.is_contiguous() && prev.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(Qe.scalar_type() == torch::kHalf && prev.scalar_type() == torch::kFloat, "Q_eff fp16, prev fp32");
  const int B = Oi.size(0), nc = Oi.size(1), H = Oi.size(2);
  auto O = torch::empty({B, nc * L, H, D}, Oi.options());
  set_smem(kda_out_kernel, sizeof(OutSmem));
  kda_out_kernel<<<B * nc * H, NT, sizeof(OutSmem), at::cuda::getCurrentCUDAStream()>>>(
      Oi.data_ptr<float>(), H16(Qe), prev.data_ptr<float>(), nc, H, O.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return O;
}

std::vector<torch::Tensor> kda_bwd_pre(torch::Tensor Qe, torch::Tensor dO, torch::Tensor q, torch::Tensor k,
                                       torch::Tensor dp, torch::Tensor g, torch::Tensor beta, torch::Tensor X,
                                       double eps) {
  check_raw(q); check_raw(k); check_raw(dO); check_raw(g);
  TORCH_CHECK(dO.scalar_type() == torch::kFloat, "dO must be fp32 [B, n, L, H, d]");
  TORCH_CHECK(Qe.is_contiguous() && X.is_contiguous(), "Q_eff, X must be contiguous");
  const int B = q.size(0), nc = q.size(1), H = q.size(3);
  auto f32 = X.options();
  auto M = torch::empty({B, nc, H, D, D}, f32);
  auto QdO = torch::empty({B, nc, H, D, D}, f32);
  set_smem(kda_bwd_pre_kernel, sizeof(PreSmem));
  kda_bwd_pre_kernel<<<B * nc * H, NT, sizeof(PreSmem), at::cuda::getCurrentCUDAStream()>>>(
      H16(Qe), dO.data_ptr<float>(), st4(dO), H16(q), st4(q), H16(k), st4(k),
      reinterpret_cast<const long long*>(dp.data_ptr<int64_t>()), st4(dp),
      g.data_ptr<float>(), st4(g), beta.data_ptr<float>(), st4(beta), X.data_ptr<float>(),
      nc, H, (float)eps, M.data_ptr<float>(), QdO.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {M, QdO};
}

std::vector<torch::Tensor> kda_bwd_post(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor dp,
                                        torch::Tensor g, torch::Tensor beta, torch::Tensor X, torch::Tensor prev,
                                        torch::Tensor dSn, torch::Tensor dM, torch::Tensor dO, double eps,
                                        int64_t slots) {
  check_raw(q); check_raw(k); check_raw(v); check_raw(dO); check_raw(g);
  TORCH_CHECK(X.is_contiguous() && prev.is_contiguous() && dSn.is_contiguous() && dM.is_contiguous(), "contiguous");
  const int B = q.size(0), nc = q.size(1), H = q.size(3), ntask = B * nc * H;
  const int nslot = (int)std::min<int64_t>(slots, ntask);
  auto pool = torch::empty({(long long)nslot * SLOT}, X.options());
  auto dq = torch::empty({B, nc, L, H, D}, q.options());
  auto dk = torch::empty_like(dq), dv = torch::empty_like(dq);
  auto dg = torch::empty({B, nc, L, H, D}, X.options());
  auto dbeta = torch::empty({B, nc, L, H}, X.options());
  set_smem(kda_bwd_post_kernel, sizeof(PostSmem));
  kda_bwd_post_kernel<<<nslot, NT, sizeof(PostSmem), at::cuda::getCurrentCUDAStream()>>>(
      H16(q), st4(q), H16(k), st4(k), H16(v), st4(v),
      reinterpret_cast<const long long*>(dp.data_ptr<int64_t>()), st4(dp),
      g.data_ptr<float>(), st4(g), beta.data_ptr<float>(), st4(beta),
      X.data_ptr<float>(), prev.data_ptr<float>(), dSn.data_ptr<float>(), dM.data_ptr<float>(),
      dO.data_ptr<float>(), st4(dO), ntask, nc, H, (float)eps, pool.data_ptr<float>(),
      reinterpret_cast<__half*>(dq.data_ptr<at::Half>()), reinterpret_cast<__half*>(dk.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(dv.data_ptr<at::Half>()), st4(dq), dg.data_ptr<float>(), st4(dg),
      dbeta.data_ptr<float>(), st4(dbeta));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dq, dk, dv, dg, dbeta};
}

// xh [B, T, H] fp32, aup [B, T, H, D] fp16 (last dim contiguous), lam_h [H] fp32 -> g [B, T / L, L, H, D] fp32
torch::Tensor kda_gate_fwd(torch::Tensor xh, torch::Tensor aup, torch::Tensor lam_h, double cap) {
  TORCH_CHECK(xh.is_cuda() && xh.dim() == 3 && xh.scalar_type() == torch::kFloat, "xh: fp32 [B, T, H]");
  TORCH_CHECK(aup.dim() == 4 && aup.size(3) == D && aup.stride(3) == 1 && aup.scalar_type() == torch::kHalf, "aup: fp16 [B, T, H, 128]");
  TORCH_CHECK(lam_h.is_contiguous() && lam_h.scalar_type() == torch::kFloat && lam_h.numel() == xh.size(2), "lam_h: fp32 [H]");
  const int B = xh.size(0), T = xh.size(1), H = xh.size(2), nc = T / L;
  TORCH_CHECK(T % L == 0 && aup.size(1) == T && aup.size(2) == H, "T must be a multiple of 128");
  auto g = torch::empty({B, nc, L, H, D}, xh.options());
  kda_gate_fwd_kernel<<<B * nc * H, D, 0, at::cuda::getCurrentCUDAStream()>>>(
      xh.data_ptr<float>(), st4(xh), H16(aup), st4(aup), lam_h.data_ptr<float>(), (float)cap, nc, H, g.data_ptr<float>(), st4(g));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return g;
}

// dg [B, n, L, H, D] fp32 -> daup [B, T, H, D] fp16, dxh [B, T, H] fp32
std::vector<torch::Tensor> kda_gate_bwd(torch::Tensor dg, torch::Tensor xh, torch::Tensor aup, torch::Tensor lam_h, double cap) {
  check_raw(dg);
  TORCH_CHECK(dg.scalar_type() == torch::kFloat, "dg fp32");
  const int B = xh.size(0), T = xh.size(1), H = xh.size(2), nc = T / L;
  TORCH_CHECK(dg.size(0) == B && dg.size(1) == nc && dg.size(3) == H, "dg shape");
  auto daup = torch::empty({B, T, H, D}, aup.options());
  auto dxh = torch::empty({B, T, H}, xh.options());
  kda_gate_bwd_kernel<<<B * nc * H, D, 0, at::cuda::getCurrentCUDAStream()>>>(
      dg.data_ptr<float>(), st4(dg), xh.data_ptr<float>(), st4(xh), H16(aup), st4(aup), lam_h.data_ptr<float>(),
      (float)cap, nc, H, reinterpret_cast<__half*>(daup.data_ptr<at::Half>()), st4(daup), dxh.data_ptr<float>(), st4(dxh));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {daup, dxh};
}

#ifdef KDA_PROF
torch::Tensor kda_prof_read() {
  unsigned long long h[16], z[16] = {0};
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(h, g_prof, sizeof(h)));
  C10_CUDA_CHECK(cudaMemcpyToSymbol(g_prof, z, sizeof(z)));
  auto out = torch::empty({16}, torch::kInt64);
  for (int i = 0; i < 16; ++i) out[i] = (int64_t)h[i];
  return out;
}
#endif

}  // namespace

TORCH_LIBRARY(kda_fused, m) {
#ifdef KDA_PROF
  m.def("prof_read() -> Tensor", &kda_prof_read);
#endif
  m.def("fwd(Tensor q, Tensor k, Tensor v, Tensor dp, Tensor g, Tensor beta, float eps) -> Tensor[]");
  m.def("out(Tensor oi, Tensor qe, Tensor prev) -> Tensor");
  m.def("gate_fwd(Tensor xh, Tensor aup, Tensor lam_h, float cap) -> Tensor");
  m.def("gate_bwd(Tensor dg, Tensor xh, Tensor aup, Tensor lam_h, float cap) -> Tensor[]");
  m.def("bwd_pre(Tensor qe, Tensor dO, Tensor q, Tensor k, Tensor dp, Tensor g, Tensor beta, Tensor X, float eps) -> Tensor[]");
  m.def("bwd_post(Tensor q, Tensor k, Tensor v, Tensor dp, Tensor g, Tensor beta, Tensor X, Tensor prev, Tensor dSn, "
        "Tensor dM, Tensor dO, float eps, int slots) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(kda_fused, CUDA, m) {
  m.impl("fwd", &kda_fwd);
  m.impl("out", &kda_out);
  m.impl("gate_fwd", &kda_gate_fwd);
  m.impl("gate_bwd", &kda_gate_bwd);
  m.impl("bwd_pre", &kda_bwd_pre);
  m.impl("bwd_post", &kda_bwd_post);
}
