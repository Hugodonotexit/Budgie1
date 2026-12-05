// Fused Gated DeltaNet chunk kernels for the V100 (2026-12-04).
//
// Same maths as budgie/gated_delta_manual.py on the raw-projection path (eps given); see the notation there:
//   q, k = normalize(raw) (fp32), v = raw.float();  c = -cumsum(lam);  r_ij = e^{c_i - c_j} [j <= i, same doc]
//   A = tril_{-1}(beta_i r_ij G_ij), G = k k^T;  P = r o (q k^T);  gam_i = cont_i e^{c_i}
//   X = [Uv | W] = (I + A)^{-1} [beta v | beta gam k]                     (fp32, blocked substitution)
//   Q_eff = gam q - P W,  O_intra = P Uv,  N = Kt^T Uv,  M = a I - Kt^T W,  Kt_j = ek_j k_j
// Matmuls whose operands retention._mm casts to fp16 (BUDGIE_BRANCH_MM=fp16) run on the tensor cores through WMMA
// with fp32 accumulation (unlike _mm, the product is not rounded to fp16); the triangular solves and dA = dR X^T stay
// fp32 on the CUDA cores, as in the autograd path. Triton has no tensor-core dot on sm_70 (3.7: FMA only), hence CUDA.
//
// One block (8 warps) per task = (batch row, chunk, head); L = 128 tokens per chunk, dk = dv = 128.
//   fwd       q, k, v raw [B, n, L, H, d] fp16, dp [B, n, L] int64, lam, beta [B, n, L, H] fp32
//             -> X [B, n, H, L, 2d], O_intra [B, n, H, L, d] fp32, Q_eff [B, n, H, L, d] fp16, M, N [.., d, d] fp32
//   out       O_intra, Q_eff, prev (state entering each chunk) -> O [B, n*L, H, d] fp32
//   bwd_pre   Q_eff, dO, k, X, ... -> M, Q_eff^T dO   (inputs of the reverse state scan)
//   bwd_post  everything after the scan -> dq, dk, dv (fp16, raw layout), dlam, dbeta (fp32); persistent blocks, each
//             with its own slot of a global scratch pool (P, r G, dG fp32, dQK fp16, dQ_eff / dq, dKt / dk, dX / dR)
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

namespace {

constexpr int L = 128;       // tokens per chunk
constexpr int D = 128;       // dk = dv
constexpr int NW = 8;        // warps per block
constexpr int NT = NW * 32;
constexpr int LDH = D + 8;   // padded row of the fp16 tiles in shared memory
constexpr int NB = L / 16;   // 16-row strips / tiles per side

using FragA = wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>;
using FragAT = wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major>;
using FragB = wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major>;
using FragBT = wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major>;
using Acc = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;

struct S4 { long long b, n, l, h; };   // strides of a [B, n, L, H(, d)] view (last dim contiguous)

struct Task {
  int b, ci, h, id;
  __device__ Task(int t, int nc, int H) : b(t / (H * nc)), ci((t / H) % nc), h(t % H), id(t) {}
};

// acc += op(A) op(B) over k tiles [k0, k1) of fp16 operands in shared memory (row length LDH):
//   AT false: A stored row-major, tile (ti, kk);  AT true: A = Y^T with Y stored row-major (rows = k index)
//   BT false: B stored row-major, tile (kk, tj);  BT true: B = Z^T with Z stored row-major (rows = output column)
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

// per-token scalars of one task
struct Scal {
  float c[L], bet[L], gam[L], ek[L], denq[L], denk[L];
  int dp[L];
  float a;
};

__device__ void load_scal(Scal& s, const Task& t, const float* lam, S4 ls, const float* beta, S4 bs,
                          const long long* dp, S4 ds) {
  const int tid = threadIdx.x;
  if (tid < L) {
    s.c[tid] = -lam[t.b * ls.b + t.ci * ls.n + tid * ls.l + t.h * ls.h];
    s.bet[tid] = beta[t.b * bs.b + t.ci * bs.n + tid * bs.l + t.h * bs.h];
    s.dp[tid] = (int)dp[t.b * ds.b + t.ci * ds.n + tid * ds.l];
  }
  __syncthreads();
  if (tid == 0) {                                   // c = (-lam).cumsum(): sequential prefix sum
    float acc = 0.f;
    for (int i = 0; i < L; ++i) { acc += s.c[i]; s.c[i] = acc; }
  }
  __syncthreads();
  if (tid < L) {
    const int i = tid;
    const float cont = s.dp[i] > i + 1 ? 1.f : 0.f;
    s.gam[i] = expf(s.c[i]) * cont;
    s.ek[i] = expf(s.c[L - 1] - s.c[i]) * ((L - 1 - i) < s.dp[L - 1] ? 1.f : 0.f);
    if (i == L - 1) s.a = expf(s.c[L - 1]) * cont;
  }
}

// row norms (denominators of F.normalize) of q and k; optionally the normalized rows as fp16 into qh / kh
__device__ void norms(Scal& s, const __half* q0, long long ql, const __half* k0, long long kl, float eps,
                      __half* qh, __half* kh) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int row = warp; row < L; row += NW) {
    float xq[4], xk[4], sq = 0.f, sk = 0.f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      xq[e] = __half2float(q0[row * ql + lane * 4 + e]);
      xk[e] = __half2float(k0[row * kl + lane * 4 + e]);
      sq += xq[e] * xq[e];
      sk += xk[e] * xk[e];
    }
    const float dq = fmaxf(sqrtf(warp_sum(sq)), eps), dk = fmaxf(sqrtf(warp_sum(sk)), eps);
    if (lane == 0) { s.denq[row] = dq; s.denk[row] = dk; }
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      if (qh) qh[row * LDH + lane * 4 + e] = __float2half_rn(xq[e] / dq);
      if (kh) kh[row * LDH + lane * 4 + e] = __float2half_rn(xk[e] / dk);
    }
  }
}

// fp16 tile [L x D] in shared memory <- f(row, col) for every element
template <class F>
__device__ __forceinline__ void fill_tile(__half* dst, F f) {
  for (int e = threadIdx.x; e < L * D; e += NT) {
    const int r = e >> 7, cc = e & 127;
    dst[r * LDH + cc] = __float2half_rn(f(r, cc));
  }
}

struct One { __device__ float operator()(int) const { return 1.f; } };
struct Neg { __device__ float operator()(int) const { return -1.f; } };

// fp16 tile [L x 128] <- mul(r) * src[r * ld + c] from fp32 rows (16-byte aligned): all 16 float4 loads of a thread
// are issued before any is used (one block per SM cannot hide the latency of one load at a time)
template <class RowMul>
__device__ __forceinline__ void tile_f32(__half* dst, const float* __restrict__ src, long long ld, RowMul mul) {
  #pragma unroll
  for (int h = 0; h < 16; h += 8) {                 // two rounds of 8 loads: 32 KB in flight, fewer live registers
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

// fp16 tile <- mul(r) * (x / den[r]) from raw fp16 rows (the normalized q / k, times a per-row factor)
template <class RowMul>
__device__ __forceinline__ void tile_raw(__half* dst, const __half* __restrict__ src, long long ld, const float* den,
                                         RowMul mul) {
  uint4 v[8];
  #pragma unroll
  for (int m = 0; m < 8; ++m) {
    const int c = threadIdx.x + NT * m, r = c >> 4, cc = (c & 15) * 8;
    v[m] = *reinterpret_cast<const uint4*>(src + r * ld + cc);
  }
  #pragma unroll
  for (int m = 0; m < 8; ++m) {
    const int c = threadIdx.x + NT * m, r = c >> 4, cc = (c & 15) * 8;
    const float f = mul(r), dn = den[r];
    const __half* h = reinterpret_cast<const __half*>(&v[m]);
    #pragma unroll
    for (int e = 0; e < 8; e += 2)
      *reinterpret_cast<__half2*>(dst + r * LDH + cc + e) =
          __floats2half2_rn(f * (__half2float(h[e]) / dn), f * (__half2float(h[e + 1]) / dn));
  }
}

// fp16 tile <- fp16 rows, copied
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

// fp16 tile <- Y + Y^T for a strictly lower-triangular fp32 [L, L] Y (one of the two terms is always 0: exact)
__device__ __forceinline__ void tile_sym(__half* dst, const float* __restrict__ src) {
  #pragma unroll
  for (int h = 0; h < 16; h += 8) {
  float4 v[8];
  #pragma unroll
  for (int m = 0; m < 8; ++m) {
    const int c = threadIdx.x + NT * (h + m), r = c >> 5, cc = (c & 31) * 4;
    v[m] = *reinterpret_cast<const float4*>(src + r * L + cc);
  }
  #pragma unroll
  for (int m = 0; m < 8; ++m) {
    const int c = threadIdx.x + NT * (h + m), r = c >> 5, cc = (c & 31) * 4;
    const float x[4] = {v[m].x, v[m].y, v[m].z, v[m].w};
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int j = cc + e;
      if (j < r) {
        const __half hv = __float2half_rn(x[e]);
        dst[r * LDH + j] = hv;
        dst[j * LDH + r] = hv;
      } else if (j == r) {
        dst[r * LDH + j] = __float2half_rn(0.f);
      }
    }
  }
  }
}

__device__ __forceinline__ float4 ld4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ void ldh4(const __half* p, float out[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
}

// tile epilogues: lane -> row lane >> 1 of the 16 x 16 tile, 8 columns from (lane & 1) * 8 (two float4 per array)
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

__device__ __forceinline__ float rdecay(const Scal& s, int i, int j) {
  const int lag = i - j;
  return (lag >= 0 && lag < s.dp[i]) ? expf(s.c[i] - s.c[j]) : 0.f;
}

// ===================================================================================================== forward
struct FwdSmem {
  Scal s;
  alignas(32) float astrip[16][L];     // the current strip of A
  alignas(32) float scratch[NW][256];  // one accumulator tile per warp (WMMA needs 32-byte alignment)
  alignas(32) __half r1[L * LDH];      // k (normalized, fp16) -> P -> Kt
  alignas(32) __half r2[L * LDH];      // q (normalized, fp16) -> W -> Uv -> W
};

__global__ void __launch_bounds__(NT, 1)
gdn_fwd_kernel(const __half* __restrict__ qr, S4 qs, const __half* __restrict__ kr, S4 ks,
               const __half* __restrict__ vr, S4 vs, const long long* __restrict__ dp, S4 ds,
               const float* __restrict__ lam, S4 ls, const float* __restrict__ beta, S4 bs,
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
  float* Xb = X + (long long)t.id * L * 2 * D;
  float* Oib = Oi + (long long)t.id * L * D;
  __half* Qeb = Qe + (long long)t.id * L * D;
  float* Mb = Mo + (long long)t.id * D * D;
  float* Nb = No + (long long)t.id * D * D;
  __half* Pb = Pscr + (long long)t.id * L * L;

  load_scal(s, t, lam, ls, beta, bs, dp, ds);
  norms(s, q0, qs.l, k0, ks.l, eps, sm.r2, sm.r1);
  __syncthreads();

  // strips of 16 rows: A and P from G = k k^T, QK = q k^T (tensor cores), then X by substitution
  float* sc = sm.scratch[warp];
  const int col = tid;                              // the X column this thread owns (0..255)
  for (int bi = 0; bi < NB; ++bi) {
    const int bj = warp;                            // this warp's 16 x 16 tile of the strip
    if (bj <= bi) {
      Acc acc;
      wmma::fill_fragment(acc, 0.f);
      mma_k<false, true>(acc, sm.r1, sm.r1, bi, bj, 0, NB);
      wmma::store_matrix_sync(sc, acc, 16, wmma::mem_row_major);
      __syncwarp();
      const int er = lane >> 1, ec = (lane & 1) * 8, i = bi * 16 + er, j0 = bj * 16 + ec;
      float rd[8], x[8];
      #pragma unroll
      for (int e = 0; e < 8; ++e) rd[e] = rdecay(s, i, j0 + e);
      #pragma unroll
      for (int e = 0; e < 8; ++e) sm.astrip[er][j0 + e] = j0 + e < i ? s.bet[i] * rd[e] * sc[er * 16 + ec + e] : 0.f;
      __syncwarp();
      wmma::fill_fragment(acc, 0.f);
      mma_k<false, true>(acc, sm.r2, sm.r1, bi, bj, 0, NB);
      wmma::store_matrix_sync(sc, acc, 16, wmma::mem_row_major);
      __syncwarp();
      #pragma unroll
      for (int e = 0; e < 8; ++e) x[e] = rd[e] * sc[er * 16 + ec + e];
      st8h(Pb + i * L + j0, x);
      __syncwarp();
    } else {
      const int er = lane >> 1, ec = (lane & 1) * 8;
      #pragma unroll
      for (int e = 0; e < 8; ++e) sm.astrip[er][bj * 16 + ec + e] = 0.f;
      *reinterpret_cast<uint4*>(Pb + (bi * 16 + er) * L + bj * 16 + ec) = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    float acc[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int i = bi * 16 + r;
      if (col < D) acc[r] = s.bet[i] * __half2float(v0[i * vs.l + col]);
      else acc[r] = (s.bet[i] * s.gam[i]) * (__half2float(k0[i * ks.l + col - D]) / s.denk[i]);
    }
    #pragma unroll 8
    for (int j = 0; j < bi * 16; ++j) {
      const float xj = Xb[j * 2 * D + col];
      #pragma unroll
      for (int r = 0; r < 16; ++r) acc[r] = fmaf(-sm.astrip[r][j], xj, acc[r]);
    }
    #pragma unroll
    for (int r = 1; r < 16; ++r) {
      #pragma unroll
      for (int u = 0; u < r; ++u) acc[r] = fmaf(-sm.astrip[r][bi * 16 + u], acc[u], acc[r]);
    }
    #pragma unroll
    for (int r = 0; r < 16; ++r) Xb[(bi * 16 + r) * 2 * D + col] = acc[r];
    __syncthreads();
  }

  // Q_eff = gam q - P W,  O_intra = P Uv,  N = Kt^T Uv,  M = a I - Kt^T W
  tile_h16(sm.r1, Pb, L);                                                       // P
  tile_f32(sm.r2, Xb + D, 2 * D);                                               // W
  __syncthreads();
  for (int u = warp; u < NB * NB; u += NW) {
    const int ti = u / NB, tj = u % NB;
    Acc acc;
    wmma::fill_fragment(acc, 0.f);
    mma_k<false, false>(acc, sm.r1, sm.r2, ti, tj, 0, ti + 1);
    wmma::store_matrix_sync(sc, acc, 16, wmma::mem_row_major);
    __syncwarp();
    {
      const int er = lane >> 1, ec = (lane & 1) * 8, i = ti * 16 + er, j0 = tj * 16 + ec;
      float x[8];
      ldh8(q0 + i * qs.l + j0, x);
      const float g = s.gam[i], dn = s.denq[i];
      #pragma unroll
      for (int e = 0; e < 8; ++e) x[e] = g * (x[e] / dn) - sc[er * 16 + ec + e];
      st8h(Qeb + i * D + j0, x);
    }
    __syncwarp();
  }
  __syncthreads();
  tile_f32(sm.r2, Xb, 2 * D);                                                   // Uv
  __syncthreads();
  for (int u = warp; u < NB * NB; u += NW) {
    const int ti = u / NB, tj = u % NB;
    Acc acc;
    wmma::fill_fragment(acc, 0.f);
    mma_k<false, false>(acc, sm.r1, sm.r2, ti, tj, 0, ti + 1);
    wmma::store_matrix_sync(Oib + (ti * 16) * D + tj * 16, acc, D, wmma::mem_row_major);
  }
  __syncthreads();
  tile_raw(sm.r1, k0, ks.l, s.denk, [&](int r) { return s.ek[r]; });           // Kt
  __syncthreads();
  for (int u = warp; u < NB * NB; u += NW) {
    const int ti = u / NB, tj = u % NB;
    Acc acc;
    wmma::fill_fragment(acc, 0.f);
    mma_k<true, false>(acc, sm.r1, sm.r2, ti, tj, 0, NB);
    wmma::store_matrix_sync(Nb + (ti * 16) * D + tj * 16, acc, D, wmma::mem_row_major);
  }
  __syncthreads();
  tile_f32(sm.r2, Xb + D, 2 * D);                                               // W again
  __syncthreads();
  for (int u = warp; u < NB * NB; u += NW) {
    const int ti = u / NB, tj = u % NB;
    Acc acc;
    wmma::fill_fragment(acc, 0.f);
    mma_k<true, false>(acc, sm.r1, sm.r2, ti, tj, 0, NB);
    wmma::store_matrix_sync(sc, acc, 16, wmma::mem_row_major);
    __syncwarp();
    {
      const int er = lane >> 1, ec = (lane & 1) * 8, i = ti * 16 + er, j0 = tj * 16 + ec;
      float x[8];
      #pragma unroll
      for (int e = 0; e < 8; ++e) x[e] = (i == j0 + e ? s.a : 0.f) - sc[er * 16 + ec + e];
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
gdn_out_kernel(const float* __restrict__ Oi, const __half* __restrict__ Qe, const float* __restrict__ prev,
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
  const long long row = (long long)H * D;           // token stride of O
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
  alignas(32) __half r1[L * LDH];
  alignas(32) __half r2[L * LDH];
};

// M = a I - Kt^T W and QdO = Q_eff^T dO, the inputs of the reverse scan dS_{c-1} = M_c^T dS_c + QdO_c
__global__ void __launch_bounds__(NT, 1)
gdn_bwd_pre_kernel(const __half* __restrict__ Qe, const float* __restrict__ dO, S4 os,
                   const __half* __restrict__ qr, S4 qs, const __half* __restrict__ kr, S4 ks,
                   const long long* __restrict__ dp, S4 ds, const float* __restrict__ lam, S4 ls,
                   const float* __restrict__ beta, S4 bs, const float* __restrict__ X,
                   int nc, int H, float eps, float* __restrict__ Mo, float* __restrict__ QdO) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  PreSmem& sm = *reinterpret_cast<PreSmem*>(smem_raw);
  Scal& s = sm.s;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const Task t(blockIdx.x, nc, H);
  const __half* q0 = qr + t.b * qs.b + t.ci * qs.n + t.h * qs.h;
  const __half* k0 = kr + t.b * ks.b + t.ci * ks.n + t.h * ks.h;
  const float* o0 = dO + t.b * os.b + t.ci * os.n + t.h * os.h;
  const __half* Qeb = Qe + (long long)t.id * L * D;
  const float* Xb = X + (long long)t.id * L * 2 * D;
  float* Mb = Mo + (long long)t.id * D * D;
  float* Qb = QdO + (long long)t.id * D * D;
  float* sc = sm.scratch[warp];

  load_scal(s, t, lam, ls, beta, bs, dp, ds);
  norms(s, q0, qs.l, k0, ks.l, eps, nullptr, nullptr);
  tile_h16(sm.r1, Qeb, D);
  tile_f32(sm.r2, o0, os.l);
  __syncthreads();
  for (int u = warp; u < NB * NB; u += NW) {        // QdO = Q_eff^T dO
    const int ti = u / NB, tj = u % NB;
    Acc acc;
    wmma::fill_fragment(acc, 0.f);
    mma_k<true, false>(acc, sm.r1, sm.r2, ti, tj, 0, NB);
    wmma::store_matrix_sync(Qb + (ti * 16) * D + tj * 16, acc, D, wmma::mem_row_major);
  }
  __syncthreads();
  tile_raw(sm.r1, k0, ks.l, s.denk, [&](int r) { return s.ek[r]; });           // Kt
  tile_f32(sm.r2, Xb + D, 2 * D);                                               // W
  __syncthreads();
  for (int u = warp; u < NB * NB; u += NW) {        // M = a I - Kt^T W
    const int ti = u / NB, tj = u % NB;
    Acc acc;
    wmma::fill_fragment(acc, 0.f);
    mma_k<true, false>(acc, sm.r1, sm.r2, ti, tj, 0, NB);
    wmma::store_matrix_sync(sc, acc, 16, wmma::mem_row_major);
    __syncwarp();
    {
      const int er = lane >> 1, ec = (lane & 1) * 8, i = ti * 16 + er, j0 = tj * 16 + ec;
      float x[8];
      #pragma unroll
      for (int e = 0; e < 8; ++e) x[e] = (i == j0 + e ? s.a : 0.f) - sc[er * 16 + ec + e];
      st8(Mb + i * D + j0, x);
    }
    __syncwarp();
  }
}

// ===================================================================================================== bwd_post
struct PostSmem {
  Scal s;
  float dgam[L], rwk[L], ee[L], dbet[L], drow[L], dcol[L];
  float prow[L][NB], pcol[NB][L];      // per-tile row / column sums of dP P (reduced in a fixed order)
  float da;
  alignas(32) float scratch[NW][256];
  alignas(32) __half r1[L * LDH];
  alignas(32) __half r2[L * LDH];
};

// per-slot scratch (floats): P, rG, dG [L, L] fp32; dQK [L, L] fp16; dQe/dq, dKt/dk [L, D]; dX/dR [L, 2D]
constexpr long long SLOT = 3LL * L * L + (L * L) / 2 + 2LL * L * D + 2LL * L * D;

#ifdef GDN_PROF
__device__ unsigned long long g_prof[16];
#define PROF_MARK(i) do { if (threadIdx.x == 0) { const long long _t = clock64(); \
  if ((i) > 0) atomicAdd(&g_prof[(i) - 1], (unsigned long long)(_t - _pt)); _pt = _t; } } while (0)
#else
#define PROF_MARK(i) do {} while (0)
#endif

__global__ void __launch_bounds__(NT, 1)
gdn_bwd_post_kernel(const __half* __restrict__ qr, S4 qs, const __half* __restrict__ kr, S4 ks,
                    const __half* __restrict__ vr, S4 vs, const long long* __restrict__ dp, S4 ds,
                    const float* __restrict__ lam, S4 ls, const float* __restrict__ beta, S4 bs,
                    const float* __restrict__ X, const float* __restrict__ prev, const float* __restrict__ dSn,
                    const float* __restrict__ dMg, const float* __restrict__ dO, S4 os,
                    int ntask, int nc, int H, float eps, float* __restrict__ pool,
                    __half* __restrict__ dq, __half* __restrict__ dk, __half* __restrict__ dv, S4 gs,
                    float* __restrict__ dlam, float* __restrict__ dbeta, S4 g4) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  PostSmem& sm = *reinterpret_cast<PostSmem*>(smem_raw);
  Scal& s = sm.s;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float* sc = sm.scratch[warp];
  float* Pg = pool + (long long)blockIdx.x * SLOT;   // this block's scratch slot
  float* rG = Pg + L * L;
  float* dG = rG + L * L;
  __half* dQK = reinterpret_cast<__half*>(dG + L * L);
  float* dQe = dG + L * L + (L * L) / 2;             // dQ_eff, later dq (before the normalize backward)
  float* dKt = dQe + L * D;                          // dKt, later dk
  float* dX = dKt + L * D;                           // [dUv | dW], later dR in place

#ifdef GDN_PROF
  long long _pt = 0;
#endif
  for (int task = blockIdx.x; task < ntask; task += gridDim.x) {
    PROF_MARK(0);
    const Task t(task, nc, H);
    const __half* q0 = qr + t.b * qs.b + t.ci * qs.n + t.h * qs.h;
    const __half* k0 = kr + t.b * ks.b + t.ci * ks.n + t.h * ks.h;
    const __half* v0 = vr + t.b * vs.b + t.ci * vs.n + t.h * vs.h;
    const float* o0 = dO + t.b * os.b + t.ci * os.n + t.h * os.h;
    const float* Xb = X + (long long)t.id * L * 2 * D;
    const float* Sb = prev + (long long)t.id * D * D;
    const float* dSb = dSn + (long long)t.id * D * D;
    const float* dMb = dMg + (long long)t.id * D * D;

    __syncthreads();                                 // the previous task is done with shared memory
    load_scal(s, t, lam, ls, beta, bs, dp, ds);
    norms(s, q0, qs.l, k0, ks.l, eps, sm.r1, sm.r2);   // r1 = q, r2 = k (fp16)
    if (tid < L) { sm.dgam[tid] = 0.f; sm.rwk[tid] = 0.f; sm.ee[tid] = 0.f; sm.dbet[tid] = 0.f; sm.drow[tid] = 0.f; sm.dcol[tid] = 0.f; }
    if (tid == 0) {
      float tr = 0.f;
      for (int i = 0; i < D; ++i) tr += dMb[i * D + i];
      sm.da = tr;
    }
    __syncthreads();

    PROF_MARK(1);
    // (1) G and QK tiles (lower) -> P = r QK and rG = r G (strictly lower) in fp32 scratch; zeros above
    for (int u = warp; u < NB * NB; u += NW) {
      const int ti = u / NB, tj = u % NB;
      const int er = lane >> 1, ec = (lane & 1) * 8, i = ti * 16 + er, j0 = tj * 16 + ec;
      if (tj > ti) {
        const float z[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        st8(Pg + i * L + j0, z); st8(rG + i * L + j0, z);
        continue;
      }
      float rd[8];
      #pragma unroll
      for (int e = 0; e < 8; ++e) rd[e] = rdecay(s, i, j0 + e);
      Acc acc;
      wmma::fill_fragment(acc, 0.f);
      mma_k<false, true>(acc, sm.r2, sm.r2, ti, tj, 0, NB);       // G = k k^T
      wmma::store_matrix_sync(sc, acc, 16, wmma::mem_row_major);
      __syncwarp();
      {
        float x[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) x[e] = j0 + e < i ? rd[e] * sc[er * 16 + ec + e] : 0.f;
        st8(rG + i * L + j0, x);
      }
      __syncwarp();
      wmma::fill_fragment(acc, 0.f);
      mma_k<false, true>(acc, sm.r1, sm.r2, ti, tj, 0, NB);       // QK = q k^T
      wmma::store_matrix_sync(sc, acc, 16, wmma::mem_row_major);
      __syncwarp();
      {
        float x[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) x[e] = rd[e] * sc[er * 16 + ec + e];
        st8(Pg + i * L + j0, x);
      }
      __syncwarp();
    }
    __syncthreads();

    PROF_MARK(2);
    // (2) dQ_eff = dO S^T  (fp32 scratch); then dgam_i = sum_d dQ_eff q
    tile_f32(sm.r1, o0, os.l);                                                  // dO
    tile_f32(sm.r2, Sb, D);                                                     // S
    __syncthreads();
    for (int u = warp; u < NB * NB; u += NW) {
      const int ti = u / NB, tj = u % NB;
      Acc acc;
      wmma::fill_fragment(acc, 0.f);
      mma_k<false, true>(acc, sm.r1, sm.r2, ti, tj, 0, NB);
      wmma::store_matrix_sync(dQe + (ti * 16) * D + tj * 16, acc, D, wmma::mem_row_major);
    }
    __syncthreads();
    for (int r0 = warp; r0 < L; r0 += 4 * NW) {      // dgam_i = dQ_eff_i . q_i (4 rows in flight, 4 elements a lane)
      float4 g[4]; float x[4][4];
      #pragma unroll
      for (int u = 0; u < 4; ++u) { const int row = r0 + u * NW; g[u] = ld4(dQe + row * D + lane * 4); ldh4(q0 + row * qs.l + lane * 4, x[u]); }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int row = r0 + u * NW; const float dn = s.denq[row];
        float p = g[u].x * (x[u][0] / dn) + g[u].y * (x[u][1] / dn) + g[u].z * (x[u][2] / dn) + g[u].w * (x[u][3] / dn);
        p = warp_sum(p);
        if (lane == 0) sm.dgam[row] = p;
      }
    }

    PROF_MARK(3);
    // (3) dKt = Uv dSn^T - W dM^T; then e_i = sum_d dKt Kt
    {
      Acc acc[NB];                                   // this warp's 8 tiles (u = warp + 8 m)
      tile_f32(sm.r1, Xb, 2 * D);                                               // Uv
      tile_f32(sm.r2, dSb, D);                                                  // dSn
      __syncthreads();
      #pragma unroll
      for (int m = 0; m < NB; ++m) {
        const int u = warp + NW * m, ti = u / NB, tj = u % NB;
        wmma::fill_fragment(acc[m], 0.f);
        mma_k<false, true>(acc[m], sm.r1, sm.r2, ti, tj, 0, NB);
      }
      __syncthreads();
      tile_f32(sm.r1, Xb + D, 2 * D, Neg());                                    // -W
      tile_f32(sm.r2, dMb, D);                                                  // dM
      __syncthreads();
      #pragma unroll
      for (int m = 0; m < NB; ++m) {
        const int u = warp + NW * m, ti = u / NB, tj = u % NB;
        mma_k<false, true>(acc[m], sm.r1, sm.r2, ti, tj, 0, NB);
        wmma::store_matrix_sync(dKt + (ti * 16) * D + tj * 16, acc[m], D, wmma::mem_row_major);
      }
    }
    __syncthreads();
    for (int r0 = warp; r0 < L; r0 += 4 * NW) {      // e_i = dKt_i . Kt_i
      float4 g[4]; float x[4][4];
      #pragma unroll
      for (int u = 0; u < 4; ++u) { const int row = r0 + u * NW; g[u] = ld4(dKt + row * D + lane * 4); ldh4(k0 + row * ks.l + lane * 4, x[u]); }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int row = r0 + u * NW; const float dn = s.denk[row], ek = s.ek[row];
        float p = g[u].x * (ek * (x[u][0] / dn)) + g[u].y * (ek * (x[u][1] / dn)) + g[u].z * (ek * (x[u][2] / dn))
                + g[u].w * (ek * (x[u][3] / dn));
        p = warp_sum(p);
        if (lane == 0) sm.ee[row] = p;
      }
    }

    PROF_MARK(4);
    // (4) dUv = P^T dO + Kt dSn,  dW = -(P^T dQ_eff + Kt dM)   -> dX
    tile_f32(sm.r1, Pg, L);                                                     // P
    tile_f32(sm.r2, o0, os.l);                                                  // dO
    __syncthreads();
    {
      Acc acc[NB];
      #pragma unroll
      for (int m = 0; m < NB; ++m) {
        const int u = warp + NW * m, ti = u / NB, tj = u % NB;
        wmma::fill_fragment(acc[m], 0.f);
        mma_k<true, false>(acc[m], sm.r1, sm.r2, ti, tj, ti, NB);           // P^T is upper triangular
      }
      __syncthreads();
      tile_raw(sm.r1, k0, ks.l, s.denk, [&](int r) { return s.ek[r]; });     // Kt
      tile_f32(sm.r2, dSb, D);                                                  // dSn
      __syncthreads();
      #pragma unroll
      for (int m = 0; m < NB; ++m) {
        const int u = warp + NW * m, ti = u / NB, tj = u % NB;
        mma_k<false, false>(acc[m], sm.r1, sm.r2, ti, tj, 0, NB);
        wmma::store_matrix_sync(dX + (ti * 16) * 2 * D + tj * 16, acc[m], 2 * D, wmma::mem_row_major);
      }
      __syncthreads();
      tile_f32(sm.r2, dMb, D);                                                  // dM (r1 = Kt still)
      __syncthreads();
      #pragma unroll
      for (int m = 0; m < NB; ++m) {
        const int u = warp + NW * m, ti = u / NB, tj = u % NB;
        wmma::fill_fragment(acc[m], 0.f);
        mma_k<false, false>(acc[m], sm.r1, sm.r2, ti, tj, 0, NB);
      }
      __syncthreads();
      tile_f32(sm.r1, Pg, L);                                                   // P
      tile_f32(sm.r2, dQe, D);                                                  // dQ_eff
      __syncthreads();
      #pragma unroll
      for (int m = 0; m < NB; ++m) {
        const int u = warp + NW * m, ti = u / NB, tj = u % NB;
        mma_k<true, false>(acc[m], sm.r1, sm.r2, ti, tj, ti, NB);
        #pragma unroll
        for (int e = 0; e < acc[m].num_elements; ++e) acc[m].x[e] = -acc[m].x[e];
        wmma::store_matrix_sync(dX + (ti * 16) * 2 * D + D + tj * 16, acc[m], 2 * D, wmma::mem_row_major);
      }
    }
    __syncthreads();

    PROF_MARK(5);
    // (5) dP = dO Uv^T - dQ_eff W^T (lower tiles) -> dQK = r dP (fp16), Dr partial sums dP P
    tile_f32(sm.r1, o0, os.l);                                                  // dO
    tile_f32(sm.r2, Xb, 2 * D);                                                 // Uv
    __syncthreads();
    {
      Acc acc[5];                                    // lower tiles u = warp + 8 m of the 36 (tile list below)
      int tis[5], tjs[5], cnt = 0;
      for (int u = warp; u < NB * (NB + 1) / 2; u += NW) {
        int ti = 0;
        while ((ti + 1) * (ti + 2) / 2 <= u) ++ti;
        tis[cnt] = ti; tjs[cnt] = u - ti * (ti + 1) / 2; ++cnt;
      }
      #pragma unroll
      for (int m = 0; m < 5; ++m) if (m < cnt) {
        wmma::fill_fragment(acc[m], 0.f);
        mma_k<false, true>(acc[m], sm.r1, sm.r2, tis[m], tjs[m], 0, NB);
      }
      __syncthreads();
      tile_f32(sm.r1, dQe, D, Neg());                                           // -dQ_eff
      tile_f32(sm.r2, Xb + D, 2 * D);                                           // W
      __syncthreads();
      #pragma unroll
      for (int m = 0; m < 5; ++m) if (m < cnt) {
        mma_k<false, true>(acc[m], sm.r1, sm.r2, tis[m], tjs[m], 0, NB);
        wmma::store_matrix_sync(sc, acc[m], 16, wmma::mem_row_major);
        __syncwarp();
        const int ti = tis[m], tj = tjs[m];
        {                                             // dQK, and Dr = dP P into this tile's row / column sums
          const int er = lane >> 1, ec = (lane & 1) * 8, i = ti * 16 + er, j0 = tj * 16 + ec;
          float pg[8], x[8];
          ld8(Pg + i * L + j0, pg);
          #pragma unroll
          for (int e = 0; e < 8; ++e) x[e] = sc[er * 16 + ec + e] * rdecay(s, i, j0 + e);
          st8h(dQK + i * L + j0, x);
          #pragma unroll
          for (int e = 0; e < 8; ++e) sc[er * 16 + ec + e] *= pg[e];
        }
        __syncwarp();
        if (lane < 16) {
          float rs = 0.f, cs = 0.f;
          for (int x = 0; x < 16; ++x) { rs += sc[lane * 16 + x]; cs += sc[x * 16 + lane]; }
          sm.prow[ti * 16 + lane][tj] = rs;           // row ti*16+lane, from tile column tj
          sm.pcol[ti][tj * 16 + lane] = cs;           // column tj*16+lane, from tile row ti
        }
        __syncwarp();
      }
      for (int u = warp; u < NB * NB; u += NW) {     // the zero upper tiles of dQK
        const int ti = u / NB, tj = u % NB;
        if (tj > ti) *reinterpret_cast<uint4*>(dQK + (ti * 16 + (lane >> 1)) * L + tj * 16 + (lane & 1) * 8) = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();
    if (tid < L) {                                   // Dr row / column sums of the dP P part, fixed order over tiles
      const int i = tid, ti = i >> 4;
      float rs = 0.f, cs = 0.f;
      for (int tj = 0; tj <= ti; ++tj) rs += sm.prow[i][tj];
      for (int tr = ti; tr < NB; ++tr) cs += sm.pcol[tr][i];
      sm.drow[i] = rs; sm.dcol[i] = cs;
    }
    __syncthreads();

    PROF_MARK(6);
    // (6) dR = (I + A)^{-T} dX, back substitution in fp32 per 16-row strip (A_ji = beta_j rG_ji, j > i)
    {
      float* ast = reinterpret_cast<float*>(sm.r1);   // A[:, strip] as [L][16]
      const int col = tid;
      for (int bi = NB - 1; bi >= 0; --bi) {
        __syncthreads();
        for (int e = tid; e < L * 16; e += NT) {
          const int j = e >> 4, r = e & 15, i = bi * 16 + r;
          ast[e] = j > i ? s.bet[j] * rG[j * L + i] : 0.f;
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
    // row pass: rwk = dRw . k, dbet = dRv . v + gam rwk, dgam += beta rwk, dv = beta dRv
    for (int r0 = warp; r0 < L; r0 += 4 * NW) {
      float4 gv[4], gw[4]; float xk[4][4], xv[4][4];
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int row = r0 + u * NW;
        gv[u] = ld4(dX + row * 2 * D + lane * 4); gw[u] = ld4(dX + row * 2 * D + D + lane * 4);
        ldh4(k0 + row * ks.l + lane * 4, xk[u]); ldh4(v0 + row * vs.l + lane * 4, xv[u]);
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int row = r0 + u * NW; const float dn = s.denk[row], bt = s.bet[row];
        const float dRv[4] = {gv[u].x, gv[u].y, gv[u].z, gv[u].w}, dRw[4] = {gw[u].x, gw[u].y, gw[u].z, gw[u].w};
        float pw = 0.f, pv = 0.f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) { pw += dRw[e] * (xk[u][e] / dn); pv += dRv[e] * xv[u][e]; }
        __half* o = dv + t.b * gs.b + t.ci * gs.n + row * gs.l + t.h * gs.h + lane * 4;
        reinterpret_cast<__half2*>(o)[0] = __floats2half2_rn(bt * dRv[0], bt * dRv[1]);
        reinterpret_cast<__half2*>(o)[1] = __floats2half2_rn(bt * dRv[2], bt * dRv[3]);
        pw = warp_sum(pw); pv = warp_sum(pv);
        if (lane == 0) { sm.rwk[row] = pw; sm.dbet[row] = pv + s.gam[row] * pw; sm.dgam[row] += bt * pw; }
      }
    }
    __syncthreads();

    PROF_MARK(7);
    // (7) dA = -tril_{-1}(dR X^T) in fp32 (shared-memory tiled), then dG = dA beta r, dbeta += dA rG, Dr += dA beta rG
    {
      constexpr int KC = 32, PADK = KC + 1;
      float* ta = reinterpret_cast<float*>(sm.r1);            // dR[:, k0:k0+32]   [L][33]
      float* tb = ta + L * PADK;                                // X [:, k0:k0+32]   [L][33]
      float* pb = tb + L * PADK;                                // dbeta partials    [L][16]
      float* pr = pb + L * 16;                                  // Dr row partials   [L][16]
      float* pc = pr + L * 16;                                  // Dr column partials [16][L]
      const int ty = tid >> 4, tx = tid & 15;
      float acc[8][8];
      #pragma unroll
      for (int m = 0; m < 8; ++m)
        #pragma unroll
        for (int n = 0; n < 8; ++n) acc[m][n] = 0.f;
      for (int k0 = 0; k0 < 2 * D; k0 += KC) {
        __syncthreads();
        float4 va[4], vb[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int c = tid + NT * m, r = c >> 3, cc = (c & 7) * 4;
          va[m] = ld4(dX + r * 2 * D + k0 + cc);
          vb[m] = ld4(Xb + r * 2 * D + k0 + cc);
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
      float rowb[8], rowr[8], colr[8];
      #pragma unroll
      for (int m = 0; m < 8; ++m) { rowb[m] = 0.f; rowr[m] = 0.f; colr[m] = 0.f; }
      #pragma unroll
      for (int m = 0; m < 8; ++m) {
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
          const int i = ty * 8 + m, j = tx * 8 + n;
          float g = 0.f;
          if (j < i) {
            const float dA = -acc[m][n], rg = rG[i * L + j];
            rowb[m] += dA * rg;                                    // dbeta_i += dA r G
            const float dr = dA * s.bet[i] * rg;                   // Dr += dA beta r G
            rowr[m] += dr; colr[n] += dr;
            g = dA * s.bet[i] * rdecay(s, i, j);                   // dG = dA beta r
          }
          dG[i * L + j] = g;
        }
      }
      #pragma unroll
      for (int m = 0; m < 8; ++m) { pb[(ty * 8 + m) * 16 + tx] = rowb[m]; pr[(ty * 8 + m) * 16 + tx] = rowr[m]; pc[ty * L + tx * 8 + m] = colr[m]; }
      __syncthreads();
      if (tid < L) {
        float b = 0.f, r = 0.f, c = 0.f;
        for (int x = 0; x < 16; ++x) { b += pb[tid * 16 + x]; r += pr[tid * 16 + x]; c += pc[x * L + tid]; }
        sm.dbet[tid] += b; sm.drow[tid] += r; sm.dcol[tid] += c;
      }
    }
    __syncthreads();

    PROF_MARK(8);
    // (8) dq = gam dQ_eff + dQK k;  dk = (beta gam) dRw + ek dKt + (dG + dG^T) k + dQK^T q   (fp32 into dQe / dKt)
    tile_h16(sm.r1, dQK, L);                                                    // dQK
    tile_raw(sm.r2, k0, ks.l, s.denk, One());                                   // k
    __syncthreads();
    for (int u = warp; u < NB * NB; u += NW) {
      const int ti = u / NB, tj = u % NB;
      Acc acc;
      wmma::fill_fragment(acc, 0.f);
      mma_k<false, false>(acc, sm.r1, sm.r2, ti, tj, 0, ti + 1);
      wmma::store_matrix_sync(sc, acc, 16, wmma::mem_row_major);
      __syncwarp();
      {
        const int er = lane >> 1, ec = (lane & 1) * 8, i = ti * 16 + er, j0 = tj * 16 + ec;
        float x[8];
        ld8(dQe + i * D + j0, x);
        const float g = s.gam[i];
        #pragma unroll
        for (int e = 0; e < 8; ++e) x[e] = g * x[e] + sc[er * 16 + ec + e];
        st8(dQe + i * D + j0, x);
      }
      __syncwarp();
    }
    {
      Acc acc[NB];
      #pragma unroll
      for (int m = 0; m < NB; ++m) {                 // dQK^T q first (r1 = dQK)... needs q in r2: do (dG + dG^T) k first
        wmma::fill_fragment(acc[m], 0.f);
      }
      __syncthreads();
      tile_sym(sm.r1, dG);                                                      // dG + dG^T
      __syncthreads();
      #pragma unroll
      for (int m = 0; m < NB; ++m) {
        const int u = warp + NW * m, ti = u / NB, tj = u % NB;
        mma_k<false, false>(acc[m], sm.r1, sm.r2, ti, tj, 0, NB);
      }
      __syncthreads();
      tile_h16(sm.r1, dQK, L);                                                  // dQK
      tile_raw(sm.r2, q0, qs.l, s.denq, One());                                 // q
      __syncthreads();
      #pragma unroll
      for (int m = 0; m < NB; ++m) {
        const int u = warp + NW * m, ti = u / NB, tj = u % NB;
        mma_k<true, false>(acc[m], sm.r1, sm.r2, ti, tj, ti, NB);           // dQK^T is upper triangular
        wmma::store_matrix_sync(sc, acc[m], 16, wmma::mem_row_major);
        __syncwarp();
        {
          const int er = lane >> 1, ec = (lane & 1) * 8, i = ti * 16 + er, j0 = tj * 16 + ec;
          float x[8], w[8];
          ld8(dKt + i * D + j0, x);
          ld8(dX + i * 2 * D + D + j0, w);
          const float bg = s.bet[i] * s.gam[i], ek = s.ek[i];
          #pragma unroll
          for (int e = 0; e < 8; ++e) x[e] = bg * w[e] + ek * x[e] + sc[er * 16 + ec + e];
          st8(dKt + i * D + j0, x);
        }
        __syncwarp();
      }
    }
    __syncthreads();

    PROF_MARK(9);
    // (9) normalize backward of q, k rows (fp16 out); dc -> dlam; dbeta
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
        const long long o = t.b * gs.b + t.ci * gs.n + row * gs.l + t.h * gs.h + lane * 4;
        reinterpret_cast<__half2*>(dq + o)[0] = __floats2half2_rn(oq[0], oq[1]);
        reinterpret_cast<__half2*>(dq + o)[1] = __floats2half2_rn(oq[2], oq[3]);
        reinterpret_cast<__half2*>(dk + o)[0] = __floats2half2_rn(ok[0], ok[1]);
        reinterpret_cast<__half2*>(dk + o)[1] = __floats2half2_rn(ok[2], ok[3]);
      }
    }
    if (tid == 0) {
      float esum = 0.f;
      for (int i = 0; i < L; ++i) esum += sm.ee[i];
      float acc = 0.f;
      for (int i = L - 1; i >= 0; --i) {
        float dc = sm.drow[i] - sm.dcol[i] + sm.dgam[i] * s.gam[i] - sm.ee[i];
        if (i == L - 1) dc += esum + sm.da * s.a;
        acc += dc;
        dlam[t.b * g4.b + t.ci * g4.n + i * g4.l + t.h * g4.h] = -acc;
      }
    }
    if (tid < L) dbeta[t.b * g4.b + t.ci * g4.n + tid * g4.l + t.h * g4.h] = sm.dbet[tid];
    __syncthreads();
    PROF_MARK(10);
  }
}

// ===================================================================================================== host side
S4 st4(const torch::Tensor& t) { return {t.stride(0), t.stride(1), t.stride(2), t.dim() > 3 ? t.stride(3) : 0}; }

void check_raw(const torch::Tensor& q) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 5 && q.size(2) == L && q.size(4) == D, "expected [B, n, 128, H, 128] on CUDA");
  TORCH_CHECK(q.stride(4) == 1, "last dim must be contiguous");
}

template <class K>
void set_smem(K kernel, int bytes) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes); }

std::vector<torch::Tensor> gdn_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor dp,
                                   torch::Tensor lam, torch::Tensor beta, double eps) {
  check_raw(q); check_raw(k); check_raw(v);
  TORCH_CHECK(q.scalar_type() == torch::kHalf && k.scalar_type() == torch::kHalf && v.scalar_type() == torch::kHalf, "q, k, v must be fp16");
  TORCH_CHECK(lam.scalar_type() == torch::kFloat && beta.scalar_type() == torch::kFloat, "lam, beta must be fp32");
  TORCH_CHECK(dp.scalar_type() == torch::kLong && dp.dim() == 3, "dp must be int64 [B, n, L]");
  const int B = q.size(0), nc = q.size(1), H = q.size(3);
  auto f32 = q.options().dtype(torch::kFloat);
  auto X = torch::empty({B, nc, H, L, 2 * D}, f32);
  auto Oi = torch::empty({B, nc, H, L, D}, f32);
  auto Qe = torch::empty({B, nc, H, L, D}, q.options());
  auto M = torch::empty({B, nc, H, D, D}, f32);
  auto N = torch::empty({B, nc, H, D, D}, f32);
  auto P = torch::empty({B, nc, H, L, L}, q.options());
  set_smem(gdn_fwd_kernel, sizeof(FwdSmem));
  gdn_fwd_kernel<<<B * nc * H, NT, sizeof(FwdSmem), at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(q.data_ptr<at::Half>()), st4(q),
      reinterpret_cast<const __half*>(k.data_ptr<at::Half>()), st4(k),
      reinterpret_cast<const __half*>(v.data_ptr<at::Half>()), st4(v),
      reinterpret_cast<const long long*>(dp.data_ptr<int64_t>()), st4(dp),
      lam.data_ptr<float>(), st4(lam), beta.data_ptr<float>(), st4(beta), nc, H, (float)eps,
      X.data_ptr<float>(), Oi.data_ptr<float>(), reinterpret_cast<__half*>(Qe.data_ptr<at::Half>()),
      M.data_ptr<float>(), N.data_ptr<float>(), reinterpret_cast<__half*>(P.data_ptr<at::Half>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {X, Oi, Qe, M, N};
}

torch::Tensor gdn_out(torch::Tensor Oi, torch::Tensor Qe, torch::Tensor prev) {
  TORCH_CHECK(Oi.is_contiguous() && Qe.is_contiguous() && prev.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(Qe.scalar_type() == torch::kHalf && prev.scalar_type() == torch::kFloat, "Q_eff fp16, prev fp32");
  const int B = Oi.size(0), nc = Oi.size(1), H = Oi.size(2);
  auto O = torch::empty({B, nc * L, H, D}, Oi.options());
  set_smem(gdn_out_kernel, sizeof(OutSmem));
  gdn_out_kernel<<<B * nc * H, NT, sizeof(OutSmem), at::cuda::getCurrentCUDAStream()>>>(
      Oi.data_ptr<float>(), reinterpret_cast<const __half*>(Qe.data_ptr<at::Half>()), prev.data_ptr<float>(),
      nc, H, O.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return O;
}

std::vector<torch::Tensor> gdn_bwd_pre(torch::Tensor Qe, torch::Tensor dO, torch::Tensor q, torch::Tensor k,
                                       torch::Tensor dp, torch::Tensor lam, torch::Tensor beta, torch::Tensor X,
                                       double eps) {
  check_raw(q); check_raw(k); check_raw(dO);
  TORCH_CHECK(dO.scalar_type() == torch::kFloat, "dO must be fp32 [B, n, L, H, d]");
  TORCH_CHECK(Qe.is_contiguous() && X.is_contiguous(), "Q_eff, X must be contiguous");
  const int B = q.size(0), nc = q.size(1), H = q.size(3);
  auto f32 = X.options();
  auto M = torch::empty({B, nc, H, D, D}, f32);
  auto QdO = torch::empty({B, nc, H, D, D}, f32);
  set_smem(gdn_bwd_pre_kernel, sizeof(PreSmem));
  gdn_bwd_pre_kernel<<<B * nc * H, NT, sizeof(PreSmem), at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(Qe.data_ptr<at::Half>()), dO.data_ptr<float>(), st4(dO),
      reinterpret_cast<const __half*>(q.data_ptr<at::Half>()), st4(q),
      reinterpret_cast<const __half*>(k.data_ptr<at::Half>()), st4(k),
      reinterpret_cast<const long long*>(dp.data_ptr<int64_t>()), st4(dp),
      lam.data_ptr<float>(), st4(lam), beta.data_ptr<float>(), st4(beta), X.data_ptr<float>(),
      nc, H, (float)eps, M.data_ptr<float>(), QdO.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {M, QdO};
}

std::vector<torch::Tensor> gdn_bwd_post(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor dp,
                                        torch::Tensor lam, torch::Tensor beta, torch::Tensor X, torch::Tensor prev,
                                        torch::Tensor dSn, torch::Tensor dM, torch::Tensor dO, double eps,
                                        int64_t slots) {
  check_raw(q); check_raw(k); check_raw(v); check_raw(dO);
  TORCH_CHECK(X.is_contiguous() && prev.is_contiguous() && dSn.is_contiguous() && dM.is_contiguous(), "contiguous");
  const int B = q.size(0), nc = q.size(1), H = q.size(3), ntask = B * nc * H;
  const int nslot = (int)std::min<int64_t>(slots, ntask);
  auto pool = torch::empty({(long long)nslot * SLOT}, X.options());
  auto dq = torch::empty({B, nc, L, H, D}, q.options());
  auto dk = torch::empty_like(dq), dv = torch::empty_like(dq);
  auto dlam = torch::empty({B, nc, L, H}, X.options()), dbeta = torch::empty_like(dlam);
  set_smem(gdn_bwd_post_kernel, sizeof(PostSmem));
  gdn_bwd_post_kernel<<<nslot, NT, sizeof(PostSmem), at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(q.data_ptr<at::Half>()), st4(q),
      reinterpret_cast<const __half*>(k.data_ptr<at::Half>()), st4(k),
      reinterpret_cast<const __half*>(v.data_ptr<at::Half>()), st4(v),
      reinterpret_cast<const long long*>(dp.data_ptr<int64_t>()), st4(dp),
      lam.data_ptr<float>(), st4(lam), beta.data_ptr<float>(), st4(beta),
      X.data_ptr<float>(), prev.data_ptr<float>(), dSn.data_ptr<float>(), dM.data_ptr<float>(),
      dO.data_ptr<float>(), st4(dO), ntask, nc, H, (float)eps, pool.data_ptr<float>(),
      reinterpret_cast<__half*>(dq.data_ptr<at::Half>()), reinterpret_cast<__half*>(dk.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(dv.data_ptr<at::Half>()), st4(dq), dlam.data_ptr<float>(), dbeta.data_ptr<float>(),
      st4(dlam));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dq, dk, dv, dlam, dbeta};
}

#ifdef GDN_PROF
torch::Tensor gdn_prof_read() {                     // per-phase clock64 sums since the last read (and reset)
  unsigned long long h[16], z[16] = {0};
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(h, g_prof, sizeof(h)));
  C10_CUDA_CHECK(cudaMemcpyToSymbol(g_prof, z, sizeof(z)));
  auto out = torch::empty({16}, torch::kInt64);
  for (int i = 0; i < 16; ++i) out[i] = (int64_t)h[i];
  return out;
}
#endif

}  // namespace

TORCH_LIBRARY(gdn_fused, m) {
#ifdef GDN_PROF
  m.def("prof_read() -> Tensor", &gdn_prof_read);
#endif
  m.def("fwd(Tensor q, Tensor k, Tensor v, Tensor dp, Tensor lam, Tensor beta, float eps) -> Tensor[]");
  m.def("out(Tensor oi, Tensor qe, Tensor prev) -> Tensor");
  m.def("bwd_pre(Tensor qe, Tensor dO, Tensor q, Tensor k, Tensor dp, Tensor lam, Tensor beta, Tensor X, float eps) -> Tensor[]");
  m.def("bwd_post(Tensor q, Tensor k, Tensor v, Tensor dp, Tensor lam, Tensor beta, Tensor X, Tensor prev, Tensor dSn, "
        "Tensor dM, Tensor dO, float eps, int slots) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(gdn_fused, CUDA, m) {
  m.impl("fwd", &gdn_fwd);
  m.impl("out", &gdn_out);
  m.impl("bwd_pre", &gdn_bwd_pre);
  m.impl("bwd_post", &gdn_bwd_post);
}
