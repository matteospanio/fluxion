// Pure-CUDA DSP kernels for fluxion-dsp-cuda (MIT License).
//
// Compiled to forward-compatible PTX (`nvcc --ptx -arch=compute_75 -std=c++17 -O3`)
// and embedded into `fluxion-dsp-cuda` for zero-libtorch, zero-libcudart execution
// via the CUDA Driver API (`libcuda.so.1` / `nvcuda.dll`).
//
// All 18 entry points are exported with `extern "C"` unmangled names and explicit
// fixed-width integer/floating-point parameter types for ABI stability with Rust's
// `cuLaunchKernel` parameter packing.

#include <math.h>
#include <stdint.h>

namespace {

// ============================================================================
// Direct Form II Transposed (DF2T) parallel prefix scan & fused sequential SOS
// ============================================================================
//
// Recurrence:
//   y[n]  = b0*x[n] + s1[n-1]
//   s1[n] = c1*x[n] - a1*s1[n-1] + s2[n-1]   (c1 = b1 - a1*b0)
//   s2[n] = c2*x[n] - a2*s1[n-1]             (c2 = b2 - a2*b0)
//
// Reduced 3x3 affine state transition matrix:
//   s[n] = M[n] * s[n-1],  s = [s1, s2, 1]^T
//   M[n] = [-a1, 1, c1*x[n]; -a2, 0, c2*x[n]; 0, 0, 1]

template <typename scalar_t>
struct Mat3x3 {
  scalar_t m[6];
};

template <typename scalar_t>
__device__ __forceinline__ Mat3x3<scalar_t> mat_identity() {
  Mat3x3<scalar_t> I;
  I.m[0] = scalar_t(1);
  I.m[1] = scalar_t(0);
  I.m[2] = scalar_t(0);
  I.m[3] = scalar_t(0);
  I.m[4] = scalar_t(1);
  I.m[5] = scalar_t(0);
  return I;
}

template <typename scalar_t>
__device__ __forceinline__ Mat3x3<scalar_t> mat_mul(
    const Mat3x3<scalar_t>& A, const Mat3x3<scalar_t>& B) {
  Mat3x3<scalar_t> R;
  R.m[0] = A.m[0] * B.m[0] + A.m[1] * B.m[3];
  R.m[1] = A.m[0] * B.m[1] + A.m[1] * B.m[4];
  R.m[2] = A.m[0] * B.m[2] + A.m[1] * B.m[5] + A.m[2];

  R.m[3] = A.m[3] * B.m[0] + A.m[4] * B.m[3];
  R.m[4] = A.m[3] * B.m[1] + A.m[4] * B.m[4];
  R.m[5] = A.m[3] * B.m[2] + A.m[4] * B.m[5] + A.m[5];
  return R;
}

// L1-bypassing global load/store with `"memory"` clobber so nvcc cannot hoist
// payload reads above the decoupled look-back spin loop and cross-SM traffic
// stays coherent through L2 across section epochs.
__device__ __forceinline__ float load_cg(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ double load_cg(const double* p) {
  double v;
  asm volatile("ld.global.cg.f64 %0, [%1];" : "=d"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void store_cg(float* p, float v) {
  asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}

__device__ __forceinline__ void store_cg(double* p, double v) {
  asm volatile("st.global.cg.f64 [%0], %1;" :: "l"(p), "d"(v) : "memory");
}

template <typename scalar_t>
__device__ __forceinline__ Mat3x3<scalar_t> load_mat_cg(const Mat3x3<scalar_t>* ptr) {
  Mat3x3<scalar_t> R;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    R.m[i] = load_cg(&ptr->m[i]);
  }
  return R;
}

template <typename scalar_t>
__device__ __forceinline__ void store_mat_cg(Mat3x3<scalar_t>* ptr, const Mat3x3<scalar_t>& M) {
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    store_cg(&ptr->m[i], M.m[i]);
  }
}

__device__ __forceinline__ int32_t load_status_acquire(const int32_t* p) {
  int32_t v;
#if __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  __threadfence();
#endif
  return v;
}

__device__ __forceinline__ void store_status_release(int32_t* p, int32_t v) {
#if __CUDA_ARCH__ >= 700
  asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
  __threadfence();
  atomicExch(p, v);
#endif
}

constexpr int BLOCK_SIZE = 512;
constexpr int LOG2_BLOCK = 9;
constexpr int kSeqRegMaxK = 16;

constexpr int32_t ST_AGG = 1;
constexpr int32_t ST_PREFIX = 2;

__device__ __forceinline__ int32_t st_tag(int32_t epoch, int32_t state) {
  return (epoch << 2) | state;
}

template <typename scalar_t>
__device__ Mat3x3<scalar_t> blelloch_exclusive_scan(Mat3x3<scalar_t>* sdata, int tid) {
  // Up-sweep (reduce)
  for (int d = 0; d < LOG2_BLOCK; ++d) {
    const int stride = 2 << d;
    const int half = 1 << d;
    const int num_active = BLOCK_SIZE >> (d + 1);
    if (tid < num_active) {
      const int right = (tid + 1) * stride - 1;
      const int left = right - half;
      sdata[right] = mat_mul<scalar_t>(sdata[right], sdata[left]);
    }
    __syncthreads();
  }

  const Mat3x3<scalar_t> block_total = sdata[BLOCK_SIZE - 1];
  __syncthreads();

  if (tid == 0) {
    sdata[BLOCK_SIZE - 1] = mat_identity<scalar_t>();
  }
  __syncthreads();

  // Down-sweep -> exclusive scan
  for (int d = LOG2_BLOCK - 1; d >= 0; --d) {
    const int stride = 2 << d;
    const int half = 1 << d;
    const int num_active = BLOCK_SIZE >> (d + 1);
    if (tid < num_active) {
      const int right = (tid + 1) * stride - 1;
      const int left = right - half;
      const Mat3x3<scalar_t> temp = sdata[left];
      sdata[left] = sdata[right];
      sdata[right] = mat_mul<scalar_t>(temp, sdata[right]);
    }
    __syncthreads();
  }

  return block_total;
}

template <typename scalar_t>
__device__ void fused_sos_sequential_impl(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ sos_dev,
    scalar_t* __restrict__ state,
    scalar_t* __restrict__ y,
    int64_t K,
    int64_t C,
    int64_t T) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= C) return;

  const scalar_t* x_c = x + c * T;
  scalar_t* y_c = y + c * T;

  if (K <= kSeqRegMaxK) {
    scalar_t b0[kSeqRegMaxK], b1[kSeqRegMaxK], b2[kSeqRegMaxK], a1[kSeqRegMaxK], a2[kSeqRegMaxK];
    scalar_t s1[kSeqRegMaxK], s2[kSeqRegMaxK];
    for (int64_t s = 0; s < K; ++s) {
      const scalar_t a0s = sos_dev[s * 6 + 3];
      const scalar_t inv = (a0s == scalar_t(1)) ? scalar_t(1) : (scalar_t(1) / a0s);
      b0[s] = sos_dev[s * 6 + 0] * inv;
      b1[s] = sos_dev[s * 6 + 1] * inv;
      b2[s] = sos_dev[s * 6 + 2] * inv;
      a1[s] = sos_dev[s * 6 + 4] * inv;
      a2[s] = sos_dev[s * 6 + 5] * inv;
      const int64_t st_idx = (s * C + c) * 2;
      s1[s] = state[st_idx + 0];
      s2[s] = state[st_idx + 1];
    }

    for (int64_t n = 0; n < T; ++n) {
      scalar_t v = x_c[n];
      for (int64_t s = 0; s < K; ++s) {
        const scalar_t out = b0[s] * v + s1[s];
        s1[s] = b1[s] * v - a1[s] * out + s2[s];
        s2[s] = b2[s] * v - a2[s] * out;
        v = out;
      }
      y_c[n] = v;
    }

    for (int64_t s = 0; s < K; ++s) {
      const int64_t st_idx = (s * C + c) * 2;
      state[st_idx + 0] = s1[s];
      state[st_idx + 1] = s2[s];
    }
  } else {
    for (int64_t s = 0; s < K; ++s) {
      const scalar_t a0s = sos_dev[s * 6 + 3];
      const scalar_t inv = (a0s == scalar_t(1)) ? scalar_t(1) : (scalar_t(1) / a0s);
      const scalar_t b0s = sos_dev[s * 6 + 0] * inv;
      const scalar_t b1s = sos_dev[s * 6 + 1] * inv;
      const scalar_t b2s = sos_dev[s * 6 + 2] * inv;
      const scalar_t a1s = sos_dev[s * 6 + 4] * inv;
      const scalar_t a2s = sos_dev[s * 6 + 5] * inv;
      const int64_t st_idx = (s * C + c) * 2;
      scalar_t s1s = state[st_idx + 0];
      scalar_t s2s = state[st_idx + 1];
      const scalar_t* src = (s == 0) ? x_c : y_c;
      for (int64_t n = 0; n < T; ++n) {
        const scalar_t v = src[n];
        const scalar_t out = b0s * v + s1s;
        s1s = b1s * v - a1s * out + s2s;
        s2s = b2s * v - a2s * out;
        y_c[n] = out;
      }
      state[st_idx + 0] = s1s;
      state[st_idx + 1] = s2s;
    }
  }
}

template <typename scalar_t>
__device__ void fused_scan_df2t_impl(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ state_in,
    scalar_t b0,
    scalar_t c1,
    scalar_t c2,
    scalar_t a1,
    scalar_t a2,
    scalar_t* __restrict__ y,
    scalar_t* __restrict__ next_state,
    int32_t* status,
    scalar_t* aggregate_raw,
    scalar_t* prefix_raw,
    int32_t* tile_counter,
    int32_t epoch,
    int64_t T,
    int64_t num_blocks) {
  auto* aggregate = reinterpret_cast<Mat3x3<scalar_t>*>(aggregate_raw);
  auto* prefix = reinterpret_cast<Mat3x3<scalar_t>*>(prefix_raw);

  const int64_t channel = static_cast<int64_t>(blockIdx.y);
  const int tid = threadIdx.x;

  __shared__ int32_t s_tile;
  if (tid == 0) s_tile = atomicAdd(&tile_counter[channel], 1);
  __syncthreads();
  const int64_t kt = static_cast<int64_t>(s_tile);
  if (kt >= num_blocks) return;

  const int64_t n = kt * BLOCK_SIZE + tid;
  const int64_t base = channel * num_blocks;

  __shared__ Mat3x3<scalar_t> sdata[BLOCK_SIZE];

  scalar_t xn = scalar_t(0);
  Mat3x3<scalar_t> my_mat;
  if (n < T) {
    xn = x[channel * T + n];
    my_mat.m[0] = -a1;
    my_mat.m[1] = scalar_t(1);
    my_mat.m[2] = c1 * xn;
    my_mat.m[3] = -a2;
    my_mat.m[4] = scalar_t(0);
    my_mat.m[5] = c2 * xn;
  } else {
    my_mat = mat_identity<scalar_t>();
  }
  sdata[tid] = my_mat;
  __syncthreads();

  const Mat3x3<scalar_t> block_total = blelloch_exclusive_scan<scalar_t>(sdata, tid);

  __shared__ Mat3x3<scalar_t> s_excl;
  if (tid == 0) {
    Mat3x3<scalar_t> excl = mat_identity<scalar_t>();
    if (kt > 0) {
      store_mat_cg(&aggregate[base + kt], block_total);
      store_status_release(&status[base + kt], st_tag(epoch, ST_AGG));
      for (int64_t j = kt - 1; j >= 0; --j) {
        int32_t s;
        do {
          s = load_status_acquire(&status[base + j]);
        } while (!((s >> 2) == epoch && (s & 3) >= ST_AGG));
        if ((s & 3) == ST_PREFIX) {
          excl = mat_mul<scalar_t>(excl, load_mat_cg(&prefix[base + j]));
          break;
        }
        excl = mat_mul<scalar_t>(excl, load_mat_cg(&aggregate[base + j]));
      }
    }
    store_mat_cg(&prefix[base + kt], mat_mul<scalar_t>(block_total, excl));
    store_status_release(&status[base + kt], st_tag(epoch, ST_PREFIX));
    s_excl = excl;
  }
  __syncthreads();

  if (n < T) {
    const scalar_t s1_init = state_in[channel * 2 + 0];
    const scalar_t s2_init = state_in[channel * 2 + 1];
    const Mat3x3<scalar_t> E_total = mat_mul<scalar_t>(sdata[tid], s_excl);
    const scalar_t s1_prev = E_total.m[0] * s1_init + E_total.m[1] * s2_init + E_total.m[2];
    y[channel * T + n] = b0 * xn + s1_prev;

    if (n == T - 1) {
      const Mat3x3<scalar_t> P_last = mat_mul<scalar_t>(my_mat, E_total);
      next_state[channel * 2 + 0] = P_last.m[0] * s1_init + P_last.m[1] * s2_init + P_last.m[2];
      next_state[channel * 2 + 1] = P_last.m[3] * s1_init + P_last.m[4] * s2_init + P_last.m[5];
    }
  }
}

template <typename scalar_t>
__device__ void oracle_phase1_df2t_impl(
    const scalar_t* __restrict__ x,
    scalar_t* __restrict__ y,
    scalar_t* __restrict__ block_agg_raw,
    const scalar_t* __restrict__ state_in,
    scalar_t* __restrict__ next_state,
    scalar_t b0,
    scalar_t c1,
    scalar_t c2,
    scalar_t a1,
    scalar_t a2,
    int64_t T,
    int64_t num_blocks) {
  auto* block_agg = reinterpret_cast<Mat3x3<scalar_t>*>(block_agg_raw);

  const int64_t channel = static_cast<int64_t>(blockIdx.y);
  const int64_t block_id = static_cast<int64_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int64_t n = block_id * BLOCK_SIZE + tid;

  __shared__ Mat3x3<scalar_t> sdata[BLOCK_SIZE];

  scalar_t xn = scalar_t(0);
  Mat3x3<scalar_t> my_mat;
  if (n < T) {
    xn = x[channel * T + n];
    my_mat.m[0] = -a1;
    my_mat.m[1] = scalar_t(1);
    my_mat.m[2] = c1 * xn;
    my_mat.m[3] = -a2;
    my_mat.m[4] = scalar_t(0);
    my_mat.m[5] = c2 * xn;
  } else {
    my_mat = mat_identity<scalar_t>();
  }
  sdata[tid] = my_mat;
  __syncthreads();

  const Mat3x3<scalar_t> block_total = blelloch_exclusive_scan<scalar_t>(sdata, tid);

  if (tid == 0) {
    block_agg[channel * num_blocks + block_id] = block_total;
  }

  if (block_id == 0 && n < T) {
    const scalar_t s1_init = state_in[channel * 2 + 0];
    const scalar_t s2_init = state_in[channel * 2 + 1];
    const Mat3x3<scalar_t>& E = sdata[tid];
    const scalar_t s1_prev = E.m[0] * s1_init + E.m[1] * s2_init + E.m[2];
    y[channel * T + n] = b0 * xn + s1_prev;
    if (n == T - 1) {
      const Mat3x3<scalar_t> P_last = mat_mul<scalar_t>(my_mat, E);
      next_state[channel * 2 + 0] = P_last.m[0] * s1_init + P_last.m[1] * s2_init + P_last.m[2];
      next_state[channel * 2 + 1] = P_last.m[3] * s1_init + P_last.m[4] * s2_init + P_last.m[5];
    }
  }
}

template <typename scalar_t>
__device__ void oracle_phase2_df2t_impl(
    scalar_t* __restrict__ block_agg_raw,
    int64_t C,
    int64_t num_blocks) {
  auto* block_agg = reinterpret_cast<Mat3x3<scalar_t>*>(block_agg_raw);

  const int64_t channel = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (channel >= C) return;

  for (int64_t i = 1; i < num_blocks; ++i) {
    const int64_t idx = channel * num_blocks + i;
    const int64_t prev = idx - 1;
    block_agg[idx] = mat_mul<scalar_t>(block_agg[idx], block_agg[prev]);
  }
}

template <typename scalar_t>
__device__ void oracle_phase3_df2t_impl(
    const scalar_t* __restrict__ x,
    scalar_t* __restrict__ y,
    const scalar_t* __restrict__ block_agg_raw,
    const scalar_t* __restrict__ state_in,
    scalar_t* __restrict__ next_state,
    scalar_t b0,
    scalar_t c1,
    scalar_t c2,
    scalar_t a1,
    scalar_t a2,
    int64_t T,
    int64_t num_blocks) {
  const auto* block_agg = reinterpret_cast<const Mat3x3<scalar_t>*>(block_agg_raw);

  const int64_t channel = static_cast<int64_t>(blockIdx.y);
  const int64_t block_id = static_cast<int64_t>(blockIdx.x);
  if (block_id == 0) return;

  const int tid = threadIdx.x;
  const int64_t n = block_id * BLOCK_SIZE + tid;

  __shared__ Mat3x3<scalar_t> sdata[BLOCK_SIZE];

  scalar_t xn = scalar_t(0);
  Mat3x3<scalar_t> my_mat;
  if (n < T) {
    xn = x[channel * T + n];
    my_mat.m[0] = -a1;
    my_mat.m[1] = scalar_t(1);
    my_mat.m[2] = c1 * xn;
    my_mat.m[3] = -a2;
    my_mat.m[4] = scalar_t(0);
    my_mat.m[5] = c2 * xn;
  } else {
    my_mat = mat_identity<scalar_t>();
  }
  sdata[tid] = my_mat;
  __syncthreads();

  blelloch_exclusive_scan<scalar_t>(sdata, tid);

  if (n < T) {
    const Mat3x3<scalar_t> inter_prefix = block_agg[channel * num_blocks + block_id - 1];
    const Mat3x3<scalar_t> E_total = mat_mul<scalar_t>(sdata[tid], inter_prefix);
    const scalar_t s1_init = state_in[channel * 2 + 0];
    const scalar_t s2_init = state_in[channel * 2 + 1];
    const scalar_t s1_prev = E_total.m[0] * s1_init + E_total.m[1] * s2_init + E_total.m[2];
    y[channel * T + n] = b0 * xn + s1_prev;

    if (n == T - 1) {
      const Mat3x3<scalar_t> P_last = mat_mul<scalar_t>(my_mat, E_total);
      next_state[channel * 2 + 0] = P_last.m[0] * s1_init + P_last.m[1] * s2_init + P_last.m[2];
      next_state[channel * 2 + 1] = P_last.m[3] * s1_init + P_last.m[4] * s2_init + P_last.m[5];
    }
  }
}

// ============================================================================
// Delay line
// ============================================================================

template <typename scalar_t>
__device__ void delay_line_impl(
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ output,
    int64_t delay_samples,
    scalar_t coeff,
    int64_t T) {
  const int64_t channel = static_cast<int64_t>(blockIdx.y);
  const int64_t n = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n >= T) return;

  const int64_t idx = channel * T + n;
  const scalar_t xn = input[idx];
  const scalar_t delayed = (n >= delay_samples) ? input[idx - delay_samples] : scalar_t(0);
  output[idx] = xn + coeff * delayed;
}

// ============================================================================
// Compressor (decoupled peak / RMS detector)
// ============================================================================

template <typename scalar_t, bool IsRMS>
__device__ void compressor_impl(
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ state,
    scalar_t threshold_db,
    scalar_t slope_comp,
    scalar_t knee_db,
    scalar_t half_knee,
    scalar_t inv_two_knee,
    scalar_t thr_knee_lo_lin,
    scalar_t makeup_db,
    scalar_t makeup_lin,
    scalar_t attack_coeff,
    scalar_t one_minus_attack,
    scalar_t release_coeff,
    scalar_t rms_coeff,
    scalar_t one_minus_rms,
    int64_t C,
    int64_t T) {
  const int64_t channel = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (channel >= C) return;

  const scalar_t* in_c = input + channel * T;
  scalar_t* out_c = output + channel * T;

  constexpr scalar_t eps = static_cast<scalar_t>(1e-12);
  constexpr scalar_t k20Log10_2 = static_cast<scalar_t>(6.02059991327962390427);
  constexpr scalar_t kLog2_10_Div20 = static_cast<scalar_t>(0.16609640474436811739);

  scalar_t y1 = state[channel * 3 + 0];
  scalar_t yL = state[channel * 3 + 1];
  scalar_t ms = state[channel * 3 + 2];

  for (int64_t n = 0; n < T; ++n) {
    const scalar_t xn = in_c[n];

    scalar_t rect;
    if constexpr (IsRMS) {
      ms = rms_coeff * ms + one_minus_rms * xn * xn;
      rect = sqrt(fmax(ms, scalar_t(0)));
    } else {
      rect = fabs(xn);
    }

    y1 = fmax(rect, release_coeff * y1);
    yL = attack_coeff * yL + one_minus_attack * y1;

    if (yL <= thr_knee_lo_lin) {
      out_c[n] = makeup_lin * xn;
      continue;
    }

    const scalar_t L = k20Log10_2 * log2(fmax(yL, eps));
    const scalar_t over = L - threshold_db;
    scalar_t gr_db;
    if (knee_db > scalar_t(0) && over <= half_knee) {
      const scalar_t t = over + half_knee;
      gr_db = slope_comp * t * t * inv_two_knee;
    } else {
      gr_db = slope_comp * over;
    }

    const scalar_t g = exp2((gr_db + makeup_db) * kLog2_10_Div20);
    out_c[n] = g * xn;
  }

  state[channel * 3 + 0] = y1;
  state[channel * 3 + 1] = yL;
  state[channel * 3 + 2] = ms;
}

// ============================================================================
// Expander / Gate (decoupled peak / RMS detector)
// ============================================================================

template <typename scalar_t, bool IsRMS>
__device__ void expander_impl(
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ state,
    scalar_t threshold_db,
    scalar_t slope,
    scalar_t knee_db,
    scalar_t half_knee,
    scalar_t inv_two_knee,
    scalar_t thr_knee_hi_lin,
    scalar_t floor_db,
    scalar_t attack_coeff,
    scalar_t one_minus_attack,
    scalar_t release_coeff,
    scalar_t rms_coeff,
    scalar_t one_minus_rms,
    int64_t C,
    int64_t T) {
  const int64_t channel = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (channel >= C) return;

  const scalar_t* in_c = input + channel * T;
  scalar_t* out_c = output + channel * T;

  constexpr scalar_t eps = static_cast<scalar_t>(1e-12);
  constexpr scalar_t k20Log10_2 = static_cast<scalar_t>(6.02059991327962390427);
  constexpr scalar_t kLog2_10_Div20 = static_cast<scalar_t>(0.16609640474436811739);

  scalar_t y1 = state[channel * 3 + 0];
  scalar_t yL = state[channel * 3 + 1];
  scalar_t ms = state[channel * 3 + 2];

  for (int64_t n = 0; n < T; ++n) {
    const scalar_t xn = in_c[n];

    scalar_t rect;
    if constexpr (IsRMS) {
      ms = rms_coeff * ms + one_minus_rms * xn * xn;
      rect = sqrt(fmax(ms, scalar_t(0)));
    } else {
      rect = fabs(xn);
    }

    y1 = fmax(rect, release_coeff * y1);
    yL = attack_coeff * yL + one_minus_attack * y1;

    if (yL >= thr_knee_hi_lin) {
      out_c[n] = xn;
      continue;
    }

    const scalar_t L = k20Log10_2 * log2(fmax(yL, eps));
    const scalar_t over = L - threshold_db;
    scalar_t gdb;
    if (knee_db > scalar_t(0) && over >= -half_knee) {
      const scalar_t t = over - half_knee;
      gdb = -slope * t * t * inv_two_knee;
    } else {
      gdb = slope * over;
    }
    gdb = fmax(gdb, floor_db);

    const scalar_t g = exp2(gdb * kLog2_10_Div20);
    out_c[n] = g * xn;
  }

  state[channel * 3 + 0] = y1;
  state[channel * 3 + 1] = yL;
  state[channel * 3 + 2] = ms;
}

// ============================================================================
// Brick-wall look-ahead limiter
// ============================================================================

template <typename scalar_t>
__device__ void limiter_impl(
    const scalar_t* __restrict__ input,
    const scalar_t* __restrict__ peak_env,
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ state,
    scalar_t threshold_lin,
    scalar_t attack_coeff,
    scalar_t release_coeff,
    int64_t C,
    int64_t T) {
  const int64_t channel = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (channel >= C) return;

  const scalar_t* in_c = input + channel * T;
  const scalar_t* peak_c = peak_env + channel * T;
  scalar_t* out_c = output + channel * T;

  constexpr scalar_t eps = static_cast<scalar_t>(1e-12);
  constexpr scalar_t one = static_cast<scalar_t>(1);
  const scalar_t one_minus_attack = one - attack_coeff;
  const scalar_t one_minus_release = one - release_coeff;

  scalar_t g = state[channel];
  for (int64_t n = 0; n < T; ++n) {
    const scalar_t gr = fmin(one, threshold_lin / fmax(peak_c[n], eps));
    if (gr < g) {
      g = attack_coeff * g + one_minus_attack * gr;
    } else {
      g = release_coeff * g + one_minus_release * gr;
    }
    const scalar_t clamp = threshold_lin / fmax(fabs(in_c[n]), eps);
    const scalar_t g_out = fmin(g, clamp);
    out_c[n] = g_out * in_c[n];
  }
  state[channel] = g;
}

// ============================================================================
// Freeverb-style reverb (8 parallel LP-damped combs + 4 series allpasses)
// ============================================================================

constexpr int kReverbNumCombs = 8;
constexpr int kReverbNumAllpass = 4;

struct ReverbDims {
  int32_t comb_len[kReverbNumCombs];
  int32_t comb_off[kReverbNumCombs];
  int32_t ap_len[kReverbNumAllpass];
  int32_t ap_off[kReverbNumAllpass];
  int32_t comb_total;
  int32_t total;
};

static_assert(sizeof(ReverbDims) == 104, "ReverbDims must be 104 bytes");
static_assert(alignof(ReverbDims) == 4, "ReverbDims must be 4-byte aligned");

template <typename scalar_t>
__device__ void reverb_impl(
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ scratch,
    scalar_t* __restrict__ fstore_g,
    int32_t* __restrict__ idx_g,
    int64_t C,
    int64_t T,
    ReverbDims dims,
    scalar_t feedback,
    scalar_t damp,
    scalar_t input_gain,
    scalar_t allpass_fb,
    scalar_t wet,
    scalar_t dry) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= C) return;

  const scalar_t one_minus_damp = static_cast<scalar_t>(1) - damp;
  const scalar_t* in_c = input + c * T;
  scalar_t* out_c = output + c * T;
  scalar_t* buf = scratch + c * static_cast<int64_t>(dims.total);

  scalar_t fstore[kReverbNumCombs];
  int32_t cidx[kReverbNumCombs];
  int32_t aidx[kReverbNumAllpass];
  scalar_t* fs_c = fstore_g + c * kReverbNumCombs;
  int32_t* idx_c = idx_g + c * (kReverbNumCombs + kReverbNumAllpass);
#pragma unroll
  for (int i = 0; i < kReverbNumCombs; ++i) {
    fstore[i] = fs_c[i];
    int32_t p = idx_c[i];
    cidx[i] = (p >= 0 && p < dims.comb_len[i]) ? p : 0;
  }
#pragma unroll
  for (int j = 0; j < kReverbNumAllpass; ++j) {
    int32_t p = idx_c[kReverbNumCombs + j];
    aidx[j] = (p >= 0 && p < dims.ap_len[j]) ? p : 0;
  }

  for (int64_t n = 0; n < T; ++n) {
    const scalar_t xn = in_c[n];
    const scalar_t inp = xn * input_gain;
    scalar_t acc = 0;

#pragma unroll
    for (int i = 0; i < kReverbNumCombs; ++i) {
      scalar_t* cb = buf + dims.comb_off[i];
      const scalar_t bo = cb[cidx[i]];
      fstore[i] = bo * one_minus_damp + fstore[i] * damp;
      cb[cidx[i]] = inp + fstore[i] * feedback;
      if (++cidx[i] >= dims.comb_len[i]) cidx[i] = 0;
      acc += bo;
    }
#pragma unroll
    for (int j = 0; j < kReverbNumAllpass; ++j) {
      scalar_t* ab = buf + dims.comb_total + dims.ap_off[j];
      const scalar_t bo = ab[aidx[j]];
      ab[aidx[j]] = acc + bo * allpass_fb;
      acc = bo - acc;
      if (++aidx[j] >= dims.ap_len[j]) aidx[j] = 0;
    }
    out_c[n] = xn * dry + acc * wet;
  }

#pragma unroll
  for (int i = 0; i < kReverbNumCombs; ++i) {
    fs_c[i] = fstore[i];
    idx_c[i] = cidx[i];
  }
#pragma unroll
  for (int j = 0; j < kReverbNumAllpass; ++j) {
    idx_c[kReverbNumCombs + j] = aidx[j];
  }
}

}  // namespace

// ============================================================================
// Extern "C" entry points (18 kernels: f32 + f64)
// ============================================================================

extern "C" {

__global__ void fused_sos_sequential_f32(
    const float* x, const float* sos_dev, float* state, float* y,
    int64_t K, int64_t C, int64_t T) {
  fused_sos_sequential_impl<float>(x, sos_dev, state, y, K, C, T);
}

__global__ void fused_sos_sequential_f64(
    const double* x, const double* sos_dev, double* state, double* y,
    int64_t K, int64_t C, int64_t T) {
  fused_sos_sequential_impl<double>(x, sos_dev, state, y, K, C, T);
}

__global__ void fused_scan_df2t_f32(
    const float* x, const float* state_in,
    float b0, float c1, float c2, float a1, float a2,
    float* y, float* next_state,
    int32_t* status, float* aggregate, float* prefix, int32_t* tile_counter,
    int32_t epoch, int64_t T, int64_t num_blocks) {
  fused_scan_df2t_impl<float>(
      x, state_in, b0, c1, c2, a1, a2, y, next_state,
      status, aggregate, prefix, tile_counter, epoch, T, num_blocks);
}

__global__ void fused_scan_df2t_f64(
    const double* x, const double* state_in,
    double b0, double c1, double c2, double a1, double a2,
    double* y, double* next_state,
    int32_t* status, double* aggregate, double* prefix, int32_t* tile_counter,
    int32_t epoch, int64_t T, int64_t num_blocks) {
  fused_scan_df2t_impl<double>(
      x, state_in, b0, c1, c2, a1, a2, y, next_state,
      status, aggregate, prefix, tile_counter, epoch, T, num_blocks);
}

__global__ void oracle_phase1_df2t_f32(
    const float* x, float* y, float* block_agg,
    const float* state_in, float* next_state,
    float b0, float c1, float c2, float a1, float a2,
    int64_t T, int64_t num_blocks) {
  oracle_phase1_df2t_impl<float>(
      x, y, block_agg, state_in, next_state, b0, c1, c2, a1, a2, T, num_blocks);
}

__global__ void oracle_phase1_df2t_f64(
    const double* x, double* y, double* block_agg,
    const double* state_in, double* next_state,
    double b0, double c1, double c2, double a1, double a2,
    int64_t T, int64_t num_blocks) {
  oracle_phase1_df2t_impl<double>(
      x, y, block_agg, state_in, next_state, b0, c1, c2, a1, a2, T, num_blocks);
}

__global__ void oracle_phase2_df2t_f32(
    float* block_agg, int64_t C, int64_t num_blocks) {
  oracle_phase2_df2t_impl<float>(block_agg, C, num_blocks);
}

__global__ void oracle_phase2_df2t_f64(
    double* block_agg, int64_t C, int64_t num_blocks) {
  oracle_phase2_df2t_impl<double>(block_agg, C, num_blocks);
}

__global__ void oracle_phase3_df2t_f32(
    const float* x, float* y, const float* block_agg,
    const float* state_in, float* next_state,
    float b0, float c1, float c2, float a1, float a2,
    int64_t T, int64_t num_blocks) {
  oracle_phase3_df2t_impl<float>(
      x, y, block_agg, state_in, next_state, b0, c1, c2, a1, a2, T, num_blocks);
}

__global__ void oracle_phase3_df2t_f64(
    const double* x, double* y, const double* block_agg,
    const double* state_in, double* next_state,
    double b0, double c1, double c2, double a1, double a2,
    int64_t T, int64_t num_blocks) {
  oracle_phase3_df2t_impl<double>(
      x, y, block_agg, state_in, next_state, b0, c1, c2, a1, a2, T, num_blocks);
}

__global__ void delay_line_f32(
    const float* input, float* output, int64_t delay_samples, float coeff, int64_t T) {
  delay_line_impl<float>(input, output, delay_samples, coeff, T);
}

__global__ void delay_line_f64(
    const double* input, double* output, int64_t delay_samples, double coeff, int64_t T) {
  delay_line_impl<double>(input, output, delay_samples, coeff, T);
}

__global__ void compressor_peak_f32(
    const float* input, float* output, float* state,
    float threshold_db, float slope_comp, float knee_db, float half_knee,
    float inv_two_knee, float thr_knee_lo_lin, float makeup_db, float makeup_lin,
    float attack_coeff, float one_minus_attack, float release_coeff,
    float rms_coeff, float one_minus_rms, int64_t C, int64_t T) {
  compressor_impl<float, false>(
      input, output, state, threshold_db, slope_comp, knee_db, half_knee,
      inv_two_knee, thr_knee_lo_lin, makeup_db, makeup_lin,
      attack_coeff, one_minus_attack, release_coeff, rms_coeff, one_minus_rms, C, T);
}

__global__ void compressor_rms_f32(
    const float* input, float* output, float* state,
    float threshold_db, float slope_comp, float knee_db, float half_knee,
    float inv_two_knee, float thr_knee_lo_lin, float makeup_db, float makeup_lin,
    float attack_coeff, float one_minus_attack, float release_coeff,
    float rms_coeff, float one_minus_rms, int64_t C, int64_t T) {
  compressor_impl<float, true>(
      input, output, state, threshold_db, slope_comp, knee_db, half_knee,
      inv_two_knee, thr_knee_lo_lin, makeup_db, makeup_lin,
      attack_coeff, one_minus_attack, release_coeff, rms_coeff, one_minus_rms, C, T);
}

__global__ void compressor_peak_f64(
    const double* input, double* output, double* state,
    double threshold_db, double slope_comp, double knee_db, double half_knee,
    double inv_two_knee, double thr_knee_lo_lin, double makeup_db, double makeup_lin,
    double attack_coeff, double one_minus_attack, double release_coeff,
    double rms_coeff, double one_minus_rms, int64_t C, int64_t T) {
  compressor_impl<double, false>(
      input, output, state, threshold_db, slope_comp, knee_db, half_knee,
      inv_two_knee, thr_knee_lo_lin, makeup_db, makeup_lin,
      attack_coeff, one_minus_attack, release_coeff, rms_coeff, one_minus_rms, C, T);
}

__global__ void compressor_rms_f64(
    const double* input, double* output, double* state,
    double threshold_db, double slope_comp, double knee_db, double half_knee,
    double inv_two_knee, double thr_knee_lo_lin, double makeup_db, double makeup_lin,
    double attack_coeff, double one_minus_attack, double release_coeff,
    double rms_coeff, double one_minus_rms, int64_t C, int64_t T) {
  compressor_impl<double, true>(
      input, output, state, threshold_db, slope_comp, knee_db, half_knee,
      inv_two_knee, thr_knee_lo_lin, makeup_db, makeup_lin,
      attack_coeff, one_minus_attack, release_coeff, rms_coeff, one_minus_rms, C, T);
}

__global__ void expander_peak_f32(
    const float* input, float* output, float* state,
    float threshold_db, float slope, float knee_db, float half_knee,
    float inv_two_knee, float thr_knee_hi_lin, float floor_db,
    float attack_coeff, float one_minus_attack, float release_coeff,
    float rms_coeff, float one_minus_rms, int64_t C, int64_t T) {
  expander_impl<float, false>(
      input, output, state, threshold_db, slope, knee_db, half_knee,
      inv_two_knee, thr_knee_hi_lin, floor_db,
      attack_coeff, one_minus_attack, release_coeff, rms_coeff, one_minus_rms, C, T);
}

__global__ void expander_rms_f32(
    const float* input, float* output, float* state,
    float threshold_db, float slope, float knee_db, float half_knee,
    float inv_two_knee, float thr_knee_hi_lin, float floor_db,
    float attack_coeff, float one_minus_attack, float release_coeff,
    float rms_coeff, float one_minus_rms, int64_t C, int64_t T) {
  expander_impl<float, true>(
      input, output, state, threshold_db, slope, knee_db, half_knee,
      inv_two_knee, thr_knee_hi_lin, floor_db,
      attack_coeff, one_minus_attack, release_coeff, rms_coeff, one_minus_rms, C, T);
}

__global__ void expander_peak_f64(
    const double* input, double* output, double* state,
    double threshold_db, double slope, double knee_db, double half_knee,
    double inv_two_knee, double thr_knee_hi_lin, double floor_db,
    double attack_coeff, double one_minus_attack, double release_coeff,
    double rms_coeff, double one_minus_rms, int64_t C, int64_t T) {
  expander_impl<double, false>(
      input, output, state, threshold_db, slope, knee_db, half_knee,
      inv_two_knee, thr_knee_hi_lin, floor_db,
      attack_coeff, one_minus_attack, release_coeff, rms_coeff, one_minus_rms, C, T);
}

__global__ void expander_rms_f64(
    const double* input, double* output, double* state,
    double threshold_db, double slope, double knee_db, double half_knee,
    double inv_two_knee, double thr_knee_hi_lin, double floor_db,
    double attack_coeff, double one_minus_attack, double release_coeff,
    double rms_coeff, double one_minus_rms, int64_t C, int64_t T) {
  expander_impl<double, true>(
      input, output, state, threshold_db, slope, knee_db, half_knee,
      inv_two_knee, thr_knee_hi_lin, floor_db,
      attack_coeff, one_minus_attack, release_coeff, rms_coeff, one_minus_rms, C, T);
}

__global__ void limiter_f32(
    const float* input, const float* peak_env, float* output, float* state,
    float threshold_lin, float attack_coeff, float release_coeff,
    int64_t C, int64_t T) {
  limiter_impl<float>(
      input, peak_env, output, state, threshold_lin, attack_coeff, release_coeff, C, T);
}

__global__ void limiter_f64(
    const double* input, const double* peak_env, double* output, double* state,
    double threshold_lin, double attack_coeff, double release_coeff,
    int64_t C, int64_t T) {
  limiter_impl<double>(
      input, peak_env, output, state, threshold_lin, attack_coeff, release_coeff, C, T);
}

__global__ void reverb_f32(
    const float* input, float* output, float* scratch, float* fstore_g, int32_t* idx_g,
    int64_t C, int64_t T, ReverbDims dims,
    float feedback, float damp, float input_gain, float allpass_fb, float wet, float dry) {
  reverb_impl<float>(
      input, output, scratch, fstore_g, idx_g, C, T, dims,
      feedback, damp, input_gain, allpass_fb, wet, dry);
}

__global__ void reverb_f64(
    const double* input, double* output, double* scratch, double* fstore_g, int32_t* idx_g,
    int64_t C, int64_t T, ReverbDims dims,
    double feedback, double damp, double input_gain, double allpass_fb, double wet, double dry) {
  reverb_impl<double>(
      input, output, scratch, fstore_g, idx_g, C, T, dims,
      feedback, damp, input_gain, allpass_fb, wet, dry);
}

}  // extern "C"
