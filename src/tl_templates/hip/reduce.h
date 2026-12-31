#pragma once

#include "common.h"

namespace tl {

struct SumOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x + y;
  }
};

struct MaxOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return tl::max(x, y);
  }
};

struct MinOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return tl::min(x, y);
  }
};

struct BitAndOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x & y;
  }
};

struct BitOrOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x | y;
  }
};

struct BitXorOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x ^ y;
  }
};

template <class Reducer, int Threads, bool UseAbs, bool NeedAccumulate>
struct SharedReduceWarp {
  template <typename T>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int total_dest, int reduce_extent, int tail,
                            T init_value) {
    if (total_dest <= 0 || reduce_extent <= 0)
      return;
    const int kWarpSize = __builtin_amdgcn_wavefrontsize();
    if (Threads % kWarpSize != 0)
      return;
    const int tid = threadIdx.x;
    const int warp_id = tid / kWarpSize;
    const int lane = tid % kWarpSize;
    const int num_warps = Threads / kWarpSize;

    for (int dest_idx = warp_id; dest_idx < total_dest; dest_idx += num_warps) {
      const int prefix = tail == 1 ? dest_idx : dest_idx / tail;
      const int suffix = tail == 1 ? 0 : dest_idx % tail;
      const int src_base = (prefix * reduce_extent) * tail + suffix;
      const int dst_index = prefix * tail + suffix;

      T partial = init_value;
      for (int rv = lane; rv < reduce_extent; rv += kWarpSize) {
        T val = src[src_base + rv * tail];
        if (UseAbs) {
          val = val < T(0) ? -val : val;
        }
        partial = Reducer()(partial, val);
      }

      for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        T other = tl::shfl_down(partial, offset, kWarpSize);
        partial = Reducer()(partial, other);
      }

      if (lane == 0) {
        if (NeedAccumulate) {
          partial = Reducer()(dst[dst_index], partial);
        }
        dst[dst_index] = partial;
      }
    }
  }
};

namespace detail {

template <int kWarpSize, class Reducer, int threads, int scale,
          int thread_offset, int batch_size, int workspace_stride>
struct AllReduceImpl {
  static constexpr int kInWarpScale = scale < kWarpSize ? scale : kWarpSize;
  static constexpr int kCrossScale = scale < kWarpSize ? kWarpSize : scale;
  static constexpr int kCrossRadix =
      threads > kCrossScale ? (threads / kCrossScale) : 1;
  static constexpr int kInWarpLanes = kWarpSize / kInWarpScale;
  static constexpr int kMergeLanes =
      kCrossRadix < kInWarpLanes ? kCrossRadix : kInWarpLanes;
  static constexpr int kItemsPerLane =
      kCrossRadix > kMergeLanes ? (kCrossRadix / kMergeLanes) : 1;

  using InWarp = AllReduceImpl<kWarpSize, Reducer, kWarpSize, kInWarpScale,
                               thread_offset, batch_size, workspace_stride>;
  using CrossWarpInLane =
      AllReduceImpl<kWarpSize, Reducer, kMergeLanes * kInWarpScale,
                    kInWarpScale, thread_offset, batch_size, workspace_stride>;
  using Next = AllReduceImpl<kWarpSize, Reducer, threads / 2, scale,
                             thread_offset, batch_size, workspace_stride>;

  template <typename T> static TL_DEVICE T Run(T x, T *red_buf = nullptr) {
    if constexpr (threads == scale) {
      return x;
    } else if constexpr (threads > kWarpSize) {
      const int rel_tid = threadIdx.x - thread_offset;
      __syncthreads();
      if constexpr (scale < kWarpSize) {
        x = InWarp::Run(x);
        red_buf[rel_tid] = x;
        __syncthreads();
        const int lane_in_group = (rel_tid & (kWarpSize - 1)) / kInWarpScale;
        const int warp_base =
            (lane_in_group & (kMergeLanes - 1)) * kItemsPerLane;
        const int group_base = rel_tid & ~(threads - kCrossScale);
        const int smem_base = group_base + warp_base * kCrossScale;
        T acc = red_buf[smem_base];
#pragma unroll 4
        for (int k = 1; k < kItemsPerLane; ++k) {
          acc = Reducer()(acc, red_buf[smem_base + k * kCrossScale]);
        }
        return CrossWarpInLane::Run(acc);
      } else {
        red_buf[rel_tid] = x;
        __syncthreads();
        const int base = rel_tid & ~(threads - kCrossScale);
        T acc = red_buf[base];
#pragma unroll 4
        for (int k = 1; k < kCrossRadix; ++k) {
          acc = Reducer()(acc, red_buf[base + k * kCrossScale]);
        }
        return acc;
      }
    } else {
      constexpr int kOffset = threads / 2;
      x = Reducer()(x, tl::shfl_xor(x, kOffset));
      if constexpr (kOffset == scale) {
        return x;
      } else {
        return Next::Run(x, red_buf);
      }
    }
  }

  template <typename T>
  static TL_DEVICE void RunBatch(T *x, T *red_buf = nullptr) {
    if constexpr (threads == scale) {
      return;
    } else if constexpr (threads > kWarpSize) {
      const int rel_tid = threadIdx.x - thread_offset;
      __syncthreads();
      if constexpr (scale < kWarpSize) {
        InWarp::RunBatch(x);
#pragma unroll
        for (int i = 0; i < batch_size; i++) {
          red_buf[rel_tid + i * workspace_stride] = x[i];
        }
        __syncthreads();
        const int lane_in_group = (rel_tid & (kWarpSize - 1)) / kInWarpScale;
        const int warp_base =
            (lane_in_group & (kMergeLanes - 1)) * kItemsPerLane;
        const int group_base = rel_tid & ~(threads - kCrossScale);
        const int smem_base = group_base + warp_base * kCrossScale;
#pragma unroll
        for (int i = 0; i < batch_size; i++) {
          T acc = red_buf[smem_base + i * workspace_stride];
#pragma unroll 4
          for (int k = 1; k < kItemsPerLane; ++k) {
            acc = Reducer()(
                acc,
                red_buf[smem_base + k * kCrossScale + i * workspace_stride]);
          }
          x[i] = acc;
        }
        CrossWarpInLane::RunBatch(x);
      } else {
#pragma unroll
        for (int i = 0; i < batch_size; i++) {
          red_buf[rel_tid + i * workspace_stride] = x[i];
        }
        __syncthreads();
        const int base = rel_tid & ~(threads - kCrossScale);
#pragma unroll
        for (int i = 0; i < batch_size; i++) {
          T acc = red_buf[base + i * workspace_stride];
#pragma unroll 4
          for (int k = 1; k < kCrossRadix; ++k) {
            acc = Reducer()(
                acc, red_buf[base + k * kCrossScale + i * workspace_stride]);
          }
          x[i] = acc;
        }
      }
    } else {
      constexpr int kOffset = threads / 2;
#pragma unroll
      for (int i = 0; i < batch_size; i++) {
        x[i] = Reducer()(x[i], tl::shfl_xor(x[i], kOffset));
      }
      if constexpr (kOffset == scale) {
        return;
      } else {
        Next::RunBatch(x, red_buf);
      }
    }
  }
};

} // namespace detail

template <class Reducer, int threads, int scale, int thread_offset = 0,
          int batch_size = 1, int workspace_stride = 0>
struct AllReduce {
  static_assert(threads > 0, "tl::AllReduce threads must be positive");
  static_assert(scale > 0, "tl::AllReduce scale must be positive");
  static_assert(threads % scale == 0,
                "tl::AllReduce threads must be divisible by scale");
  static_assert(((threads / scale) & (threads / scale - 1)) == 0,
                "AllReduce reduce width (threads / scale) must be a power of "
                "two");
  static_assert((scale & (scale - 1)) == 0,
                "AllReduce scale (thread stride between reduce participants) "
                "must be a power of two");

  // Scalar interface (backward-compatible).
  template <typename T> static TL_DEVICE T run(T x, T *red_buf = nullptr) {
    if (__builtin_amdgcn_wavefrontsize() == 32) {
      return detail::AllReduceImpl<32, Reducer, threads, scale, thread_offset,
                                   batch_size, workspace_stride>::Run(x,
                                                                      red_buf);
    }
    return detail::AllReduceImpl<64, Reducer, threads, scale, thread_offset,
                                 batch_size, workspace_stride>::Run(x, red_buf);
  }

  // Batch interface (named run_batch to avoid overload-resolution ambiguity).
  template <typename T>
  static TL_DEVICE void run_batch(T *x, T *red_buf = nullptr) {
    if (__builtin_amdgcn_wavefrontsize() == 32) {
      detail::AllReduceImpl<32, Reducer, threads, scale, thread_offset,
                            batch_size, workspace_stride>::RunBatch(x, red_buf);
    } else {
      detail::AllReduceImpl<64, Reducer, threads, scale, thread_offset,
                            batch_size, workspace_stride>::RunBatch(x, red_buf);
    }
  }
};

template <typename T, typename ReduceOp>
TL_DEVICE T warp_reduce(T value, ReduceOp op) {
  // 5-step butterfly reduction with width=32, matching CUDA's 32-lane warp
  // semantics on CDNA (wave64) and RDNA (wave32) targets.
  //
  // On CDNA (wave64, 64-lane wavefronts) with threads=32 per block:
  //   Only lanes 0-31 are active; lanes 32-63 hold uninitialised VGPRs.
  //   The old step `__shfl_xor(value, 32)` without a width argument read
  //   from those uninitialised lanes, producing NaN or garbage.
  //   width=32 confines every shuffle to the [0,31] group, preventing this.
  //
  // On CDNA with threads=64 (one full wave64):
  //   width=32 splits the wavefront into two independent 32-lane groups.
  //   Lane 0 of each group holds the group partial sum, which is exactly what
  //   kernels that assume logical warp_size=32 expect for their inter-warp
  //   shared-memory reductions.
  //
  // On RDNA (wave32, 32-lane wavefronts):
  //   width=32 equals the wavefront size, so behaviour is identical to
  //   omitting the width argument.
  //
  // Note: this intentionally preserves 32-lane logical-warp semantics for
  // backward compatibility.  Full wave64 utilisation (6-step, width=64) would
  // require restructuring inter-warp shared-memory communication in all
  // kernels and is deferred to a separate optimisation pass.
  value = op(value, __shfl_xor(value, 16, 32));
  value = op(value, __shfl_xor(value, 8, 32));
  value = op(value, __shfl_xor(value, 4, 32));
  value = op(value, __shfl_xor(value, 2, 32));
  value = op(value, __shfl_xor(value, 1, 32));
  return value;
}

template <typename T> TL_DEVICE T warp_reduce_sum(T value) {
  return warp_reduce<T>(value, SumOp());
}

template <typename T> TL_DEVICE T warp_reduce_max(T value) {
  return warp_reduce<T>(value, MaxOp());
}

template <typename T> TL_DEVICE T warp_reduce_min(T value) {
  return warp_reduce<T>(value, MinOp());
}

template <typename T> TL_DEVICE T warp_reduce_bitand(T value) {
  return warp_reduce<T>(value, BitAndOp());
}

template <typename T> TL_DEVICE T warp_reduce_bitor(T value) {
  return warp_reduce<T>(value, BitOrOp());
}

} // namespace tl
