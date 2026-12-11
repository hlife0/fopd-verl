#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/arch/barrier.h"
#include "cutlass/arch/reg_reconfig.h"
#include "cute/tensor.hpp"
#include "cute/arch/cluster_sm90.hpp"
#include "cute/arch/copy_sm90_tma.hpp"
#include "cute/arch/mma_sm90_gmma.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/atom/copy_traits_sm90_tma.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <vector>

namespace fopd_p1 {

using namespace cute;

constexpr int kMaxTopK = 64;
constexpr int kHalfBM = 64;
constexpr int kBM = 128;              // 2 Cooperative Consumer WarpGroups x 64 rows
constexpr int kBN = 128;              // Small L2 working set (26 MiB < 50 MiB L2) + allows kStages = 5!
constexpr int kBK = 64;
constexpr int kStages = 5;            // 5-stage TMA + 2-in-flight async WGMMA pipeline (hides full TMA latency!)
constexpr int kConsumerThreads = 256; // 2 Consumer WarpGroups (8 warps, 232 regs/thread via setmaxnreg)
constexpr int kCtaThreads = 384;      // + 1 Dedicated TMA Producer WarpGroup (40 regs/thread via setmaxnreg)

struct ValId {
    float val;
    int32_t id;
};

__device__ __forceinline__ bool better_pair(ValId a, ValId b) {
    return (a.val > b.val) || (a.val == b.val && a.id < b.id);
}

__device__ __forceinline__ bool is_token_valid(
    int32_t vid,
    int32_t effective_vocab_size,
    const uint32_t* __restrict__ banned_bitmask
) {
    if (vid < 0 || vid >= effective_vocab_size) {
        return false;
    }
    if (banned_bitmask != nullptr) {
        uint32_t word = banned_bitmask[vid >> 5];
        if ((word >> (vid & 31)) & 1u) {
            return false;
        }
    }
    return true;
}

// Sort 64 ValId elements descending across 32 lanes of a warp:
// lane l holds e0 at index (2*l) and e1 at index (2*l + 1). Zero shared memory, zero barriers.
__device__ __forceinline__ void warp_bitonic_sort_64_desc(ValId& e0, ValId& e1, int lane) {
    const int i0 = lane << 1;
    #pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (j == 1) {
                bool dir_desc = ((i0 & k) == 0);
                if (better_pair(e0, e1) != dir_desc) {
                    ValId tmp = e0;
                    e0 = e1;
                    e1 = tmp;
                }
            } else {
                const int lane_delta = j >> 1;
                ValId o0, o1;
                o0.val = __shfl_xor_sync(0xffffffffu, e0.val, lane_delta);
                o0.id  = __shfl_xor_sync(0xffffffffu, e0.id,  lane_delta);
                o1.val = __shfl_xor_sync(0xffffffffu, e1.val, lane_delta);
                o1.id  = __shfl_xor_sync(0xffffffffu, e1.id,  lane_delta);
                const bool is_lower = ((lane & lane_delta) == 0);
                const bool dir_desc = ((i0 & k) == 0);
                const bool keep_better = (is_lower == dir_desc);
                e0 = keep_better ? (better_pair(e0, o0) ? e0 : o0) : (better_pair(e0, o0) ? o0 : e0);
                e1 = keep_better ? (better_pair(e1, o1) ? e1 : o1) : (better_pair(e1, o1) ? o1 : e1);
            }
        }
    }
}

// Merge two already-descending 64-element warp arrays A (a0, a1) and B (b0, b1) into top-64 descending in (a0, a1).
__device__ __forceinline__ void warp_bitonic_merge_top64(ValId& a0, ValId& a1, ValId b0, ValId b1, int lane) {
    // Reverse B across warp: lane (31 - lane) == (lane ^ 31); its b1 is B[63 - 2*lane], its b0 is B[63 - (2*lane+1)]
    ValId rev_b0, rev_b1;
    rev_b0.val = __shfl_xor_sync(0xffffffffu, b1.val, 31);
    rev_b0.id  = __shfl_xor_sync(0xffffffffu, b1.id,  31);
    rev_b1.val = __shfl_xor_sync(0xffffffffu, b0.val, 31);
    rev_b1.id  = __shfl_xor_sync(0xffffffffu, b0.id,  31);

    a0 = better_pair(a0, rev_b0) ? a0 : rev_b0;
    a1 = better_pair(a1, rev_b1) ? a1 : rev_b1;

    // Bitonic merge pass for k = 64 (dir_desc is unconditionally true since i0 < 64)
    #pragma unroll
    for (int j = 32; j > 0; j >>= 1) {
        if (j == 1) {
            if (!better_pair(a0, a1)) {
                ValId tmp = a0;
                a0 = a1;
                a1 = tmp;
            }
        } else {
            const int lane_delta = j >> 1;
            ValId o0, o1;
            o0.val = __shfl_xor_sync(0xffffffffu, a0.val, lane_delta);
            o0.id  = __shfl_xor_sync(0xffffffffu, a0.id,  lane_delta);
            o1.val = __shfl_xor_sync(0xffffffffu, a1.val, lane_delta);
            o1.id  = __shfl_xor_sync(0xffffffffu, a1.id,  lane_delta);
            const bool keep_better = ((lane & lane_delta) == 0);
            a0 = keep_better ? (better_pair(a0, o0) ? a0 : o0) : (better_pair(a0, o0) ? o0 : a0);
            a1 = keep_better ? (better_pair(a1, o1) ? a1 : o1) : (better_pair(a1, o1) ? o1 : a1);
        }
    }
}

// SM90 CuTe types for [BM=128 (2x64), BN=256, BK=64] K-major BF16 TMA (+ 4x1x1 Multicast) + WGMMA
using ElementBF16 = cutlass::bfloat16_t;
using SmemLayoutAtom = cute::GMMA::Layout_K_SW128_Atom<ElementBF16>;
using SmemLayoutHalfA = decltype(tile_to_shape(
    SmemLayoutAtom{},
    make_shape(Int<kHalfBM>{}, Int<kBK>{}, Int<kStages>{}),
    Step<_1, _2, _3>{}
));
using SmemLayoutB = decltype(tile_to_shape(
    SmemLayoutAtom{},
    make_shape(Int<kBN>{}, Int<kBK>{}, Int<kStages>{}),
    Step<_1, _2, _3>{}
));
using TiledMma = decltype(make_tiled_mma(
    cute::SM90_64x128x16_F32BF16BF16_SS<cute::GMMA::Major::K, cute::GMMA::Major::K>{}
));
using StrideMK = cute::Stride<int64_t, Int<1>>;

struct SuperChunkSharedStorage {
    cute::array_aligned<ElementBF16, cute::cosize_v<SmemLayoutHalfA>, 128> smem_A0; // 40 KiB (64x64x5)
    cute::array_aligned<ElementBF16, cute::cosize_v<SmemLayoutHalfA>, 128> smem_A1; // 40 KiB (64x64x5)
    cute::array_aligned<ElementBF16, cute::cosize_v<SmemLayoutB>, 128> smem_B;      // 80 KiB (128x64x5 shared!)
    alignas(128) __nv_bfloat16 sC_wg[2][32][kBN];                                   // 16 KiB (8 KiB private per WarpGroup!)
    alignas(16) __nv_bfloat16 top_val_bf16[kBM][kMaxTopK];                          // 16 KiB (lossless BF16 top-64 values)
    alignas(16) int32_t top_id[kBM][kMaxTopK];                                      // 32 KiB
    float row_max[kBM];
    float row_sum[kBM];
    int64_t row_tgt_id[kBM];
    float row_tgt_val[kBM];
    int32_t s_n_tile[kStages];
    uint8_t row_owns_tgt[kBM];
    alignas(16) cutlass::arch::ClusterTransactionBarrier full_bar[kStages];
    alignas(16) cutlass::arch::ClusterTransactionBarrier empty_bar[kStages];
}; // Total <= 232,448 bytes (H800 227 KiB/SM limit)!
static_assert(sizeof(SuperChunkSharedStorage) <= 232448, "SMEM exceeds H800 227 KiB limit");

__device__ __forceinline__ void wg_bar_sync(int wg_id) {
    uint32_t bar_id = static_cast<uint32_t>(2 + wg_id);
    asm volatile("bar.sync %0, 128;\n" :: "r"(bar_id) : "memory");
}

template <class TmaA, class TmaB>
struct TmaParams {
    TmaA tma_a;
    TmaB tma_b;
    int32_t* work_counters;
    int32_t M;
    int32_t V;
    int32_t H;
    int32_t num_n_tiles;
    int32_t tiles_per_group;
    int32_t num_n_groups;
    int32_t effective_vocab_size;
    int32_t steal_chunk;
};

template <int kClusterM, class TmaParamsT>
__global__ __cluster_dims__(kClusterM, 1, 1) __launch_bounds__(kCtaThreads, 1)
void sm90_fused_lm_head_superchunk_kernel(
    const __grid_constant__ TmaParamsT params,
    const uint32_t* __restrict__ banned_bitmask,
    const int64_t* __restrict__ target_ids,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    float* __restrict__ part_top_vals,
    int32_t* __restrict__ part_top_ids,
    float* __restrict__ target_logits
) {
    extern __shared__ char smem_buf[];
    SuperChunkSharedStorage& smem = *reinterpret_cast<SuperChunkSharedStorage*>(smem_buf);

    const int tid = threadIdx.x;
    const int pid_m = blockIdx.x;   // varies fastest -> 4-CTA cluster along M shares W via TMA Multicast!
    const int pid_ng = blockIdx.y;

    const int m_base = pid_m * kBM;
    const int valid_rows = max(0, min(kBM, params.M - m_base));
    const bool has_half1 = (valid_rows > kHalfBM);
    const int n_tile_start = pid_ng * params.tiles_per_group;
    const int n_tile_end = min(params.num_n_tiles, n_tile_start + params.tiles_per_group);

    // Initialize SMEM accumulators & TMA barriers once per CTA across all 384 threads
    for (int r = tid; r < kBM; r += kCtaThreads) {
        smem.row_max[r] = -INFINITY;
        smem.row_sum[r] = 0.0f;
        int64_t tgt = (r < valid_rows && target_ids != nullptr) ? target_ids[m_base + r] : -1;
        smem.row_tgt_id[r] = tgt;
        smem.row_tgt_val[r] = -INFINITY;
        smem.row_owns_tgt[r] = (pid_ng == 0 && (tgt < 0 || tgt >= params.V)) ? 1u : 0u;
    }
    for (int idx = tid; idx < kBM * kMaxTopK; idx += kCtaThreads) {
        smem.top_val_bf16[idx >> 6][idx & 63] = __float2bfloat16(-65504.0f);
        smem.top_id[idx >> 6][idx & 63] = INT32_MAX;
    }
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < kStages; ++s) {
            smem.full_bar[s].init(1);
            smem.empty_bar[s].init(kConsumerThreads);
        }
        cute::prefetch_tma_descriptor(params.tma_a.get_tma_descriptor());
        cute::prefetch_tma_descriptor(params.tma_b.get_tma_descriptor());
    }
    cutlass::arch::fence_barrier_init();
    if constexpr (kClusterM > 1) {
        cute::cluster_arrive_relaxed();
        cute::cluster_wait();
    }
    __syncthreads();

    const bool use_dyn_steal = (kClusterM == 1) && (params.work_counters != nullptr);

    if (valid_rows > 0 && !use_dyn_steal && n_tile_start >= n_tile_end) {
        for (int r = tid; r < valid_rows; r += kCtaThreads) {
            int64_t slot = static_cast<int64_t>(m_base + r) * params.num_n_groups + pid_ng;
            part_max[slot] = -INFINITY;
            part_sum[slot] = 0.0f;
            if (target_logits != nullptr && smem.row_owns_tgt[r]) {
                target_logits[m_base + r] = smem.row_tgt_val[r];
            }
            for (int j = 0; j < kMaxTopK; ++j) {
                part_top_vals[slot * kMaxTopK + j] = -INFINITY;
                part_top_ids[slot * kMaxTopK + j] = INT32_MAX;
            }
        }
    } else if (valid_rows > 0) {
        const int num_k_tiles = params.H / kBK;
        constexpr uint32_t kTmaTxBytesFull = static_cast<uint32_t>(
            (2 * kHalfBM * kBK + kBN * kBK) * sizeof(ElementBF16)
        );
        constexpr uint32_t kTmaTxBytesHalf0 = static_cast<uint32_t>(
            (kHalfBM * kBK + kBN * kBK) * sizeof(ElementBF16)
        );
        const uint32_t tx_bytes = has_half1 ? kTmaTxBytesFull : kTmaTxBytesHalf0;

        // =========================================================================
        // WarpGroup 2 (tid >= 256): Dedicated TMA Producer (40 regs)
        // =========================================================================
        if (tid >= kConsumerThreads) {
            cutlass::arch::warpgroup_reg_dealloc<40>();
            if (tid == kConsumerThreads) {
                const uint32_t cta_rank = (kClusterM > 1) ? cute::block_rank_in_cluster() : 0u;
                constexpr uint16_t kMcastMask = static_cast<uint16_t>((1u << kClusterM) - 1u);

                Tensor sA0 = make_tensor(make_smem_ptr(smem.smem_A0.data()), SmemLayoutHalfA{});
                Tensor sA1 = make_tensor(make_smem_ptr(smem.smem_A1.data()), SmemLayoutHalfA{});
                Tensor sB  = make_tensor(make_smem_ptr(smem.smem_B.data()),  SmemLayoutB{});
                Tensor mA  = params.tma_a.get_tma_tensor(make_shape(params.M, params.H));
                Tensor mB  = params.tma_b.get_tma_tensor(make_shape(params.V, params.H));

                Tensor gA0 = local_tile(mA, make_shape(Int<kHalfBM>{}, Int<kBK>{}), make_coord(pid_m * 2, _));
                Tensor gA1 = local_tile(mA, make_shape(Int<kHalfBM>{}, Int<kBK>{}), make_coord(pid_m * 2 + 1, _));
                auto cta_tma_a = params.tma_a.get_slice(Int<0>{});
                auto cta_tma_b = params.tma_b.get_slice(cta_rank);
                Tensor tAgA0 = cta_tma_a.partition_S(gA0);
                Tensor tAgA1 = cta_tma_a.partition_S(gA1);
                Tensor tAsA0 = cta_tma_a.partition_D(sA0);
                Tensor tAsA1 = cta_tma_a.partition_D(sA1);
                Tensor tBsB  = cta_tma_b.partition_D(sB);

                int prod_step = 0;
                int prod_stage = 0;
                uint32_t empty_phase[kStages] = {0};

                auto issue_n_tile = [&](int n_tile) {
                    Tensor gB_n = local_tile(mB, make_shape(Int<kBN>{}, Int<kBK>{}), make_coord(n_tile, _));
                    Tensor tBgB = cta_tma_b.partition_S(gB_n);
                    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
                        if (prod_step >= kStages) {
                            smem.empty_bar[prod_stage].wait(empty_phase[prod_stage]);
                            empty_phase[prod_stage] ^= 1u;
                        }
                        if (k_tile == 0) {
                            smem.s_n_tile[prod_stage] = n_tile;
                            __threadfence_block();
                        }
                        smem.full_bar[prod_stage].arrive_and_expect_tx(tx_bytes);
                        uint64_t* bar_ptr = reinterpret_cast<uint64_t*>(&smem.full_bar[prod_stage]);
                        cute::copy(params.tma_a.with(*bar_ptr), tAgA0(_, _, _, k_tile), tAsA0(_, _, _, prod_stage));
                        if (has_half1) {
                            cute::copy(params.tma_a.with(*bar_ptr), tAgA1(_, _, _, k_tile), tAsA1(_, _, _, prod_stage));
                        }
                        if constexpr (kClusterM > 1) {
                            cute::copy(params.tma_b.with(*bar_ptr, kMcastMask), tBgB(_, _, _, k_tile), tBsB(_, _, _, prod_stage));
                        } else {
                            cute::copy(params.tma_b.with(*bar_ptr), tBgB(_, _, _, k_tile), tBsB(_, _, _, prod_stage));
                        }
                        ++prod_step;
                        prod_stage = (prod_stage == kStages - 1) ? 0 : (prod_stage + 1);
                    }
                };

                if (use_dyn_steal) {
                    while (true) {
                        int n_base_tile = atomicAdd(&params.work_counters[pid_m], params.steal_chunk);
                        if (n_base_tile >= params.num_n_tiles) {
                            break;
                        }
                        int n_end_tile = min(params.num_n_tiles, n_base_tile + params.steal_chunk);
                        for (int n_tile = n_base_tile; n_tile < n_end_tile; ++n_tile) {
                            issue_n_tile(n_tile);
                        }
                    }
                } else {
                    for (int n_tile = n_tile_start; n_tile < n_tile_end; ++n_tile) {
                        issue_n_tile(n_tile);
                    }
                }

                // Deliver lock-free termination sentinel (-1) to consumers via full_bar
                if (prod_step >= kStages) {
                    smem.empty_bar[prod_stage].wait(empty_phase[prod_stage]);
                    empty_phase[prod_stage] ^= 1u;
                }
                smem.s_n_tile[prod_stage] = -1;
                __threadfence_block();
                smem.full_bar[prod_stage].arrive();
            }
        } else {
            // =========================================================================
            // WarpGroups 0 & 1 (tid < 256): 2 Cooperative Consumers (232 regs, Peeled WGMMA!)
            // =========================================================================
            cutlass::arch::warpgroup_reg_alloc<232>();

            const int wg_id = tid >> 7;          // 0 or 1
            const int wg_tid = tid & 127;        // 0..127 within WarpGroup
            const int wg_warp = wg_tid >> 5;     // 0..3 within WarpGroup
            const int lane = tid & 31;           // 0..31

            ElementBF16* my_smem_a_ptr = (wg_id == 0) ? smem.smem_A0.data() : smem.smem_A1.data();
            Tensor sA = make_tensor(make_smem_ptr(my_smem_a_ptr), SmemLayoutHalfA{});
            Tensor sB = make_tensor(make_smem_ptr(smem.smem_B.data()), SmemLayoutB{});

            TiledMma tiled_mma;
            auto thr_mma = tiled_mma.get_thread_slice(wg_tid);
            Tensor tCsA = thr_mma.partition_A(sA);
            Tensor tCsB = thr_mma.partition_B(sB);
            Tensor tCrA = thr_mma.make_fragment_A(tCsA);
            Tensor tCrB = thr_mma.make_fragment_B(tCsB);

            Tensor cC = make_identity_tensor(make_shape(Int<kHalfBM>{}, Int<kBN>{}));
            Tensor tCcC = thr_mma.partition_C(cC);

            const bool wg_active = (wg_id == 0) || has_half1;
            const uint32_t peer_cta = static_cast<uint32_t>(tid & (kClusterM - 1));

            auto arrive_empty = [&](int stage) {
                if constexpr (kClusterM > 1) {
                    smem.empty_bar[stage].arrive(peer_cta);
                } else {
                    smem.empty_bar[stage].arrive();
                }
            };

            int cons_stage = 0;
            uint32_t full_phase[kStages] = {0};

            auto adv_stage = [](int s) -> int {
                return (s == kStages - 1) ? 0 : (s + 1);
            };

            if (!wg_active) {
                // Inactive half1 consumer (only when M <= 64): participate in 2-deep TMA barriers
                while (true) {
                    smem.full_bar[cons_stage].wait(full_phase[cons_stage]);
                    full_phase[cons_stage] ^= 1u;
                    if (smem.s_n_tile[cons_stage] < 0) {
                        break;
                    }
                    int stage_m2 = cons_stage;
                    cons_stage = adv_stage(cons_stage);

                    smem.full_bar[cons_stage].wait(full_phase[cons_stage]);
                    full_phase[cons_stage] ^= 1u;
                    int stage_m1 = cons_stage;
                    cons_stage = adv_stage(cons_stage);

                    for (int k_tile = 2; k_tile < num_k_tiles; ++k_tile) {
                        smem.full_bar[cons_stage].wait(full_phase[cons_stage]);
                        full_phase[cons_stage] ^= 1u;
                        arrive_empty(stage_m2);
                        stage_m2 = stage_m1;
                        stage_m1 = cons_stage;
                        cons_stage = adv_stage(cons_stage);
                    }
                    arrive_empty(stage_m2);
                    arrive_empty(stage_m1);
                }
            } else {
                // Active Consumer WarpGroup: 5-stage pipeline with k_tile = 0 & 1 peeled and 2 WGMMA batches
                // kept continuously in flight (warpgroup_wait<2>()) + 3 stages TMA prefetch lookahead!
                int tiles_done = 0;
                while (true) {
                    // Peeled k_tile = 0 (delivers dynamic n_tile or -1 sentinel; ScaleOut::Zero on kb = 0)
                    smem.full_bar[cons_stage].wait(full_phase[cons_stage]);
                    full_phase[cons_stage] ^= 1u;
                    const int n_tile = smem.s_n_tile[cons_stage];
                    if (n_tile < 0) {
                        break;
                    }
                    Tensor accum = partition_fragment_C(tiled_mma, make_shape(Int<kHalfBM>{}, Int<kBN>{}));
                    cute::warpgroup_arrive();
                    tiled_mma.accumulate_ = cute::GMMA::ScaleOut::Zero;
                    #pragma unroll
                    for (int kb = 0; kb < cute::size<2>(tCrA); ++kb) {
                        cute::gemm(tiled_mma, tCrA(_, _, kb, cons_stage), tCrB(_, _, kb, cons_stage), accum);
                        tiled_mma.accumulate_ = cute::GMMA::ScaleOut::One;
                    }
                    cute::warpgroup_commit_batch();
                    int stage_m2 = cons_stage;
                    cons_stage = adv_stage(cons_stage);

                    // Peeled k_tile = 1 (2nd WGMMA batch queued back-to-back!)
                    smem.full_bar[cons_stage].wait(full_phase[cons_stage]);
                    full_phase[cons_stage] ^= 1u;
                    cute::warpgroup_arrive();
                    cute::gemm(tiled_mma, tCrA(_, _, _, cons_stage), tCrB(_, _, _, cons_stage), accum);
                    cute::warpgroup_commit_batch();
                    int stage_m1 = cons_stage;
                    cons_stage = adv_stage(cons_stage);

                    // Steady-state 5-stage async WGMMA pipeline for k_tile = 2 .. num_k_tiles - 1
                    for (int k_tile = 2; k_tile < num_k_tiles; ++k_tile) {
                        smem.full_bar[cons_stage].wait(full_phase[cons_stage]);
                        full_phase[cons_stage] ^= 1u;

                        cute::warpgroup_arrive();
                        cute::gemm(tiled_mma, tCrA(_, _, _, cons_stage), tCrB(_, _, _, cons_stage), accum);
                        cute::warpgroup_commit_batch();
                        cute::warpgroup_wait<2>();

                        arrive_empty(stage_m2);
                        stage_m2 = stage_m1;
                        stage_m1 = cons_stage;
                        cons_stage = adv_stage(cons_stage);
                    }

                    cute::warpgroup_wait<0>();
                    cute::warpgroup_fence_operand(accum);
                    arrive_empty(stage_m2);
                    arrive_empty(stage_m1);

                    // Ultra-fast Quad-Vectorized Epilogue (4 lanes/row -> all 32 rows in 1 parallel pass,
                    // uint4 128-bit SMEM loads, 2 quad shuffles for LSE/max, O(1) parallel shift-insert for 1-hit tiles!)
                    const int32_t v0 = n_tile * kBN;
                    const bool first_tile = (tiles_done == 0);
                    const float neg_inf = -INFINITY;
                    const int quad = lane >> 2;          // 0..7
                    const int lane_in_quad = lane & 3;   // 0..3
                    const int col_base = lane_in_quad * 32;
                    const int c0 = lane << 1;
                    const int c1 = c0 + 1;

                    // Precompute 32-bit validity mask for this lane_in_quad's 32 contiguous columns [v0+col_base .. +31]
                    const int32_t rem32 = params.effective_vocab_size - (v0 + col_base);
                    uint32_t valid_mask32 = (rem32 <= 0) ? 0u : ((rem32 >= 32) ? 0xffffffffu : ((1u << rem32) - 1u));
                    if (banned_bitmask != nullptr && valid_mask32 != 0u) {
                        valid_mask32 &= ~banned_bitmask[(v0 + col_base) >> 5];
                    }

                    // Also precompute 4 lane validity flags for Case 2 (multi-hit full 32-lane bitonic sort)
                    const bool ok_m0 = is_token_valid(v0 + c0,      params.effective_vocab_size, banned_bitmask);
                    const bool ok_m1 = is_token_valid(v0 + c1,      params.effective_vocab_size, banned_bitmask);
                    const bool ok_m2 = is_token_valid(v0 + 64 + c0, params.effective_vocab_size, banned_bitmask);
                    const bool ok_m3 = is_token_valid(v0 + 64 + c1, params.effective_vocab_size, banned_bitmask);

                    #pragma unroll
                    for (int half_pass = 0; half_pass < 2; ++half_pass) {
                        const int row_base_in_wg = half_pass * 32;
                        if (wg_id * kHalfBM + row_base_in_wg >= valid_rows) {
                            break;
                        }
                        if ((wg_warp >> 1) == half_pass) {
                            #pragma unroll
                            for (int i = 0; i < cute::size(accum); ++i) {
                                const int lr = static_cast<int>(cute::get<0>(tCcC(i))) - row_base_in_wg;
                                const int lc = static_cast<int>(cute::get<1>(tCcC(i)));
                                smem.sC_wg[wg_id][lr][lc] = __float2bfloat16(accum(i));
                            }
                        }
                        wg_bar_sync(wg_id);

                        const int sub_end = min(32, valid_rows - (wg_id * kHalfBM + row_base_in_wg));
                        const int sr = wg_warp * 8 + quad; // 1 dedicated quad (4 threads) per row across all 32 rows!
                        const bool row_ok = (sr < sub_end);
                        const int r = wg_id * kHalfBM + row_base_in_wg + sr;

                        float fv[32];
                        ValId l_best{neg_inf, INT32_MAX};
                        int beat_cnt = 0;

                        if (row_ok) {
                            const int64_t row_tgt = smem.row_tgt_id[r];
                            const int32_t rel_tgt = (row_tgt >= v0 + col_base && row_tgt < v0 + col_base + 32)
                                                  ? static_cast<int32_t>(row_tgt - (v0 + col_base))
                                                  : -1;
                            ValId prev_kth{neg_inf, INT32_MAX};
                            if (!first_tile) {
                                int32_t pk_id = smem.top_id[r][kMaxTopK - 1];
                                float pk_val = (pk_id == INT32_MAX) ? neg_inf : __bfloat162float(smem.top_val_bf16[r][kMaxTopK - 1]);
                                prev_kth = ValId{pk_val, pk_id};
                            }

                            const uint4* vec_ptr = reinterpret_cast<const uint4*>(&smem.sC_wg[wg_id][sr][col_base]);
                            if (valid_mask32 == 0xffffffffu && rel_tgt < 0) {
                                // Fast unmasked path (99.8% of tiles): zero validity or target branches!
                                #pragma unroll
                                for (int v4 = 0; v4 < 4; ++v4) {
                                    uint4 raw = vec_ptr[v4];
                                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                                    #pragma unroll
                                    for (int p = 0; p < 4; ++p) {
                                        float2 f2 = __bfloat1622float2(b2[p]);
                                        const int j0 = v4 * 8 + p * 2;
                                        const int j1 = j0 + 1;
                                        fv[j0] = f2.x;
                                        fv[j1] = f2.y;
                                        ValId cur0{f2.x, v0 + col_base + j0};
                                        ValId cur1{f2.y, v0 + col_base + j1};
                                        if (better_pair(cur0, l_best)) l_best = cur0;
                                        if (better_pair(cur1, l_best)) l_best = cur1;
                                        if (!first_tile) {
                                            if (better_pair(cur0, prev_kth)) ++beat_cnt;
                                            if (better_pair(cur1, prev_kth)) ++beat_cnt;
                                        }
                                    }
                                }
                            } else {
                                if (rel_tgt >= 0) {
                                    smem.row_owns_tgt[r] = 1u;
                                }
                                #pragma unroll
                                for (int v4 = 0; v4 < 4; ++v4) {
                                    uint4 raw = vec_ptr[v4];
                                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                                    #pragma unroll
                                    for (int p = 0; p < 4; ++p) {
                                        float2 f2 = __bfloat1622float2(b2[p]);
                                        const int j0 = v4 * 8 + p * 2;
                                        const int j1 = j0 + 1;

                                        if ((valid_mask32 >> j0) & 1u) {
                                            fv[j0] = f2.x;
                                            int32_t vid0 = v0 + col_base + j0;
                                            if (j0 == rel_tgt) smem.row_tgt_val[r] = f2.x;
                                            ValId cur0{f2.x, vid0};
                                            if (better_pair(cur0, l_best)) l_best = cur0;
                                            if (!first_tile && better_pair(cur0, prev_kth)) ++beat_cnt;
                                        } else {
                                            fv[j0] = neg_inf;
                                        }

                                        if ((valid_mask32 >> j1) & 1u) {
                                            fv[j1] = f2.y;
                                            int32_t vid1 = v0 + col_base + j1;
                                            if (j1 == rel_tgt) smem.row_tgt_val[r] = f2.y;
                                            ValId cur1{f2.y, vid1};
                                            if (better_pair(cur1, l_best)) l_best = cur1;
                                            if (!first_tile && better_pair(cur1, prev_kth)) ++beat_cnt;
                                        } else {
                                            fv[j1] = neg_inf;
                                        }
                                    }
                                }
                            }
                        }

                        // Reduce (l_best, beat_cnt) across the 4 lanes of each quad (ONLY 2 xor shuffle steps!)
                        #pragma unroll
                        for (int mask = 2; mask > 0; mask >>= 1) {
                            ValId ob;
                            ob.val = __shfl_xor_sync(0xffffffffu, l_best.val, mask);
                            ob.id  = __shfl_xor_sync(0xffffffffu, l_best.id,  mask);
                            int oc = __shfl_xor_sync(0xffffffffu, beat_cnt,   mask);
                            if (better_pair(ob, l_best)) l_best = ob;
                            beat_cnt += oc;
                        }
                        const float tile_max = l_best.val;

                        // Quad-local LSE sum & 2-shuffle reduction
                        float t_sum = 0.0f;
                        if (row_ok && tile_max > neg_inf) {
                            if (valid_mask32 == 0xffffffffu) {
                                #pragma unroll
                                for (int j = 0; j < 32; ++j) {
                                    t_sum += __expf(fv[j] - tile_max);
                                }
                            } else {
                                #pragma unroll
                                for (int j = 0; j < 32; ++j) {
                                    if (fv[j] > neg_inf) {
                                        t_sum += __expf(fv[j] - tile_max);
                                    }
                                }
                            }
                        }
                        #pragma unroll
                        for (int mask = 2; mask > 0; mask >>= 1) {
                            t_sum += __shfl_xor_sync(0xffffffffu, t_sum, mask);
                        }
                        if (row_ok && lane_in_quad == 0 && tile_max > neg_inf) {
                            float r_max = smem.row_max[r];
                            float r_sum = smem.row_sum[r];
                            if (tile_max > r_max) {
                                r_sum = (r_max > neg_inf ? r_sum * __expf(r_max - tile_max) : 0.0f) + t_sum;
                                r_max = tile_max;
                            } else {
                                r_sum += t_sum * __expf(tile_max - r_max);
                            }
                            smem.row_max[r] = r_max;
                            smem.row_sum[r] = r_sum;
                        }

                        // Fast path 1: Exactly 1 element in the 128-col tile beat prev_kth -> O(1) parallel shift-insert!
                        uint32_t single_mask = __ballot_sync(
                            0xffffffffu,
                            row_ok && (lane_in_quad == 0) && !first_tile && (beat_cnt == 1)
                        );
                        while (single_mask != 0u) {
                            const int src_lane = __ffs(single_mask) - 1;
                            const int q = src_lane >> 2;
                            const int active_r = wg_id * kHalfBM + row_base_in_wg + wg_warp * 8 + q;

                            ValId X;
                            X.val = __shfl_sync(0xffffffffu, l_best.val, src_lane);
                            X.id  = __shfl_sync(0xffffffffu, l_best.id,  src_lane);

                            int32_t id0 = smem.top_id[active_r][c0];
                            int32_t id1 = smem.top_id[active_r][c1];
                            ValId a0{(id0 == INT32_MAX) ? neg_inf : __bfloat162float(smem.top_val_bf16[active_r][c0]), id0};
                            ValId a1{(id1 == INT32_MAX) ? neg_inf : __bfloat162float(smem.top_val_bf16[active_r][c1]), id1};
                            ValId prev;
                            if (lane == 0) {
                                prev = ValId{INFINITY, -1};
                            } else {
                                int32_t pid = smem.top_id[active_r][c0 - 1];
                                prev = ValId{(pid == INT32_MAX) ? neg_inf : __bfloat162float(smem.top_val_bf16[active_r][c0 - 1]), pid};
                            }
                            __syncwarp();

                            ValId n0 = better_pair(a0, X) ? a0 : (better_pair(prev, X) ? X : prev);
                            ValId n1 = better_pair(a1, X) ? a1 : (better_pair(a0,   X) ? X : a0);
                            smem.top_val_bf16[active_r][c0] = (n0.id == INT32_MAX) ? __float2bfloat16(-65504.0f) : __float2bfloat16(n0.val);
                            smem.top_id[active_r][c0]       = n0.id;
                            smem.top_val_bf16[active_r][c1] = (n1.id == INT32_MAX) ? __float2bfloat16(-65504.0f) : __float2bfloat16(n1.val);
                            smem.top_id[active_r][c1]       = n1.id;
                            __syncwarp();

                            single_mask &= (single_mask - 1u);
                        }

                        // Fast path 2: first_tile or >= 2 elements beat prev_kth -> 32-lane bitonic merge from sC_wg!
                        uint32_t multi_mask = __ballot_sync(
                            0xffffffffu,
                            row_ok && (lane_in_quad == 0) && (first_tile || beat_cnt >= 2)
                        );
                        while (multi_mask != 0u) {
                            const int src_lane = __ffs(multi_mask) - 1;
                            const int q = src_lane >> 2;
                            const int active_sr = wg_warp * 8 + q;
                            const int active_r = wg_id * kHalfBM + row_base_in_wg + active_sr;
                            const __nv_bfloat16* row_ptr = &smem.sC_wg[wg_id][active_sr][0];

                            const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row_ptr + c0));
                            const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row_ptr + 64 + c0));

                            ValId p0 = ok_m0 ? ValId{f01.x, v0 + c0}      : ValId{neg_inf, INT32_MAX};
                            ValId p1 = ok_m1 ? ValId{f01.y, v0 + c1}      : ValId{neg_inf, INT32_MAX};
                            ValId p2 = ok_m2 ? ValId{f23.x, v0 + 64 + c0} : ValId{neg_inf, INT32_MAX};
                            ValId p3 = ok_m3 ? ValId{f23.y, v0 + 64 + c1} : ValId{neg_inf, INT32_MAX};

                            warp_bitonic_sort_64_desc(p0, p1, lane);
                            warp_bitonic_sort_64_desc(p2, p3, lane);
                            warp_bitonic_merge_top64(p0, p1, p2, p3, lane);

                            if (!first_tile) {
                                int32_t oid0 = smem.top_id[active_r][c0];
                                int32_t oid1 = smem.top_id[active_r][c1];
                                ValId old0{(oid0 == INT32_MAX) ? neg_inf : __bfloat162float(smem.top_val_bf16[active_r][c0]), oid0};
                                ValId old1{(oid1 == INT32_MAX) ? neg_inf : __bfloat162float(smem.top_val_bf16[active_r][c1]), oid1};
                                warp_bitonic_merge_top64(old0, old1, p0, p1, lane);
                                p0 = old0;
                                p1 = old1;
                            }
                            smem.top_val_bf16[active_r][c0] = (p0.id == INT32_MAX) ? __float2bfloat16(-65504.0f) : __float2bfloat16(p0.val);
                            smem.top_id[active_r][c0]       = p0.id;
                            smem.top_val_bf16[active_r][c1] = (p1.id == INT32_MAX) ? __float2bfloat16(-65504.0f) : __float2bfloat16(p1.val);
                            smem.top_id[active_r][c1]       = p1.id;
                            __syncwarp();

                            multi_mask &= (multi_mask - 1u);
                        }
                        wg_bar_sync(wg_id);
                    }
                    ++tiles_done;
                }

                // Write compact group partial summary (stays in 50 MiB L2!)
                const int c0 = lane << 1;
                const int c1 = c0 + 1;
                const int wg_end = min(kHalfBM, valid_rows - wg_id * kHalfBM);
                for (int sr = wg_warp; sr < wg_end; sr += 4) {
                    const int r = wg_id * kHalfBM + sr;
                    const int gm = m_base + r;
                    const int64_t slot = static_cast<int64_t>(gm) * params.num_n_groups + pid_ng;
                    if (lane == 0) {
                        part_max[slot] = smem.row_max[r];
                        part_sum[slot] = smem.row_sum[r];
                        if (target_logits != nullptr && smem.row_owns_tgt[r]) {
                            target_logits[gm] = smem.row_tgt_val[r];
                        }
                    }
                    int32_t id0 = smem.top_id[r][c0];
                    int32_t id1 = smem.top_id[r][c1];
                    part_top_vals[slot * kMaxTopK + c0] = (id0 == INT32_MAX) ? -INFINITY : __bfloat162float(smem.top_val_bf16[r][c0]);
                    part_top_ids[slot * kMaxTopK + c0]  = id0;
                    part_top_vals[slot * kMaxTopK + c1] = (id1 == INT32_MAX) ? -INFINITY : __bfloat162float(smem.top_val_bf16[r][c1]);
                    part_top_ids[slot * kMaxTopK + c1]  = id1;
                }
            }
        }
    }

    if constexpr (kClusterM > 1) {
        cute::cluster_arrive_relaxed();
        cute::cluster_wait();
        __syncthreads();
    }
}

// Final cross-group reduction: 1 CTA (128 threads = 4 warps) per token row m.
// Merges num_n_groups (<= 128) pre-sorted Top-64 lists + LSE, writes final state and prompt LogprobsTensors!
__global__ void reduce_n_groups_topk_lse_kernel(
    int32_t M,
    int32_t num_n_groups,
    int32_t k_prompt,
    const float* __restrict__ part_max,
    const float* __restrict__ part_sum,
    const float* __restrict__ part_top_vals,
    const int32_t* __restrict__ part_top_ids,
    const int64_t* __restrict__ target_ids,
    const float* __restrict__ target_logits,
    float* __restrict__ running_max,
    float* __restrict__ running_sum,
    float* __restrict__ top_vals,
    int32_t* __restrict__ top_ids,
    int64_t* __restrict__ out_ids,
    float* __restrict__ out_lps,
    int64_t* __restrict__ out_ranks
) {
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int c0 = lane << 1;
    const int c1 = c0 + 1;
    const float neg_inf = -INFINITY;

    __shared__ float s_wmax[4];
    __shared__ float s_wsum[4];
    __shared__ float s_wtop_val[4][kMaxTopK];
    __shared__ int32_t s_wtop_id[4][kMaxTopK];

    float w_max = neg_inf;
    float w_sum = 0.0f;
    ValId w_e0 = {neg_inf, INT32_MAX};
    ValId w_e1 = {neg_inf, INT32_MAX};
    bool has_any = false;

    for (int g = warp_id; g < num_n_groups; g += 4) {
        const int64_t slot = static_cast<int64_t>(m) * num_n_groups + g;
        float gm = part_max[slot];
        float gs = part_sum[slot];
        if (gm > w_max) {
            w_sum = (w_max > neg_inf ? w_sum * expf(w_max - gm) : 0.0f) + gs;
            w_max = gm;
        } else if (gm > neg_inf) {
            w_sum += gs * expf(gm - w_max);
        }
        ValId g0 = {part_top_vals[slot * kMaxTopK + c0], part_top_ids[slot * kMaxTopK + c0]};
        ValId g1 = {part_top_vals[slot * kMaxTopK + c1], part_top_ids[slot * kMaxTopK + c1]};
        if (!has_any) {
            w_e0 = g0;
            w_e1 = g1;
            has_any = true;
        } else {
            warp_bitonic_merge_top64(w_e0, w_e1, g0, g1, lane);
        }
    }

    if (lane == 0) {
        s_wmax[warp_id] = w_max;
        s_wsum[warp_id] = w_sum;
    }
    s_wtop_val[warp_id][c0] = w_e0.val;
    s_wtop_id[warp_id][c0]  = w_e0.id;
    s_wtop_val[warp_id][c1] = w_e1.val;
    s_wtop_id[warp_id][c1]  = w_e1.id;
    __syncthreads();

    if (warp_id == 0) {
        float f_max = s_wmax[0];
        float f_sum = s_wsum[0];
        ValId f0 = {s_wtop_val[0][c0], s_wtop_id[0][c0]};
        ValId f1 = {s_wtop_val[0][c1], s_wtop_id[0][c1]};
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            float wm = s_wmax[w];
            float ws = s_wsum[w];
            if (wm > f_max) {
                f_sum = (f_max > neg_inf ? f_sum * expf(f_max - wm) : 0.0f) + ws;
                f_max = wm;
            } else if (wm > neg_inf) {
                f_sum += ws * expf(wm - f_max);
            }
            ValId o0 = {s_wtop_val[w][c0], s_wtop_id[w][c0]};
            ValId o1 = {s_wtop_val[w][c1], s_wtop_id[w][c1]};
            warp_bitonic_merge_top64(f0, f1, o0, o1, lane);
        }

        int32_t out_id0 = (f0.id == INT32_MAX) ? 0 : f0.id;
        int32_t out_id1 = (f1.id == INT32_MAX) ? 0 : f1.id;
        top_vals[m * kMaxTopK + c0] = f0.val;
        top_ids[m * kMaxTopK + c0]  = out_id0;
        top_vals[m * kMaxTopK + c1] = f1.val;
        top_ids[m * kMaxTopK + c1]  = out_id1;
        if (lane == 0) {
            running_max[m] = f_max;
            running_sum[m] = f_sum;
        }

        if (k_prompt >= 0 && target_ids != nullptr && out_ids != nullptr) {
            const float lse = (f_max > neg_inf && f_sum > 0.0f) ? (f_max + logf(f_sum)) : 0.0f;
            const int width = 1 + k_prompt;
            const int64_t tgt = target_ids[m];

            if (c0 < k_prompt) {
                out_ids[m * width + 1 + c0] = static_cast<int64_t>(out_id0);
                out_lps[m * width + 1 + c0] = f0.val - lse;
            }
            if (c1 < k_prompt) {
                out_ids[m * width + 1 + c1] = static_cast<int64_t>(out_id1);
                out_lps[m * width + 1 + c1] = f1.val - lse;
            }

            // Find exact 1-based rank of tgt inside top-64 via warp ballot!
            int match_pos = (f0.id != INT32_MAX && static_cast<int64_t>(out_id0) == tgt) ? (c0 + 1)
                          : ((f1.id != INT32_MAX && static_cast<int64_t>(out_id1) == tgt) ? (c1 + 1) : 0);
            uint32_t hit_mask = __ballot_sync(0xffffffffu, match_pos > 0);
            int hit_rank = k_prompt + 1;
            if (hit_mask != 0u) {
                int src_lane = __ffs(hit_mask) - 1;
                hit_rank = __shfl_sync(0xffffffffu, match_pos, src_lane);
            }
            if (lane == 0) {
                out_ids[m * width] = tgt;
                out_lps[m * width] = target_logits[m] - lse;
                out_ranks[m] = static_cast<int64_t>(hit_rank);
            }
        }
    }
}

template <typename IndexT>
__global__ void extract_decode_topk_kernel(
    int32_t R,
    int32_t k_decode,
    const IndexT* __restrict__ logits_indices,
    const float* __restrict__ running_max,
    const float* __restrict__ running_sum,
    const float* __restrict__ top_vals,
    const int32_t* __restrict__ top_ids,
    int64_t* __restrict__ sampled_ids,
    int64_t* __restrict__ dec_ids,
    float* __restrict__ dec_lps,
    int64_t* __restrict__ dec_ranks
) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const int tid = threadIdx.x;
    const int64_t idx = static_cast<int64_t>(logits_indices[r]);

    if (tid == 0) {
        sampled_ids[r] = static_cast<int64_t>(top_ids[idx * kMaxTopK]);
    }
    if (k_decode < 0) {
        return;
    }

    const int width = 1 + k_decode;
    const float r_max = running_max[idx];
    const float r_sum = running_sum[idx];
    const float lse = (r_max > -INFINITY && r_sum > 0.0f) ? (r_max + logf(r_sum)) : 0.0f;

    if (tid == 0) {
        dec_ids[r * width] = static_cast<int64_t>(top_ids[idx * kMaxTopK]);
        dec_lps[r * width] = top_vals[idx * kMaxTopK] - lse;
        dec_ranks[r] = 1;
    }
    if (tid < k_decode) {
        dec_ids[r * width + 1 + tid] = static_cast<int64_t>(top_ids[idx * kMaxTopK + tid]);
        dec_lps[r * width + 1 + tid] = top_vals[idx * kMaxTopK + tid] - lse;
    }
}

} // namespace fopd_p1

using namespace fopd_p1;

namespace {

int get_p1_mcast_cluster_cfg() {
    static int cfg = -1;
    if (cfg < 0) {
        const char* env = std::getenv("FOPD_MCAST_CLUSTER");
        cfg = (env != nullptr && env[0] != '\0') ? std::atoi(env) : 1;
    }
    return cfg;
}

int32_t get_p1_steal_chunk_cfg() {
    static int32_t chunk = -1;
    if (chunk < 0) {
        const char* env = std::getenv("FOPD_P1_STEAL_CHUNK");
        int v = (env != nullptr && env[0] != '\0') ? std::atoi(env) : 2;
        chunk = std::max<int32_t>(1, v);
    }
    return chunk;
}

int32_t* get_p1_zeroed_work_counters(int dev, int32_t num_m_tiles, cudaStream_t stream, at::Tensor& fallback_tensor) {
    constexpr int kMaxTilesPerSlot = 32; // up to M = 4096 (128-byte cache-line isolated per slot)
    constexpr int kNumSlots = 4096;
    constexpr size_t kRingBytes = static_cast<size_t>(kNumSlots) * kMaxTilesPerSlot * sizeof(int32_t);
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap_status);
    if (dev < 0 || dev >= 16 || num_m_tiles > kMaxTilesPerSlot || cap_status != cudaStreamCaptureStatusNone) {
        fallback_tensor = at::zeros({num_m_tiles}, at::TensorOptions().device(at::kCUDA, dev).dtype(at::kInt));
        return fallback_tensor.data_ptr<int32_t>();
    }
    static std::mutex mtx[16];
    static int32_t* ring_ptr[16] = {nullptr};
    static int slot_head[16] = {0};
    static cudaStream_t bound_stream[16] = {nullptr};

    std::lock_guard<std::mutex> lock(mtx[dev]);
    if (ring_ptr[dev] == nullptr) {
        TORCH_CHECK(cudaMalloc(&ring_ptr[dev], kRingBytes) == cudaSuccess, "cudaMalloc p1 work_counters ring failed");
        slot_head[dev] = 0;
        bound_stream[dev] = stream;
    } else if (stream != bound_stream[dev]) {
        fallback_tensor = at::zeros({num_m_tiles}, at::TensorOptions().device(at::kCUDA, dev).dtype(at::kInt));
        return fallback_tensor.data_ptr<int32_t>();
    }
    if (slot_head[dev] >= kNumSlots) {
        slot_head[dev] = 0;
    }
    if (slot_head[dev] == 0) {
        TORCH_CHECK(cudaMemsetAsync(ring_ptr[dev], 0, kRingBytes, stream) == cudaSuccess,
                    "cudaMemsetAsync p1 work_counters failed");
    }
    return ring_ptr[dev] + (slot_head[dev]++) * kMaxTilesPerSlot;
}

} // namespace

std::vector<at::Tensor> fused_lm_head_topk_forward(
    const at::Tensor& hidden_states,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& target_ids_opt,
    const c10::optional<at::Tensor>& logits_indices_opt,
    const c10::optional<at::Tensor>& banned_bitmask_opt,
    int64_t effective_vocab_size,
    int64_t k_prompt,
    int64_t k_decode,
    int64_t v_chunk,
    at::Tensor& workspace_flat_buf,
    at::Tensor& running_max_buf,
    at::Tensor& running_sum_buf,
    at::Tensor& top_vals_buf,
    at::Tensor& top_ids_buf,
    at::Tensor& target_logits_buf
) {
    TORCH_CHECK(hidden_states.is_cuda() && weight.is_cuda(), "hidden_states and weight must be CUDA tensors");
    TORCH_CHECK(hidden_states.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16,
                "hidden_states and weight must be bfloat16");
    TORCH_CHECK(hidden_states.dim() == 2 && weight.dim() == 2, "hidden_states and weight must be 2D");
    TORCH_CHECK(hidden_states.is_contiguous() && weight.is_contiguous(), "hidden_states and weight must be contiguous");
    TORCH_CHECK(k_prompt <= kMaxTopK && k_decode <= kMaxTopK, "k_prompt and k_decode must be <= 64");

    const int dev = hidden_states.get_device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int64_t M = hidden_states.size(0);
    const int64_t H = hidden_states.size(1);
    const int64_t V = weight.size(0);
    TORCH_CHECK(weight.size(1) == H, "hidden dimension mismatch");
    TORCH_CHECK(M > 0, "M must be > 0");
    TORCH_CHECK((H % kBK) == 0, "H must be a multiple of 64 for SM90 TMA+WGMMA");

    if (effective_vocab_size <= 0 || effective_vocab_size > V) {
        effective_vocab_size = V;
    }

    const int32_t num_m_tiles = static_cast<int32_t>((M + kBM - 1) / kBM);
    const int32_t num_n_tiles = static_cast<int32_t>((V + kBN - 1) / kBN);

    // Single persistent 64-CTA wave on the 64-SM Green Context:
    // Maximizes on-chip reduction ratio (up to 297x at M=2048 -> only 4.2 MB L2-resident partials!),
    // tightens running Top-64 threshold prev_kth across 38k tokens per CTA, and keeps all M-tiles co-resident!
    int32_t num_n_groups = 4;
    if (v_chunk > 0) {
        int32_t tiles_per_g = std::max<int32_t>(1, static_cast<int32_t>(v_chunk / kBN));
        num_n_groups = std::min<int32_t>(128, (num_n_tiles + tiles_per_g - 1) / tiles_per_g);
    } else {
        num_n_groups = std::max<int32_t>(1, 64 / num_m_tiles);
    }
    num_n_groups = std::max<int32_t>(1, std::min<int32_t>(num_n_groups, std::min<int32_t>(128, num_n_tiles)));
    const int32_t tiles_per_group = (num_n_tiles + num_n_groups - 1) / num_n_groups;

    // Pack group partial buffers into workspace_flat_buf (reinterpreted as byte arena):
    // part_max [M*G float], part_sum [M*G float], part_top_vals [M*G*64 float], part_top_ids [M*G*64 int32]
    const int64_t mg = M * static_cast<int64_t>(num_n_groups);
    const int64_t bytes_max = ((mg * static_cast<int64_t>(sizeof(float)) + 255) / 256) * 256;
    const int64_t bytes_sum = bytes_max;
    const int64_t bytes_tval = ((mg * kMaxTopK * static_cast<int64_t>(sizeof(float)) + 255) / 256) * 256;
    const int64_t bytes_tid  = ((mg * kMaxTopK * static_cast<int64_t>(sizeof(int32_t)) + 255) / 256) * 256;
    const int64_t total_ws_bf16 = (bytes_max + bytes_sum + bytes_tval + bytes_tid + 1) / 2;

    if (workspace_flat_buf.numel() < total_ws_bf16) {
        workspace_flat_buf = at::empty({total_ws_bf16}, hidden_states.options());
    }
    uint8_t* ws_base = reinterpret_cast<uint8_t*>(workspace_flat_buf.data_ptr());
    float* part_max_ptr = reinterpret_cast<float*>(ws_base);
    float* part_sum_ptr = reinterpret_cast<float*>(ws_base + bytes_max);
    float* part_tval_ptr = reinterpret_cast<float*>(ws_base + bytes_max + bytes_sum);
    int32_t* part_tid_ptr = reinterpret_cast<int32_t*>(ws_base + bytes_max + bytes_sum + bytes_tval);

    if (running_max_buf.size(0) < M) {
        auto f32_opts = hidden_states.options().dtype(at::kFloat);
        auto i32_opts = hidden_states.options().dtype(at::kInt);
        running_max_buf = at::empty({M}, f32_opts);
        running_sum_buf = at::empty({M}, f32_opts);
        top_vals_buf = at::empty({M, kMaxTopK}, f32_opts);
        top_ids_buf = at::empty({M, kMaxTopK}, i32_opts);
        target_logits_buf = at::empty({M}, f32_opts);
    }

    const int64_t* target_ids_ptr = nullptr;
    at::Tensor target_ids_contig;
    if (target_ids_opt.has_value() && target_ids_opt->defined()) {
        TORCH_CHECK(target_ids_opt->numel() >= M, "target_ids smaller than M");
        target_ids_contig = target_ids_opt->to(at::kLong).contiguous();
        target_ids_ptr = target_ids_contig.data_ptr<int64_t>();
    }

    const uint32_t* banned_ptr = nullptr;
    if (banned_bitmask_opt.has_value() && banned_bitmask_opt->defined() && banned_bitmask_opt->numel() > 0) {
        TORCH_CHECK(banned_bitmask_opt->is_cuda() && banned_bitmask_opt->is_contiguous(),
                    "banned_bitmask must be contiguous CUDA tensor");
        banned_ptr = reinterpret_cast<const uint32_t*>(banned_bitmask_opt->data_ptr<int32_t>());
    }

    float* r_max_ptr = running_max_buf.data_ptr<float>();
    float* r_sum_ptr = running_sum_buf.data_ptr<float>();
    float* t_vals_ptr = top_vals_buf.data_ptr<float>();
    int32_t* t_ids_ptr = top_ids_buf.data_ptr<int32_t>();
    float* tgt_lgt_ptr = (target_ids_ptr != nullptr) ? target_logits_buf.data_ptr<float>() : nullptr;

    const auto* ptr_A = reinterpret_cast<const ElementBF16*>(hidden_states.data_ptr<at::BFloat16>());
    const auto* ptr_B = reinterpret_cast<const ElementBF16*>(weight.data_ptr<at::BFloat16>());
    Tensor tensor_A = make_tensor(make_gmem_ptr(ptr_A), make_layout(make_shape(static_cast<int>(M), static_cast<int>(H)), StrideMK{H, Int<1>{}}));
    Tensor tensor_B = make_tensor(make_gmem_ptr(ptr_B), make_layout(make_shape(static_cast<int>(V), static_cast<int>(H)), StrideMK{H, Int<1>{}}));

    auto tma_a = make_tma_copy(SM90_TMA_LOAD{}, tensor_A, SmemLayoutHalfA{}(_, _, Int<0>{}), make_shape(Int<kHalfBM>{}, Int<kBK>{}), Int<1>{});

    constexpr size_t kSmemBytes = sizeof(SuperChunkSharedStorage);
    dim3 grid(static_cast<unsigned int>(num_m_tiles), static_cast<unsigned int>(num_n_groups), 1);

    const int cluster_cfg = get_p1_mcast_cluster_cfg();
    const int32_t steal_chunk = get_p1_steal_chunk_cfg();
    const bool use_cluster2 = (cluster_cfg >= 2) && (num_m_tiles >= 2) && ((num_m_tiles % 2) == 0);
    at::Tensor fallback_counters;
    if (use_cluster2) {
        auto tma_b_mc = make_tma_copy(SM90_TMA_LOAD_MULTICAST{}, tensor_B, SmemLayoutB{}(_, _, Int<0>{}), make_shape(Int<kBN>{}, Int<kBK>{}), Int<2>{});
        using ParamsMC = TmaParams<decltype(tma_a), decltype(tma_b_mc)>;
        ParamsMC params{
            tma_a,
            tma_b_mc,
            nullptr,
            static_cast<int32_t>(M),
            static_cast<int32_t>(V),
            static_cast<int32_t>(H),
            num_n_tiles,
            tiles_per_group,
            num_n_groups,
            static_cast<int32_t>(effective_vocab_size),
            steal_chunk
        };
        static bool smem_attr_mc[16] = {false};
        if (dev >= 0 && dev < 16 && !smem_attr_mc[dev]) {
            TORCH_CHECK(
                cudaFuncSetAttribute(
                    sm90_fused_lm_head_superchunk_kernel<2, ParamsMC>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(kSmemBytes)
                ) == cudaSuccess,
                "cudaFuncSetAttribute MaxDynamicSharedMemorySize (cluster2) failed"
            );
            smem_attr_mc[dev] = true;
        }
        sm90_fused_lm_head_superchunk_kernel<2, ParamsMC><<<grid, kCtaThreads, kSmemBytes, stream>>>(
            params,
            banned_ptr,
            target_ids_ptr,
            part_max_ptr,
            part_sum_ptr,
            part_tval_ptr,
            part_tid_ptr,
            tgt_lgt_ptr
        );
    } else {
        int32_t* work_counters_ptr = get_p1_zeroed_work_counters(dev, num_m_tiles, stream, fallback_counters);
        auto tma_b_uni = make_tma_copy(SM90_TMA_LOAD{}, tensor_B, SmemLayoutB{}(_, _, Int<0>{}), make_shape(Int<kBN>{}, Int<kBK>{}), Int<1>{});
        using ParamsUni = TmaParams<decltype(tma_a), decltype(tma_b_uni)>;
        ParamsUni params{
            tma_a,
            tma_b_uni,
            work_counters_ptr,
            static_cast<int32_t>(M),
            static_cast<int32_t>(V),
            static_cast<int32_t>(H),
            num_n_tiles,
            tiles_per_group,
            num_n_groups,
            static_cast<int32_t>(effective_vocab_size),
            steal_chunk
        };
        static bool smem_attr_uni[16] = {false};
        if (dev >= 0 && dev < 16 && !smem_attr_uni[dev]) {
            TORCH_CHECK(
                cudaFuncSetAttribute(
                    sm90_fused_lm_head_superchunk_kernel<1, ParamsUni>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(kSmemBytes)
                ) == cudaSuccess,
                "cudaFuncSetAttribute MaxDynamicSharedMemorySize (cluster1) failed"
            );
            smem_attr_uni[dev] = true;
        }
        sm90_fused_lm_head_superchunk_kernel<1, ParamsUni><<<grid, kCtaThreads, kSmemBytes, stream>>>(
            params,
            banned_ptr,
            target_ids_ptr,
            part_max_ptr,
            part_sum_ptr,
            part_tval_ptr,
            part_tid_ptr,
            tgt_lgt_ptr
        );
    }

    auto i64_opts = hidden_states.options().dtype(at::kLong);
    auto f32_opts = hidden_states.options().dtype(at::kFloat);

    at::Tensor prompt_ids_out, prompt_lps_out, prompt_ranks_out;
    int64_t* p_ids_ptr = nullptr;
    float* p_lps_ptr = nullptr;
    int64_t* p_ranks_ptr = nullptr;
    if (k_prompt >= 0 && target_ids_ptr != nullptr) {
        prompt_ids_out = at::empty({M, 1 + k_prompt}, i64_opts);
        prompt_lps_out = at::empty({M, 1 + k_prompt}, f32_opts);
        prompt_ranks_out = at::empty({M}, i64_opts);
        p_ids_ptr = prompt_ids_out.data_ptr<int64_t>();
        p_lps_ptr = prompt_lps_out.data_ptr<float>();
        p_ranks_ptr = prompt_ranks_out.data_ptr<int64_t>();
    }

    reduce_n_groups_topk_lse_kernel<<<static_cast<unsigned int>(M), 128, 0, stream>>>(
        static_cast<int32_t>(M),
        num_n_groups,
        static_cast<int32_t>(k_prompt),
        part_max_ptr,
        part_sum_ptr,
        part_tval_ptr,
        part_tid_ptr,
        target_ids_ptr,
        tgt_lgt_ptr,
        r_max_ptr,
        r_sum_ptr,
        t_vals_ptr,
        t_ids_ptr,
        p_ids_ptr,
        p_lps_ptr,
        p_ranks_ptr
    );

    at::Tensor sampled_ids_out, dec_ids_out, dec_lps_out, dec_ranks_out;
    if (logits_indices_opt.has_value() && logits_indices_opt->defined() && logits_indices_opt->numel() > 0) {
        at::Tensor idx_contig = logits_indices_opt->contiguous();
        const int64_t R = idx_contig.numel();
        sampled_ids_out = at::empty({R, 1}, i64_opts);
        int64_t* dec_ids_ptr = nullptr;
        float* dec_lps_ptr = nullptr;
        int64_t* dec_ranks_ptr = nullptr;
        if (k_decode >= 0) {
            dec_ids_out = at::empty({R, 1 + k_decode}, i64_opts);
            dec_lps_out = at::empty({R, 1 + k_decode}, f32_opts);
            dec_ranks_out = at::empty({R}, i64_opts);
            dec_ids_ptr = dec_ids_out.data_ptr<int64_t>();
            dec_lps_ptr = dec_lps_out.data_ptr<float>();
            dec_ranks_ptr = dec_ranks_out.data_ptr<int64_t>();
        }
        if (idx_contig.scalar_type() == at::kInt) {
            extract_decode_topk_kernel<int32_t><<<static_cast<unsigned int>(R), kMaxTopK, 0, stream>>>(
                static_cast<int32_t>(R),
                static_cast<int32_t>(k_decode),
                idx_contig.data_ptr<int32_t>(),
                r_max_ptr,
                r_sum_ptr,
                t_vals_ptr,
                t_ids_ptr,
                sampled_ids_out.data_ptr<int64_t>(),
                dec_ids_ptr,
                dec_lps_ptr,
                dec_ranks_ptr
            );
        } else {
            at::Tensor idx_i64 = idx_contig.to(at::kLong);
            extract_decode_topk_kernel<int64_t><<<static_cast<unsigned int>(R), kMaxTopK, 0, stream>>>(
                static_cast<int32_t>(R),
                static_cast<int32_t>(k_decode),
                idx_i64.data_ptr<int64_t>(),
                r_max_ptr,
                r_sum_ptr,
                t_vals_ptr,
                t_ids_ptr,
                sampled_ids_out.data_ptr<int64_t>(),
                dec_ids_ptr,
                dec_lps_ptr,
                dec_ranks_ptr
            );
        }
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {
        prompt_ids_out,
        prompt_lps_out,
        prompt_ranks_out,
        sampled_ids_out,
        dec_ids_out,
        dec_lps_out,
        dec_ranks_out
    };
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "fused_lm_head_topk_forward",
        &fused_lm_head_topk_forward,
        "SM90 TMA+WGMMA On-Chip Fused lm_head + Online FP32 LSE + TopK-64 + Unified Decode TopK"
    );
}
