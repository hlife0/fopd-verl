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
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace fopd_p3b {

using namespace cute;

constexpr int kHalfBM = 64;
constexpr int kBM = 128;              // 2 Cooperative Consumer WarpGroups x 64 rows
constexpr int kBK = 64;
constexpr int kStages = 4;            // 4-stage TMA + warpgroup_wait<2>() async WGMMA pipeline
constexpr int kConsumerThreads = 256; // 2 Consumer WarpGroups (232 regs/thread via setmaxnreg)
constexpr int kCtaThreads = 384;      // + 1 TMA Producer WarpGroup (40 regs/thread via setmaxnreg)

using ElementBF16 = cutlass::bfloat16_t;
using SmemLayoutAtom = cute::GMMA::Layout_K_SW128_Atom<ElementBF16>;
using StrideMK = cute::Stride<int64_t, Int<1>>;

__device__ __forceinline__ void wg_bar_sync_p3b(int wg_id) {
    uint32_t bar_id = static_cast<uint32_t>(2 + wg_id);
    asm volatile("bar.sync %0, 128;\n" :: "r"(bar_id) : "memory");
}

// =============================================================================
// 1. 64-SM Persistent Along-M TMA-Multicast BF16 Linear ([BM=128, BN=256, BK=64])
// =============================================================================
constexpr int kLinBN = 256;

using LinSmemLayoutHalfA = decltype(tile_to_shape(
    SmemLayoutAtom{},
    make_shape(Int<kHalfBM>{}, Int<kBK>{}, Int<kStages>{}),
    Step<_1, _2, _3>{}
));
using LinSmemLayoutB = decltype(tile_to_shape(
    SmemLayoutAtom{},
    make_shape(Int<kLinBN>{}, Int<kBK>{}, Int<kStages>{}),
    Step<_1, _2, _3>{}
));
using LinTiledMma = decltype(make_tiled_mma(
    cute::SM90_64x256x16_F32BF16BF16_SS<cute::GMMA::Major::K, cute::GMMA::Major::K>{}
));

struct LinSharedStorage {
    cute::array_aligned<ElementBF16, cute::cosize_v<LinSmemLayoutHalfA>, 128> smem_A0; // 32 KiB
    cute::array_aligned<ElementBF16, cute::cosize_v<LinSmemLayoutHalfA>, 128> smem_A1; // 32 KiB
    cute::array_aligned<ElementBF16, cute::cosize_v<LinSmemLayoutB>, 128> smem_B;      // 128 KiB
    alignas(128) __nv_bfloat16 sOut_wg[2][32][kLinBN];                                 // 32 KiB
    int32_t s_n_tile[kStages];
    alignas(16) cutlass::arch::ClusterTransactionBarrier full_bar[kStages];
    alignas(16) cutlass::arch::ClusterTransactionBarrier empty_bar[kStages];
}; // Total <= 232,448 bytes!

static_assert(sizeof(LinSharedStorage) <= 232448, "LinSharedStorage exceeds H800 SMEM limit");

template <class TmaA, class TmaB>
struct LinTmaParams {
    TmaA tma_a;
    TmaB tma_b;
    __nv_bfloat16* out_ptr;
    int32_t* work_counters;
    int32_t M;
    int32_t N;
    int32_t K;
    int32_t num_m_tiles;
    int32_t num_n_tiles;
    int32_t n_Group_stride;
};

template <int kClusterM, class ParamsT>
__global__ __cluster_dims__(kClusterM, 1, 1) __launch_bounds__(kCtaThreads, 1)
void sm90_64sm_mcast_linear_kernel(const __grid_constant__ ParamsT params) {
    extern __shared__ char smem_buf[];
    LinSharedStorage& smem = *reinterpret_cast<LinSharedStorage*>(smem_buf);

    const int tid = threadIdx.x;
    const int pid_m = blockIdx.x; // 0 .. num_m_tiles - 1 (all M-tiles co-resident when num_m_tiles <= 16!)
    const int n_slot = blockIdx.y; // persistent N worker slot 0 .. n_Group_stride - 1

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

    const int m_base = pid_m * kBM;
    const int valid_rows = max(0, min(kBM, params.M - m_base));
    const bool has_half1 = (valid_rows > kHalfBM);
    const int num_k_tiles = params.K / kBK;

    constexpr uint32_t kTxFull = static_cast<uint32_t>((2 * kHalfBM * kBK + kLinBN * kBK) * sizeof(ElementBF16));
    constexpr uint32_t kTxHalf = static_cast<uint32_t>((kHalfBM * kBK + kLinBN * kBK) * sizeof(ElementBF16));
    const uint32_t tx_bytes = has_half1 ? kTxFull : kTxHalf;

    if (valid_rows > 0) {
        if (tid >= kConsumerThreads) {
            cutlass::arch::warpgroup_reg_dealloc<40>();
            if (tid == kConsumerThreads) {
                const uint32_t cta_rank = (kClusterM > 1) ? cute::block_rank_in_cluster() : 0u;
                constexpr uint16_t kMcastMask = static_cast<uint16_t>((1u << kClusterM) - 1u);

                Tensor sA0 = make_tensor(make_smem_ptr(smem.smem_A0.data()), LinSmemLayoutHalfA{});
                Tensor sA1 = make_tensor(make_smem_ptr(smem.smem_A1.data()), LinSmemLayoutHalfA{});
                Tensor sB  = make_tensor(make_smem_ptr(smem.smem_B.data()),  LinSmemLayoutB{});
                Tensor mA  = params.tma_a.get_tma_tensor(make_shape(params.M, params.K));
                Tensor mB  = params.tma_b.get_tma_tensor(make_shape(params.N, params.K));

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
                const bool use_dyn_steal = (kClusterM == 1) && (params.work_counters != nullptr);

                auto issue_n_tile = [&](int n_tile) {
                    Tensor gB_n = local_tile(mB, make_shape(Int<kLinBN>{}, Int<kBK>{}), make_coord(n_tile, _));
                    Tensor tBgB = cta_tma_b.partition_S(gB_n);
                    for (int kt = 0; kt < num_k_tiles; ++kt) {
                        if (prod_step >= kStages) {
                            smem.empty_bar[prod_stage].wait(empty_phase[prod_stage]);
                            empty_phase[prod_stage] ^= 1u;
                        }
                        if (kt == 0) {
                            smem.s_n_tile[prod_stage] = n_tile;
                            __threadfence_block();
                        }
                        smem.full_bar[prod_stage].arrive_and_expect_tx(tx_bytes);
                        uint64_t* bar_ptr = reinterpret_cast<uint64_t*>(&smem.full_bar[prod_stage]);
                        cute::copy(params.tma_a.with(*bar_ptr), tAgA0(_, _, _, kt), tAsA0(_, _, _, prod_stage));
                        if (has_half1) {
                            cute::copy(params.tma_a.with(*bar_ptr), tAgA1(_, _, _, kt), tAsA1(_, _, _, prod_stage));
                        }
                        if constexpr (kClusterM > 1) {
                            cute::copy(params.tma_b.with(*bar_ptr, kMcastMask), tBgB(_, _, _, kt), tBsB(_, _, _, prod_stage));
                        } else {
                            cute::copy(params.tma_b.with(*bar_ptr), tBgB(_, _, _, kt), tBsB(_, _, _, prod_stage));
                        }
                        ++prod_step;
                        prod_stage = (prod_stage == kStages - 1) ? 0 : (prod_stage + 1);
                    }
                };

                if (use_dyn_steal) {
                    while (true) {
                        int n_tile = atomicAdd(&params.work_counters[pid_m], 1);
                        if (n_tile >= params.num_n_tiles) {
                            break;
                        }
                        issue_n_tile(n_tile);
                    }
                } else {
                    for (int n_tile = n_slot; n_tile < params.num_n_tiles; n_tile += params.n_Group_stride) {
                        issue_n_tile(n_tile);
                    }
                }

                if (prod_step >= kStages) {
                    smem.empty_bar[prod_stage].wait(empty_phase[prod_stage]);
                    empty_phase[prod_stage] ^= 1u;
                }
                smem.s_n_tile[prod_stage] = -1;
                __threadfence_block();
                smem.full_bar[prod_stage].arrive();
            }
        } else {
            cutlass::arch::warpgroup_reg_alloc<232>();

            const int wg_id = tid >> 7;
            const int wg_tid = tid & 127;
            const int wg_warp = wg_tid >> 5;
            const int lane = tid & 31;
            const bool wg_active = (wg_id == 0) || has_half1;
            const uint32_t peer_cta = static_cast<uint32_t>(tid & (kClusterM - 1));

            auto arrive_empty = [&](int stage) {
                if constexpr (kClusterM > 1) {
                    smem.empty_bar[stage].arrive(peer_cta);
                } else {
                    smem.empty_bar[stage].arrive();
                }
            };
            auto adv_stage = [](int s) -> int { return (s == kStages - 1) ? 0 : (s + 1); };

            ElementBF16* my_a = (wg_id == 0) ? smem.smem_A0.data() : smem.smem_A1.data();
            Tensor sA = make_tensor(make_smem_ptr(my_a), LinSmemLayoutHalfA{});
            Tensor sB = make_tensor(make_smem_ptr(smem.smem_B.data()), LinSmemLayoutB{});

            LinTiledMma tiled_mma;
            auto thr_mma = tiled_mma.get_thread_slice(wg_tid);
            Tensor tCsA = thr_mma.partition_A(sA);
            Tensor tCsB = thr_mma.partition_B(sB);
            Tensor tCrA = thr_mma.make_fragment_A(tCsA);
            Tensor tCrB = thr_mma.make_fragment_B(tCsB);
            Tensor cC = make_identity_tensor(make_shape(Int<kHalfBM>{}, Int<kLinBN>{}));
            Tensor tCcC = thr_mma.partition_C(cC);

            int cons_stage = 0;
            uint32_t full_phase[kStages] = {0};

            if (!wg_active) {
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

                    for (int kt = 2; kt < num_k_tiles; ++kt) {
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
                while (true) {
                    // Peeled kt = 0 (delivers dynamic n_tile or -1 sentinel)
                    smem.full_bar[cons_stage].wait(full_phase[cons_stage]);
                    full_phase[cons_stage] ^= 1u;
                    const int n_tile = smem.s_n_tile[cons_stage];
                    if (n_tile < 0) {
                        break;
                    }
                    Tensor accum = partition_fragment_C(tiled_mma, make_shape(Int<kHalfBM>{}, Int<kLinBN>{}));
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

                    // Peeled kt = 1
                    smem.full_bar[cons_stage].wait(full_phase[cons_stage]);
                    full_phase[cons_stage] ^= 1u;
                    cute::warpgroup_arrive();
                    cute::gemm(tiled_mma, tCrA(_, _, _, cons_stage), tCrB(_, _, _, cons_stage), accum);
                    cute::warpgroup_commit_batch();
                    int stage_m1 = cons_stage;
                    cons_stage = adv_stage(cons_stage);

                    for (int kt = 2; kt < num_k_tiles; ++kt) {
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

                    // Coalesced 128-bit uint4 (8 x BF16) global store via private sOut_wg[wg_id][32][256]
                    const int n_base = n_tile * kLinBN;
                    const int col_vec = lane * 8; // 32 lanes * 8 BF16 = 256 columns!
                    #pragma unroll
                    for (int half_pass = 0; half_pass < 2; ++half_pass) {
                        const int row_base_in_wg = half_pass * 32;
                        if (wg_id * kHalfBM + row_base_in_wg >= valid_rows) break;
                        if ((wg_warp >> 1) == half_pass) {
                            #pragma unroll
                            for (int i = 0; i < cute::size(accum); ++i) {
                                const int lr = static_cast<int>(cute::get<0>(tCcC(i))) - row_base_in_wg;
                                const int lc = static_cast<int>(cute::get<1>(tCcC(i)));
                                smem.sOut_wg[wg_id][lr][lc] = __float2bfloat16(accum(i));
                            }
                        }
                        wg_bar_sync_p3b(wg_id);

                        const int sub_end = min(32, valid_rows - (wg_id * kHalfBM + row_base_in_wg));
                        for (int sr = wg_warp; sr < sub_end; sr += 4) {
                            const int gm = m_base + wg_id * kHalfBM + row_base_in_wg + sr;
                            uint4 v = *reinterpret_cast<const uint4*>(&smem.sOut_wg[wg_id][sr][col_vec]);
                            *reinterpret_cast<uint4*>(params.out_ptr + static_cast<int64_t>(gm) * params.N + n_base + col_vec) = v;
                        }
                        wg_bar_sync_p3b(wg_id);
                    }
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

// =============================================================================
// 2. 64-SM Persistent TMA-Multicast Dual-GEMM Register-Fused SwiGLU
//    Y = silu(X @ W_gate^T) * (X @ W_up^T), ZERO [M, 2*I] HBM write/read!
// =============================================================================
constexpr int kSwiBN = 128;

using SwiSmemLayoutB = decltype(tile_to_shape(
    SmemLayoutAtom{},
    make_shape(Int<kSwiBN>{}, Int<kBK>{}, Int<kStages>{}),
    Step<_1, _2, _3>{}
));
using SwiTiledMma = decltype(make_tiled_mma(
    cute::SM90_64x128x16_F32BF16BF16_SS<cute::GMMA::Major::K, cute::GMMA::Major::K>{}
));

struct SwiSharedStorage {
    cute::array_aligned<ElementBF16, cute::cosize_v<LinSmemLayoutHalfA>, 128> smem_A0; // 32 KiB
    cute::array_aligned<ElementBF16, cute::cosize_v<LinSmemLayoutHalfA>, 128> smem_A1; // 32 KiB
    cute::array_aligned<ElementBF16, cute::cosize_v<SwiSmemLayoutB>, 128> smem_Bg;     // 64 KiB (Gate)
    cute::array_aligned<ElementBF16, cute::cosize_v<SwiSmemLayoutB>, 128> smem_Bu;     // 64 KiB (Up)
    alignas(128) __nv_bfloat16 sOut_wg[2][32][kSwiBN];                                 // 16 KiB
    int32_t s_n_tile[kStages];
    alignas(16) cutlass::arch::ClusterTransactionBarrier full_bar[kStages];
    alignas(16) cutlass::arch::ClusterTransactionBarrier empty_bar[kStages];
}; // Total <= 232,448 bytes!

static_assert(sizeof(SwiSharedStorage) <= 232448, "SwiSharedStorage exceeds H800 SMEM limit");

template <class TmaA, class TmaB>
struct SwiTmaParams {
    TmaA tma_a;
    TmaB tma_bg;
    TmaB tma_bu;
    __nv_bfloat16* out_ptr;
    int32_t* work_counters;
    int32_t M;
    int32_t I;
    int32_t K;
    int32_t num_m_tiles;
    int32_t num_n_tiles;
    int32_t n_group_stride;
};

template <int kClusterM, class ParamsT>
__global__ __cluster_dims__(kClusterM, 1, 1) __launch_bounds__(kCtaThreads, 1)
void sm90_64sm_mcast_dual_swiglu_kernel(const __grid_constant__ ParamsT params) {
    extern __shared__ char smem_buf[];
    SwiSharedStorage& smem = *reinterpret_cast<SwiSharedStorage*>(smem_buf);

    const int tid = threadIdx.x;
    const int pid_m = blockIdx.x;
    const int n_slot = blockIdx.y;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < kStages; ++s) {
            smem.full_bar[s].init(1);
            smem.empty_bar[s].init(kConsumerThreads);
        }
        cute::prefetch_tma_descriptor(params.tma_a.get_tma_descriptor());
        cute::prefetch_tma_descriptor(params.tma_bg.get_tma_descriptor());
        cute::prefetch_tma_descriptor(params.tma_bu.get_tma_descriptor());
    }
    cutlass::arch::fence_barrier_init();
    if constexpr (kClusterM > 1) {
        cute::cluster_arrive_relaxed();
        cute::cluster_wait();
    }
    __syncthreads();

    const int m_base = pid_m * kBM;
    const int valid_rows = max(0, min(kBM, params.M - m_base));
    const bool has_half1 = (valid_rows > kHalfBM);
    const int num_k_tiles = params.K / kBK;

    constexpr uint32_t kTxFull = static_cast<uint32_t>((2 * kHalfBM * kBK + 2 * kSwiBN * kBK) * sizeof(ElementBF16));
    constexpr uint32_t kTxHalf = static_cast<uint32_t>((kHalfBM * kBK + 2 * kSwiBN * kBK) * sizeof(ElementBF16));
    const uint32_t tx_bytes = has_half1 ? kTxFull : kTxHalf;

    if (valid_rows > 0) {
        if (tid >= kConsumerThreads) {
            cutlass::arch::warpgroup_reg_dealloc<40>();
            if (tid == kConsumerThreads) {
                const uint32_t cta_rank = (kClusterM > 1) ? cute::block_rank_in_cluster() : 0u;
                constexpr uint16_t kMcastMask = static_cast<uint16_t>((1u << kClusterM) - 1u);

                Tensor sA0 = make_tensor(make_smem_ptr(smem.smem_A0.data()), LinSmemLayoutHalfA{});
                Tensor sA1 = make_tensor(make_smem_ptr(smem.smem_A1.data()), LinSmemLayoutHalfA{});
                Tensor sBg = make_tensor(make_smem_ptr(smem.smem_Bg.data()), SwiSmemLayoutB{});
                Tensor sBu = make_tensor(make_smem_ptr(smem.smem_Bu.data()), SwiSmemLayoutB{});
                Tensor mA  = params.tma_a.get_tma_tensor(make_shape(params.M, params.K));
                Tensor mBg = params.tma_bg.get_tma_tensor(make_shape(params.I, params.K));
                Tensor mBu = params.tma_bu.get_tma_tensor(make_shape(params.I, params.K));

                Tensor gA0 = local_tile(mA, make_shape(Int<kHalfBM>{}, Int<kBK>{}), make_coord(pid_m * 2, _));
                Tensor gA1 = local_tile(mA, make_shape(Int<kHalfBM>{}, Int<kBK>{}), make_coord(pid_m * 2 + 1, _));
                auto cta_tma_a  = params.tma_a.get_slice(Int<0>{});
                auto cta_tma_bg = params.tma_bg.get_slice(cta_rank);
                auto cta_tma_bu = params.tma_bu.get_slice(cta_rank);
                Tensor tAgA0 = cta_tma_a.partition_S(gA0);
                Tensor tAgA1 = cta_tma_a.partition_S(gA1);
                Tensor tAsA0 = cta_tma_a.partition_D(sA0);
                Tensor tAsA1 = cta_tma_a.partition_D(sA1);
                Tensor tBgsB = cta_tma_bg.partition_D(sBg);
                Tensor tBusB = cta_tma_bu.partition_D(sBu);

                int prod_step = 0;
                int prod_stage = 0;
                uint32_t empty_phase[kStages] = {0};
                const bool use_dyn_steal = (kClusterM == 1) && (params.work_counters != nullptr);

                auto issue_n_tile = [&](int n_tile) {
                    Tensor gBg_n = local_tile(mBg, make_shape(Int<kSwiBN>{}, Int<kBK>{}), make_coord(n_tile, _));
                    Tensor gBu_n = local_tile(mBu, make_shape(Int<kSwiBN>{}, Int<kBK>{}), make_coord(n_tile, _));
                    Tensor tBg_g = cta_tma_bg.partition_S(gBg_n);
                    Tensor tBu_g = cta_tma_bu.partition_S(gBu_n);
                    for (int kt = 0; kt < num_k_tiles; ++kt) {
                        if (prod_step >= kStages) {
                            smem.empty_bar[prod_stage].wait(empty_phase[prod_stage]);
                            empty_phase[prod_stage] ^= 1u;
                        }
                        if (kt == 0) {
                            smem.s_n_tile[prod_stage] = n_tile;
                            __threadfence_block();
                        }
                        smem.full_bar[prod_stage].arrive_and_expect_tx(tx_bytes);
                        uint64_t* bar_ptr = reinterpret_cast<uint64_t*>(&smem.full_bar[prod_stage]);
                        cute::copy(params.tma_a.with(*bar_ptr), tAgA0(_, _, _, kt), tAsA0(_, _, _, prod_stage));
                        if (has_half1) {
                            cute::copy(params.tma_a.with(*bar_ptr), tAgA1(_, _, _, kt), tAsA1(_, _, _, prod_stage));
                        }
                        if constexpr (kClusterM > 1) {
                            cute::copy(params.tma_bg.with(*bar_ptr, kMcastMask), tBg_g(_, _, _, kt), tBgsB(_, _, _, prod_stage));
                            cute::copy(params.tma_bu.with(*bar_ptr, kMcastMask), tBu_g(_, _, _, kt), tBusB(_, _, _, prod_stage));
                        } else {
                            cute::copy(params.tma_bg.with(*bar_ptr), tBg_g(_, _, _, kt), tBgsB(_, _, _, prod_stage));
                            cute::copy(params.tma_bu.with(*bar_ptr), tBu_g(_, _, _, kt), tBusB(_, _, _, prod_stage));
                        }
                        ++prod_step;
                        prod_stage = (prod_stage == kStages - 1) ? 0 : (prod_stage + 1);
                    }
                };

                if (use_dyn_steal) {
                    while (true) {
                        int n_tile = atomicAdd(&params.work_counters[pid_m], 1);
                        if (n_tile >= params.num_n_tiles) {
                            break;
                        }
                        issue_n_tile(n_tile);
                    }
                } else {
                    for (int n_tile = n_slot; n_tile < params.num_n_tiles; n_tile += params.n_group_stride) {
                        issue_n_tile(n_tile);
                    }
                }

                if (prod_step >= kStages) {
                    smem.empty_bar[prod_stage].wait(empty_phase[prod_stage]);
                    empty_phase[prod_stage] ^= 1u;
                }
                smem.s_n_tile[prod_stage] = -1;
                __threadfence_block();
                smem.full_bar[prod_stage].arrive();
            }
        } else {
            cutlass::arch::warpgroup_reg_alloc<232>();

            const int wg_id = tid >> 7;
            const int wg_tid = tid & 127;
            const int wg_warp = wg_tid >> 5;
            const int lane = tid & 31;
            const bool wg_active = (wg_id == 0) || has_half1;
            const uint32_t peer_cta = static_cast<uint32_t>(tid & (kClusterM - 1));

            auto arrive_empty = [&](int stage) {
                if constexpr (kClusterM > 1) {
                    smem.empty_bar[stage].arrive(peer_cta);
                } else {
                    smem.empty_bar[stage].arrive();
                }
            };
            auto adv_stage = [](int s) -> int { return (s == kStages - 1) ? 0 : (s + 1); };

            ElementBF16* my_a = (wg_id == 0) ? smem.smem_A0.data() : smem.smem_A1.data();
            Tensor sA  = make_tensor(make_smem_ptr(my_a), LinSmemLayoutHalfA{});
            Tensor sBg = make_tensor(make_smem_ptr(smem.smem_Bg.data()), SwiSmemLayoutB{});
            Tensor sBu = make_tensor(make_smem_ptr(smem.smem_Bu.data()), SwiSmemLayoutB{});

            SwiTiledMma mma_g;
            SwiTiledMma mma_u;
            auto thr_g = mma_g.get_thread_slice(wg_tid);
            auto thr_u = mma_u.get_thread_slice(wg_tid);
            Tensor tCsA  = thr_g.partition_A(sA);
            Tensor tCsBg = thr_g.partition_B(sBg);
            Tensor tCsBu = thr_u.partition_B(sBu);
            Tensor tCrA  = thr_g.make_fragment_A(tCsA);
            Tensor tCrBg = thr_g.make_fragment_B(tCsBg);
            Tensor tCrBu = thr_u.make_fragment_B(tCsBu);
            Tensor cC = make_identity_tensor(make_shape(Int<kHalfBM>{}, Int<kSwiBN>{}));
            Tensor tCcC = thr_g.partition_C(cC);

            int cons_stage = 0;
            uint32_t full_phase[kStages] = {0};

            if (!wg_active) {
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

                    for (int kt = 2; kt < num_k_tiles; ++kt) {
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
                while (true) {
                    // Peeled kt = 0 (delivers dynamic n_tile or -1 sentinel)
                    smem.full_bar[cons_stage].wait(full_phase[cons_stage]);
                    full_phase[cons_stage] ^= 1u;
                    const int n_tile = smem.s_n_tile[cons_stage];
                    if (n_tile < 0) {
                        break;
                    }
                    Tensor acc_g = partition_fragment_C(mma_g, make_shape(Int<kHalfBM>{}, Int<kSwiBN>{}));
                    Tensor acc_u = partition_fragment_C(mma_u, make_shape(Int<kHalfBM>{}, Int<kSwiBN>{}));
                    cute::warpgroup_arrive();
                    mma_g.accumulate_ = cute::GMMA::ScaleOut::Zero;
                    mma_u.accumulate_ = cute::GMMA::ScaleOut::Zero;
                    #pragma unroll
                    for (int kb = 0; kb < cute::size<2>(tCrA); ++kb) {
                        cute::gemm(mma_g, tCrA(_, _, kb, cons_stage), tCrBg(_, _, kb, cons_stage), acc_g);
                        cute::gemm(mma_u, tCrA(_, _, kb, cons_stage), tCrBu(_, _, kb, cons_stage), acc_u);
                        mma_g.accumulate_ = cute::GMMA::ScaleOut::One;
                        mma_u.accumulate_ = cute::GMMA::ScaleOut::One;
                    }
                    cute::warpgroup_commit_batch();
                    int stage_m2 = cons_stage;
                    cons_stage = adv_stage(cons_stage);

                    // Peeled kt = 1
                    smem.full_bar[cons_stage].wait(full_phase[cons_stage]);
                    full_phase[cons_stage] ^= 1u;
                    cute::warpgroup_arrive();
                    cute::gemm(mma_g, tCrA(_, _, _, cons_stage), tCrBg(_, _, _, cons_stage), acc_g);
                    cute::gemm(mma_u, tCrA(_, _, _, cons_stage), tCrBu(_, _, _, cons_stage), acc_u);
                    cute::warpgroup_commit_batch();
                    int stage_m1 = cons_stage;
                    cons_stage = adv_stage(cons_stage);

                    for (int kt = 2; kt < num_k_tiles; ++kt) {
                        smem.full_bar[cons_stage].wait(full_phase[cons_stage]);
                        full_phase[cons_stage] ^= 1u;
                        cute::warpgroup_arrive();
                        cute::gemm(mma_g, tCrA(_, _, _, cons_stage), tCrBg(_, _, _, cons_stage), acc_g);
                        cute::gemm(mma_u, tCrA(_, _, _, cons_stage), tCrBu(_, _, _, cons_stage), acc_u);
                        cute::warpgroup_commit_batch();
                        cute::warpgroup_wait<2>();
                        arrive_empty(stage_m2);
                        stage_m2 = stage_m1;
                        stage_m1 = cons_stage;
                        cons_stage = adv_stage(cons_stage);
                    }
                    cute::warpgroup_wait<0>();
                    cute::warpgroup_fence_operand(acc_g);
                    cute::warpgroup_fence_operand(acc_u);
                    arrive_empty(stage_m2);
                    arrive_empty(stage_m1);

                    // In-register SwiGLU: silu(gate) * up -> coalesced global BF16 store (64-bit uint2 = 4 BF16s/lane)
                    const int n_base = n_tile * kSwiBN;
                    const int col_vec = lane * 4; // 32 lanes * 4 BF16 = 128 columns!
                    #pragma unroll
                    for (int half_pass = 0; half_pass < 2; ++half_pass) {
                        const int row_base_in_wg = half_pass * 32;
                        if (wg_id * kHalfBM + row_base_in_wg >= valid_rows) break;
                        if ((wg_warp >> 1) == half_pass) {
                            #pragma unroll
                            for (int i = 0; i < cute::size(acc_g); ++i) {
                                const int lr = static_cast<int>(cute::get<0>(tCcC(i))) - row_base_in_wg;
                                const int lc = static_cast<int>(cute::get<1>(tCcC(i)));
                                float g = acc_g(i);
                                float u = acc_u(i);
                                float val = (g / (1.0f + __expf(-g))) * u;
                                smem.sOut_wg[wg_id][lr][lc] = __float2bfloat16(val);
                            }
                        }
                        wg_bar_sync_p3b(wg_id);

                        const int sub_end = min(32, valid_rows - (wg_id * kHalfBM + row_base_in_wg));
                        for (int sr = wg_warp; sr < sub_end; sr += 4) {
                            const int gm = m_base + wg_id * kHalfBM + row_base_in_wg + sr;
                            uint2 v = *reinterpret_cast<const uint2*>(&smem.sOut_wg[wg_id][sr][col_vec]);
                            *reinterpret_cast<uint2*>(params.out_ptr + static_cast<int64_t>(gm) * params.I + n_base + col_vec) = v;
                        }
                        wg_bar_sync_p3b(wg_id);
                    }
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

} // namespace fopd_p3b

using namespace fopd_p3b;

namespace {

int get_p3b_mcast_cluster_cfg() {
    static int cfg = -1;
    if (cfg < 0) {
        const char* env = std::getenv("FOPD_MCAST_CLUSTER");
        cfg = (env != nullptr && env[0] != '\0') ? std::atoi(env) : 1;
    }
    return cfg;
}

int32_t* get_p3b_zeroed_work_counters(int dev, int32_t num_m_tiles, cudaStream_t stream, at::Tensor& fallback_tensor) {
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
        TORCH_CHECK(cudaMalloc(&ring_ptr[dev], kRingBytes) == cudaSuccess, "cudaMalloc p3b work_counters ring failed");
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
                    "cudaMemsetAsync p3b work_counters failed");
    }
    return ring_ptr[dev] + (slot_head[dev]++) * kMaxTilesPerSlot;
}

} // namespace

at::Tensor teacher_64sm_bf16_linear_forward(const at::Tensor& x, const at::Tensor& weight, int64_t sm_budget) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "x and weight must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16, "BF16 required");
    TORCH_CHECK(weight.dim() == 2 && weight.is_contiguous(), "weight must be 2D contiguous [N, K]");

    auto orig_sizes = x.sizes().vec();
    const int64_t K = weight.size(1);
    const int64_t N = weight.size(0);
    TORCH_CHECK(x.size(-1) == K, "K mismatch");

    at::Tensor x_2d = x.is_contiguous() ? x.reshape({-1, K}) : x.contiguous().reshape({-1, K});
    const int64_t M = x_2d.size(0);
    orig_sizes.back() = N;
    if (M == 0) return at::empty(orig_sizes, x.options());

    if ((K % kBK) != 0 || (N % kLinBN) != 0 || (K / kBK) < 2) {
        return at::mm(x_2d, weight.t()).reshape(orig_sizes);
    }

    const int dev = x_2d.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    at::Tensor out_2d = at::empty({M, N}, x.options());

    const int32_t num_m_tiles = static_cast<int32_t>((M + kBM - 1) / kBM);
    const int32_t num_n_tiles = static_cast<int32_t>(N / kLinBN);
    const int32_t target_ctas = static_cast<int32_t>(sm_budget > 0 ? sm_budget : 64);
    const int32_t n_slots = std::max<int32_t>(1, std::min<int32_t>(num_n_tiles, target_ctas / num_m_tiles));

    const auto* ptr_A = reinterpret_cast<const ElementBF16*>(x_2d.data_ptr<at::BFloat16>());
    const auto* ptr_B = reinterpret_cast<const ElementBF16*>(weight.data_ptr<at::BFloat16>());
    auto* ptr_D = reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>());

    Tensor tensor_A = make_tensor(make_gmem_ptr(ptr_A), make_layout(make_shape(static_cast<int>(M), static_cast<int>(K)), StrideMK{K, Int<1>{}}));
    Tensor tensor_B = make_tensor(make_gmem_ptr(ptr_B), make_layout(make_shape(static_cast<int>(N), static_cast<int>(K)), StrideMK{K, Int<1>{}}));
    auto tma_a = make_tma_copy(SM90_TMA_LOAD{}, tensor_A, LinSmemLayoutHalfA{}(_, _, Int<0>{}), make_shape(Int<kHalfBM>{}, Int<kBK>{}), Int<1>{});

    constexpr size_t kSmemBytes = sizeof(LinSharedStorage);
    dim3 grid(static_cast<unsigned int>(num_m_tiles), static_cast<unsigned int>(n_slots), 1);

    const int cluster_cfg = get_p3b_mcast_cluster_cfg();
    at::Tensor fallback_counters;
    // Default cluster_cfg == 1: MPS-resilient 1-CTA cluster + lock-free per-pid_m atomic dynamic work-stealing.
    if (cluster_cfg >= 4 && target_ctas >= 128 && num_m_tiles >= 4 && (num_m_tiles % 4) == 0) {
        auto tma_b = make_tma_copy(SM90_TMA_LOAD_MULTICAST{}, tensor_B, LinSmemLayoutB{}(_, _, Int<0>{}), make_shape(Int<kLinBN>{}, Int<kBK>{}), Int<4>{});
        using P4 = LinTmaParams<decltype(tma_a), decltype(tma_b)>;
        P4 p{tma_a, tma_b, ptr_D, nullptr, static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K), num_m_tiles, num_n_tiles, n_slots};
        static bool a4[16] = {false};
        if (dev >= 0 && dev < 16 && !a4[dev]) {
            cudaFuncSetAttribute(sm90_64sm_mcast_linear_kernel<4, P4>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes));
            cudaFuncSetAttribute(sm90_64sm_mcast_linear_kernel<4, P4>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
            a4[dev] = true;
        }
        sm90_64sm_mcast_linear_kernel<4, P4><<<grid, kCtaThreads, kSmemBytes, stream>>>(p);
    } else if (cluster_cfg >= 2 && num_m_tiles >= 2 && (num_m_tiles % 2) == 0) {
        auto tma_b = make_tma_copy(SM90_TMA_LOAD_MULTICAST{}, tensor_B, LinSmemLayoutB{}(_, _, Int<0>{}), make_shape(Int<kLinBN>{}, Int<kBK>{}), Int<2>{});
        using P2 = LinTmaParams<decltype(tma_a), decltype(tma_b)>;
        P2 p{tma_a, tma_b, ptr_D, nullptr, static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K), num_m_tiles, num_n_tiles, n_slots};
        static bool a2[16] = {false};
        if (dev >= 0 && dev < 16 && !a2[dev]) {
            cudaFuncSetAttribute(sm90_64sm_mcast_linear_kernel<2, P2>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes));
            a2[dev] = true;
        }
        sm90_64sm_mcast_linear_kernel<2, P2><<<grid, kCtaThreads, kSmemBytes, stream>>>(p);
    } else {
        int32_t* work_counters_ptr = get_p3b_zeroed_work_counters(dev, num_m_tiles, stream, fallback_counters);
        auto tma_b = make_tma_copy(SM90_TMA_LOAD{}, tensor_B, LinSmemLayoutB{}(_, _, Int<0>{}), make_shape(Int<kLinBN>{}, Int<kBK>{}), Int<1>{});
        using P1 = LinTmaParams<decltype(tma_a), decltype(tma_b)>;
        P1 p{tma_a, tma_b, ptr_D, work_counters_ptr, static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K), num_m_tiles, num_n_tiles, n_slots};
        static bool a1[16] = {false};
        if (dev >= 0 && dev < 16 && !a1[dev]) {
            cudaFuncSetAttribute(sm90_64sm_mcast_linear_kernel<1, P1>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes));
            a1[dev] = true;
        }
        sm90_64sm_mcast_linear_kernel<1, P1><<<grid, kCtaThreads, kSmemBytes, stream>>>(p);
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_2d.reshape(orig_sizes);
}

at::Tensor teacher_64sm_bf16_dual_swiglu_forward(const at::Tensor& x, const at::Tensor& gate_up_weight, int64_t sm_budget) {
    TORCH_CHECK(x.is_cuda() && gate_up_weight.is_cuda(), "x and gate_up_weight must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && gate_up_weight.scalar_type() == at::kBFloat16, "BF16 required");
    TORCH_CHECK(gate_up_weight.dim() == 2 && gate_up_weight.is_contiguous(), "gate_up_weight must be 2D contiguous [2*I, K]");

    auto orig_sizes = x.sizes().vec();
    const int64_t K = gate_up_weight.size(1);
    const int64_t two_I = gate_up_weight.size(0);
    TORCH_CHECK((two_I % 2) == 0 && x.size(-1) == K, "Invalid gate_up_weight dimensions");
    const int64_t I = two_I / 2;

    at::Tensor x_2d = x.is_contiguous() ? x.reshape({-1, K}) : x.contiguous().reshape({-1, K});
    const int64_t M = x_2d.size(0);
    orig_sizes.back() = I;
    if (M == 0) return at::empty(orig_sizes, x.options());

    TORCH_CHECK((K % kBK) == 0 && (I % kSwiBN) == 0 && (K / kBK) >= 2, "Dimensions must be multiples of 128/64");

    const int dev = x_2d.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    at::Tensor out_2d = at::empty({M, I}, x.options());

    const int32_t num_m_tiles = static_cast<int32_t>((M + kBM - 1) / kBM);
    const int32_t num_n_tiles = static_cast<int32_t>(I / kSwiBN);
    const int32_t target_ctas = static_cast<int32_t>(sm_budget > 0 ? sm_budget : 64);
    const int32_t n_slots = std::max<int32_t>(1, std::min<int32_t>(num_n_tiles, target_ctas / num_m_tiles));

    const auto* ptr_A  = reinterpret_cast<const ElementBF16*>(x_2d.data_ptr<at::BFloat16>());
    const auto* ptr_Bg = reinterpret_cast<const ElementBF16*>(gate_up_weight.data_ptr<at::BFloat16>());
    const auto* ptr_Bu = ptr_Bg + (I * K);
    auto* ptr_D = reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>());

    Tensor tensor_A  = make_tensor(make_gmem_ptr(ptr_A),  make_layout(make_shape(static_cast<int>(M), static_cast<int>(K)), StrideMK{K, Int<1>{}}));
    Tensor tensor_Bg = make_tensor(make_gmem_ptr(ptr_Bg), make_layout(make_shape(static_cast<int>(I), static_cast<int>(K)), StrideMK{K, Int<1>{}}));
    Tensor tensor_Bu = make_tensor(make_gmem_ptr(ptr_Bu), make_layout(make_shape(static_cast<int>(I), static_cast<int>(K)), StrideMK{K, Int<1>{}}));
    auto tma_a = make_tma_copy(SM90_TMA_LOAD{}, tensor_A, LinSmemLayoutHalfA{}(_, _, Int<0>{}), make_shape(Int<kHalfBM>{}, Int<kBK>{}), Int<1>{});

    constexpr size_t kSmemBytes = sizeof(SwiSharedStorage);
    dim3 grid(static_cast<unsigned int>(num_m_tiles), static_cast<unsigned int>(n_slots), 1);

    const int cluster_cfg = get_p3b_mcast_cluster_cfg();
    at::Tensor fallback_counters;
    // Note: kSwiBN = 128 supports multicast up to Int<2> cleanly along 128-row SW128 atom boxes!
    if (cluster_cfg >= 2 && num_m_tiles >= 2 && (num_m_tiles % 2) == 0) {
        auto tma_bg = make_tma_copy(SM90_TMA_LOAD_MULTICAST{}, tensor_Bg, SwiSmemLayoutB{}(_, _, Int<0>{}), make_shape(Int<kSwiBN>{}, Int<kBK>{}), Int<2>{});
        auto tma_bu = make_tma_copy(SM90_TMA_LOAD_MULTICAST{}, tensor_Bu, SwiSmemLayoutB{}(_, _, Int<0>{}), make_shape(Int<kSwiBN>{}, Int<kBK>{}), Int<2>{});
        using P2 = SwiTmaParams<decltype(tma_a), decltype(tma_bg)>;
        P2 p{tma_a, tma_bg, tma_bu, ptr_D, nullptr, static_cast<int32_t>(M), static_cast<int32_t>(I), static_cast<int32_t>(K), num_m_tiles, num_n_tiles, n_slots};
        static bool a2[16] = {false};
        if (dev >= 0 && dev < 16 && !a2[dev]) {
            cudaFuncSetAttribute(sm90_64sm_mcast_dual_swiglu_kernel<2, P2>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes));
            a2[dev] = true;
        }
        sm90_64sm_mcast_dual_swiglu_kernel<2, P2><<<grid, kCtaThreads, kSmemBytes, stream>>>(p);
    } else {
        int32_t* work_counters_ptr = get_p3b_zeroed_work_counters(dev, num_m_tiles, stream, fallback_counters);
        auto tma_bg = make_tma_copy(SM90_TMA_LOAD{}, tensor_Bg, SwiSmemLayoutB{}(_, _, Int<0>{}), make_shape(Int<kSwiBN>{}, Int<kBK>{}), Int<1>{});
        auto tma_bu = make_tma_copy(SM90_TMA_LOAD{}, tensor_Bu, SwiSmemLayoutB{}(_, _, Int<0>{}), make_shape(Int<kSwiBN>{}, Int<kBK>{}), Int<1>{});
        using P1 = SwiTmaParams<decltype(tma_a), decltype(tma_bg)>;
        P1 p{tma_a, tma_bg, tma_bu, ptr_D, work_counters_ptr, static_cast<int32_t>(M), static_cast<int32_t>(I), static_cast<int32_t>(K), num_m_tiles, num_n_tiles, n_slots};
        static bool a1[16] = {false};
        if (dev >= 0 && dev < 16 && !a1[dev]) {
            cudaFuncSetAttribute(sm90_64sm_mcast_dual_swiglu_kernel<1, P1>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes));
            a1[dev] = true;
        }
        sm90_64sm_mcast_dual_swiglu_kernel<1, P1><<<grid, kCtaThreads, kSmemBytes, stream>>>(p);
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_2d.reshape(orig_sizes);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("teacher_64sm_bf16_linear_forward", &teacher_64sm_bf16_linear_forward, "64-SM Persistent TMA-Multicast BF16 Linear");
    m.def("teacher_64sm_bf16_dual_swiglu_forward", &teacher_64sm_bf16_dual_swiglu_forward, "64-SM Persistent TMA-Multicast BF16 Dual-GEMM SwiGLU");
}
