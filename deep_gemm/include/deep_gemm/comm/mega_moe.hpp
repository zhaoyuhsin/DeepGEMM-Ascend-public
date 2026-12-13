#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

#include <c_api/asc_simd.h>
#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>
#include <utils/debug/asc_assert.h>

namespace deep_gemm::mega_moe::comm {

constexpr uint32_t kNumThreadsPerWarp = 32;

// Start near the average nonempty source size; coprimality makes the row permutation bijective
__simt_callee__ __aicore__ constexpr uint32_t get_src_m_stride(uint32_t num_tokens, uint32_t num_src_ranks) {
    if (num_src_ranks <= 1)
        return 1;
    for (uint32_t stride = simt::ceil_div(num_tokens, num_src_ranks);; ++ stride) {
        uint32_t a = stride, b = num_tokens;
        while (b != 0) {
            const uint32_t remainder = a % b;
            a = b;
            b = remainder;
        }
        if (a == 1)
            return stride;
    }
}

// The predicate may advance work; true means the wait is complete
template <typename pred_t, typename print_timeout_t>
__aicore__ __forceinline__ void wait_until(const pred_t& pred, const print_timeout_t& print_timeout) {
    // 60 seconds at 1 GHz on Ascend 950DT
    constexpr uint64_t kNumTimeoutCycles = 60ull * 1'000'000'000;
    const auto start_cycle = static_cast<uint64_t>(asc_get_system_cycle());
    while (not pred()) {
        if (static_cast<uint64_t>(asc_get_system_cycle()) - start_cycle >= kNumTimeoutCycles) {
            print_timeout();
            trap();
        }
    }
}

__aicore__ inline void print_local_timeout(uint32_t rank_idx) {
    __asc_aicore::printf("MegaMoE local wait timeout: rank=%u core=%u\n", rank_idx, block_idx);
}

__aicore__ inline void print_peer_timeout(uint32_t rank_idx, uint32_t aiv_idx, uint32_t peer_idx,
                                         uint64_t prefix, bool wait_done) {
    __asc_aicore::printf("MegaMoE peer wait timeout: rank=%u aiv=%u peer=%u prefix=0x%llx wait_done=%u\n",
                         rank_idx, aiv_idx, peer_idx, prefix, wait_done);
}

template <const auto& kWorkspace>
__aicore__ inline bool is_block_ready(__gm__ uint8_t* buffer, layout::ProgressStage stage,
                                      uint32_t progress_slot_idx, uint32_t num_expected_completions) {
    constexpr auto& kConfig = kWorkspace.config;
    // Each shard increases monotonically; their sum cannot publish readiness early
    uint32_t completed = 0;
    #pragma unroll
    for (uint32_t shard_idx = 0; shard_idx < layout::kNumProgressShards; ++ shard_idx)
        completed += asc_load_dev(kWorkspace.progress.blocks.template get_ptr<uint8_t>(buffer,
            kConfig.get_progress_idx(stage, progress_slot_idx, shard_idx, kWorkspace.num_max_progress_blocks)));
    return completed >= num_expected_completions;
}

__aicore__ __forceinline__ void backoff(uint64_t cycles = 64u) {
    const auto until = static_cast<uint64_t>(asc_get_system_cycle()) + cycles;
    while (static_cast<uint64_t>(asc_get_system_cycle()) < until) {}
}

template <const auto& kWorkspace>
__aicore__ inline void wait_for_block(__gm__ uint8_t* buffer, uint32_t rank_idx, layout::ProgressStage stage,
                                      uint32_t progress_slot_idx, uint32_t num_expected_completions) {
    wait_until([&]() __aicore__ {
        if (is_block_ready<kWorkspace>(buffer, stage, progress_slot_idx, num_expected_completions))
            return true;
        backoff();
        return false;
    }, [&]() __aicore__ { print_local_timeout(rank_idx); });
}

// Work around SIMT lambda instantiation crashes in CANN 9.2 template VFs
#define DG_SIMT_WAIT_UNTIL(predicate, print_timeout) do { \
    const uint64_t wait_start_cycle = clock64(); \
    while (not (predicate)) { \
        if (static_cast<uint64_t>(clock64()) - wait_start_cycle >= 60ull * 1'650'000'000) { \
            print_timeout; \
            __trap(); \
        } \
    } \
} while (false)

// 枚举原版 M-block，连续同组的块共用一段，混合块必须限制在 ring 容量内。
template <const auto& kWorkspace, bool kLowLatency>
__aicore__ inline uint32_t build_pod_v4_schedule(__gm__ uint8_t* buffer, uint32_t rank_idx, uint32_t routed_blocks) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t kLocalExperts = kConfig.num_experts / kConfig.num_ranks;
    constexpr uint32_t kGroupRanks = kConfig.get_pod_union_group_ranks();
    constexpr uint32_t kMixedLimit = kConfig.get_num_ring_blocks() < layout::kNumCompletionMBlocks ?
        kConfig.get_num_ring_blocks() : layout::kNumCompletionMBlocks;
    const auto segments = kWorkspace.pod_v4_segments.get_ptr(buffer);
    if constexpr (kConfig.pod_union_sync == layout::PodUnionSync::kV5) {
        // 两组都能填满原版 M-block 且全部结果能留在 ring，才允许延后 C1。
        bool full_blocks = routed_blocks <= kConfig.get_num_ring_blocks();
        uint32_t local_blocks = 0;
        for (uint32_t expert = 0; expert < kLocalExperts and full_blocks; ++expert) {
            const auto prefix = kWorkspace.expert_src_m_end.get_ptr(buffer, expert * kConfig.src_m_end_gm_stride);
            const uint32_t total = asc_load_dev(prefix + kConfig.num_ranks - 1);
            const uint32_t lower = asc_load_dev(prefix + kGroupRanks - 1);
            full_blocks = lower % layout::BLOCK_M == 0 and total % layout::BLOCK_M == 0;
            local_blocks += (rank_idx < kGroupRanks ? lower : total - lower) / layout::BLOCK_M;
        }
        if (full_blocks and local_blocks != 0 and local_blocks < routed_blocks) {
            for (uint32_t i = 0; i < local_blocks; ++i)
                asc_store_dev(segments + i, local_blocks);
            for (uint32_t i = local_blocks; i < routed_blocks; ++i)
                asc_store_dev(segments + i, (1u << 24) | routed_blocks);
            return layout::kPodLagSchedule;
        }
    }
    uint32_t block = 0, begin = 0, traffic = layout::kPodUnionMixed;
    for (uint32_t expert = 0; expert < kLocalExperts; ++expert) {
        const auto prefix = kWorkspace.expert_src_m_end.get_ptr(buffer, expert * kConfig.src_m_end_gm_stride);
        const uint32_t total = asc_load_dev(prefix + kConfig.num_ranks - 1);
        const uint32_t lower_group_tokens = asc_load_dev(prefix + kGroupRanks - 1);
        const uint32_t first = expert & 1;
        const uint32_t split = ((rank_idx / kGroupRanks) ^ first) == 0 ? lower_group_tokens : total - lower_group_tokens;
        const uint32_t blocks = kConfig.template get_routed_m_blocks<kLowLatency>(total);
        for (uint32_t local_block = 0; local_block < blocks; ++local_block, ++block) {
            const auto rows = layout::get_expert_block_rows(total, blocks, local_block);
            const uint32_t kind = layout::get_pod_union_traffic(rows, split, first);
            if (kind != traffic or (traffic == layout::kPodUnionMixed and block - begin == kMixedLimit)) {
                for (; begin < block; ++begin)
                    asc_store_dev(segments + begin, (traffic << 24) | block);
                traffic = kind;
            }
        }
    }
    for (; begin < block; ++begin)
        asc_store_dev(segments + begin, (traffic << 24) | block);
    return layout::kPodFixedMSchedule;
}

// Dispatch, source prefixes, and optional reverse mapping share one VF lifetime
enum class MetadataPhase { kFull, kPreparePacked, kReceivePacked };

constexpr uint32_t kPackedInboxWords = 8, kPackedInboxBytes = 64;
constexpr uint64_t kPackedInboxTail = layout::kNumMaxRanks * kPackedInboxWords;
constexpr uint64_t kPackedInboxReady = 0x8080808080808080ull;

template <const auto& kWorkspace>
__aicore__ constexpr __gm__ uint64_t* packed_metadata_inbox(
    __gm__ uint8_t* buffer, uint64_t bank, uint32_t source_rank) {
    // 在未分配的 bank 尾部保留每个来源 rank 的一条 64 B 记录，宿主布局不变。
    static_assert(static_cast<uint64_t>(kWorkspace.config.num_experts) * layout::kNumFastSrcSlotsPerExpert
                  <= layout::kFastSrcMetadataBankElems - kPackedInboxTail);
    return kWorkspace.fast_src_metadata.get_ptr(buffer, (bank + 1) * layout::kFastSrcMetadataBankElems -
        kPackedInboxTail + source_rank * kPackedInboxWords);
}

// BS32 的 count 和 token-topk 索引各占 8 bit。每字节带到达位，
// 接收方等全部字节，允许 64 B DMA 以更细粒度变得可见。
__aicore__ constexpr uint64_t encode_packed_metadata(uint32_t count, uint32_t index, uint32_t weight) {
    const uint64_t payload = (static_cast<uint64_t>(count) << 40) |
                             (static_cast<uint64_t>(index) << 32) | weight;
    uint64_t tagged = kPackedInboxReady;
    #pragma unroll
    for (uint32_t byte = 0; byte < 7; ++byte)
        tagged |= ((payload >> (7 * byte)) & 0x7full) << (8 * byte);
    return tagged;
}

__aicore__ constexpr uint64_t decode_packed_metadata(uint64_t tagged) {
    uint64_t payload = 0;
    #pragma unroll
    for (uint32_t byte = 0; byte < 7; ++byte)
        payload |= ((tagged >> (8 * byte)) & 0x7full) << (7 * byte);
    return payload;
}

template <const auto& kWorkspace, bool kLowLatency, bool kTimer,
          MetadataPhase kPhase = MetadataPhase::kFull>
__simt_vf__ __aicore__ __launch_bounds__(layout::kNumDispatchThreads)
void build_metadata(__gm__ uint8_t* buffer, uint32_t num_tokens, uint32_t rank_idx, uint32_t core_idx,
                     __ubuf__ const int64_t* ub_offsets, __gm__ int32_t* cumulative_local_expert_recv_stats,
                     __gm__ int64_t* metadata_probe, __gm__ int64_t* metadata_detail, __ubuf__ uint64_t* outbox) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t kNumExpertsPerRank = kConfig.num_experts / kConfig.num_ranks;
    constexpr uint32_t kNumCountsPerSector = kL2SectorBytes / sizeof(uint32_t);
    // Cover destination ranks and one expert per sending thread group, within the core budget.
    const uint32_t num_metadata_cores = min(max(kConfig.num_ranks, simt::ceil_div(kConfig.num_experts, kNumCountsPerSector)), kNumAICores);
    const uint32_t thread_idx = threadIdx.x;
    // SIMT clock64 is independent from the Scalar system clock in the outer trace.
    const bool observe = kTimer and kLowLatency and kNumExpertsPerRank == 6 and metadata_probe != nullptr and thread_idx == 0;
    int64_t simt_start = 0, prep_done = 0, count_issued = 0, route_issued = 0;
    int64_t count_poll_started = 0, counts_seen = 0, prefix_issued = 0;
    const bool observe_waves = kTimer and kConfig.num_ranks == 64 and metadata_detail != nullptr and thread_idx < 32;
    int64_t wave_poll[2]{}, wave_loaded[2]{}, wave_stored[2]{}, wave_reduced[2]{}, wave_scan[2]{};
    if (observe)
        simt_start = clock64();

    alignas(32) __ubuf__ uint64_t ub_meta_bank[4];
    if constexpr (kLowLatency) {
        if (thread_idx == 0)
            ub_meta_bank[0] = (asc_ldcg(&kWorkspace.retired.get_ptr(buffer)->epoch) + 1ull) & 1ull;
    }

    const bool sends_metadata = kPhase != MetadataPhase::kReceivePacked and core_idx < num_metadata_cores;
    const uint32_t expert_begin = core_idx * kConfig.num_experts / num_metadata_cores;
    const uint32_t expert_end = (core_idx + 1) * kConfig.num_experts / num_metadata_cores;
    __ubuf__ uint32_t ub_expert_send_count[kConfig.num_experts];
    static_assert(sizeof(ub_expert_send_count) + kConfig.num_ranks * sizeof(int64_t) <= UBSizeBytes, "Metadata UB overflow");
    if (sends_metadata) {
        for (uint32_t expert_idx = expert_begin + thread_idx; expert_idx < expert_end; expert_idx += layout::kNumDispatchThreads)
            ub_expert_send_count[expert_idx] = 0;
    }
    // bank 的加载和计数清零彼此独立。只收 count 的核也要等 bank 可读。
    if (kLowLatency or sends_metadata)
        asc_syncthreads();
    const uint64_t meta_bank = kLowLatency ? ub_meta_bank[0] : 0ull;

    if (sends_metadata) {
        uint64_t next_epoch = 0;
        const auto expert_token_topk_idx = kWorkspace.expert_token_topk_idx.get_ptr(buffer);
        const uint32_t dst_rank_begin = expert_begin / kNumExpertsPerRank;
        const uint32_t dst_rank_end = simt::ceil_div(expert_end, kNumExpertsPerRank);
        // Overlap peer retirement checks with local route staging.
        if (thread_idx < kNumThreadsPerWarp) {
            // Previous peer completion retires metadata reads; growth still needs full retirement.
            const auto previous = __builtin_bit_cast(layout::RetiredState,
                                                     asc_ldcg(reinterpret_cast<__gm__ ulong4*>(kWorkspace.retired.get_ptr(buffer))));
            next_epoch = previous.epoch + 1;
            const bool metadata_reusable = previous.num_experts == kConfig.num_experts and
                kWorkspace.src_token_metadata.offset + kConfig.num_src_indices * sizeof(uint64_t) <= previous.metadata_end;
            // In URMA sentinel mode, expert_recv_count, fast_src_metadata, and combine_input are all double-buffered by
            // (epoch & 1), so steady-state metadata_reusable=true needs zero cross-rank peer-epoch polling.
            for (uint32_t peer_idx = dst_rank_begin + thread_idx; not metadata_reusable and peer_idx < dst_rank_end; peer_idx += kNumThreadsPerWarp) {
                const auto peer_base = layout::SymBuffer::map(buffer, peer_idx, ub_offsets);
                const auto peer_epoch_ptr = reinterpret_cast<__gm__ volatile uint64_t*>(&kWorkspace.retired.get_ptr(peer_base)->epoch);
                DG_SIMT_WAIT_UNTIL(*peer_epoch_ptr >= next_epoch - 1,
                    __asc_simt_vf::printf("MegaMoE prior retirement timeout: rank=%u core=%u peer=%u expected=%llu current=%llu\n",
                                          rank_idx, core_idx, peer_idx, next_epoch - 1, *peer_epoch_ptr));
            }
        } else {
            // Count and stage routes within this core's expert range
            for (uint32_t token_topk_idx = thread_idx - kNumThreadsPerWarp; token_topk_idx < num_tokens * kConfig.num_topk; token_topk_idx += layout::kNumDispatchThreads - kNumThreadsPerWarp) {
                const auto expert_idx = *kWorkspace.input.topk_idx.template get_ptr<uint32_t>(buffer, token_topk_idx);
                assert(expert_idx == ~uint32_t{0} or expert_idx < kConfig.num_experts);
                // Core 0 initializes every route's destination before publishing this epoch
                if (core_idx == 0)
                    *kWorkspace.token_dst_metadata.get_ptr(buffer, token_topk_idx) =
                        expert_idx == ~uint32_t{0} ? ~uint32_t{0} : (expert_idx / kNumExpertsPerRank << 24) | 0x00ffffffu;
                if (expert_idx < expert_begin or expert_idx >= expert_end)
                    continue;
                const uint32_t slot_idx = asc_atomic_add(ub_expert_send_count + expert_idx, 1u);
                expert_token_topk_idx[static_cast<uint64_t>(expert_idx) * kConfig.num_src_slots_per_expert + slot_idx] = token_topk_idx;
            }
        }
        // Retire each core's staging; core 0 also retires all route initialization
        asc_threadfence();
        asc_syncthreads();
        if (observe)
            prep_done = clock64();
        if (core_idx == 0 and thread_idx == 0) {
            *kWorkspace.dispatch_epoch.get_ptr(buffer) = next_epoch;
            if constexpr (not kLowLatency)
                asc_threadfence();
        }
        const auto send_counts = [&]() __aicore__ __simt_callee__ {
            for (uint32_t expert_idx = expert_begin + thread_idx; expert_idx < expert_end; expert_idx += layout::kNumDispatchThreads) {
                const auto remote_base = layout::SymBuffer::map(buffer, expert_idx / kNumExpertsPerRank, ub_offsets);
                asc_stcg(kWorkspace.expert_recv_count.get_ptr(remote_base,
                    meta_bank * layout::kNumMaxExperts + kConfig.get_expert_recv_idx(rank_idx, expert_idx % kNumExpertsPerRank)),
                    layout::kCountArrivalBit | ub_expert_send_count[expert_idx]);
                if (observe and expert_idx == 0)
                    count_issued = clock64();
            }
        };
        if constexpr (kPhase == MetadataPhase::kPreparePacked) {
            static_assert(kNumExpertsPerRank == 6 and kLowLatency);
            static_assert(kConfig.num_max_tokens_per_rank * kConfig.num_topk <= UINT8_MAX);
            if (thread_idx < (expert_end - expert_begin) / kNumExpertsPerRank * kPackedInboxWords) {
                const auto lane = thread_idx % kPackedInboxWords;
                const auto expert = expert_begin + thread_idx / kPackedInboxWords * kNumExpertsPerRank + lane;
                uint32_t count = 0, index = 0, weight = 0;
                if (lane < kNumExpertsPerRank) {
                    count = ub_expert_send_count[expert];
                    if (count != 0) {
                        index = expert_token_topk_idx[static_cast<uint64_t>(expert) * kConfig.num_src_slots_per_expert];
                        weight = *kWorkspace.input.topk_weights.template get_ptr<uint32_t>(buffer, index);
                    }
                }
                outbox[thread_idx] = encode_packed_metadata(count, index, weight);
            }
        } else if constexpr (kLowLatency) {
            send_counts();
        }
        // Each warp sends one expert at a time
        constexpr uint32_t kNumWarps = layout::kNumDispatchThreads / kNumThreadsPerWarp;
        const uint32_t lane_idx = thread_idx % kNumThreadsPerWarp;

        for (uint32_t expert_idx = expert_begin + thread_idx / kNumThreadsPerWarp;
             expert_idx < expert_end; expert_idx += kNumWarps) {
            const uint32_t num_send_tokens = ub_expert_send_count[expert_idx];
            if constexpr (kLowLatency)
                assert(num_send_tokens <= layout::kNumFastSrcSlotsPerExpert);
            const uint32_t dst_rank_idx = expert_idx / kNumExpertsPerRank;
            const uint32_t local_expert_idx = expert_idx % kNumExpertsPerRank;
            const auto remote_base = layout::SymBuffer::map(buffer, dst_rank_idx, ub_offsets);
            const auto token_topk_idx_ptr = expert_token_topk_idx + static_cast<uint64_t>(expert_idx) * kConfig.num_src_slots_per_expert;

            // Ship route weights with indices to avoid per-route remote Scalar reads
            constexpr uint32_t kInlineRows = kPhase == MetadataPhase::kPreparePacked ? 1 : 0;
            for (uint32_t slot_idx = lane_idx + kInlineRows; slot_idx < num_send_tokens; slot_idx += kNumThreadsPerWarp) {
                const uint32_t token_topk_idx = token_topk_idx_ptr[slot_idx];
                const uint32_t weight_bits = *kWorkspace.input.topk_weights.template get_ptr<uint32_t>(buffer, token_topk_idx);
                const auto dst_meta_ptr = kLowLatency
                    ? kWorkspace.fast_src_metadata.get_ptr(remote_base,
                        meta_bank * layout::kFastSrcMetadataBankElems +
                        kConfig.get_src_metadata_idx(local_expert_idx, rank_idx, slot_idx, layout::kNumFastSrcSlotsPerExpert))
                    : kWorkspace.src_token_metadata.get_ptr(remote_base,
                        kConfig.get_src_metadata_idx(local_expert_idx, rank_idx, slot_idx, 0));
                asc_stcg(dst_meta_ptr,
                    (static_cast<uint64_t>(weight_bits) << 32) | (kLowLatency ? layout::kRecordArrivalBit : 0) | token_topk_idx);
                if (observe and expert_idx == 0 and slot_idx == 0)
                    route_issued = clock64();
            }
        }
        if constexpr (not kLowLatency) {
            if (core_idx != 0 and thread_idx == 0)
                DG_SIMT_WAIT_UNTIL(*reinterpret_cast<__gm__ volatile uint64_t*>(kWorkspace.dispatch_epoch.get_ptr(buffer)) >= next_epoch,
                    __asc_simt_vf::printf("MegaMoE local route initialization timeout: rank=%u core=%u\n", rank_idx, core_idx));
            asc_threadfence();
            asc_syncthreads();
            send_counts();
        }
    }

    if constexpr (kPhase == MetadataPhase::kPreparePacked)
        return;

    // Retire outgoing counts while the first warp builds incoming prefixes.
    uint32_t num_contributed_m_blocks = 0, contributed_phase0_blocks = 0;
    for (uint32_t local_expert_idx = core_idx; thread_idx < kNumThreadsPerWarp and local_expert_idx < kNumExpertsPerRank; local_expert_idx += kNumAICores) {
        const auto src_m_end_ptr = kWorkspace.expert_src_m_end.get_ptr(buffer, local_expert_idx * kConfig.src_m_end_gm_stride);
        uint32_t carry = 0, num_src_ranks = 0;
        uint32_t first_group_tokens = 0, first_group_src_ranks = 0;
        if (observe)
            count_poll_started = clock64();
        for (uint32_t src_rank_begin = 0; src_rank_begin < kConfig.num_ranks; src_rank_begin += kNumThreadsPerWarp) {
            const uint32_t wave = src_rank_begin / kNumThreadsPerWarp;
            if (observe_waves and thread_idx == 0)
                wave_poll[wave] = clock64();
            const uint32_t src_rank_idx = src_rank_begin + thread_idx;
            uint32_t prefix = 0;
            if (src_rank_idx < kConfig.num_ranks) {
                if constexpr (kPhase == MetadataPhase::kReceivePacked) {
                    auto slot = packed_metadata_inbox<kWorkspace>(buffer, meta_bank, src_rank_idx) + local_expert_idx;
                    uint64_t tagged;
                    DG_SIMT_WAIT_UNTIL(((tagged = asc_ldcg(slot)) & kPackedInboxReady) == kPackedInboxReady,
                        __asc_simt_vf::printf("MegaMoE packed count timeout: core=%u expert=%u source=%u\n",
                                              core_idx, local_expert_idx, src_rank_idx));
                    if (observe_waves)
                        wave_loaded[wave] = clock64();
                    const auto payload = decode_packed_metadata(tagged);
                    prefix = static_cast<uint32_t>(payload >> 40);
                    if (prefix != 0) {
                        // 沿用 AIV1 的路由表接口，在发布前缀之前补齐本卡槽 0。
                        const auto first = kWorkspace.fast_src_metadata.get_ptr(buffer,
                            meta_bank * layout::kFastSrcMetadataBankElems +
                            kConfig.get_src_metadata_idx(local_expert_idx, src_rank_idx, 0,
                                                        layout::kNumFastSrcSlotsPerExpert));
                        asc_stcg(first, (payload << 32) | layout::kRecordArrivalBit | ((payload >> 32) & 0xffull));
                    }
                    asc_stcg(slot, uint64_t{0});
                } else {
                    const auto recv_count_ptr = reinterpret_cast<__gm__ volatile uint32_t*>(
                        kWorkspace.expert_recv_count.get_ptr(buffer,
                            meta_bank * layout::kNumMaxExperts + kConfig.get_expert_recv_idx(src_rank_idx, local_expert_idx)));
                    DG_SIMT_WAIT_UNTIL((prefix = *recv_count_ptr) != 0,
                        __asc_simt_vf::printf("MegaMoE source count timeout: core=%u expert=%u source=%u\n", core_idx, local_expert_idx, src_rank_idx));
                    if (observe_waves)
                        wave_loaded[wave] = clock64();
                    *recv_count_ptr = 0;
                    prefix &= layout::kCountValueMask;
                }
                *kWorkspace.expert_recv_stats.get_ptr(buffer, src_rank_idx * kNumExpertsPerRank + local_expert_idx) = prefix;
            }
            if (observe_waves)
                wave_stored[wave] = clock64();
            const uint32_t nonempty = prefix != 0;
            num_src_ranks += asc_reduce_add(nonempty);
            if (observe_waves and thread_idx == 0)
                wave_reduced[wave] = clock64();
            // The existing warp reduction observes the last wave's count loads and count clears.
            if (observe and src_rank_begin + kNumThreadsPerWarp >= kConfig.num_ranks)
                counts_seen = clock64();
            if constexpr ((kConfig.pod_union_phases or kConfig.pod_union_fixed_m) and kConfig.get_pod_union_group_ranks() < kNumThreadsPerWarp) {
                // EP32 的组边界在 warp 中间，独立计数前半 warp 的非空来源。
                first_group_src_ranks = asc_reduce_add(thread_idx < kConfig.get_pod_union_group_ranks() ? nonempty : 0u);
            }
            #pragma unroll
            for (uint32_t lane_offset = 1; lane_offset < kNumThreadsPerWarp; lane_offset *= 2) {
                const uint32_t previous = asc_shfl_up(prefix, lane_offset);
                if (thread_idx >= lane_offset)
                    prefix += previous;
            }
            prefix += carry;
            carry = asc_shfl(prefix, kNumThreadsPerWarp - 1);
            if constexpr (kConfig.pod_union_phases or kConfig.pod_union_fixed_m) {
                constexpr uint32_t kGroupRanks = kConfig.get_pod_union_group_ranks();
                if constexpr (kGroupRanks < kNumThreadsPerWarp) {
                    first_group_tokens = asc_shfl(prefix, kGroupRanks - 1);
                } else if (src_rank_begin + kNumThreadsPerWarp == kGroupRanks) {
                    first_group_tokens = carry;
                    first_group_src_ranks = num_src_ranks;
                }
            }
            if (src_rank_idx < kConfig.num_ranks)
                src_m_end_ptr[src_rank_idx] = prefix;
            if (observe_waves and thread_idx == 0)
                wave_scan[wave] = clock64();
        }
        if (thread_idx == 0) {
            if constexpr (kConfig.pod_union_phases or kConfig.pod_union_fixed_m) {
                const bool own_first_group = rank_idx < kConfig.get_pod_union_group_ranks();
                const uint32_t phase0_tokens = own_first_group ? first_group_tokens : carry - first_group_tokens;
                const uint32_t phase0_sources = own_first_group ? first_group_src_ranks : num_src_ranks - first_group_src_ranks;
                *kWorkspace.expert_src_m_stride.get_ptr(buffer, local_expert_idx) = get_src_m_stride(phase0_tokens, phase0_sources);
                *kWorkspace.expert_src_m_stride.get_ptr(buffer, kNumExpertsPerRank + local_expert_idx) =
                    get_src_m_stride(carry - phase0_tokens, num_src_ranks - phase0_sources);
                if constexpr (kConfig.pod_union_phases) {
                    const uint32_t phase0_blocks = kConfig.template get_routed_m_blocks<kLowLatency>(phase0_tokens);
                    contributed_phase0_blocks += phase0_blocks;
                    num_contributed_m_blocks += phase0_blocks + kConfig.template get_routed_m_blocks<kLowLatency>(carry - phase0_tokens);
                } else {
                    num_contributed_m_blocks += kConfig.template get_routed_m_blocks<kLowLatency>(carry);
                }
            } else {
                *kWorkspace.expert_src_m_stride.get_ptr(buffer, local_expert_idx) = get_src_m_stride(carry, num_src_ranks);
                num_contributed_m_blocks += kConfig.template get_routed_m_blocks<kLowLatency>(carry);
            }
            if (cumulative_local_expert_recv_stats != nullptr)
                asc_atomic_add(cumulative_local_expert_recv_stats + local_expert_idx, static_cast<int32_t>(carry));
        }
    }
    if (thread_idx < kNumThreadsPerWarp and core_idx < kNumExpertsPerRank) {
        asc_threadfence();
        if (thread_idx == 0) {
            if constexpr (kConfig.pod_union_phases) {
                asc_atomic_add(kWorkspace.pod_phase0_blocks.get_ptr(buffer), contributed_phase0_blocks);
                asc_threadfence();
            }
            asc_stcg(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx), layout::kMetadataPrefixesReady);
            if (observe)
                prefix_issued = clock64();
            asc_atomic_add(kWorkspace.routed_m_block_count.get_ptr(buffer), layout::kCountArrivalBit + num_contributed_m_blocks);
        }
    }
    if (thread_idx == 0) {
        const auto routed_m_block_count_ptr = reinterpret_cast<__gm__ volatile uint32_t*>(kWorkspace.routed_m_block_count.get_ptr(buffer));
        uint32_t packed_count;
        DG_SIMT_WAIT_UNTIL(((packed_count = *routed_m_block_count_ptr) & ~layout::kCountValueMask) == min(kNumExpertsPerRank, kNumAICores) * layout::kCountArrivalBit,
            __asc_simt_vf::printf("MegaMoE metadata count timeout: rank=%u core=%u packed_count=0x%x\n", rank_idx, core_idx, packed_count));
        // Publish diagnostic clocks after the native metadata flags are issued.
        if (observe) {
            const int64_t simt_end = clock64();
            metadata_probe[0] = simt_start;
            metadata_probe[1] = prep_done;
            metadata_probe[2] = count_issued;
            metadata_probe[3] = route_issued;
            metadata_probe[4] = count_poll_started;
            metadata_probe[5] = counts_seen;
            metadata_probe[6] = prefix_issued;
            metadata_probe[7] = simt_end;
        }
    }

    // 在原有前缀和 routed block count 都发布后再写探针。每个 lane 写自己的时间戳，离线取最大值。
    if (observe_waves) {
        #pragma unroll
        for (uint32_t wave = 0; wave < 2; ++wave) {
            auto slots = metadata_detail + wave * (3 + 2 * kNumThreadsPerWarp);
            if (thread_idx == 0) {
                slots[0] = wave_poll[wave];
                slots[1] = wave_reduced[wave];
                slots[2] = wave_scan[wave];
            }
            slots[3 + thread_idx] = wave_loaded[wave];
            slots[3 + kNumThreadsPerWarp + thread_idx] = wave_stored[wave];
        }
    }

    // Large-batch early reduction needs each route's producer block; low-latency mode waits on the final prefix.
    if constexpr (not kLowLatency) {
        asc_syncthreads();
        alignas(32) __ubuf__ uint32_t ub_expert_src_m_end[kNumExpertsPerRank * kConfig.src_m_end_ub_stride];
        // Copy source prefixes to UB, skipping GM row padding
        for (uint32_t word_idx = threadIdx.x; word_idx < kNumExpertsPerRank * kConfig.src_m_end_ub_stride; word_idx += layout::kNumDispatchThreads)
            ub_expert_src_m_end[word_idx] = asc_ldcg(kWorkspace.expert_src_m_end.get_ptr(buffer,
                word_idx / kConfig.src_m_end_ub_stride * kConfig.src_m_end_gm_stride + word_idx % kConfig.src_m_end_ub_stride));
        asc_syncthreads();
        uint32_t pool_block_begin = 0;
        for (uint32_t local_expert_idx = 0; local_expert_idx < kNumExpertsPerRank; ++ local_expert_idx) {
            const auto ub_src_m_end = ub_expert_src_m_end + local_expert_idx * kConfig.src_m_end_ub_stride;
            const uint32_t num_expert_tokens = ub_src_m_end[kConfig.num_ranks - 1];
            if (num_expert_tokens == 0) continue;
            const uint32_t src_m_stride = asc_ldcg(kWorkspace.expert_src_m_stride.get_ptr(buffer, local_expert_idx));
            // Match ExpertCursor: distribute M fracs across M-blocks
            const uint32_t num_expert_m_blocks = simt::ceil_div(num_expert_tokens, layout::BLOCK_M);
            const uint32_t num_m_fracs = simt::ceil_div(num_expert_tokens, FRAC_MN);
            const uint32_t num_m_fracs_per_block = num_m_fracs / num_expert_m_blocks;
            const uint32_t num_larger_m_blocks = num_m_fracs % num_expert_m_blocks;
            for (uint32_t m_idx = threadIdx.x * kNumAICores + core_idx; m_idx < num_expert_tokens; m_idx += layout::kNumDispatchThreads * kNumAICores) {
                const uint32_t m_frac_idx = m_idx / FRAC_MN;
                const uint32_t expert_m_block_idx = m_frac_idx < num_larger_m_blocks * (num_m_fracs_per_block + 1) ?
                    m_frac_idx / (num_m_fracs_per_block + 1) : (m_frac_idx - num_larger_m_blocks) / num_m_fracs_per_block;
                const uint32_t src_m_idx = static_cast<uint64_t>(m_idx) * src_m_stride % num_expert_tokens;
                uint32_t src_rank_idx = 0;
                while (src_m_idx >= ub_src_m_end[src_rank_idx]) ++ src_rank_idx;
                const uint32_t src_slot_idx = src_m_idx - (src_rank_idx ? ub_src_m_end[src_rank_idx - 1] : 0);
                const uint64_t token_metadata = *kWorkspace.src_token_metadata.get_ptr(buffer,
                    kConfig.get_src_metadata_idx(local_expert_idx, src_rank_idx, src_slot_idx));
                const auto src_base = layout::SymBuffer::map(buffer, src_rank_idx, ub_offsets);
                *kWorkspace.token_dst_metadata.get_ptr(src_base, static_cast<uint32_t>(token_metadata)) = (rank_idx << 24) | (pool_block_begin + expert_m_block_idx);
            }
            pool_block_begin += num_expert_m_blocks;
        }
        asc_threadfence();
        asc_syncthreads();
    }
}

#undef DG_SIMT_WAIT_UNTIL

} // namespace deep_gemm::mega_moe::comm
