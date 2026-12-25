#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <string>
#include <thread>
#include <vector>

namespace nc {

// Two independent communication channels so main_stream_ and moe_stream_
// can execute concurrent AllReduces on separate ConnectX-7 RoCE rails
// with zero serialization or lock contention.
enum TpChannelId : int {
    TP_CH_MAIN = 0, // [T, 3072] BF16 (up to 28 MiB/slot)
    TP_CH_MOE  = 1, // [T,  768] BF16 (up to  8 MiB/slot)
    TP_NUM_CHANNELS = 2
};

// Control-plane RPC commands sent from Rank 0 (scheduler) -> Rank 1 (worker).
enum TpRpcOp : uint32_t {
    TP_RPC_NOP                    = 0,
    TP_RPC_SHUTDOWN               = 1,
    TP_RPC_RESET_SLOT             = 2,
    TP_RPC_FLUSH_GDP              = 3,
    TP_RPC_KV_SYNC_PAGES          = 4,  // Sync slot's page table (alloc/release/cow)
    TP_RPC_KV_COPY_PAGE           = 5,  // Single 9-layer COW physical page clone
    TP_RPC_SAVE_GLOBAL_PREFIX     = 6,  // Copy slot GDP state + last_hidden to global_prefixes_[idx]
    TP_RPC_RESTORE_GLOBAL_PREFIX  = 7,  // Restore slot GDP state from global_prefixes_[idx]
    TP_RPC_SAVE_SLOT_CKPT         = 8,  // Legacy flat-mode prompt/gen ckpt save
    TP_RPC_RESTORE_SLOT_CKPT      = 9,  // Legacy flat-mode prompt/gen ckpt restore
    TP_RPC_TRUNK_RANGE            = 10, // Prefill / single-slot forward_trunk_range
    TP_RPC_TRUNK_LANES            = 11, // Batched / speculative decode forward_trunk_lanes (+ ext graph)
    TP_RPC_MTP_LAYER              = 12, // Single-slot forward_mtp_layer
    TP_RPC_MTP_LANES              = 13, // Batched forward_mtp_lanes (+ mtp draft graph)
    TP_RPC_MTP_CACHE_ONLY_LAYER   = 14, // Single-slot forward_mtp_cache_only_layer
    TP_RPC_MTP_CACHE_ONLY_LANES   = 15, // Batched forward_mtp_cache_only_lanes
    TP_RPC_COMMIT_GDP_RING        = 16, // Update slot gdp_committed_buf / pending_tau / read_bank / cur_pos / mtp_pos
    TP_RPC_BARRIER                = 17,
};

struct TpConfig {
    int tp_size = 1;                  // 1 = single GPU, 2 = 2x DGX Spark TP+EP
    int tp_rank = 0;                  // 0 = head (HTTP + scheduler), 1 = worker
    std::string master_addr = "127.0.0.1";
    int master_port = 29580;
    std::string backend = "auto";     // "auto" | "roce" | "tcp"
    std::string ib_devs;              // optional CSV e.g. "rocep1s0f0,roceP2p1s0f0"
    int gid_index = -1;               // -1 = auto-detect IPv4 RoCE v2 GID
};

struct TpCommImpl;

class TpComm {
public:
    TpComm() = default;
    ~TpComm();

    TpComm(const TpComm&) = delete;
    TpComm& operator=(const TpComm&) = delete;

    // Initialize rank rendezvous + RoCE v2 (or TCP fallback) channels + GPU mailboxes.
    // Returns true on success (always true for tp_size <= 1).
    bool init(const TpConfig& cfg);
    void shutdown();

    bool active() const { return tp_size_ > 1; }
    int tp_size() const { return tp_size_; }
    int tp_rank() const { return tp_rank_; }
    bool is_roce() const;
    std::string backend_summary() const;

    // 100% CUDA Graph capture & replay compatible BF16 sum AllReduce (in-place on dev_buf).
    // Uses coherent zero-copy mapped host memory + GPU-resident monotonic sequence counter
    // + ConnectX-7 RDMA WRITE (with direct-to-GPU rx_flag notification) or TCP fallback.
    void allreduce_bf16(
        __nv_bfloat16* dev_buf,
        int numel,
        TpChannelId channel,
        cudaStream_t stream);

    // 100% CUDA Graph compatible Rank 0 -> Rank 1 device buffer broadcast over the GPU mailbox.
    void broadcast_bytes(
        void* dev_buf,
        size_t nbytes,
        TpChannelId channel,
        cudaStream_t stream);

    // Reliable control-plane messaging over the TCP rendezvous socket (Rank 0 <-> Rank 1).
    bool send_bytes(const void* data, size_t bytes);
    bool recv_bytes(void* data, size_t bytes);

    template <typename T>
    bool send_pod(const T& v) {
        return send_bytes(&v, sizeof(T));
    }

    template <typename T>
    bool recv_pod(T& v) {
        return recv_bytes(&v, sizeof(T));
    }

    // Host-side barrier across ranks over the control socket.
    bool host_barrier();

private:
    int tp_size_ = 1;
    int tp_rank_ = 0;
    TpCommImpl* impl_ = nullptr;
};

} // namespace nc
