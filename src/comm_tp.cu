#include "nc_comm.h"
#include "nc_types.h"

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>

#ifdef NC_HAS_IBVERBS
#include <infiniband/verbs.h>
#endif

namespace nc {

namespace {

constexpr size_t CH_SLOT_BYTES[TP_NUM_CHANNELS] = {
    28ULL * 1024 * 1024, // TP_CH_MAIN: covers [4096, 3072] BF16 (24 MiB) in 1 RDMA write
    8ULL  * 1024 * 1024, // TP_CH_MOE:  covers [4096,  768] BF16 ( 6 MiB) in 1 RDMA write
};

// Cache-line-isolated coherent control block shared by GPU kernels, CPU poller, and ConnectX-7 NIC.
struct alignas(128) TpChannelCtrl {
    alignas(64) volatile uint64_t tx_seq[2];
    alignas(64) volatile uint64_t tx_bytes[2];
    alignas(64) volatile uint64_t rx_seq[2];
};

// ============================================================================
// GPU Mailbox Kernels (100% CUDA Graph Capture & Replay Compatible!)
// ============================================================================

__device__ __forceinline__ uint64_t ld_acq_sys_u64(const volatile uint64_t* ptr) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_rel_sys_u64(volatile uint64_t* ptr, uint64_t v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(v) : "memory");
}

// Kernel 1: Copy dev_buf[0..numel-1] -> coherent tx_buf[(*d_gpu_seq) & 1]
__global__ void comm_stage_tx_bf16_kernel(
    const __nv_bfloat16* __restrict__ dev_buf,
    __nv_bfloat16* __restrict__ tx_buf0,
    __nv_bfloat16* __restrict__ tx_buf1,
    const uint64_t* __restrict__ d_gpu_seq,
    int numel)
{
    const uint64_t seq = *d_gpu_seq;
    __nv_bfloat16* dst = (seq & 1ULL) ? tx_buf1 : tx_buf0;

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int vec8 = numel >> 3; // 8x BF16 = 16 bytes (uint4)
    const uint4* src4 = reinterpret_cast<const uint4*>(dev_buf);
    uint4* dst4       = reinterpret_cast<uint4*>(dst);
    for (int i = tid; i < vec8; i += stride) {
        dst4[i] = src4[i];
    }
    int tail0 = vec8 << 3;
    for (int i = tail0 + tid; i < numel; i += stride) {
        dst[i] = dev_buf[i];
    }
}

// Kernel 2 (single thread): Publish (tx_bytes, tx_seq) with system-scope release,
// spin on rx_seq with system-scope acquire until peer RDMA write completes, then advance *d_gpu_seq.
__global__ void comm_trigger_and_wait_kernel(
    TpChannelCtrl* __restrict__ ctrl,
    uint64_t* __restrict__ d_gpu_seq,
    uint64_t nbytes)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const uint64_t seq = *d_gpu_seq;
    const int slot = static_cast<int>(seq & 1ULL);

    ctrl->tx_bytes[slot] = nbytes;
    __threadfence_system();
    st_rel_sys_u64(&ctrl->tx_seq[slot], seq);

    // Poll until remote ConnectX-7 NIC (or TCP rx thread) writes rx_seq[slot] == seq.
    while (ld_acq_sys_u64(&ctrl->rx_seq[slot]) < seq) {
        // Tiny sleep hint reduces power/C2C traffic during the ~4-8 us RDMA RTT.
#if __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
    }
    *d_gpu_seq = seq + 1ULL;
}

// Kernel 3: In-place BF16 sum (FP32 add) dev_buf[i] += rx_buf[(*d_gpu_seq - 1) & 1][i]
__global__ void comm_reduce_add_bf16_kernel(
    __nv_bfloat16* __restrict__ dev_buf,
    const __nv_bfloat16* __restrict__ rx_buf0,
    const __nv_bfloat16* __restrict__ rx_buf1,
    const uint64_t* __restrict__ d_gpu_seq,
    int numel)
{
    const uint64_t prev_seq = (*d_gpu_seq) - 1ULL;
    const __nv_bfloat16* peer = (prev_seq & 1ULL) ? rx_buf1 : rx_buf0;

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int pairs = numel >> 1;
    __nv_bfloat162* dst2       = reinterpret_cast<__nv_bfloat162*>(dev_buf);
    const __nv_bfloat162* src2 = reinterpret_cast<const __nv_bfloat162*>(peer);
    for (int i = tid; i < pairs; i += stride) {
        float2 a = __bfloat1622float2(dst2[i]);
        float2 b = __bfloat1622float2(src2[i]);
        dst2[i] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
    }
    if ((numel & 1) && tid == 0) {
        int last = numel - 1;
        dev_buf[last] = __float2bfloat16(__bfloat162float(dev_buf[last]) + __bfloat162float(peer[last]));
    }
}

// Broadcast kernels (Rank 0 -> Rank 1) using the exact same ping-pong mailbox + GPU seq counter.
__global__ void comm_stage_tx_bytes_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ tx0,
    uint8_t* __restrict__ tx1,
    const uint64_t* __restrict__ d_gpu_seq,
    size_t nbytes)
{
    const uint64_t seq = *d_gpu_seq;
    uint8_t* dst = (seq & 1ULL) ? tx1 : tx0;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t n4 = nbytes >> 2;
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
    uint32_t* d4       = reinterpret_cast<uint32_t*>(dst);
    for (size_t i = tid; i < n4; i += stride) d4[i] = s4[i];
    for (size_t i = (n4 << 2) + tid; i < nbytes; i += stride) dst[i] = src[i];
}

__global__ void comm_copy_rx_bytes_kernel(
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ rx0,
    const uint8_t* __restrict__ rx1,
    const uint64_t* __restrict__ d_gpu_seq,
    size_t nbytes)
{
    const uint64_t prev_seq = (*d_gpu_seq) - 1ULL;
    const uint8_t* src = (prev_seq & 1ULL) ? rx1 : rx0;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t n4 = nbytes >> 2;
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
    uint32_t* d4       = reinterpret_cast<uint32_t*>(dst);
    for (size_t i = tid; i < n4; i += stride) d4[i] = s4[i];
    for (size_t i = (n4 << 2) + tid; i < nbytes; i += stride) dst[i] = src[i];
}

// ============================================================================
// Socket Helpers
// ============================================================================

bool sock_send_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < n) {
        ssize_t r = send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        sent += static_cast<size_t>(r);
    }
    return true;
}

bool sock_recv_all(int fd, void* buf, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < n) {
        ssize_t r = recv(fd, p + got, n - got, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

void tune_tcp_socket(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    int buf = 16 * 1024 * 1024;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
}

int tcp_listen_and_accept(int port, int timeout_s) {
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) return -1;
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(srv, 4) != 0) {
        std::fprintf(stderr, "[tp-comm] bind/listen on port %d failed: %s\n", port, std::strerror(errno));
        close(srv);
        return -1;
    }
    timeval tv{};
    tv.tv_sec = timeout_s;
    setsockopt(srv, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    int conn = accept(srv, nullptr, nullptr);
    close(srv);
    if (conn >= 0) tune_tcp_socket(conn);
    return conn;
}

int tcp_connect_retry(const std::string& host, int port, int timeout_s) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
    while (std::chrono::steady_clock::now() < deadline) {
        addrinfo hints{};
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* res = nullptr;
        std::string port_s = std::to_string(port);
        if (getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) == 0 && res) {
            int fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
            if (fd >= 0) {
                if (connect(fd, res->ai_addr, res->ai_addrlen) == 0) {
                    freeaddrinfo(res);
                    tune_tcp_socket(fd);
                    return fd;
                }
                close(fd);
            }
            freeaddrinfo(res);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    std::fprintf(stderr, "[tp-comm] Timed out connecting to %s:%d\n", host.c_str(), port);
    return -1;
}

inline void cpu_relax() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    asm volatile("pause" ::: "memory");
#endif
}

struct TcpDataHeader {
    uint32_t slot;
    uint32_t pad;
    uint64_t seq;
    uint64_t nbytes;
};

#ifdef NC_HAS_IBVERBS
struct RoceQpWireInfo {
    uint32_t qp_num;
    uint16_t lid;
    uint8_t  port_num;
    uint8_t  gid_index;
    uint8_t  gid[16];
    uint64_t rx_addr[2];
    uint32_t rx_rkey[2];
    uint64_t flag_addr;
    uint32_t flag_rkey;
    uint32_t mtu;
};

struct RoceRailHandle {
    std::string dev_name;
    ibv_context* ctx = nullptr;
    ibv_pd* pd       = nullptr;
    uint8_t port_num = 1;
    int gid_index    = 3;
    ibv_gid local_gid{};
    uint16_t lid     = 0;
    ibv_mtu mtu      = IBV_MTU_4096;
};

static bool is_ipv4_mapped_gid(const ibv_gid& g) {
    for (int i = 0; i < 10; ++i) {
        if (g.raw[i] != 0) return false;
    }
    return g.raw[10] == 0xff && g.raw[11] == 0xff &&
           (g.raw[12] != 0 || g.raw[13] != 0 || g.raw[14] != 0 || g.raw[15] != 0);
}

static bool is_roce_v2_gid(const char* dev_name, uint8_t port_num, int idx) {
    char path[256];
    std::snprintf(path, sizeof(path),
                  "/sys/class/infiniband/%s/ports/%u/gid_attrs/types/%d",
                  dev_name, port_num, idx);
    FILE* f = std::fopen(path, "r");
    if (!f) return false;
    char buf[64]{};
    bool ok = (std::fgets(buf, sizeof(buf), f) != nullptr) && (std::strstr(buf, "RoCE v2") != nullptr);
    std::fclose(f);
    return ok;
}

static int find_roce_v2_gid_index(ibv_context* ctx, const char* dev_name, uint8_t port_num,
                                  int gid_tbl_len, int forced_idx, ibv_gid& out_gid) {
    if (forced_idx >= 0 && forced_idx < gid_tbl_len) {
        if (ibv_query_gid(ctx, port_num, forced_idx, &out_gid) == 0) return forced_idx;
    }
    // Prefer IPv4-mapped RoCE v2 GID (typically index 3 on DGX Spark ConnectX-7)
    int fallback_v2 = -1;
    ibv_gid fallback_gid{};
    for (int i = 0; i < gid_tbl_len; ++i) {
        ibv_gid g{};
        if (ibv_query_gid(ctx, port_num, i, &g) != 0) continue;
        bool nonzero = false;
        for (int b = 0; b < 16; ++b) if (g.raw[b] != 0) nonzero = true;
        if (!nonzero) continue;
        if (is_roce_v2_gid(dev_name, port_num, i)) {
            if (is_ipv4_mapped_gid(g)) {
                out_gid = g;
                return i;
            }
            if (fallback_v2 < 0) {
                fallback_v2 = i;
                fallback_gid = g;
            }
        }
    }
    if (fallback_v2 >= 0) {
        out_gid = fallback_gid;
        return fallback_v2;
    }
    return -1;
}

static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t a = item.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) continue;
        size_t b = item.find_last_not_of(" \t\r\n");
        out.push_back(item.substr(a, b - a + 1));
    }
    return out;
}
#endif

} // namespace

struct TpChannelState {
    int ch_id = 0;
    size_t slot_bytes = 0;

    // Coherent mapped pinned host buffers (directly accessible by GPU, CPU, and ConnectX-7 NIC)
    void* h_tx[2] = {nullptr, nullptr};
    void* h_rx[2] = {nullptr, nullptr};
    __nv_bfloat16* d_tx[2] = {nullptr, nullptr};
    __nv_bfloat16* d_rx[2] = {nullptr, nullptr};

    TpChannelCtrl* h_ctrl = nullptr;
    TpChannelCtrl* d_ctrl = nullptr;
    uint64_t* d_gpu_seq   = nullptr; // Device-resident monotonic seq (starts at 1)

    uint64_t polled_tx_seq[2] = {0, 0};

    // TCP fallback data socket & receiver thread
    int tcp_fd = -1;
    std::thread tcp_rx_thread;

#ifdef NC_HAS_IBVERBS
    int rail_idx = -1;
    ibv_cq* cq = nullptr;
    ibv_qp* qp = nullptr;
    ibv_mr* mr_tx[2] = {nullptr, nullptr};
    ibv_mr* mr_rx[2] = {nullptr, nullptr};
    ibv_mr* mr_ctrl  = nullptr;
    RoceQpWireInfo peer_info{};
    uint64_t inflight_sends = 0;
#endif
};

struct TpCommImpl {
    TpConfig cfg;
    int ctrl_fd = -1;
    bool use_roce = false;
    std::string summary;
    std::atomic<bool> stop{false};

    TpChannelState ch[TP_NUM_CHANNELS];
    std::thread poller_thread;

#ifdef NC_HAS_IBVERBS
    std::vector<RoceRailHandle> rails;
#endif

    bool init_channels_memory() {
        for (int c = 0; c < TP_NUM_CHANNELS; ++c) {
            auto& st = ch[c];
            st.ch_id = c;
            st.slot_bytes = CH_SLOT_BYTES[c];
            for (int s = 0; s < 2; ++s) {
                NC_CUDA_CHECK(cudaHostAlloc(&st.h_tx[s], st.slot_bytes, cudaHostAllocMapped));
                NC_CUDA_CHECK(cudaHostAlloc(&st.h_rx[s], st.slot_bytes, cudaHostAllocMapped));
                std::memset(st.h_tx[s], 0, 4096);
                std::memset(st.h_rx[s], 0, 4096);
                void* dptr = nullptr;
                NC_CUDA_CHECK(cudaHostGetDevicePointer(&dptr, st.h_tx[s], 0));
                st.d_tx[s] = static_cast<__nv_bfloat16*>(dptr);
                NC_CUDA_CHECK(cudaHostGetDevicePointer(&dptr, st.h_rx[s], 0));
                st.d_rx[s] = static_cast<__nv_bfloat16*>(dptr);
            }
            NC_CUDA_CHECK(cudaHostAlloc(&st.h_ctrl, sizeof(TpChannelCtrl), cudaHostAllocMapped));
            std::memset(st.h_ctrl, 0, sizeof(TpChannelCtrl));
            void* dctrl = nullptr;
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&dctrl, st.h_ctrl, 0));
            st.d_ctrl = static_cast<TpChannelCtrl*>(dctrl);

            NC_CUDA_CHECK(cudaMalloc(&st.d_gpu_seq, sizeof(uint64_t)));
            uint64_t init_seq = 1ULL;
            NC_CUDA_CHECK(cudaMemcpy(st.d_gpu_seq, &init_seq, sizeof(uint64_t), cudaMemcpyHostToDevice));
        }
        return true;
    }

#ifdef NC_HAS_IBVERBS
    bool try_init_roce() {
        int num_devs = 0;
        ibv_device** dev_list = ibv_get_device_list(&num_devs);
        if (!dev_list || num_devs <= 0) {
            if (dev_list) ibv_free_device_list(dev_list);
            return false;
        }

        std::vector<std::string> wanted = split_csv(cfg.ib_devs);
        auto dev_matches = [&](const char* name) {
            if (wanted.empty()) return true;
            for (const auto& w : wanted) {
                if (w == name) return true;
            }
            return false;
        };

        for (int i = 0; i < num_devs; ++i) {
            const char* name = ibv_get_device_name(dev_list[i]);
            if (!dev_matches(name)) continue;
            ibv_context* ctx = ibv_open_device(dev_list[i]);
            if (!ctx) continue;
            ibv_port_attr pattr{};
            if (ibv_query_port(ctx, 1, &pattr) != 0 || pattr.state != IBV_PORT_ACTIVE) {
                ibv_close_device(ctx);
                continue;
            }
            ibv_gid gid{};
            int gid_idx = find_roce_v2_gid_index(ctx, name, 1, pattr.gid_tbl_len, cfg.gid_index, gid);
            if (gid_idx < 0) {
                ibv_close_device(ctx);
                continue;
            }
            ibv_pd* pd = ibv_alloc_pd(ctx);
            if (!pd) {
                ibv_close_device(ctx);
                continue;
            }
            RoceRailHandle rh;
            rh.dev_name  = name;
            rh.ctx       = ctx;
            rh.pd        = pd;
            rh.port_num  = 1;
            rh.gid_index = gid_idx;
            rh.local_gid = gid;
            rh.lid       = pattr.lid;
            rh.mtu       = pattr.active_mtu;
            rails.push_back(rh);
            if (rails.size() >= TP_NUM_CHANNELS) break;
        }
        ibv_free_device_list(dev_list);

        if (rails.empty()) return false;

        // Exchange rail count and negotiate RoCE availability with peer
        uint32_t local_ok = static_cast<uint32_t>(rails.size());
        uint32_t peer_ok  = 0;
        if (cfg.tp_rank == 0) {
            if (!sock_send_all(ctrl_fd, &local_ok, sizeof(local_ok)) ||
                !sock_recv_all(ctrl_fd, &peer_ok, sizeof(peer_ok))) {
                return false;
            }
        } else {
            if (!sock_recv_all(ctrl_fd, &peer_ok, sizeof(peer_ok)) ||
                !sock_send_all(ctrl_fd, &local_ok, sizeof(local_ok))) {
                return false;
            }
        }
        if (peer_ok == 0) return false;
        size_t active_rails = std::min<size_t>(rails.size(), peer_ok);

        const int mr_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
        for (int c = 0; c < TP_NUM_CHANNELS; ++c) {
            auto& st = ch[c];
            st.rail_idx = static_cast<int>(c % active_rails);
            auto& rh = rails[st.rail_idx];

            for (int s = 0; s < 2; ++s) {
                st.mr_tx[s] = ibv_reg_mr(rh.pd, st.h_tx[s], st.slot_bytes, mr_flags);
                st.mr_rx[s] = ibv_reg_mr(rh.pd, st.h_rx[s], st.slot_bytes, mr_flags);
                if (!st.mr_tx[s] || !st.mr_rx[s]) {
                    std::fprintf(stderr, "[tp-comm] ibv_reg_mr failed on %s ch=%d: %s\n",
                                 rh.dev_name.c_str(), c, std::strerror(errno));
                    return false;
                }
            }
            st.mr_ctrl = ibv_reg_mr(rh.pd, st.h_ctrl, sizeof(TpChannelCtrl), mr_flags);
            if (!st.mr_ctrl) {
                std::fprintf(stderr, "[tp-comm] ibv_reg_mr(ctrl) failed on %s: %s\n",
                             rh.dev_name.c_str(), std::strerror(errno));
                return false;
            }

            st.cq = ibv_create_cq(rh.ctx, 256, nullptr, nullptr, 0);
            if (!st.cq) return false;

            ibv_qp_init_attr qia{};
            qia.send_cq = st.cq;
            qia.recv_cq = st.cq;
            qia.qp_type = IBV_QPT_RC;
            qia.cap.max_send_wr     = 128;
            qia.cap.max_recv_wr     = 16;
            qia.cap.max_send_sge    = 1;
            qia.cap.max_recv_sge    = 1;
            qia.cap.max_inline_data = 64;
            st.qp = ibv_create_qp(rh.pd, &qia);
            if (!st.qp) return false;

            // INIT
            ibv_qp_attr attr{};
            attr.qp_state        = IBV_QPS_INIT;
            attr.pkey_index      = 0;
            attr.port_num        = rh.port_num;
            attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_LOCAL_WRITE;
            if (ibv_modify_qp(st.qp, &attr,
                              IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
                std::fprintf(stderr, "[tp-comm] modify_qp INIT failed: %s\n", std::strerror(errno));
                return false;
            }

            RoceQpWireInfo local_info{};
            local_info.qp_num    = st.qp->qp_num;
            local_info.lid       = rh.lid;
            local_info.port_num  = rh.port_num;
            local_info.gid_index = static_cast<uint8_t>(rh.gid_index);
            std::memcpy(local_info.gid, rh.local_gid.raw, 16);
            local_info.rx_addr[0] = reinterpret_cast<uint64_t>(st.h_rx[0]);
            local_info.rx_addr[1] = reinterpret_cast<uint64_t>(st.h_rx[1]);
            local_info.rx_rkey[0] = st.mr_rx[0]->rkey;
            local_info.rx_rkey[1] = st.mr_rx[1]->rkey;
            local_info.flag_addr  = reinterpret_cast<uint64_t>(&st.h_ctrl->rx_seq[0]);
            local_info.flag_rkey  = st.mr_ctrl->rkey;
            local_info.mtu        = static_cast<uint32_t>(rh.mtu);

            if (cfg.tp_rank == 0) {
                if (!sock_send_all(ctrl_fd, &local_info, sizeof(local_info)) ||
                    !sock_recv_all(ctrl_fd, &st.peer_info, sizeof(st.peer_info))) return false;
            } else {
                if (!sock_recv_all(ctrl_fd, &st.peer_info, sizeof(st.peer_info)) ||
                    !sock_send_all(ctrl_fd, &local_info, sizeof(local_info))) return false;
            }

            // RTR
            ibv_qp_attr rtr{};
            rtr.qp_state              = IBV_QPS_RTR;
            rtr.path_mtu              = static_cast<ibv_mtu>(std::min<uint32_t>(rh.mtu, st.peer_info.mtu));
            rtr.dest_qp_num           = st.peer_info.qp_num;
            rtr.rq_psn                = 0;
            rtr.max_dest_rd_atomic    = 1;
            rtr.min_rnr_timer         = 12;
            rtr.ah_attr.is_global     = 1;
            rtr.ah_attr.dlid          = st.peer_info.lid;
            rtr.ah_attr.sl            = 0;
            rtr.ah_attr.src_path_bits = 0;
            rtr.ah_attr.port_num      = rh.port_num;
            rtr.ah_attr.grh.hop_limit = 64;
            rtr.ah_attr.grh.sgid_index = static_cast<uint8_t>(rh.gid_index);
            std::memcpy(rtr.ah_attr.grh.dgid.raw, st.peer_info.gid, 16);
            if (ibv_modify_qp(st.qp, &rtr,
                              IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                              IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                              IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
                std::fprintf(stderr, "[tp-comm] modify_qp RTR failed on %s ch=%d: %s\n",
                             rh.dev_name.c_str(), c, std::strerror(errno));
                return false;
            }

            // RTS
            ibv_qp_attr rts{};
            rts.qp_state      = IBV_QPS_RTS;
            rts.timeout       = 14;
            rts.retry_cnt     = 7;
            rts.rnr_retry     = 7;
            rts.sq_psn        = 0;
            rts.max_rd_atomic = 1;
            if (ibv_modify_qp(st.qp, &rts,
                              IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                              IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
                std::fprintf(stderr, "[tp-comm] modify_qp RTS failed on %s ch=%d: %s\n",
                             rh.dev_name.c_str(), c, std::strerror(errno));
                return false;
            }
        }

        // Verify RoCE datapath with a tiny 8-byte ping-pong probe on every channel
        for (int c = 0; c < TP_NUM_CHANNELS; ++c) {
            auto& st = ch[c];
            uint64_t magic = 0x5A5A0000ULL + static_cast<uint64_t>(c);
            ibv_sge sge{};
            sge.addr   = reinterpret_cast<uint64_t>(&magic);
            sge.length = sizeof(magic);
            ibv_send_wr wr{};
            wr.wr_id      = 0xBEEF0000ULL + c;
            wr.sg_list    = &sge;
            wr.num_sge    = 1;
            wr.opcode     = IBV_WR_RDMA_WRITE;
            wr.send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED;
            wr.wr.rdma.remote_addr = st.peer_info.rx_addr[0];
            wr.wr.rdma.rkey        = st.peer_info.rx_rkey[0];
            ibv_send_wr* bad = nullptr;
            if (ibv_post_send(st.qp, &wr, &bad) != 0) {
                std::fprintf(stderr, "[tp-comm] RoCE probe post_send failed on ch=%d\n", c);
                return false;
            }
            auto t0 = std::chrono::steady_clock::now();
            bool cq_ok = false;
            while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5)) {
                ibv_wc wc{};
                int n = ibv_poll_cq(st.cq, 1, &wc);
                if (n > 0) {
                    if (wc.status != IBV_WC_SUCCESS) {
                        std::fprintf(stderr, "[tp-comm] RoCE probe WC error on ch=%d: %s (%d)\n",
                                     c, ibv_wc_status_str(wc.status), static_cast<int>(wc.status));
                        return false;
                    }
                    cq_ok = true;
                    break;
                }
                cpu_relax();
            }
            if (!cq_ok) {
                std::fprintf(stderr, "[tp-comm] RoCE probe timed out on ch=%d\n", c);
                return false;
            }
        }

        // Sync both ranks before clearing rx[0] probe word
        uint32_t ok_sync = 1;
        uint32_t peer_sync = 0;
        if (cfg.tp_rank == 0) {
            if (!sock_send_all(ctrl_fd, &ok_sync, 4) || !sock_recv_all(ctrl_fd, &peer_sync, 4)) return false;
        } else {
            if (!sock_recv_all(ctrl_fd, &peer_sync, 4) || !sock_send_all(ctrl_fd, &ok_sync, 4)) return false;
        }
        for (int c = 0; c < TP_NUM_CHANNELS; ++c) {
            std::memset(ch[c].h_rx[0], 0, 64);
        }

        summary = "RoCE v2 (";
        for (size_t i = 0; i < active_rails; ++i) {
            if (i > 0) summary += " + ";
            summary += rails[i].dev_name + " gid=" + std::to_string(rails[i].gid_index);
        }
        summary += ")";
        return true;
    }

    void post_roce_slot(TpChannelState& st, int slot, uint64_t seq, uint64_t nbytes) {
        // Drain completions before ring gets full
        if (st.inflight_sends >= 32) {
            ibv_wc wcs[32];
            while (st.inflight_sends >= 32 && !stop.load(std::memory_order_relaxed)) {
                int n = ibv_poll_cq(st.cq, 32, wcs);
                if (n > 0) {
                    for (int i = 0; i < n; ++i) {
                        if (wcs[i].status != IBV_WC_SUCCESS) {
                            std::fprintf(stderr, "[tp-comm] FATAL RoCE WC error ch=%d: %s\n",
                                         st.ch_id, ibv_wc_status_str(wcs[i].status));
                            std::abort();
                        }
                    }
                    st.inflight_sends -= static_cast<uint64_t>(n);
                } else {
                    cpu_relax();
                }
            }
        }

        uint64_t seq_val = seq;
        ibv_sge sge_data{};
        sge_data.addr   = reinterpret_cast<uint64_t>(st.h_tx[slot]);
        sge_data.length = static_cast<uint32_t>(nbytes);
        sge_data.lkey   = st.mr_tx[slot]->lkey;

        ibv_sge sge_flag{};
        sge_flag.addr   = reinterpret_cast<uint64_t>(&seq_val);
        sge_flag.length = sizeof(seq_val);

        ibv_send_wr wr_flag{};
        wr_flag.wr_id      = seq;
        wr_flag.next       = nullptr;
        wr_flag.sg_list    = &sge_flag;
        wr_flag.num_sge    = 1;
        wr_flag.opcode     = IBV_WR_RDMA_WRITE;
        wr_flag.send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED;
        wr_flag.wr.rdma.remote_addr = st.peer_info.flag_addr + static_cast<uint64_t>(slot) * sizeof(uint64_t);
        wr_flag.wr.rdma.rkey        = st.peer_info.flag_rkey;

        ibv_send_wr wr_data{};
        ibv_send_wr* head = &wr_flag;
        if (nbytes > 0) {
            wr_data.wr_id      = seq;
            wr_data.next       = &wr_flag;
            wr_data.sg_list    = &sge_data;
            wr_data.num_sge    = 1;
            wr_data.opcode     = IBV_WR_RDMA_WRITE;
            wr_data.send_flags = 0; // Unsignaled; wr_flag completion guarantees wr_data completed in order!
            wr_data.wr.rdma.remote_addr = st.peer_info.rx_addr[slot];
            wr_data.wr.rdma.rkey        = st.peer_info.rx_rkey[slot];
            head = &wr_data;
        }

        ibv_send_wr* bad = nullptr;
        if (ibv_post_send(st.qp, head, &bad) != 0) {
            std::fprintf(stderr, "[tp-comm] FATAL ibv_post_send failed ch=%d: %s\n",
                         st.ch_id, std::strerror(errno));
            std::abort();
        }
        st.inflight_sends++;

        // Opportunistic non-blocking CQ drain to keep CQ fresh
        ibv_wc wcs[16];
        int n = ibv_poll_cq(st.cq, 16, wcs);
        if (n > 0) {
            for (int i = 0; i < n; ++i) {
                if (wcs[i].status != IBV_WC_SUCCESS) {
                    std::fprintf(stderr, "[tp-comm] FATAL RoCE WC error ch=%d: %s\n",
                                 st.ch_id, ibv_wc_status_str(wcs[i].status));
                    std::abort();
                }
            }
            st.inflight_sends -= static_cast<uint64_t>(n);
        }
    }
#endif

    bool init_tcp_data_channels() {
        for (int c = 0; c < TP_NUM_CHANNELS; ++c) {
            int data_port = cfg.master_port + 1 + c;
            if (cfg.tp_rank == 0) {
                ch[c].tcp_fd = tcp_listen_and_accept(data_port, 60);
            } else {
                ch[c].tcp_fd = tcp_connect_retry(cfg.master_addr, data_port, 60);
            }
            if (ch[c].tcp_fd < 0) return false;
            ch[c].tcp_rx_thread = std::thread([this, c]() {
                auto& st = ch[c];
                while (!stop.load(std::memory_order_relaxed)) {
                    TcpDataHeader hdr{};
                    if (!sock_recv_all(st.tcp_fd, &hdr, sizeof(hdr))) break;
                    if (hdr.slot > 1 || hdr.nbytes > st.slot_bytes) break;
                    if (hdr.nbytes > 0) {
                        if (!sock_recv_all(st.tcp_fd, st.h_rx[hdr.slot], static_cast<size_t>(hdr.nbytes))) break;
                    }
                    __atomic_store_n(&st.h_ctrl->rx_seq[hdr.slot], hdr.seq, __ATOMIC_RELEASE);
                }
            });
        }
        summary = "TCP (master=" + cfg.master_addr + ":" + std::to_string(cfg.master_port) + ")";
        return true;
    }

    void poller_loop() {
        auto last_active = std::chrono::steady_clock::now();
        while (!stop.load(std::memory_order_relaxed)) {
            bool did_work = false;
            for (int c = 0; c < TP_NUM_CHANNELS; ++c) {
                auto& st = ch[c];
                for (int s = 0; s < 2; ++s) {
                    uint64_t seq = __atomic_load_n(&st.h_ctrl->tx_seq[s], __ATOMIC_ACQUIRE);
                    if (seq > st.polled_tx_seq[s]) {
                        uint64_t nbytes = st.h_ctrl->tx_bytes[s];
                        st.polled_tx_seq[s] = seq;
#ifdef NC_HAS_IBVERBS
                        if (use_roce) {
                            post_roce_slot(st, s, seq, nbytes);
                        } else
#endif
                        {
                            TcpDataHeader hdr{static_cast<uint32_t>(s), 0u, seq, nbytes};
                            if (!sock_send_all(st.tcp_fd, &hdr, sizeof(hdr)) ||
                                (nbytes > 0 && !sock_send_all(st.tcp_fd, st.h_tx[s], static_cast<size_t>(nbytes)))) {
                                stop.store(true, std::memory_order_release);
                                return;
                            }
                        }
                        did_work = true;
                    }
                }
            }
            if (did_work) {
                last_active = std::chrono::steady_clock::now();
            } else {
                // Spin hot for 50ms after any traffic for minimum RDMA latency; sleep 20us when idle.
                if (std::chrono::steady_clock::now() - last_active > std::chrono::milliseconds(50)) {
                    std::this_thread::sleep_for(std::chrono::microseconds(20));
                } else {
                    cpu_relax();
                }
            }
        }
    }

    void cleanup() {
        stop.store(true, std::memory_order_release);
        for (int c = 0; c < TP_NUM_CHANNELS; ++c) {
            if (ch[c].tcp_fd >= 0) {
                ::shutdown(ch[c].tcp_fd, SHUT_RDWR);
            }
        }
        if (poller_thread.joinable()) poller_thread.join();
        for (int c = 0; c < TP_NUM_CHANNELS; ++c) {
            if (ch[c].tcp_rx_thread.joinable()) ch[c].tcp_rx_thread.join();
            if (ch[c].tcp_fd >= 0) { close(ch[c].tcp_fd); ch[c].tcp_fd = -1; }
#ifdef NC_HAS_IBVERBS
            if (ch[c].qp) { ibv_destroy_qp(ch[c].qp); ch[c].qp = nullptr; }
            if (ch[c].cq) { ibv_destroy_cq(ch[c].cq); ch[c].cq = nullptr; }
            for (int s = 0; s < 2; ++s) {
                if (ch[c].mr_tx[s]) { ibv_dereg_mr(ch[c].mr_tx[s]); ch[c].mr_tx[s] = nullptr; }
                if (ch[c].mr_rx[s]) { ibv_dereg_mr(ch[c].mr_rx[s]); ch[c].mr_rx[s] = nullptr; }
            }
            if (ch[c].mr_ctrl) { ibv_dereg_mr(ch[c].mr_ctrl); ch[c].mr_ctrl = nullptr; }
#endif
            for (int s = 0; s < 2; ++s) {
                if (ch[c].h_tx[s]) { cudaFreeHost(ch[c].h_tx[s]); ch[c].h_tx[s] = nullptr; }
                if (ch[c].h_rx[s]) { cudaFreeHost(ch[c].h_rx[s]); ch[c].h_rx[s] = nullptr; }
            }
            if (ch[c].h_ctrl) { cudaFreeHost(ch[c].h_ctrl); ch[c].h_ctrl = nullptr; }
            if (ch[c].d_gpu_seq) { cudaFree(ch[c].d_gpu_seq); ch[c].d_gpu_seq = nullptr; }
        }
#ifdef NC_HAS_IBVERBS
        for (auto& rh : rails) {
            if (rh.pd) ibv_dealloc_pd(rh.pd);
            if (rh.ctx) ibv_close_device(rh.ctx);
        }
        rails.clear();
#endif
        if (ctrl_fd >= 0) { close(ctrl_fd); ctrl_fd = -1; }
    }
};

TpComm::~TpComm() {
    shutdown();
}

bool TpComm::init(const TpConfig& cfg) {
    shutdown();
    tp_size_ = std::max(1, cfg.tp_size);
    tp_rank_ = cfg.tp_rank;
    if (tp_size_ == 1) return true;
    if (tp_size_ != 2 || (tp_rank_ != 0 && tp_rank_ != 1)) {
        std::fprintf(stderr, "[tp-comm] Only tp_size=1 or tp_size=2 (rank 0/1) is supported (got size=%d rank=%d)\n",
                     tp_size_, tp_rank_);
        return false;
    }

    auto* impl = new TpCommImpl();
    impl->cfg = cfg;
    impl_ = impl;

    // 1. Control-plane TCP rendezvous
    std::printf("[tp-comm] Rank %d/%d rendezvous on %s:%d (backend=%s)...\n",
                tp_rank_, tp_size_, cfg.master_addr.c_str(), cfg.master_port, cfg.backend.c_str());
    std::fflush(stdout);
    if (tp_rank_ == 0) {
        impl->ctrl_fd = tcp_listen_and_accept(cfg.master_port, 120);
    } else {
        impl->ctrl_fd = tcp_connect_retry(cfg.master_addr, cfg.master_port, 120);
    }
    if (impl->ctrl_fd < 0) {
        shutdown();
        return false;
    }

    // Verify protocol handshake
    uint32_t magic_tx = 0x4E435450u; // "NCTP"
    uint32_t magic_rx = 0;
    if (tp_rank_ == 0) {
        if (!send_pod(magic_tx) || !recv_pod(magic_rx) || magic_rx != magic_tx) { shutdown(); return false; }
    } else {
        if (!recv_pod(magic_rx) || magic_rx != magic_tx || !send_pod(magic_tx)) { shutdown(); return false; }
    }

    // 2. Allocate coherent zero-copy GPU mailbox buffers
    if (!impl->init_channels_memory()) {
        shutdown();
        return false;
    }

    // 3. Negotiate RoCE v2 vs TCP data channels
    bool want_roce = (cfg.backend != "tcp");
    uint8_t local_roce_ok = 0;
#ifdef NC_HAS_IBVERBS
    if (want_roce) {
        if (impl->try_init_roce()) {
            local_roce_ok = 1;
        } else if (cfg.backend == "roce") {
            std::fprintf(stderr, "[tp-comm] RoCE backend explicitly requested but initialization failed.\n");
            shutdown();
            return false;
        } else {
            std::printf("[tp-comm] RoCE unavailable; falling back to TCP data channels.\n");
        }
    }
#else
    if (cfg.backend == "roce") {
        std::fprintf(stderr, "[tp-comm] Built without libibverbs; cannot use backend=roce.\n");
        shutdown();
        return false;
    }
#endif

    uint8_t peer_roce_ok = 0;
    if (tp_rank_ == 0) {
        if (!send_pod(local_roce_ok) || !recv_pod(peer_roce_ok)) { shutdown(); return false; }
    } else {
        if (!recv_pod(peer_roce_ok) || !send_pod(local_roce_ok)) { shutdown(); return false; }
    }

    if (local_roce_ok && peer_roce_ok) {
        impl->use_roce = true;
    } else {
        impl->use_roce = false;
        if (!impl->init_tcp_data_channels()) {
            shutdown();
            return false;
        }
    }

    // 4. Start background poller thread
    impl->poller_thread = std::thread([impl]() { impl->poller_loop(); });

    std::printf("[tp-comm] Rank %d/%d ready! Transport: %s\n",
                tp_rank_, tp_size_, impl->summary.c_str());
    std::fflush(stdout);
    return true;
}

void TpComm::shutdown() {
    if (impl_) {
        impl_->cleanup();
        delete impl_;
        impl_ = nullptr;
    }
    tp_size_ = 1;
    tp_rank_ = 0;
}

bool TpComm::is_roce() const {
    return impl_ && impl_->use_roce;
}

std::string TpComm::backend_summary() const {
    return impl_ ? impl_->summary : "single-gpu";
}

void TpComm::allreduce_bf16(
    __nv_bfloat16* dev_buf,
    int numel,
    TpChannelId channel,
    cudaStream_t stream)
{
    if (!impl_ || tp_size_ <= 1 || numel <= 0) return;
    auto& st = impl_->ch[static_cast<int>(channel)];
    const uint64_t nbytes = static_cast<uint64_t>(numel) * sizeof(__nv_bfloat16);
    if (nbytes > st.slot_bytes) {
        std::fprintf(stderr, "[tp-comm] FATAL allreduce_bf16 %llu B > channel %d cap %zu B\n",
                     static_cast<unsigned long long>(nbytes), static_cast<int>(channel), st.slot_bytes);
        std::abort();
    }

    const int vec8 = (numel + 7) >> 3;
    const int stage_blocks = std::max(1, std::min(192, (vec8 + 255) / 256));
    comm_stage_tx_bf16_kernel<<<stage_blocks, 256, 0, stream>>>(
        dev_buf, st.d_tx[0], st.d_tx[1], st.d_gpu_seq, numel);

    comm_trigger_and_wait_kernel<<<1, 32, 0, stream>>>(
        st.d_ctrl, st.d_gpu_seq, nbytes);

    const int pairs = (numel + 1) >> 1;
    const int red_blocks = std::max(1, std::min(192, (pairs + 255) / 256));
    comm_reduce_add_bf16_kernel<<<red_blocks, 256, 0, stream>>>(
        dev_buf, st.d_rx[0], st.d_rx[1], st.d_gpu_seq, numel);
}

void TpComm::broadcast_bytes(
    void* dev_buf,
    size_t nbytes,
    TpChannelId channel,
    cudaStream_t stream)
{
    if (!impl_ || tp_size_ <= 1 || nbytes == 0) return;
    auto& st = impl_->ch[static_cast<int>(channel)];
    if (nbytes > st.slot_bytes) {
        std::fprintf(stderr, "[tp-comm] FATAL broadcast_bytes %zu B > channel %d cap %zu B\n",
                     nbytes, static_cast<int>(channel), st.slot_bytes);
        std::abort();
    }
    const int n4 = static_cast<int>((nbytes + 3) >> 2);
    const int blocks = std::max(1, std::min(192, (n4 + 255) / 256));
    if (tp_rank_ == 0) {
        comm_stage_tx_bytes_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<const uint8_t*>(dev_buf),
            reinterpret_cast<uint8_t*>(st.d_tx[0]),
            reinterpret_cast<uint8_t*>(st.d_tx[1]),
            st.d_gpu_seq, nbytes);
        comm_trigger_and_wait_kernel<<<1, 32, 0, stream>>>(
            st.d_ctrl, st.d_gpu_seq, static_cast<uint64_t>(nbytes));
    } else {
        comm_trigger_and_wait_kernel<<<1, 32, 0, stream>>>(
            st.d_ctrl, st.d_gpu_seq, 0ULL);
        comm_copy_rx_bytes_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<uint8_t*>(dev_buf),
            reinterpret_cast<const uint8_t*>(st.d_rx[0]),
            reinterpret_cast<const uint8_t*>(st.d_rx[1]),
            st.d_gpu_seq, nbytes);
    }
}

bool TpComm::send_bytes(const void* data, size_t bytes) {
    if (!impl_ || impl_->ctrl_fd < 0) return false;
    return sock_send_all(impl_->ctrl_fd, data, bytes);
}

bool TpComm::recv_bytes(void* data, size_t bytes) {
    if (!impl_ || impl_->ctrl_fd < 0) return false;
    return sock_recv_all(impl_->ctrl_fd, data, bytes);
}

bool TpComm::host_barrier() {
    if (!impl_ || tp_size_ <= 1) return true;
    uint32_t tok = 0xB4121E12u;
    uint32_t rx  = 0;
    if (tp_rank_ == 0) {
        return send_pod(tok) && recv_pod(rx) && rx == tok;
    }
    return recv_pod(rx) && rx == tok && send_pod(tok);
}

} // namespace nc
