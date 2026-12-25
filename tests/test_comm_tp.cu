#include "nc_comm.h"
#include "nc_types.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    nc::TpConfig cfg;
    cfg.tp_size = 2;
    int iters = 200;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--rank" && i + 1 < argc) cfg.tp_rank = std::atoi(argv[++i]);
        else if (a == "--master" && i + 1 < argc) cfg.master_addr = argv[++i];
        else if (a == "--port" && i + 1 < argc) cfg.master_port = std::atoi(argv[++i]);
        else if (a == "--backend" && i + 1 < argc) cfg.backend = argv[++i];
        else if (a == "--ib-devs" && i + 1 < argc) cfg.ib_devs = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    }

    nc::TpComm comm;
    if (!comm.init(cfg)) {
        std::fprintf(stderr, "TpComm init failed\n");
        return 1;
    }

    cudaStream_t s0 = nullptr, s1 = nullptr;
    NC_CUDA_CHECK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    NC_CUDA_CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));

    // 1. Correctness check on both channels (small + medium + CUDA Graph replay)
    const int sizes[] = {768, 4 * 768, 4 * 3072, 32 * 3072, 2048 * 3072};
    for (int numel : sizes) {
        nc::TpChannelId ch = (numel <= 4 * 768) ? nc::TP_CH_MOE : nc::TP_CH_MAIN;
        cudaStream_t st = (ch == nc::TP_CH_MOE) ? s1 : s0;

        std::vector<__nv_bfloat16> h_in(numel), h_out(numel);
        float base = (cfg.tp_rank == 0) ? 1.25f : 2.50f;
        for (int i = 0; i < numel; ++i) {
            h_in[i] = __float2bfloat16(base + static_cast<float>(i % 17) * 0.125f);
        }

        __nv_bfloat16* d_buf = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_buf, static_cast<size_t>(numel) * sizeof(__nv_bfloat16)));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_buf, h_in.data(), static_cast<size_t>(numel) * 2, cudaMemcpyHostToDevice, st));
        comm.allreduce_bf16(d_buf, numel, ch, st);
        NC_CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_buf, static_cast<size_t>(numel) * 2, cudaMemcpyDeviceToHost, st));
        NC_CUDA_CHECK(cudaStreamSynchronize(st));

        double max_err = 0.0;
        for (int i = 0; i < numel; ++i) {
            float exp_v = (1.25f + 2.50f) + 2.0f * static_cast<float>(i % 17) * 0.125f;
            double err = std::fabs(static_cast<double>(__bfloat162float(h_out[i])) - exp_v);
            if (err > max_err) max_err = err;
        }
        cudaFree(d_buf);
        if (max_err > 1e-2) {
            std::fprintf(stderr, "Rank %d FAIL numel=%d ch=%d max_err=%g\n", cfg.tp_rank, numel, int(ch), max_err);
            return 2;
        }
        if (cfg.tp_rank == 0) {
            std::printf("[test_comm_tp] PASS numel=%d (%zu KiB) ch=%d max_err=%.6f\n",
                        numel, (static_cast<size_t>(numel) * 2) / 1024, int(ch), max_err);
        }
    }

    // 2. CUDA Graph capture + replay benchmark (simulates 100 AllReduces per decode step!)
    const int graph_numel = 4 * 3072; // 24 KiB (C=1 MTP=3 verify)
    __nv_bfloat16* d_g = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_g, graph_numel * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMemset(d_g, 0, graph_numel * sizeof(__nv_bfloat16)));

    cudaGraph_t graph = nullptr;
    NC_CUDA_CHECK(cudaStreamBeginCapture(s0, cudaStreamCaptureModeThreadLocal));
    for (int k = 0; k < 10; ++k) {
        comm.allreduce_bf16(d_g, graph_numel, nc::TP_CH_MAIN, s0);
    }
    NC_CUDA_CHECK(cudaStreamEndCapture(s0, &graph));
    cudaGraphExec_t exec = nullptr;
    NC_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    NC_CUDA_CHECK(cudaGraphDestroy(graph));

    // Warmup
    for (int i = 0; i < 20; ++i) {
        NC_CUDA_CHECK(cudaGraphLaunch(exec, s0));
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(s0));
    comm.host_barrier();

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        NC_CUDA_CHECK(cudaGraphLaunch(exec, s0));
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(s0));
    auto t1 = std::chrono::steady_clock::now();
    double us_per_ar = std::chrono::duration<double, std::micro>(t1 - t0).count() / (iters * 10.0);

    if (cfg.tp_rank == 0) {
        std::printf("[test_comm_tp] CUDA Graph AllReduce (24 KiB, %s): %.2f us/AllReduce (100x = %.2f ms)\n",
                    comm.backend_summary().c_str(), us_per_ar, us_per_ar * 0.1);
    }

    // 3. Large prefill bandwidth test (24 MiB)
    const int pf_numel = 4096 * 3072;
    __nv_bfloat16* d_pf = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_pf, static_cast<size_t>(pf_numel) * 2));
    NC_CUDA_CHECK(cudaMemset(d_pf, 0, static_cast<size_t>(pf_numel) * 2));
    for (int i = 0; i < 3; ++i) comm.allreduce_bf16(d_pf, pf_numel, nc::TP_CH_MAIN, s0);
    NC_CUDA_CHECK(cudaStreamSynchronize(s0));
    comm.host_barrier();

    auto tp0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) comm.allreduce_bf16(d_pf, pf_numel, nc::TP_CH_MAIN, s0);
    NC_CUDA_CHECK(cudaStreamSynchronize(s0));
    auto tp1 = std::chrono::steady_clock::now();
    double ms_24m = std::chrono::duration<double, std::milli>(tp1 - tp0).count() / 20.0;
    if (cfg.tp_rank == 0) {
        double gbps = (24.0 * 1024.0 * 1024.0) / (ms_24m * 1e6);
        std::printf("[test_comm_tp] Prefill AllReduce (24 MiB, %s): %.2f ms (%.2f GB/s unidirectional)\n",
                    comm.backend_summary().c_str(), ms_24m, gbps);
    }

    cudaGraphExecDestroy(exec);
    cudaFree(d_g);
    cudaFree(d_pf);
    cudaStreamDestroy(s0);
    cudaStreamDestroy(s1);
    comm.shutdown();
    return 0;
}
