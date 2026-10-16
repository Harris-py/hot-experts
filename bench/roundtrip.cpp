// Times the GPU<->CPU handoff costs that dominate MoE expert offload on Vulkan/MoltenVK.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"
#include <chrono>
#include <cstdio>
#include <vector>
#include <algorithm>

using clk = std::chrono::steady_clock;
static double us(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }

static void report(const char * name, std::vector<double> & t) {
    std::sort(t.begin(), t.end());
    printf("%-34s median %8.1f us   p10 %8.1f   p90 %8.1f\n", name, t[t.size()/2], t[t.size()/10], t[t.size()*9/10]);
}

int main(int argc, char ** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 2048;  // hidden size: LFM2-8B-A1B is 2048
    const int iters = 300;
    ggml_backend_t gpu = ggml_backend_vk_init(0);
    if (!gpu) { fprintf(stderr, "no vulkan device\n"); return 1; }

    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * c = ggml_add(ctx, a, b);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);

    std::vector<float> host(n, 1.0f), out(n);
    ggml_backend_tensor_set(b, host.data(), 0, n * sizeof(float));
    std::vector<double> t_up, t_down, t_compute, t_round;
    for (int i = 0; i < iters + 20; i++) {
        auto t0 = clk::now();
        ggml_backend_tensor_set(a, host.data(), 0, n * sizeof(float));
        auto t1 = clk::now();
        ggml_backend_graph_compute(gpu, gf);
        ggml_backend_synchronize(gpu);
        auto t2 = clk::now();
        ggml_backend_tensor_get(c, out.data(), 0, n * sizeof(float));
        auto t3 = clk::now();
        if (i < 20) continue;  // warm-up
        t_up.push_back(us(t0, t1)); t_compute.push_back(us(t1, t2)); t_down.push_back(us(t2, t3)); t_round.push_back(us(t0, t3));
    }
    printf("vector of %d floats (%zu bytes), %d iterations\n", n, n * sizeof(float), iters);
    report("upload host->GPU", t_up);
    report("tiny GPU compute + sync", t_compute);
    report("download GPU->host", t_down);
    report("full round trip", t_round);
    printf("check: out[0] = %.1f (expect %.1f)\n", out[0], 2.0f);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(gpu);
}
