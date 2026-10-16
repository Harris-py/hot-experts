// Checks that CPU mul_mat_id treats expert id -1 as "skip": the output row is zero and
// every other row is identical to a run where that slot has a real expert id.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int run(ggml_type wtype, int n_tokens) {
    const int n_embd = 512, n_ff = 256, n_expert = 8, n_used = 4;
    ggml_init_params ip = { 64u * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * w   = ggml_new_tensor_3d(ctx, wtype, n_embd, n_ff, n_expert);
    ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tokens);
    ggml_tensor * ida = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
    ggml_tensor * idb = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<float> wf(ggml_nelements(w));
    for (auto & v : wf) v = u(rng);
    ggml_quantize_chunk(wtype, wf.data(), w->data, 0, n_ff * n_expert, n_embd, nullptr);
    for (int64_t i = 0; i < ggml_nelements(x); ++i) ((float *) x->data)[i] = u(rng);

    // distinct experts per token; mask about 40% of the slots in ida
    int masked = 0;
    for (int t = 0; t < n_tokens; ++t) {
        std::vector<int> perm(n_expert);
        for (int e = 0; e < n_expert; ++e) perm[e] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int k = 0; k < n_used; ++k) {
            ((int32_t *) idb->data)[t * n_used + k] = perm[k];
            const bool m = (rng() % 5) < 2;
            ((int32_t *) ida->data)[t * n_used + k] = m ? -1 : perm[k];
            masked += m;
        }
    }

    ggml_tensor * ya = ggml_mul_mat_id(ctx, w, x, ida);
    ggml_tensor * yb = ggml_mul_mat_id(ctx, w, x, idb);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ya);
    ggml_build_forward_expand(gf, yb);
    ggml_graph_compute_with_ctx(ctx, gf, 6);

    int bad = 0;
    double max_err = 0;
    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < n_used; ++k) {
            const float * ra = (const float *) ((const char *) ya->data + k * ya->nb[1] + t * ya->nb[2]);
            const float * rb = (const float *) ((const char *) yb->data + k * yb->nb[1] + t * yb->nb[2]);
            const bool m = ((int32_t *) ida->data)[t * n_used + k] < 0;
            // masked rows must be exactly zero; others may differ by rounding when the
            // row count per expert changes the kernel (tiled vs vec_dot), so compare relatively
            double num = 0, den = 0;
            for (int i = 0; i < n_ff; ++i) {
                if (m && ra[i] != 0.f) { num = 1e30; break; }
                if (!m) { num += (ra[i] - rb[i]) * (ra[i] - rb[i]); den += rb[i] * rb[i]; }
            }
            const double err = m ? num : (den > 0 ? sqrt(num / den) : 0);
            if (err > max_err) max_err = err;
            if (err > 1e-5) { bad++; fprintf(stderr, "  t=%d k=%d masked=%d rel_err=%g\n", t, k, m, err); }
        }
    }
    printf("%-6s n_tokens=%-4d masked %3d/%-4d bad rows %d max rel err %.1e  %s\n", ggml_type_name(wtype), n_tokens, masked, n_tokens * n_used, bad, max_err, bad ? "FAIL" : "OK");
    ggml_free(ctx);
    return bad;
}

int main() {
    int bad = 0;
    for (ggml_type t : { GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
        for (int n : { 1, 4, 33, 512 }) {
            bad += run(t, n);
        }
    }
    return bad ? 1 : 0;
}
