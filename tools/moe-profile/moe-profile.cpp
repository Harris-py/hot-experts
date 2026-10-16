// moe-profile: record which experts each MoE layer routes to on real text, then
// choose a static set of "hot" experts to keep on the GPU under a VRAM budget.
//
// Idea taken from Strata (MIT): a profile-ranked static residency table, scored
// by held-out hit rate. Here the routing is read from llama.cpp's graph via the
// eval callback on the "ffn_moe_topk-<il>" tensors (I32 [n_expert_used, n_tokens]).
//
// usage: moe-profile -m model.gguf -f text.txt [-c 512] [--max-tokens N]
//                    [--heldout 0.2] [--budget-mib 2500] [-o profile.json] [-t threads]

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct profile_state {
    int n_layer = 0;
    int n_expert = 0;
    bool heldout = false;                     // which split the current chunk belongs to
    std::vector<std::vector<uint64_t>> train; // [layer][expert] selection counts
    std::vector<std::vector<uint64_t>> test;
    std::vector<int32_t> buf;
};

static bool topk_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    static const char prefix[] = "ffn_moe_topk-";
    const bool match = strncmp(t->name, prefix, sizeof(prefix) - 1) == 0;
    if (ask) {
        return match;
    }
    if (!match || t->type != GGML_TYPE_I32) {
        return true;
    }
    auto * st = (profile_state *) user_data;
    const int il = atoi(t->name + sizeof(prefix) - 1);
    if (il < 0 || il >= st->n_layer) {
        return true;
    }
    // the tensor may be a view with strides; copy it row by row
    const int64_t n_used = t->ne[0];
    const int64_t n_tok  = t->ne[1];
    st->buf.resize(n_used);
    auto & counts = st->heldout ? st->test : st->train;
    for (int64_t i = 0; i < n_tok; ++i) {
        const size_t off = i * t->nb[1];
        if (ggml_backend_buffer_is_host(t->buffer)) {
            for (int64_t j = 0; j < n_used; ++j) {
                st->buf[j] = *(const int32_t *) ((const char *) t->data + off + j * t->nb[0]);
            }
        } else {
            ggml_backend_tensor_get(t, st->buf.data(), off, n_used * sizeof(int32_t));
        }
        for (int64_t j = 0; j < n_used; ++j) {
            const int32_t e = st->buf[j];
            if (e >= 0 && e < st->n_expert) {
                counts[il][e]++;
            }
        }
    }
    return true;
}

// bytes of one expert (gate + up + down, or gate_up + down) per layer, from the gguf
static std::vector<size_t> expert_bytes_per_layer(const char * path, int n_layer, int n_expert) {
    std::vector<size_t> bytes(n_layer, 0);
    gguf_init_params ip = { /*no_alloc*/ true, /*ctx*/ nullptr };
    gguf_context * g = gguf_init_from_file(path, ip);
    if (!g) {
        return bytes;
    }
    for (int il = 0; il < n_layer; ++il) {
        for (const char * w : { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps" }) {
            char name[128];
            snprintf(name, sizeof(name), "blk.%d.%s.weight", il, w);
            const int64_t id = gguf_find_tensor(g, name);
            if (id >= 0) {
                bytes[il] += gguf_get_tensor_size(g, id) / n_expert;
            }
        }
    }
    gguf_free(g);
    return bytes;
}

static double hit_rate(const std::vector<std::vector<uint64_t>> & counts, const std::vector<std::vector<bool>> & hot) {
    uint64_t hit = 0, all = 0;
    for (size_t il = 0; il < counts.size(); ++il) {
        for (size_t e = 0; e < counts[il].size(); ++e) {
            all += counts[il][e];
            if (hot[il][e]) {
                hit += counts[il][e];
            }
        }
    }
    return all ? (double) hit / all : 0.0;
}

// greedy over all (layer, expert): highest train selections per byte first, until the budget is used
static std::vector<std::vector<bool>> choose_hot(const profile_state & st, const std::vector<size_t> & bytes, size_t budget, size_t * used) {
    struct cand { int il, e; double score; size_t b; };
    std::vector<cand> c;
    for (int il = 0; il < st.n_layer; ++il) {
        if (bytes[il] == 0) {
            continue; // dense layer
        }
        for (int e = 0; e < st.n_expert; ++e) {
            c.push_back({ il, e, (double) st.train[il][e] / bytes[il], bytes[il] });
        }
    }
    std::stable_sort(c.begin(), c.end(), [](const cand & a, const cand & b) { return a.score > b.score; });
    std::vector<std::vector<bool>> hot(st.n_layer, std::vector<bool>(st.n_expert, false));
    *used = 0;
    for (const auto & x : c) {
        if (*used + x.b > budget) {
            continue;
        }
        hot[x.il][x.e] = true;
        *used += x.b;
    }
    return hot;
}

int main(int argc, char ** argv) {
    std::string model_path, text_path, out_path = "moe-profile.json";
    int n_ctx = 512, n_threads = 6;
    long max_tokens = 60000;
    double heldout_frac = 0.2;
    double budget_mib = 2500;
    bool op_offload = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return std::string(argv[++i]); };
        if      (a == "-m") model_path = next();
        else if (a == "-f") text_path = next();
        else if (a == "-o") out_path = next();
        else if (a == "-c") n_ctx = std::stoi(next());
        else if (a == "-t") n_threads = std::stoi(next());
        else if (a == "--max-tokens") max_tokens = std::stol(next());
        else if (a == "--heldout") heldout_frac = std::stod(next());
        else if (a == "--budget-mib") budget_mib = std::stod(next());
        else if (a == "--op-offload") op_offload = true;
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    if (model_path.empty() || text_path.empty()) {
        fprintf(stderr, "usage: %s -m model.gguf -f text.txt [-c 512] [--max-tokens N] [--heldout 0.2] [--budget-mib 2500] [-o out.json]\n", argv[0]);
        return 1;
    }

    std::ifstream fin(text_path);
    std::stringstream ss; ss << fin.rdbuf();
    const std::string text = ss.str();

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; // routing does not depend on the device; CPU avoids per-tensor GPU syncs
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "failed to load model\n"); return 1; }

    profile_state st;
    st.n_layer = llama_model_n_layer(model);
    {
        gguf_init_params ip = { true, nullptr };
        gguf_context * g = gguf_init_from_file(model_path.c_str(), ip);
        const char * arch_key = "general.architecture";
        std::string arch = gguf_get_val_str(g, gguf_find_key(g, arch_key));
        int64_t k = gguf_find_key(g, (arch + ".expert_count").c_str());
        st.n_expert = k >= 0 ? (int) gguf_get_val_u32(g, k) : 0;
        gguf_free(g);
    }
    if (st.n_expert <= 0) { fprintf(stderr, "not an MoE model\n"); return 1; }
    st.train.assign(st.n_layer, std::vector<uint64_t>(st.n_expert, 0));
    st.test.assign(st.n_layer, std::vector<uint64_t>(st.n_expert, 0));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_ctx;
    cp.n_ubatch = n_ctx;
    cp.n_threads = cp.n_threads_batch = n_threads;
    // by default stay on the CPU: offloading big batches would re-upload all weights to the GPU every chunk
    cp.op_offload = op_offload;
    cp.cb_eval = topk_cb;
    cp.cb_eval_user_data = &st;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "failed to create context\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    int n = -llama_tokenize(vocab, text.c_str(), (int) text.size(), nullptr, 0, true, false);
    std::vector<llama_token> toks(n);
    llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), n, true, false);
    if ((long) toks.size() > max_tokens) toks.resize(max_tokens);

    const int n_chunks = (int) toks.size() / n_ctx;
    const int n_test = std::max(1, (int) (n_chunks * heldout_frac));
    fprintf(stderr, "tokens %zu, chunks %d (held-out %d), layers %d, experts %d\n", toks.size(), n_chunks, n_test, st.n_layer, st.n_expert);
    for (int c = 0; c < n_chunks; ++c) {
        st.heldout = c >= n_chunks - n_test; // the last chunks are held out
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch b = llama_batch_get_one(toks.data() + (size_t) c * n_ctx, n_ctx);
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed at chunk %d\n", c); return 1; }
        if ((c + 1) % 4 == 0 || c + 1 == n_chunks) {
            fprintf(stderr, "progress %d/%d chunks\n", c + 1, n_chunks);
        }
    }
    fprintf(stderr, "\n");

    const std::vector<size_t> bytes = expert_bytes_per_layer(model_path.c_str(), st.n_layer, st.n_expert);
    size_t total = 0;
    for (int il = 0; il < st.n_layer; ++il) total += bytes[il] * st.n_expert;
    printf("all experts: %.0f MiB\n", total / 1048576.0);
    printf("%10s %10s %12s %12s\n", "budget MiB", "used MiB", "train hit", "held-out hit");
    for (double mib : { 500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0 }) {
        size_t used;
        auto hot = choose_hot(st, bytes, (size_t) (mib * 1048576), &used);
        printf("%10.0f %10.0f %12.4f %12.4f\n", mib, used / 1048576.0, hit_rate(st.train, hot), hit_rate(st.test, hot));
    }

    // residency for the requested budget
    size_t used;
    auto hot = choose_hot(st, bytes, (size_t) (budget_mib * 1048576), &used);
    FILE * fo = fopen(out_path.c_str(), "w");
    fprintf(fo, "{\n  \"model\": \"%s\",\n  \"n_layer\": %d,\n  \"n_expert\": %d,\n  \"budget_mib\": %.0f,\n  \"used_mib\": %.1f,\n",
            model_path.c_str(), st.n_layer, st.n_expert, budget_mib, used / 1048576.0);
    fprintf(fo, "  \"heldout_hit\": %.4f,\n  \"layers\": [\n", hit_rate(st.test, hot));
    for (int il = 0; il < st.n_layer; ++il) {
        fprintf(fo, "    {\"il\": %d, \"expert_bytes\": %zu, \"hot\": [", il, bytes[il]);
        bool first = true;
        for (int e = 0; e < st.n_expert; ++e) if (hot[il][e]) { fprintf(fo, "%s%d", first ? "" : ",", e); first = false; }
        fprintf(fo, "], \"train\": [");
        for (int e = 0; e < st.n_expert; ++e) fprintf(fo, "%s%llu", e ? "," : "", (unsigned long long) st.train[il][e]);
        fprintf(fo, "], \"heldout\": [");
        for (int e = 0; e < st.n_expert; ++e) fprintf(fo, "%s%llu", e ? "," : "", (unsigned long long) st.test[il][e]);
        fprintf(fo, "]}%s\n", il + 1 < st.n_layer ? "," : "");
    }
    fprintf(fo, "  ]\n}\n");
    fclose(fo);
    printf("wrote %s (budget %.0f MiB, used %.0f MiB, held-out hit %.4f)\n", out_path.c_str(), budget_mib, used / 1048576.0, hit_rate(st.test, hot));

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
