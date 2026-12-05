// Runs Inkling 2 in llama.cpp and writes its named intermediate tensors as golden references
// for rifosh, in the format of src/rf_tensor_file.h.
//
//   rf_golden_dump -m MODEL.gguf -o OUT_DIR [-p PROMPT | -f PROMPT_FILE] [-n DECODE_STEPS]
//                  [-t THREADS] [--ngl N] [--filter REGEX] [--top K] [--ubatch N]
//
// Step 0 evaluates the whole prompt (special tokens such as <|end_message|> parsed, as
// llama-cli does); each later step evaluates the greedy next token. Every
// tensor the graph names that matches the filter is written to
// OUT_DIR/step-SSS/NNNNN-<name>.rft, NNNNN being the order of evaluation within the step; a
// matching matrix product's input follows it as <name>.src1. The
// order matters: llama.cpp numbers tensors by cache slot (0-47), which is not the order of
// layer visits once the loop starts.
//
// OUT_DIR/index.tsv lists every file with its step, order, name, op, dtype and shape, then the
// names of the tensor's sources (the op's inputs, comma-separated, "?" for an unnamed one).
// OUT_DIR/meta.tsv records the model, the llama.cpp commit, the settings, and the tokens of
// each step: the input tokens and the greedy next token; with --top K, also each step's K
// largest logits ("top STEP id:logit,..."), largest first. Text values (the prompt and the
// generated text) are written with \\, \t and \n escaped, one line each.
//
// This is a tool, not part of rifosh: it is C++ because llama.cpp is.

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <regex>
#include <string>
#include <vector>

#ifndef LLAMA_CPP_COMMIT
#define LLAMA_CPP_COMMIT "unknown"
#endif

namespace
{

// The residual stream and each block's outputs, per layer visit, and the expert matmuls
// (with their inputs, see eval_callback); plus the final norm and logits. --filter . dumps
// every named tensor (about 900 MiB for a 5-token prompt step).
const char *const default_filter =
    "^(attn_norm|Qcur|Kcur|Vcur|Rcur|kqv_out|attn_out|ffn_inp|ffn_moe_logits|ffn_moe_probs|"
    "ffn_moe_topk|ffn_moe_weights_norm|ffn_moe_gate_up|ffn_moe_down|ffn_moe_out|ffn_out|l_out)"
    "-[0-9]+$|"
    "^(result_norm|result_output)$";

struct options {
    std::string model;
    std::string out_dir;
    std::string prompt = "The capital of France is";
    int decode_steps = 2;
    int threads = 16;
    int ngl = 0;
    std::string filter = default_filter;
    int top = 0;
    int ubatch = 0; // tokens a llama.cpp ubatch; 0: the whole prompt at once
};

struct dump_state {
    std::filesystem::path out_dir;
    std::regex filter;
    FILE *index = nullptr;
    int step = 0;
    int order = 0;
    std::vector<uint8_t> staging;
    std::vector<uint8_t> file;
    size_t files = 0;
    uint64_t bytes = 0;
    bool failed = false;
};

bool dumpable(ggml_type type)
{
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 ||
           type == GGML_TYPE_I32;
}

void put_u32(std::vector<uint8_t> &out, uint32_t v)
{
    for (int i = 0; i < 4; i++) {
        out.push_back(static_cast<uint8_t>(v >> (8 * i)));
    }
}

void put_u64(std::vector<uint8_t> &out, uint64_t v)
{
    for (int i = 0; i < 8; i++) {
        out.push_back(static_cast<uint8_t>(v >> (8 * i)));
    }
}

// Appends element (i0, i1, i2, i3) of a possibly strided tensor as 4 little-endian bytes,
// converting F16 and BF16 to F32.
void put_element(std::vector<uint8_t> &out, const ggml_tensor *t, const uint8_t *base, int64_t i0,
                 int64_t i1, int64_t i2, int64_t i3)
{
    const uint8_t *p = base + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
    uint32_t bits = 0;
    switch (t->type) {
    case GGML_TYPE_F32:
    case GGML_TYPE_I32:
        std::memcpy(&bits, p, 4);
        break;
    case GGML_TYPE_F16: {
        ggml_fp16_t h;
        std::memcpy(&h, p, sizeof h);
        const float f = ggml_fp16_to_fp32(h);
        std::memcpy(&bits, &f, 4);
        break;
    }
    case GGML_TYPE_BF16: {
        ggml_bf16_t h;
        std::memcpy(&h, p, sizeof h);
        const float f = ggml_bf16_to_fp32(h);
        std::memcpy(&bits, &f, 4);
        break;
    }
    default:
        std::abort();
    }
    put_u32(out, bits);
}

// Writes t under `name`, which is t->name except for a matmul input (see eval_callback).
bool write_tensor(dump_state &s, const ggml_tensor *t, const std::string &name)
{
    const bool host = t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer);
    const uint8_t *base = static_cast<const uint8_t *>(t->data);
    if (!host) {
        s.staging.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, s.staging.data(), 0, s.staging.size());
        base = s.staging.data();
    }

    const int ndim = ggml_n_dims(t);
    const uint32_t dtype = t->type == GGML_TYPE_I32 ? 1 : 0;
    std::vector<uint8_t> &f = s.file;
    f.clear();
    f.insert(f.end(), {'R', 'F', 'T', '1'});
    put_u32(f, dtype);
    put_u32(f, static_cast<uint32_t>(ndim));
    for (int d = 0; d < ndim; d++) {
        put_u64(f, static_cast<uint64_t>(t->ne[d]));
    }
    put_u32(f, static_cast<uint32_t>(name.size()));
    f.insert(f.end(), name.begin(), name.end());
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
                for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
                    put_element(f, t, base, i0, i1, i2, i3);
                }
            }
        }
    }

    char file_name[GGML_MAX_NAME + 64];
    std::snprintf(file_name, sizeof file_name, "%05d-%s.rft", s.order, name.c_str());
    char step_dir[32];
    std::snprintf(step_dir, sizeof step_dir, "step-%03d", s.step);
    const std::filesystem::path relative = std::filesystem::path(step_dir) / file_name;
    const std::filesystem::path path = s.out_dir / relative;

    FILE *out = std::fopen(path.c_str(), "wb");
    if (out == nullptr || std::fwrite(f.data(), 1, f.size(), out) != f.size()) {
        std::fprintf(stderr, "%s: %s\n", path.c_str(), std::strerror(errno));
        if (out != nullptr) {
            std::fclose(out);
        }
        return false;
    }
    if (std::fclose(out) != 0) {
        std::fprintf(stderr, "%s: %s\n", path.c_str(), std::strerror(errno));
        return false;
    }

    std::fprintf(s.index, "%d\t%d\t%s\t%s\t%s\t", s.step, s.order, name.c_str(), ggml_op_desc(t),
                 dtype == 1 ? "i32" : "f32");
    for (int d = 0; d < ndim; d++) {
        std::fprintf(s.index, "%s%lld", d == 0 ? "" : ",", static_cast<long long>(t->ne[d]));
    }
    std::fprintf(s.index, "\t%s\t", relative.c_str());
    bool first = true;
    for (const ggml_tensor *src : t->src) {
        if (src != nullptr) {
            std::fprintf(s.index, "%s%s", first ? "" : ",", src->name[0] != '\0' ? src->name : "?");
            first = false;
        }
    }
    std::fputc('\n', s.index);
    s.files++;
    s.bytes += f.size();
    return true;
}

bool eval_callback(ggml_tensor *t, bool ask, void *user_data)
{
    auto &s = *static_cast<dump_state *>(user_data);
    const bool wanted = t->name[0] != '\0' && dumpable(t->type) && ggml_nelements(t) > 0 &&
                        std::regex_search(t->name, s.filter);
    if (ask) {
        return wanted;
    }
    if (wanted && !s.failed) {
        if (!write_tensor(s, t, t->name)) {
            s.failed = true;
        }
        s.order++;
        // A matrix product's input is often an unnamed node (for the MoE block, the normed
        // residual), so it is written too, as <name>.src1. A matmul never runs in place, so its
        // input is still intact here.
        const ggml_tensor *in = t->src[1];
        if ((t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) && in != nullptr &&
            dumpable(in->type) && !s.failed) {
            if (!write_tensor(s, in, std::string(t->name) + ".src1")) {
                s.failed = true;
            }
            s.order++;
        }
    }
    return true;
}

bool parse_int(const char *text, int min, int *out)
{
    char *end = nullptr;
    const long v = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || v < min || v > 1000000) {
        return false;
    }
    *out = static_cast<int>(v);
    return true;
}

bool parse_options(int argc, char **argv, options &o)
{
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        if (i + 1 >= argc) {
            return false;
        }
        const char *value = argv[++i];
        if (arg == "-m") {
            o.model = value;
        } else if (arg == "-o") {
            o.out_dir = value;
        } else if (arg == "-p") {
            o.prompt = value;
        } else if (arg == "-f") {
            std::FILE *f = std::fopen(value, "rb");
            if (f == nullptr) {
                return false;
            }
            o.prompt.clear();
            char buffer[4096];
            size_t n = 0;
            while ((n = std::fread(buffer, 1, sizeof buffer, f)) > 0) {
                o.prompt.append(buffer, n);
            }
            std::fclose(f);
        } else if (arg == "--top") {
            if (!parse_int(value, 1, &o.top)) {
                return false;
            }
        } else if (arg == "-n") {
            if (!parse_int(value, 0, &o.decode_steps)) {
                return false;
            }
        } else if (arg == "-t") {
            if (!parse_int(value, 1, &o.threads)) {
                return false;
            }
        } else if (arg == "--ubatch") {
            if (!parse_int(value, 1, &o.ubatch)) {
                return false;
            }
        } else if (arg == "--ngl") {
            if (!parse_int(value, 0, &o.ngl)) {
                return false;
            }
        } else if (arg == "--filter") {
            o.filter = value;
        } else {
            return false;
        }
    }
    return !o.model.empty() && !o.out_dir.empty();
}

llama_token argmax(const float *logits, int n)
{
    int best = 0;
    for (int i = 1; i < n; i++) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return best;
}

// Writes key, then text with backslash, tab and newline escaped, on one line.
void write_text(FILE *meta, const char *key, const std::string &text)
{
    std::fprintf(meta, "%s\t", key);
    for (const char c : text) {
        if (c == '\\') {
            std::fputs("\\\\", meta);
        } else if (c == '\t') {
            std::fputs("\\t", meta);
        } else if (c == '\n') {
            std::fputs("\\n", meta);
        } else {
            std::fputc(c, meta);
        }
    }
    std::fputc('\n', meta);
}

// The k largest logits of a step, largest first (ties: lower id first).
void write_top(FILE *meta, int step, const float *logits, int n_vocab, int k)
{
    std::vector<int> ids(static_cast<size_t>(n_vocab));
    for (int i = 0; i < n_vocab; i++) {
        ids[static_cast<size_t>(i)] = i;
    }
    k = std::min(k, n_vocab);
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [logits](int a, int b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    });
    std::fprintf(meta, "top\t%d\t", step);
    for (int i = 0; i < k; i++) {
        const int id = ids[static_cast<size_t>(i)];
        std::fprintf(meta, "%s%d:%.9g", i == 0 ? "" : ",", id, static_cast<double>(logits[id]));
    }
    std::fputc('\n', meta);
}

void write_tokens(FILE *meta, const char *key, int step, const std::vector<llama_token> &tokens)
{
    std::fprintf(meta, "%s\t%d\t", key, step);
    for (size_t i = 0; i < tokens.size(); i++) {
        std::fprintf(meta, "%s%d", i == 0 ? "" : ",", tokens[i]);
    }
    std::fputc('\n', meta);
}

} // namespace

int main(int argc, char **argv)
{
    options o;
    if (!parse_options(argc, argv, o)) {
        std::fputs(
            "usage: rf_golden_dump -m MODEL.gguf -o OUT_DIR [-p PROMPT | -f PROMPT_FILE]\n"
            "                      [-n DECODE_STEPS] [-t THREADS] [--ngl N] [--filter REGEX]\n"
            "                      [--top K]\n",
            stderr);
        return 2;
    }

    dump_state s;
    s.out_dir = o.out_dir;
    try {
        s.filter = std::regex(o.filter);
    } catch (const std::regex_error &e) {
        std::fprintf(stderr, "bad --filter: %s\n", e.what());
        return 2;
    }
    std::error_code ec;
    if (std::filesystem::exists(s.out_dir) && !std::filesystem::is_empty(s.out_dir)) {
        std::fprintf(stderr, "%s exists and is not empty; refusing to mix dumps\n",
                     o.out_dir.c_str());
        return 2;
    }
    std::filesystem::create_directories(s.out_dir, ec);
    if (ec) {
        std::fprintf(stderr, "%s: %s\n", o.out_dir.c_str(), ec.message().c_str());
        return 1;
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = o.ngl;
    llama_model *model = llama_model_load_from_file(o.model.c_str(), mp);
    if (model == nullptr) {
        std::fprintf(stderr, "cannot load %s\n", o.model.c_str());
        return 1;
    }
    const llama_vocab *vocab = llama_model_get_vocab(model);

    std::vector<llama_token> tokens(o.prompt.size() + 16);
    const int n_prompt = llama_tokenize(vocab, o.prompt.c_str(), static_cast<int>(o.prompt.size()),
                                        tokens.data(), static_cast<int>(tokens.size()), true, true);
    if (n_prompt <= 0) {
        std::fputs("tokenization failed\n", stderr);
        return 1;
    }
    tokens.resize(static_cast<size_t>(n_prompt));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(n_prompt + o.decode_steps + 16);
    cp.n_batch = cp.n_ctx;
    cp.n_ubatch = o.ubatch > 0 ? static_cast<uint32_t>(o.ubatch) : cp.n_ctx;
    cp.n_threads = o.threads;
    cp.n_threads_batch = o.threads;
    // With the model on the CPU, keep every op there: by default llama.cpp moves large batches
    // of host-weight matmuls to the GPU.
    cp.op_offload = o.ngl > 0;
    cp.cb_eval = eval_callback;
    cp.cb_eval_user_data = &s;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) {
        std::fputs("cannot create context\n", stderr);
        return 1;
    }

    const std::filesystem::path index_path = s.out_dir / "index.tsv";
    const std::filesystem::path meta_path = s.out_dir / "meta.tsv";
    s.index = std::fopen(index_path.c_str(), "w");
    FILE *meta = std::fopen(meta_path.c_str(), "w");
    if (s.index == nullptr || meta == nullptr) {
        std::fprintf(stderr, "cannot write %s\n", o.out_dir.c_str());
        return 1;
    }
    std::fputs("step\torder\tname\top\tdtype\tshape\tfile\tsrcs\n", s.index);
    std::fprintf(meta, "model\t%s\n", o.model.c_str());
    std::fprintf(meta, "model_bytes\t%llu\n",
                 static_cast<unsigned long long>(std::filesystem::file_size(o.model)));
    std::fprintf(meta, "llama_cpp_commit\t%s\n", LLAMA_CPP_COMMIT);
    std::fprintf(meta, "n_gpu_layers\t%d\n", o.ngl);
    std::fprintf(meta, "n_ubatch\t%u\n", cp.n_ubatch);
    std::fprintf(meta, "filter\t%s\n", o.filter.c_str());
    write_text(meta, "prompt", o.prompt);
    std::fprintf(meta, "n_vocab\t%d\n", llama_vocab_n_tokens(vocab));

    std::vector<llama_token> input = tokens;
    std::string text = o.prompt;
    int status = 0;
    for (int step = 0; step <= o.decode_steps; step++) {
        s.step = step;
        s.order = 0;
        char step_dir[32];
        std::snprintf(step_dir, sizeof step_dir, "step-%03d", step);
        std::filesystem::create_directories(s.out_dir / step_dir);

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        const int rc =
            llama_decode(ctx, llama_batch_get_one(input.data(), static_cast<int>(input.size())));
#pragma GCC diagnostic pop
        if (rc != 0 || s.failed) {
            std::fprintf(stderr, "step %d failed (llama_decode returned %d)\n", step, rc);
            status = 1;
            break;
        }
        const float *logits = llama_get_logits_ith(ctx, -1);
        const llama_token next = argmax(logits, llama_vocab_n_tokens(vocab));
        write_tokens(meta, "input", step, input);
        write_tokens(meta, "next", step, {next});
        if (o.top > 0) {
            write_top(meta, step, logits, llama_vocab_n_tokens(vocab), o.top);
        }

        char piece[256];
        const int n = llama_token_to_piece(vocab, next, piece, sizeof piece, 0, false);
        if (n > 0) {
            text.append(piece, static_cast<size_t>(n));
        }
        std::fprintf(stderr, "step %d: %zu tokens in, %d tensors, next token %d\n", step,
                     input.size(), s.order, next);
        input = {next};
    }

    write_text(meta, "text", text);
    std::fclose(meta);
    std::fclose(s.index);
    std::fprintf(stderr, "%zu tensors, %.1f MiB in %s\ntext: %s\n", s.files,
                 static_cast<double>(s.bytes) / (1 << 20), o.out_dir.c_str(), text.c_str());

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return status;
}
