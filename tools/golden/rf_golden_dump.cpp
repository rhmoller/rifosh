// Runs Inkling 2 in llama.cpp and writes its named intermediate tensors as golden references
// for rifosh, in the format of tests/rf_tensor_file.h.
//
//   rf_golden_dump -m MODEL.gguf -o OUT_DIR [-p PROMPT | -f PROMPT_FILE] [-n DECODE_STEPS]
//                  [-t THREADS] [--ngl N] [--filter REGEX] [--top K] [--ubatch N]
//                  [--mtp MTP.gguf] [--dflash2 DFLASH2.gguf]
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
// With --mtp the dumps are of an MTP drafter's passes instead, the prompt's catch-up and
// DECODE_STEPS draft steps (see run_mtp). With --dflash2 they are of a DFlash2 drafter's
// injections and blocks, DECODE_STEPS + 1 rounds of them (see run_dflash2).
//
// This is a tool, not part of rifosh: it is C++ because llama.cpp is.

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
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

const char *const default_vit_filter =
    "^(pre_ln|patch_embd|patch_bias|embeddings|inp_pos_emb|encoder_out|projected)$|"
    "^(layer_out|layer_out_scaled)-[0-9]+$";

struct options {
    std::string model;
    std::string out_dir;
    std::string prompt = "The capital of France is";
    int decode_steps = 2;
    int threads = 16;
    int ngl = 0;
    std::string filter = default_filter;
    std::string vit_filter = default_vit_filter;
    int top = 0;
    int ubatch = 0;      // tokens a llama.cpp ubatch; 0: the whole prompt at once
    std::string mtp;     // the MTP drafter's file: dump its passes instead (see run_mtp)
    std::string dflash2; // a DFlash2 drafter's file: dump its passes instead (see run_dflash2)
    std::string mmproj;  // vision projector file (requires --image and --image-max-tokens)
    std::string image;   // input image file for --mmproj
    int image_max_tokens = 0;
};

struct dump_state {
    std::filesystem::path out_dir;
    std::regex filter;
    std::regex vit_filter;
    FILE *index = nullptr;
    int step = 0;
    int order = 0;
    std::vector<uint8_t> staging;
    std::vector<uint8_t> file;
    size_t files = 0;
    uint64_t bytes = 0;
    bool dumped_inp_raw = false;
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

bool vit_eval_callback(ggml_tensor *t, bool ask, void *user_data)
{
    auto &s = *static_cast<dump_state *>(user_data);
    // inp_raw is a graph input (leaf), so ggml never calls cb_eval on it directly. Capture it
    // the first time a computed node reads it as a source.
    const ggml_tensor *inp_raw = nullptr;
    if (!s.dumped_inp_raw) {
        for (const ggml_tensor *src : t->src) {
            if (src != nullptr && std::strcmp(src->name, "inp_raw") == 0 && dumpable(src->type)) {
                inp_raw = src;
                break;
            }
        }
    }
    const bool wanted = t->name[0] != '\0' && dumpable(t->type) && ggml_nelements(t) > 0 &&
                        std::regex_search(t->name, s.vit_filter);
    if (ask) {
        return wanted || inp_raw != nullptr;
    }
    if (inp_raw != nullptr && !s.dumped_inp_raw && !s.failed) {
        s.dumped_inp_raw = true;
        if (!write_tensor(s, inp_raw, "inp_raw")) {
            s.failed = true;
        }
        s.order++;
    }
    if (wanted && !s.failed) {
        if (!write_tensor(s, t, t->name)) {
            s.failed = true;
        }
        s.order++;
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
        } else if (arg == "--vit-filter") {
            o.vit_filter = value;
        } else if (arg == "--mtp") {
            o.mtp = value;
        } else if (arg == "--dflash2") {
            o.dflash2 = value;
        } else if (arg == "--mmproj") {
            o.mmproj = value;
        } else if (arg == "--image") {
            o.image = value;
        } else if (arg == "--image-max-tokens") {
            if (!parse_int(value, 1, &o.image_max_tokens)) {
                return false;
            }
        } else {
            return false;
        }
    }
    if (o.model.empty() || o.out_dir.empty()) {
        return false;
    }
    const int modes =
        (!o.mtp.empty() ? 1 : 0) + (!o.dflash2.empty() ? 1 : 0) + (!o.mmproj.empty() ? 1 : 0);
    if (modes > 1) {
        return false;
    }
    if (!o.mmproj.empty()) {
        return !o.image.empty() && o.image_max_tokens > 0;
    }
    return o.image.empty() && o.image_max_tokens == 0;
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

// Writes count rows of width floats under `name`, as a [width, count] F32 tensor.
bool write_rows(dump_state &s, const char *name, const float *rows, int64_t width, int64_t count)
{
    ggml_tensor t{};
    t.type = GGML_TYPE_F32;
    t.ne[0] = width;
    t.ne[1] = count;
    t.ne[2] = 1;
    t.ne[3] = 1;
    t.nb[0] = sizeof(float);
    t.nb[1] = t.nb[0] * static_cast<size_t>(width);
    t.nb[2] = t.nb[1] * static_cast<size_t>(count);
    t.nb[3] = t.nb[2];
    t.data = const_cast<float *>(rows);
    std::snprintf(t.name, sizeof t.name, "%s", name);
    const bool ok = write_tensor(s, &t, name);
    s.order++;
    return ok;
}

// One pass of the MTP context: tokens at positions pos0, pos0 + 1, ..., token i paired with
// state row i (width floats each); the last one's logits and h_nextn out.
bool mtp_pass(llama_context *ctx, const std::vector<llama_token> &tokens, int pos0,
              const std::vector<float> &states, int64_t width, std::vector<float> &logits,
              std::vector<float> &h_nextn)
{
    llama_batch_ext *batch = llama_batch_ext_init(ctx);
    bool ok = batch != nullptr;
    int32_t last = -1;
    for (size_t i = 0; i < tokens.size() && ok; i++) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos[4] = {pos0 + static_cast<int>(i), 0, 0, 0};
        const llama_embd state = {states.data() + i * static_cast<size_t>(width), 1,
                                  static_cast<size_t>(width)};
        ok = idx >= 0 && llama_batch_ext_set_pos(batch, idx, pos) &&
             llama_batch_ext_set_embd_state(batch, idx, state) &&
             llama_batch_ext_set_output_logits(batch, idx, i + 1 == tokens.size());
        last = idx;
    }
    ok = ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
    if (ok) {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
        const float *l = llama_get_logits_ith(ctx, last);
        const float *h = llama_get_embeddings_nextn_ith(ctx, last);
        ok = l != nullptr && h != nullptr;
        if (ok) {
            logits.assign(l, l + n_vocab);
            h_nextn.assign(h, h + width);
        }
    }
    if (batch != nullptr) {
        llama_batch_ext_free(batch);
    }
    return ok;
}

// --mtp: the target evaluates the prompt (not dumped) and gives its h_nextn rows, written as
// "h_tgt" [width, prompt] in step 0. Step 0 is then the MTP context catching up on the prompt:
// token i at position i paired with the target's row i - 1 (zeros for the first), as
// llama.cpp's draft-mtp driver pairs them. Step k >= 1 is draft step k: the target's greedy
// next token (k = 1) or the last draft at position prompt - 1 + k, paired with the target's last
// row (k = 1) or the previous step's h_nextn. "input" and "next" record each step's tokens
// and greedy pick (the target's own next token as "target_next").
int run_mtp(const options &o, dump_state &s, FILE *meta, llama_model *model, llama_context *ctx_tgt,
            llama_context_params cp, const std::vector<llama_token> &tokens)
{
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = o.ngl;
    mp.load_mtp = true;
    llama_model *mtp = llama_model_load_from_file(o.mtp.c_str(), mp);
    if (mtp == nullptr) {
        std::fprintf(stderr, "cannot load %s\n", o.mtp.c_str());
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int64_t width = llama_model_n_embd_out(model);
    const int n = static_cast<int>(tokens.size());
    std::vector<llama_token> prompt = tokens;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    if (llama_decode(ctx_tgt, llama_batch_get_one(prompt.data(), n)) != 0) {
#pragma GCC diagnostic pop
        std::fputs("the target's prompt pass failed\n", stderr);
        return 1;
    }
    const float *rows = llama_get_embeddings_nextn(ctx_tgt);
    if (rows == nullptr) {
        std::fputs("the target gave no h_nextn rows\n", stderr);
        return 1;
    }
    const std::vector<float> h(rows, rows + static_cast<size_t>(n) * width);
    const llama_token target_next = argmax(llama_get_logits_ith(ctx_tgt, -1), n_vocab);
    write_tokens(meta, "target_next", 0, {target_next});
    std::fprintf(meta, "mtp\t%s\n", o.mtp.c_str());

    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.ctx_other = ctx_tgt;
    cp.cb_eval = eval_callback;
    cp.cb_eval_user_data = &s;
    llama_context *ctx = llama_init_from_model(mtp, cp);
    if (ctx == nullptr) {
        std::fputs("cannot create the MTP context\n", stderr);
        return 1;
    }
    llama_set_embeddings_nextn(ctx, true, true);

    std::vector<float> logits;
    std::vector<float> h_nextn;
    int status = 0;
    llama_token draft = target_next;
    for (int step = 0; step <= o.decode_steps; step++) {
        s.step = step;
        s.order = 0;
        char step_dir[32];
        std::snprintf(step_dir, sizeof step_dir, "step-%03d", step);
        std::filesystem::create_directories(s.out_dir / step_dir);
        std::vector<llama_token> input;
        std::vector<float> states;
        int pos0 = 0;
        if (step == 0) {
            if (!write_rows(s, "h_tgt", h.data(), width, n)) {
                status = 1;
                break;
            }
            input = tokens;
            states.assign(static_cast<size_t>(width), 0.0f);
            states.insert(states.end(), h.begin(), h.end() - width);
        } else {
            input = {draft};
            pos0 = n - 1 + step;
            states = step == 1 ? std::vector<float>(h.end() - width, h.end()) : h_nextn;
        }
        if (!mtp_pass(ctx, input, pos0, states, width, logits, h_nextn) || s.failed) {
            std::fprintf(stderr, "MTP step %d failed\n", step);
            status = 1;
            break;
        }
        const llama_token next = argmax(logits.data(), n_vocab);
        write_tokens(meta, "input", step, input);
        write_tokens(meta, "next", step, {next});
        if (o.top > 0) {
            write_top(meta, step, logits.data(), n_vocab, o.top);
        }
        std::fprintf(stderr, "MTP step %d: %zu tokens in, %d tensors, next token %d\n", step,
                     input.size(), s.order, next);
        if (step > 0) {
            draft = next;
        }
    }
    llama_free(ctx);
    llama_model_free(mtp);
    return status;
}

// The target's "hc_mixed" of every layer in a pass: the first of each layer, which is the token
// mixer's hyper-connection mix (the MoE's follows it under the same name). A DFlash2 drafter
// whose dflash.target_feature is hc_mixed reads five of them (see run_dflash2).
struct feature_capture {
    std::vector<std::vector<float>> rows; // by layer: [n_embd x tokens] of the last pass
    std::vector<bool> seen;
    bool failed = false;

    void start()
    {
        seen.assign(seen.size(), false);
    }
};

bool capture_callback(ggml_tensor *t, bool ask, void *user_data)
{
    auto &c = *static_cast<feature_capture *>(user_data);
    static const char prefix[] = "hc_mixed-";
    if (std::strncmp(t->name, prefix, sizeof prefix - 1) != 0) {
        return !ask;
    }
    const size_t il = static_cast<size_t>(std::atoi(t->name + sizeof prefix - 1));
    if (il >= c.seen.size() || c.seen[il]) {
        return !ask;
    }
    if (ask) {
        return true;
    }
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        c.failed = true;
        return true;
    }
    c.rows[il].resize(static_cast<size_t>(ggml_nelements(t)));
    ggml_backend_tensor_get(t, c.rows[il].data(), 0, ggml_nbytes(t));
    c.seen[il] = true;
    return true;
}

// The model's value of a metadata key as text, or "" without it.
std::string meta_value(const llama_model *model, const char *key)
{
    char buf[64] = {};
    return llama_model_meta_val_str(model, key, buf, sizeof buf) >= 0 ? buf : "";
}

// --dflash2: rounds of a DFlash2 drafter (architecture dflash with a candidate selector) beside
// the target, as llama.cpp's draft-dflash2 driver runs it, but with the features the drafter's
// dflash.target_feature names: for hc_mixed, the target's "hc_mixed" at the drafter's target
// layers (llama.cpp itself hands a Qwen4 drafter the mean of the four streams).
//
// Round r (0 to DECODE_STEPS) is two steps. Step 2r: the target evaluates its tokens (the
// prompt, then its own greedy token of the round before; not dumped), and their features
// ("features", [layers x n_embd, tokens]) are injected into the drafter at their positions.
// Step 2r + 1: the block [next, mask x (block_size - 1)] at the next positions, next the
// target's greedy token; "lattice" is the selector's output a block row ([n_embd, block_size]:
// top_k candidates, then top_k x top_k scores, successor fastest), and meta has the block's
// tokens ("input"), the greedy walk's picks ("drafts") and their probabilities ("draft_p").
// The block's own keys are then taken out of the drafter's cache, as the driver does.
int run_dflash2(const options &o, dump_state &s, FILE *meta, llama_model *model,
                llama_context *ctx_tgt, feature_capture &cap, llama_context_params cp,
                const std::vector<llama_token> &tokens)
{
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = o.ngl;
    llama_model *dft = llama_model_load_from_file(o.dflash2.c_str(), mp);
    if (dft == nullptr) {
        std::fprintf(stderr, "cannot load %s\n", o.dflash2.c_str());
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int64_t width = llama_model_n_embd(model);
    const int64_t n_embd = llama_model_n_embd(dft);
    const int32_t *layers = llama_model_target_layer_ids(dft);
    const int64_t n_layers = llama_model_target_layer_ids_n(dft);
    const int block = std::atoi(meta_value(dft, "dflash.block_size").c_str());
    const int top_k = llama_model_dflash_selector_top_k(dft);
    const bool causal = meta_value(dft, "dflash.attention.causal") == "true";
    const llama_token mask = llama_vocab_mask(llama_model_get_vocab(dft));
    if (meta_value(dft, "dflash.target_feature") != "hc_mixed" || layers == nullptr || block < 2 ||
        top_k <= 0 || top_k * (top_k + 1) > n_embd) {
        std::fputs("not a DFlash2 drafter that reads hc_mixed\n", stderr);
        return 1;
    }
    std::fprintf(meta, "dflash2\t%s\n", o.dflash2.c_str());
    std::fprintf(meta, "causal\t%d\n", causal ? 1 : 0);

    cp.ctx_other = ctx_tgt;
    cp.cb_eval = eval_callback;
    cp.cb_eval_user_data = &s;
    llama_context *ctx = llama_init_from_model(dft, cp);
    if (ctx == nullptr) {
        std::fputs("cannot create the drafter's context\n", stderr);
        return 1;
    }
    llama_set_embeddings_nextn(ctx, true, false);
    llama_set_causal_attn(ctx, causal);
    llama_batch_ext *batch = llama_batch_ext_init(ctx);

    int status = batch != nullptr ? 0 : 1;
    std::vector<llama_token> input = tokens;
    int pos = 0; // positions the target and the drafter hold
    for (int round = 0; round <= o.decode_steps && status == 0; round++) {
        cap.start();
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        const int rc = llama_decode(
            ctx_tgt, llama_batch_get_one(input.data(), static_cast<int>(input.size())));
#pragma GCC diagnostic pop
        const int n = static_cast<int>(input.size());
        std::vector<float> features(static_cast<size_t>(n * n_layers * width));
        bool ok = rc == 0 && !cap.failed;
        for (int64_t k = 0; k < n_layers && ok; k++) {
            const size_t il = static_cast<size_t>(layers[k]);
            ok = il < cap.seen.size() && cap.seen[il] &&
                 cap.rows[il].size() == static_cast<size_t>(n * width);
            for (int i = 0; i < n && ok; i++) {
                std::memcpy(features.data() + (i * n_layers + k) * width,
                            cap.rows[il].data() + i * width,
                            static_cast<size_t>(width) * sizeof(float));
            }
        }
        if (!ok) {
            std::fprintf(stderr, "round %d: the target gave no features\n", round);
            status = 1;
            break;
        }
        const llama_token next = argmax(llama_get_logits_ith(ctx_tgt, -1), n_vocab);

        // the injection
        s.step = 2 * round;
        s.order = 0;
        char step_dir[32];
        std::snprintf(step_dir, sizeof step_dir, "step-%03d", s.step);
        std::filesystem::create_directories(s.out_dir / step_dir);
        ok = write_rows(s, "features", features.data(), n_layers * width, n);
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n && ok; i++) {
            const llama_embd row = {features.data() + i * n_layers * width, 1,
                                    static_cast<size_t>(n_layers * width)};
            const int32_t idx = llama_batch_ext_add_embd(batch, 0, row);
            const llama_pos at[4] = {pos + i, pos + i, pos + i, 0};
            ok = idx >= 0 && llama_batch_ext_set_pos(batch, idx, at);
        }
        ok = ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0 && !s.failed;
        write_tokens(meta, "input", s.step, input);
        pos += n;

        // the block
        s.step = 2 * round + 1;
        s.order = 0;
        std::snprintf(step_dir, sizeof step_dir, "step-%03d", s.step);
        std::filesystem::create_directories(s.out_dir / step_dir);
        std::vector<llama_token> row_tokens(static_cast<size_t>(block), mask);
        row_tokens[0] = next;
        llama_batch_ext_clear(batch);
        for (int i = 0; i < block && ok; i++) {
            const int32_t idx =
                llama_batch_ext_add_token(batch, 0, row_tokens[static_cast<size_t>(i)]);
            const llama_pos at[4] = {pos + i, 0, 0, 0};
            ok = idx >= 0 && llama_batch_ext_set_pos(batch, idx, at);
        }
        ok = ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0 && !s.failed;
        const float *lattice = ok ? llama_get_embeddings_nextn(ctx) : nullptr;
        if (lattice == nullptr || !write_rows(s, "lattice", lattice, n_embd, block)) {
            std::fprintf(stderr, "round %d failed\n", round);
            status = 1;
            break;
        }
        // the greedy walk of common/speculative.cpp's draft-dflash2
        std::vector<llama_token> drafts;
        std::string probabilities;
        int predecessor = 0;
        for (int i = 1; i < block; i++) {
            const float *row = lattice + i * n_embd;
            const float *scores = row + top_k + predecessor * top_k;
            predecessor = static_cast<int>(std::max_element(scores, scores + top_k) - scores);
            float sum = 0.0f;
            for (int k = 0; k < top_k; k++) {
                sum += std::exp(scores[k] - scores[predecessor]);
            }
            char text[32];
            std::snprintf(text, sizeof text, "%s%.9g", i == 1 ? "" : ",",
                          static_cast<double>(1.0f / sum));
            probabilities += text;
            drafts.push_back(static_cast<llama_token>(row[predecessor]));
        }
        write_tokens(meta, "input", s.step, row_tokens);
        write_tokens(meta, "drafts", s.step, drafts);
        std::fprintf(meta, "draft_p\t%d\t%s\n", s.step, probabilities.c_str());
        std::fprintf(stderr, "round %d: %d tokens in, next %d, first drafts %d %d %d\n", round, n,
                     next, drafts[0], drafts.size() > 1 ? drafts[1] : -1,
                     drafts.size() > 2 ? drafts[2] : -1);
        if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, pos, -1)) {
            std::fputs("cannot take the block out of the drafter's cache\n", stderr);
            status = 1;
        }
        input = {next};
    }
    if (batch != nullptr) {
        llama_batch_ext_free(batch);
    }
    llama_free(ctx);
    llama_model_free(dft);
    return status;
}

// --mmproj + --image + --image-max-tokens: decodes the image through mtmd (writing raw RGB
// bytes to rgb.bin), encodes it in step 0 (dumping inp_raw, matching ViT tensors via cb_eval,
// and the projected rows as projected_embd), evaluates all chunks in step 1 (multimodal
// prefill), then runs DECODE_STEPS greedy decode steps (steps 2..).
int run_vision(const options &o, dump_state &s, FILE *meta, llama_model *model)
{
    const llama_vocab *vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int64_t n_embd_inp = llama_model_n_embd_inp(model);

    mtmd_context_params mparams = mtmd_context_params_default();
    mparams.use_gpu = o.ngl > 0;
    mparams.n_threads = o.threads;
    mparams.warmup = false;
    mparams.image_max_tokens = o.image_max_tokens;
    mparams.cb_eval = vit_eval_callback;
    mparams.cb_eval_user_data = &s;

    mtmd_context *mctx = mtmd_init_from_file(o.mmproj.c_str(), model, mparams);
    if (mctx == nullptr) {
        std::fprintf(stderr, "cannot load mmproj %s\n", o.mmproj.c_str());
        return 1;
    }

    auto bmp_wrap = mtmd_helper_bitmap_init_from_file(mctx, o.image.c_str(), false,
                                                      mtmd_helper_init_opt_default());
    if (bmp_wrap.bitmap == nullptr) {
        std::fprintf(stderr, "cannot load image %s\n", o.image.c_str());
        mtmd_free(mctx);
        return 1;
    }
    mtmd::bitmap bmp(bmp_wrap.bitmap);
    if (bmp_wrap.video_ctx != nullptr) {
        mtmd_helper_video_free(bmp_wrap.video_ctx);
    }

    const std::filesystem::path rgb_path = s.out_dir / "rgb.bin";
    FILE *rgb_file = std::fopen(rgb_path.c_str(), "wb");
    if (rgb_file == nullptr ||
        std::fwrite(bmp.data(), 1, bmp.n_bytes(), rgb_file) != bmp.n_bytes() ||
        std::fclose(rgb_file) != 0) {
        std::fprintf(stderr, "cannot write %s\n", rgb_path.c_str());
        mtmd_free(mctx);
        return 1;
    }

    std::string prompt = o.prompt;
    const char *marker = mtmd_default_marker();
    if (prompt.find(marker) == std::string::npos) {
        prompt = std::string(marker) + "\n" + prompt;
    }

    mtmd_input_text inp_text{};
    inp_text.text = prompt.c_str();
    inp_text.text_len = prompt.size();
    inp_text.add_special = true;
    inp_text.parse_special = true;

    const mtmd_bitmap *bitmaps[1] = {bmp.ptr.get()};
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    if (mtmd_tokenize(mctx, chunks.ptr.get(), &inp_text, bitmaps, 1) != 0) {
        std::fputs("mtmd_tokenize failed\n", stderr);
        mtmd_free(mctx);
        return 1;
    }

    std::fprintf(meta, "mmproj\t%s\n", o.mmproj.c_str());
    std::fprintf(meta, "mmproj_bytes\t%llu\n",
                 static_cast<unsigned long long>(std::filesystem::file_size(o.mmproj)));
    std::fprintf(meta, "image\t%s\n", o.image.c_str());
    std::fprintf(meta, "image_bytes\t%llu\n",
                 static_cast<unsigned long long>(std::filesystem::file_size(o.image)));
    std::fprintf(meta, "image_nx\t%u\n", bmp.nx());
    std::fprintf(meta, "image_ny\t%u\n", bmp.ny());
    std::fprintf(meta, "image_id\t%s\n", bmp.id().c_str());
    std::fprintf(meta, "image_max_tokens\t%d\n", o.image_max_tokens);
    std::fprintf(meta, "vit_filter\t%s\n", o.vit_filter.c_str());
    write_text(meta, "prompt", prompt);

    const size_t n_chunks = chunks.size();
    std::vector<std::vector<float>> chunk_embds(n_chunks);

    // Step 0: encode image chunk(s) on the ViT.
    s.step = 0;
    s.order = 0;
    std::filesystem::create_directories(s.out_dir / "step-000");

    for (size_t i = 0; i < n_chunks; i++) {
        const mtmd_input_chunk *chunk = chunks[i];
        const auto ctype = mtmd_input_chunk_get_type(chunk);
        if (ctype == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t nt = 0;
            const llama_token *toks = mtmd_input_chunk_get_tokens_text(chunk, &nt);
            std::vector<llama_token> v(toks, toks + nt);
            write_tokens(meta, "chunk_text", static_cast<int>(i), v);
        } else if (ctype == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            const size_t nt = mtmd_input_chunk_get_n_tokens(chunk);
            const llama_pos np = mtmd_input_chunk_get_n_pos(chunk);
            std::fprintf(meta, "chunk_image\t%zu\t%zu\t%d\n", i, nt, static_cast<int>(np));
            s.dumped_inp_raw = false;
            if (mtmd_encode_chunk(mctx, chunk) != 0 || s.failed) {
                std::fprintf(stderr, "mtmd_encode_chunk %zu failed\n", i);
                mtmd_free(mctx);
                return 1;
            }
            const float *embd = mtmd_get_output_embd(mctx);
            if (embd == nullptr) {
                std::fputs("mtmd_get_output_embd returned null\n", stderr);
                mtmd_free(mctx);
                return 1;
            }
            chunk_embds[i].assign(embd, embd + nt * static_cast<size_t>(n_embd_inp));
            if (!write_rows(s, "projected_embd", chunk_embds[i].data(), n_embd_inp,
                            static_cast<int64_t>(nt))) {
                mtmd_free(mctx);
                return 1;
            }
            std::fprintf(stderr, "step 0 (encode): %zu image tokens, %d tensors\n", nt, s.order);
        } else {
            std::fputs("unsupported non-image media chunk\n", stderr);
            mtmd_free(mctx);
            return 1;
        }
    }

    const llama_pos total_pos = mtmd_helper_get_n_pos(chunks.ptr.get());
    const size_t total_toks = mtmd_helper_get_n_tokens(chunks.ptr.get());
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(std::max<size_t>(total_toks, static_cast<size_t>(total_pos)) +
                                     static_cast<size_t>(o.decode_steps) + 64);
    cp.n_batch = cp.n_ctx;
    cp.n_ubatch = o.ubatch > 0 ? static_cast<uint32_t>(o.ubatch) : cp.n_ctx;
    cp.n_threads = o.threads;
    cp.n_threads_batch = o.threads;
    cp.op_offload = o.ngl > 0;
    cp.cb_eval = eval_callback;
    cp.cb_eval_user_data = &s;
    std::fprintf(meta, "n_ubatch\t%u\n", cp.n_ubatch);

    llama_context *ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) {
        std::fputs("cannot create context\n", stderr);
        mtmd_free(mctx);
        return 1;
    }

    // Step 1: multimodal prefill across all chunks (using the already-encoded image embeddings).
    s.step = 1;
    s.order = 0;
    std::filesystem::create_directories(s.out_dir / "step-001");
    llama_pos n_past = 0;
    int status = 0;
    for (size_t i = 0; i < n_chunks && status == 0; i++) {
        const mtmd_input_chunk *chunk = chunks[i];
        const bool is_last = (i + 1 == n_chunks);
        int32_t rc = 0;
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            rc = mtmd_helper_eval_chunk_single(mctx, ctx, chunk, n_past, 0,
                                               static_cast<int32_t>(cp.n_batch), is_last, &n_past);
        } else {
            rc = mtmd_helper_decode_image_chunk(mctx, ctx, chunk, chunk_embds[i].data(), n_past, 0,
                                                static_cast<int32_t>(cp.n_batch), &n_past, nullptr,
                                                nullptr);
        }
        if (rc != 0 || s.failed) {
            std::fprintf(stderr, "prefill chunk %zu failed (rc=%d)\n", i, rc);
            status = 1;
        }
    }

    std::string generated;
    if (status == 0) {
        const float *logits = llama_get_logits_ith(ctx, -1);
        if (logits == nullptr) {
            std::fputs("no logits after multimodal prefill\n", stderr);
            status = 1;
        } else {
            llama_token next = argmax(logits, n_vocab);
            write_tokens(meta, "next", 1, {next});
            if (o.top > 0) {
                write_top(meta, 1, logits, n_vocab, o.top);
            }
            char piece[256];
            const int np = llama_token_to_piece(vocab, next, piece, sizeof piece, 0, false);
            if (np > 0) {
                generated.append(piece, static_cast<size_t>(np));
            }
            std::fprintf(stderr, "step 1 (prefill): %zu tokens, n_past %d, %d tensors, next %d\n",
                         total_toks, static_cast<int>(n_past), s.order, next);

            llama_batch_ext *batch = llama_batch_ext_init(ctx);
            if (batch == nullptr) {
                status = 1;
            }
            for (int d = 0; d < o.decode_steps && status == 0; d++) {
                s.step = 2 + d;
                s.order = 0;
                char step_dir[32];
                std::snprintf(step_dir, sizeof step_dir, "step-%03d", s.step);
                std::filesystem::create_directories(s.out_dir / step_dir);

                llama_batch_ext_clear(batch);
                const int32_t idx = llama_batch_ext_add_token(batch, 0, next);
                const llama_pos pos[4] = {n_past, n_past, n_past, 0};
                if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, pos) ||
                    !llama_batch_ext_set_output_logits(batch, idx, true) ||
                    llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0 || s.failed) {
                    std::fprintf(stderr, "decode step %d failed\n", s.step);
                    status = 1;
                    break;
                }
                n_past++;
                const float *dl = llama_get_logits_ith(ctx, idx);
                const llama_token cur_in = next;
                next = argmax(dl, n_vocab);
                write_tokens(meta, "input", s.step, {cur_in});
                write_tokens(meta, "next", s.step, {next});
                if (o.top > 0) {
                    write_top(meta, s.step, dl, n_vocab, o.top);
                }
                const int gn = llama_token_to_piece(vocab, next, piece, sizeof piece, 0, false);
                if (gn > 0) {
                    generated.append(piece, static_cast<size_t>(gn));
                }
                std::fprintf(stderr, "step %d: 1 token in, %d tensors, next token %d\n", s.step,
                             s.order, next);
            }
            if (batch != nullptr) {
                llama_batch_ext_free(batch);
            }
        }
    }

    write_text(meta, "text", generated);
    llama_free(ctx);
    mtmd_free(mctx);
    return status;
}

} // namespace

int main(int argc, char **argv)
{
    options o;
    if (!parse_options(argc, argv, o)) {
        std::fputs(
            "usage: rf_golden_dump -m MODEL.gguf -o OUT_DIR [-p PROMPT | -f PROMPT_FILE]\n"
            "                      [-n DECODE_STEPS] [-t THREADS] [--ngl N] [--filter REGEX]\n"
            "                      [--vit-filter REGEX] [--top K] [--ubatch N]\n"
            "                      [--mtp MTP.gguf | --dflash2 DFLASH2.gguf |\n"
            "                       --mmproj MMPROJ.gguf --image FILE --image-max-tokens N]\n",
            stderr);
        return 2;
    }

    dump_state s;
    s.out_dir = o.out_dir;
    try {
        s.filter = std::regex(o.filter);
        s.vit_filter = std::regex(o.vit_filter);
    } catch (const std::regex_error &e) {
        std::fprintf(stderr, "bad filter regex: %s\n", e.what());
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

    if (!o.mmproj.empty()) {
        const std::filesystem::path index_path = s.out_dir / "index.tsv";
        const std::filesystem::path meta_path = s.out_dir / "meta.tsv";
        s.index = std::fopen(index_path.c_str(), "w");
        FILE *meta = std::fopen(meta_path.c_str(), "w");
        if (s.index == nullptr || meta == nullptr) {
            std::fprintf(stderr, "cannot write %s\n", o.out_dir.c_str());
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        std::fputs("step\torder\tname\top\tdtype\tshape\tfile\tsrcs\n", s.index);
        std::fprintf(meta, "model\t%s\n", o.model.c_str());
        std::fprintf(meta, "model_bytes\t%llu\n",
                     static_cast<unsigned long long>(std::filesystem::file_size(o.model)));
        std::fprintf(meta, "llama_cpp_commit\t%s\n", LLAMA_CPP_COMMIT);
        std::fprintf(meta, "n_gpu_layers\t%d\n", o.ngl);
        std::fprintf(meta, "filter\t%s\n", o.filter.c_str());
        std::fprintf(meta, "n_vocab\t%d\n", llama_vocab_n_tokens(vocab));
        const int status = run_vision(o, s, meta, model);
        std::fclose(meta);
        std::fclose(s.index);
        std::fprintf(stderr, "%zu tensors, %.1f MiB in %s\n", s.files,
                     static_cast<double>(s.bytes) / (1 << 20), o.out_dir.c_str());
        llama_model_free(model);
        llama_backend_free();
        return status;
    }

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
    const llama_context_params cp_plain = cp;
    feature_capture cap;
    if (!o.dflash2.empty()) {
        const size_t n_layer = static_cast<size_t>(llama_model_n_layer(model));
        cap.rows.resize(n_layer);
        cap.seen.resize(n_layer);
        cp.cb_eval = capture_callback;
        cp.cb_eval_user_data = &cap;
    } else if (o.mtp.empty()) {
        cp.cb_eval = eval_callback;
        cp.cb_eval_user_data = &s;
    }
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
    if (!o.mtp.empty() || !o.dflash2.empty()) {
        if (!o.mtp.empty()) {
            llama_set_embeddings_nextn(ctx, true, false);
        }
        const int status = o.mtp.empty()
                               ? run_dflash2(o, s, meta, model, ctx, cap, cp_plain, tokens)
                               : run_mtp(o, s, meta, model, ctx, cp_plain, tokens);
        std::fclose(meta);
        std::fclose(s.index);
        std::fprintf(stderr, "%zu tensors, %.1f MiB in %s\n", s.files,
                     static_cast<double>(s.bytes) / (1 << 20), o.out_dir.c_str());
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return status;
    }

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
