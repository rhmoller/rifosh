# VGPR Headroom, Video Frame Selection & Cancellation, and Server/Constraint Modularization

Date: 2026-12-22. Preset: `release` (ROCm 10.2, amdclang 24.0.0, gfx1151).

Follow-up to [2026-12-22-state-review.md](2026-12-22-state-review.md) sections 2 and 3.

## 1. Kernel VGPR headroom (`nemochonk_attention.hip`, `vision_attention.hip`)

Five kernels sat at 241–256 of 256 VGPRs (two right at the 256/256 spill cliff). On `gfx1151`,
LLVM's scheduler was hoisting all 5–16 LDS fragment loads (`half16`, 8 VGPRs each) ahead of the
WMMA loop on top of live accumulator tiles.

- `src/kernels/nemochonk_attention.hip`:
  - `softmax_sum::add`: added `__builtin_amdgcn_sched_barrier(0)` every 4th WMMA (`(b & 3U) == 3U`)
    to cap live `vf` fragments while keeping `acc[16]` statically unrolled in registers (0 scratch).
  - `sparse_pre_tile`: added `__builtin_amdgcn_sched_barrier(0)` every 2nd `c` tile.
  - `index_score_prefill_kernel`: moved `w_reg[4][8]` (32 VGPRs) into 512 B of `idx_pre_lds`,
    rolled the head loop (`#pragma unroll 1`), and used `#pragma unroll 2` in `idx_pre_wmma_head`.
- `src/kernels/vision_attention.hip`:
  - `step_key_block`: added `__builtin_amdgcn_sched_barrier(0)` every 2nd tile in both `c` and `b`
    loops, keeping `q` and `acc` statically unrolled (0 scratch).

Measured on `bench_nemochonk` and `bench_vision` (`release`, 2026-12-22):

| Kernel | Benchmark | VGPRs (before → after) | Before | After | Delta |
|---|---|---:|---:|---:|---:|
| `vision_attention_kernel<80,8,2,64>` | `qwen4_16060` attn | `252 → 223` (`-29`) | `1286.0 ms` (`27.7 TFLOP/s`) | **`1149.0 ms`** (`31.0 TFLOP/s`) | **`+11.9%`** (`-156 ms` encode) |
| `vision_attention_kernel<128,8,1,64>` | `nemochonk_8320` attn | `241 → 195` (`-46`) | `698.0 ms` (`24.4 TFLOP/s`) | **`655.7 ms`** (`25.9 TFLOP/s`) | **`+6.5%`** |
| `index_score_prefill_kernel` | `dsa_pref_96k` | `252 → 117` (`-135`) | `128.19 ms` | **`127.71 ms`** | **`+0.4%`** |
| `attention_sparse_prefill_kernel` | `dsa_pref_96k` | `256 → 205` (`-51`) | (paired above) | (paired above) | — |
| `attention_prefill_kernel` | `prefill_8k` | `256 → 229` (`-27`) | `61.52 ms` | `62.33 ms` | `-1.3%` |

All 13 kernels across both files now sit below 230 VGPRs with 0 bytes of scratch (`no_scratch.sh`
warning list reduced from 15 to 10 kernels).

## 2. Video frame selection & mid-stream cancellation (`src/rf_video.{h,c}`)

- **Selective decoding before scaling/piping**: `build_vf_graph()` collapses unique planned frame
  indices into contiguous `between(n,a,b)` / `eq(n,a)` runs and emits a balanced binary `+` tree
  (depth ≤ 10 even for 768 frames, avoiding `av_expr_parse` recursion limits) into
  `-vf select='...',format=rgb24,scale=...` plus `-frames:v <n_unique>`. Unselected frames never
  undergo RGB24 conversion, bicubic scaling, or pipe IPC; duplicate planned indices reuse the
  decoded RGB buffer on the host. Output is bit-exact against full-clip decode.
- **Mid-stream cancellation**: added `rf_video_cancel_fn` checked before spawn and every ≤100 ms
  in `read_deadline()`, terminating `ffprobe`/`ffmpeg` cleanly via `SIGTERM`→`SIGKILL`. Wired
  into `rf_server_media.c` (`on_video_cancel` checks `rf_srv_stopping()`, `rf_srv_between_tokens()`,
  and `c->gone`) so client disconnects abort video decoding immediately and `/health` stays
  responsive.

## 3. Modularizing `rf_chat_constraint.c` & `rf_server.c` + OOM isolation

- **Constrained decoding split** (`2,686 LOC` → 3 cohesive files + internal header in `chat`):
  - `src/rf_chat_constraint_internal.h` (216 lines)
  - `src/rf_chat_constraint_schema.c` (545 lines): vocabulary index & JSON-Schema IR compiler
  - `src/rf_chat_constraint_nfa.c` (1,052 lines): JSON byte NFA & XML/ATEM parameter NFA
  - `src/rf_chat_constraint.c` (949 lines): chat-format wrappers, masking & state transitions
- **HTTP server split** (`4,138 LOC` → 4 cohesive files + internal header in `server`):
  - `src/rf_server_internal.h` (240 lines)
  - `src/rf_server.c` (1,328 lines): transport, routing, model lifecycle, event loop
  - `src/rf_server_cache.c` (827 lines): KV prefix caching, slots, base-pinning, prefill & decode
  - `src/rf_server_media.c` (1,314 lines): image/video caches, deferred encode, BPE prefix adoption,
    multimodal prompt assembly
  - `src/rf_server_endpoints.c` (554 lines): `/v1/chat/completions` & `/v1/completions`
- **Server global & OOM cleanup**:
  - Removed file-scope `g_quiet` and `g_cors` globals by storing `const struct server *s` on
    `struct conn` (`rf_srv_say(s, ...)` and `cors_of(c)`).
  - Isolated `s->busy->failures` in `serve_others()` by crediting any `rf_buf_failures()` delta
    incurred while answering other connections' `GET` requests back to `s->busy->failures`, so a
    transient `GET` OOM cannot abort an active `POST` stream.
- Updated `tools/layers.py` (`("server", ["rf_server*.[ch]"])`) — 177 files, 18 modules, 0
  violations, 0 cycles.
