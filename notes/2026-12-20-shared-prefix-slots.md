# Shared-prefix base, multi-turn checkpoints, and grow-on-demand KV slots

Date: 2026-12-20.

## Motivation

In multi-agent / coding-harness workloads (`--slots 4 --context 131072`), every conversation
shares the same large system prompt and tool definitions (`2K–8K` tokens), subagents branch
from intermediate turns, and most slots are either idle or short while one slot grows long.
Previously:

1. Every slot pre-allocated full `max_context` KV buffers up front (`~4.0 GiB` on Qwen4+MTP,
   `~6.3 GiB` on Inkling+DSpark, `~1.5 GiB` on NemoChonk+MTP at 131K), and `clone` copied the
   full buffer even when cloning a 3K prefix.
2. Only two snapshots existed per sequence (`HEAD` and `REPLY`), so a server could neither
   roll back more than one turn nor fork an earlier turn into a free slot.
3. If active slots were evicted by unrelated requests, the shared system prompt + tools head
   was lost.
4. Qwen4 and Inkling chat templates placed `head_end` before leading `system` / `developer`
   messages (only NemoChonk included them), so conversations sharing a large system prompt
   without identical tools could not reuse or pin it.

On gfx1151, ROCm VMM (`hipMemCreate` / virtual page mapping) is unsupported and the attention
kernels sit at the 256-VGPR ceiling (`nemochonk_attention` 256/256, `inkling_attention`
249/256), so split-KV attention pointers inside kernels would spill registers to scratch.
Grow-on-demand per-slot KV (`4096` initial cap doubling to `max_context`) + proportional
`[0..pos)` `clone` + a dedicated pinned shared-base sequence keeps attention kernels untouched
while solving both memory and cross-slot sharing.

## What changed

1. **Grow-on-demand KV caches + proportional `[0..pos)` `clone` across all three families and
   DSpark**:
   - Qwen4 (`src/rf_qwen4_forward_internal.h`, `src/rf_qwen4_state.c`, `src/rf_qwen4_forward.c`):
     separated fixed `state_block` (recurrent rings, snapshots, `h_rows`) from growable
     `kv_block` (`k_cache`, `v_cache`, `idx_raw`, `idx_pooled`, MTP `df_k`/`df_v`); initial cap
     `min(max_context, 4096)`, doubling via `rf_qwen4_ensure_kv`; `clone` copies `[0..src->pos)`
     and `[0..src->mpos)` only.
   - NemoChonk (`src/rf_nemochonk_forward.c`): separated fixed `device` from growable
     `kv_device` (10 MQA layers + MTP `k`/`v`), initial cap `4096`, doubling via `ensure_kv_cap`;
     proportional `clone`.
   - Inkling (`src/rf_inkling_forward.c`, `src/rf_inkling_draft.c`): per-sequence fixed block
     plus growable global KV (and growable DSpark drafter `kv_block` starting at `4096`,
     keeping `max_context` when `tier_top > 0`); proportional `clone` in both target and DSpark.
2. **4 snapshots per sequence** (`RF_SNAPSHOT_REPLY`, `RF_SNAPSHOT_HEAD`, `RF_SNAPSHOT_TURN0`,
   `RF_SNAPSHOT_TURN1` in `src/rf_engine.h`, all three forward passes, DSpark, and toy family).
3. **Pinned shared base + 3-turn rolling ring + non-destructive turn forking**
   (`src/rf_server.c`):
   - Opens `.sequences = slots + 1`; sequence `slots` is the pinned `base_slot` (only grows to
     `head`, e.g. 4K tokens) holding the latest `HEAD` (`>= 64` tokens), surviving full active-
     slot eviction even when `--slots 1`.
   - Rotates `{RF_SNAPSHOT_REPLY, RF_SNAPSHOT_TURN0, RF_SNAPSHOT_TURN1}` to retain the 3 most
     recent turn boundaries per slot.
   - `fork_of` searches all active slots (`HEAD`, 3 turn checkpoints, and live end) plus
     `base_slot` for the deepest forkable prefix; matching an earlier turn when another slot is
     free forks into the LRU slot instead of destroying the longer conversation.
4. **Consistent `head_end` across all chat templates** (`src/rf_chat_qwen4.c`,
   `src/rf_chat_inkling.c`): leading `system` / `developer` messages are now included in
   `head_end` alongside tools, matching `src/rf_chat_nemochonk.c`.

## Measured results (release preset, 2026-12-20, Strix Halo)

Command: `rifosh serve MODEL [--draft DRAFT] --context 131072 --slots 4`, cold `~3185`-token
system+user prompt, followed by `5` unrelated prompts evicting all 4 active slots, followed by a
new conversation sharing the same system prompt (`scratch/bench_slots.py`):

| Model (`ctx=131072, slots=4`) | Startup GPU delta (VRAM+GTT) | Cold `prompt_ms` | Shared-base fork `prompt_ms` | Reused tokens | Speedup |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B + MTP | `27.5 GiB` | `1683.1 ms` | `90.1 ms` | `3176 / 3193` | **18.7×** |
| Inkling-2-Mini + DSpark | `23.8 GiB` | `2140.7 ms` | `106.4 ms` | `3171 / 3181` | **20.1×** |
| NemoChonk-95B + MTP | `54.7 GiB` | `3526.0 ms` | `106.3 ms` | `3173 / 3182` | **33.2×** |

## Verification

- `tests/test_server_toy.py` (`test_shared_base_and_turn_forks`): pinned shared base survives
  full slot eviction on both 2-slot and 1-slot servers; branching from an earlier turn forks
  into the free slot without evicting the longer conversation; 1-slot 2-turn rollback restores
  turn 1's snapshot.
- `tests/family_suite.c` (`four_snapshots_keep_independent_checkpoints`): verified across toy,
  Inkling+DSpark, Qwen4+MTP, Qwen4+DFlash2, and NemoChonk+MTP.
- `tests/model/test_qwen4_golden.c` (`kv_growth_and_clone_across_4096`): prefills `4150`
  tokens (growing `4096 -> 8192`), clones into an ungrown slot, restores `RF_SNAPSHOT_TURN0`,
  and verifies identical greedy decode tokens.
- Full `tools/check.sh commit`.
