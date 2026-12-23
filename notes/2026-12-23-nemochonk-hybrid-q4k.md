# NemoChonk Hybrid Requant Support (`MXFP4` Experts + `Q4_K`/`Q6_K` Dense)

Date: 2026-12-23. Preset: `release` (ROCm 10.2, amdclang 24.0.0, gfx1151, Strix Halo).

## Why

In stock `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf`, the 512 routed experts (`MXFP4`, 4.25
bpw) are 90% of file size (`44.62 GiB`) but only 17% of decode memory traffic (`935 MB/tok`). The
remaining 83% (`4.4 GB/tok`) is `Q8_0` dense projections (GDP, MQA, shared experts, dense FFNs,
output head), capping Strix Halo plain decode at ~43 tok/s (`5.57 GB/tok` on a ~240 GB/s bus).

## What changed

- **Loader (`src/rf_nemochonk.h`, `src/rf_nemochonk.c`)**:
  - `dense_matrix()` accepts `RF_Q8_0`, `RF_Q4_K`, or `RF_Q6_K` (requiring `k % 256 == 0` for
    `Q4_K`/`Q6_K`, which holds for every NemoChonk dense weight: `768`, `1536`, `3072`, `4096`,
    `6144`, `12288`).
  - `token_embd` accepts `RF_Q8_0`, `RF_Q4_K`, or `RF_Q6_K` (`m->token_embd_type`).
  - `load_mtp_tensors()` accepts any supported dense type for the drafter's unused `token_embd` /
    `output` tensors, so the existing `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` sidecar works
    directly with hybrid `Q4_K`/`Q6_K` trunks without re-exporting.
- **Forward pass (`src/rf_nemochonk_forward.c`)**:
  - Dispatches `RF_Q4_K` (`rf_matvec_q4_k_segments_tokens` / `rf_gemm_q4_k_segments`) and `RF_Q6_K`
    (`rf_matvec_q6_k_tokens` / `rf_gemm_q6_k`) alongside `RF_Q8_0`, with zero new `.hip` kernels.
  - `products()` groups outputs by quant type so mixed layers (e.g. `Q4_K` GDP `q/k/v/gate` +
    `Q8_0` `ssm_alpha`/`ssm_beta`) still fuse into one `Q4_K` launch and one `Q8_0` launch.
  - Stock `Q8_0` tensors keep their exact fused `rf_nemochonk_q8_0_relu2` and
    `rf_nemochonk_moe_tail` paths unchanged.

## Hybrid requant recipe

Built locally from the merged stock `MXFP4_MOE` GGUF (`50,891 MiB → 49,187 MiB`) via
`llama-quantize`:

```bash
llama-quantize --allow-requantize \
  --tensor-type 'blk\.[0-9]+\.attn_(q|k|v|output|gate)\.weight=q4_k' \
  --tensor-type 'blk\.[0-9]+\.ffn_(up|down)(_shexp)?\.weight=q4_k' \
  --output-tensor-type q6_k \
  NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf \
  NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q4K.gguf \
  MXFP4_MOE 16
```

- **Untouched byte-for-byte**: all 56 routed expert tensors (`MXFP4`, `44.62 GiB`), `token_embd`
  (`Q8_0`), `ffn_latent_{down,up}` (`Q8_0`), `ssm_{alpha,beta}` (`Q8_0`), `indexer.*` (`Q8_0`),
  `ffn_gate_inp` (`F32` → exact `BF16` at load).
- **Quantized**: GDP/MQA `attn_{q,k,v,output,gate}` + shared experts + dense FFNs → `Q4_K`
  (`-1,514 MiB/tok`); `output.weight` → `Q6_K` (`-186 MiB/tok`). Total reduction: **`-1.70 GiB/tok`**
  (`-32%` decode traffic).
- Exposed side-by-side in `~/.config/rifosh/models.conf` as `[nemochonk]` (stock) and
  `[nemochonk-q4k]` (hybrid) for zero-flag model-selector switching.

## Measured results (`release`, Strix Halo, `4 / 0.30` MTP defaults)

| Workload | Baseline (`580b231`, stock) | Stock (`b8337e3`) | Hybrid `MXFP4` + `Q4_K`/`Q6_K` | Total speedup |
|---|---:|---:|---:|---:|
| Prefill 2K (`2,281` tok) | `792.4 tok/s` | `938.1 tok/s` | **`965.8 tok/s`** | **`+21.9%`** |
| Prefill 8K (`~9.3K` tok) | `787.1 tok/s` | `935.1 tok/s` | **`989.8 tok/s`** | **`+25.8%`** |
| Prefill 16K (`~18.6K` tok) | `808.3 tok/s` | `921.1 tok/s` | **`1031.5 tok/s`** | **`+27.6%`** |
| Plain greedy decode (256 tok) | `34.35 tok/s` (`29.11 ms`) | `35.01 tok/s` (`28.57 ms`) | **`48.50 tok/s`** (`20.62 ms`) | **`+41.2%`** |
| MTP greedy code (256 tok) | `47.52 tok/s` | `47.9 tok/s` | **`60.95 tok/s`** (`2.30 tok/pass`) | **`+28.3%`** |
| MTP greedy code (180 tok, `effort=low`) | — | `58.32 tok/s` | **`66.43 tok/s`** (`2.59 tok/pass`) | **`+13.9%`** vs stock |
| MTP sampled thinking (`s=42/43/44`) | `46.53 tok/s` | `49.7 tok/s` | **`54.78 tok/s`** (`57.29` on s=42) | **`+17.7%`** |
| Long-context MTP burst (`8K/16K`) | `74.0 / 75.8 tok/s` | `78.3 / 76.8 tok/s` | **`104.1 / 101.0 tok/s`** | **`+33–41%`** |

Verified `test_nemochonk_spec` (`8/8` passed, `79%` full-vocab MTP acceptance) directly on
`NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q4K.gguf` alongside full `./tools/check.sh commit`.
