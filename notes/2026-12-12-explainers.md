# Two explainers in docs/ (2026-12-12)

`docs/architecture.md` explains the theory an inference engine rests on (prefill and decode,
the roofline, the decode budget, mixture of experts, caches and state, speculative decoding,
exactness) and how rifosh's code is laid out around it (the module layers, a request's path,
the engine contract, the two models, the kernels, the gate). `docs/hip.md` explains HIP with
rifosh's kernels as the examples. The README links both.

They are Markdown for GitHub: Mermaid diagrams for structure, and four hand-written SVGs in
`docs/img/` for the figures (roofline, decode budget, speculative timeline, HIP's hierarchies),
each on a white card so that they read in GitHub's light and dark themes.

## What the numbers are

No new measurements. Every figure is from the notes, and each says which:

- Roofline: 240 GB/s (LEARNINGS 3.1), 47-50 TFLOPS WMMA (inference fundamentals). The points
  are arithmetic: Q4_K at 4.5 bits a weight, 2 FLOPs a weight a token, so 3.6 FLOP/byte for
  one token, 28 for 8; prefill at 2048 tokens and ~128 tokens an expert.
- Decode budget: Inkling's bytes a token (LEARNINGS 3) and its rocprofv3 table of 2026-12-11
  (progress.md).
- Speculative timeline: Qwen4 + DFlash2 on the code prompt, 41.6 ms a round, 5.0 tokens, 16.3
  ms a plain pass ([dflash2](2026-12-10-dflash2.md)).
- GPU facts: `rocminfo` on 2026-12-12 (40 compute units, 2 SIMDs each, wave32, up to 32 waves
  a CU, workgroups up to 1024 threads).

Checked against the code while writing: `moe_legacy.hip` holds the Q8_0/Q5_0 expert products;
some expert kernels size their LDS at launch (`moe_legacy.hip`, `moe_q4_k.hip`); the first
token of a 29,033-token botface turn came 1.1 s after the request (1,366 new tokens prefilled).

## Open

- The SVGs were rendered with `rsvg-convert` and looked at. The Mermaid diagrams were not
  rendered here (mermaid-cli was not run); GitHub renders them, and a diagram that fails to
  parse shows its error there.
- The pages describe the code of `507101c`. A change to the module rules, the engine contract
  or the kernels' layout should change them too.
