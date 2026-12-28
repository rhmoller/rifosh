# NemoChonk Venture 9: Suffix-Grafted Tree-MTP & Post-Ventures `VerifyPlanner` Audit (2026-12-28)

## Summary

Measured the post-Venture-8 `T = 1..8` verify pass latency curve and MTP draft-level cost on
`MXFP4_MOE-Q4K` + `Q4K-imatrix` MTP, swept `n_draft = 4 / 5 / 6`, evaluated lossless
short-suffix grafting onto Tree-MTP (`match_len = 3..4`), and ran a paired A/B/A sweep of
recalibrated `VerifyPlanner` curves across all 5 canonical workloads.

**Result: bounded / negative — kept existing `n_draft = 4`, `match_len >= 5/6` lookup
preemption, and `VerifyPlanner` constants unchanged** (no code regressions shipped).

## 1. Post-Venture-8 Verify Pass & MTP Draft Curve (`MXFP4_MOE-Q4K`)

- **Coherent token verify pass (`probe_v8_ceiling`):** `T = 1: 14.49 ms (1.000×)`,
  `T = 5: 22.80 ms (1.574×)`, `T = 7: 28.69 ms (1.980×)`.
- **Worst-case random distinct tokens (`probe_v9_curve`, minimal expert sharing):**
  - Greedy: `T = 1..8 = 16.76 / 20.00 / 22.66 / 25.67 / 28.82 / 33.10 / 36.89 / 42.94 ms`
    (`1.00 / 1.19 / 1.35 / 1.53 / 1.72 / 1.98 / 2.20 / 2.56×`).
  - Sampled (`min_p = 0.005` + host logit copy): `18.68 / 22.15 / 25.07 / 28.35 / 31.22 / 36.27
    / 40.45 / 47.01 ms`.
- **MTP single-level draft cost (with block-40 `up_screen`, `ColQ4K`, 262k `sign_head`):**
  `width = 1: 0.741 ms` (`0.051×` of `T = 1`), `width = 2: 1.061 ms` (`0.073×` of `T = 1`).

## 2. `n_draft` Sweep (`4 / 5 / 6`)

| `n_draft` | `quicksort_g` | `verbatim_edit` | `verbatim_code` | `code_t0.7` | `prose_t1.0` | 5-Workload Mean |
|---:|---:|---:|---:|---:|---:|---:|
| **4 (shipped)** | 84.9 | **102.4** | 159.7 | **117.4** | 79.1 | **108.7 tok/s** |
| 5 | **87.9** | 100.9 | 159.2 | 112.8 | 76.5 | 107.5 tok/s |
| 6 | 85.8 | 99.2 | **160.6** | 114.3 | **79.2** | 107.8 tok/s |

## 3. Suffix-Grafted Tree-MTP (`match_len = 3..4`, Negative)

Grafting short suffix-lookup continuations (`match_len = 3..4`, below the full `5/6`
preemption threshold) onto Tree-MTP as zero-draft-cost branches (with lossless point-mass
`q = 1.0` proposal distributions under `rf_sample_verify_tree`) yielded **zero extra accepted
tokens** across all 4 greedy/code workloads:
- `quicksort_g`: `164/284` → `164/293` (+0 accepted, +9 wasted drafts)
- `verbatim_edit`: `196/329` → `196/336` (+0 accepted, +7 wasted drafts)
- `verbatim_code`: `319/400` → `319/410` (+0 accepted, +10 wasted drafts)
- `code_t0.7`: `206/267` → `206/282` (+0 accepted, +15 wasted drafts)

Real verbatim spans (`match_len >= 5`) are already captured by full lookup preemption, and
shorter 3–4 token matches either duplicate MTP's existing tree or are incidental false hits.

## 4. `VerifyPlanner` Recalibration (Paired A/B/A, Bounded)

| Config | `quicksort_g` | `verbatim_edit` | `verbatim_code` | `code_t0.7` | `prose_t1.0` | 5-Workload Mean |
|---|---:|---:|---:|---:|---:|---:|
| Old baseline (start) | 91.8 | 101.2 | 155.1 | **116.5** | 78.4 | **108.58 tok/s** |
| Recalibrated (`tv = 0.58, nd = 4`) | **95.4** | **102.5** | 156.8 | 99.3 | 79.8 | 106.76 tok/s |
| Recalibrated (`tv = 0.64, nd = 4`) | 94.4 | 102.2 | 154.7 | 105.4 | 76.1 | 106.56 tok/s |
| Recalibrated (`tv = 0.52, nd = 4`) | 94.9 | 102.1 | **160.6** | 94.8 | **84.0** | 107.29 tok/s |
| Recalibrated (`tv = 0.64, nd = 5`) | 94.4 | 102.0 | 155.9 | 105.8 | 76.8 | 107.01 tok/s |
| Old baseline (repeat) | 93.6 | 102.4 | 153.7 | **116.5** | 79.6 | **109.17 tok/s** |

Steeper post-Ventures pass-cost curves trimmed low-confidence greedy drafts (`quicksort_g`
`93.6 → 95.4 tok/s`, `acc 57.7% → 65.7%`), but double-throttled sampled turns alongside
`rf_spec.c`'s `sampled_policy` EMA (`code_t0.7` dropped `116.5 → 99.3–105.8 tok/s`), reducing
overall 5-workload mean. Keeping the existing `VerifyPlanner` constants preserves the best
balance across greedy and sampled workloads.
