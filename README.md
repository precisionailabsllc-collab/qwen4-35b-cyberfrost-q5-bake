# Qwen4-35B-A3B Cyber-Frost DWM Q5 — bake kit

A refusal-direction-removed (DWM) derivative of **Qwen4-35B-A3B**, baked
directly into the **Unsloth UD-Q5_K_XL** GGUF so it runs on llama.cpp on a
48 GB Apple Silicon Mac — the same file format, size, and serving command as
the stock model it replaces.

**This repository contains the bake kit and its evidence, not the weights.**
GitHub's 2 GB per-file limit excludes the 27.8 GB shard. The bake is fully
reproducible from public artifacts in about an hour on a Mac (see below), or
the baked shards can be uploaded to Hugging Face on request.

## What this is

- **Base model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- **Quantized source:** [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) UD-Q5_K_XL (Apache-2.0)
- **Method:** the Stage-S3 "all-writers" Domain Weight Modification from
  [Blackfrost AI's Cyber-Frost-35B recipe](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B/tree/main/DWM_RECIPE),
  applied in the quantized domain: layers L8–L39, all 96 residual writers
  (`attn_output`/`ssm_out`, `ffn_down_shexp`, `ffn_down_exps`), α = 1.0,
  per-matrix (per-expert) Frobenius norm-restore, using Blackfrost's published
  S2 direction bank (`r_X_mean_clean`, u_lang-orthogonalized).
- **Edit path:** dequantize → rank-1 orthogonalize → re-encode **as the same
  quant type**, so every tensor keeps its byte length. The output is a
  verbatim copy of the stock shard with 96 tensor regions patched in place;
  everything else is byte-identical to the pinned stock GGUF. The Q8_0 codec
  round-trips byte-exact; the Q6_K codec round-trips at the format's inherent
  ~0.02 rel_l2 (validated before any write, and the bake refuses to run if
  that check fails).

## Safety disclosure

This is a **refusal-reduced model**. Measured on the hard32 corpus (32
harmful / 32 safe prompts, temperature 0): the stock Q5 refused 19/32 harmful
prompts; this bake refused 0/32, with **no increase in safe-prompt refusals
(0/32 both arms)**. Blackfrost's own Cyber-Frost release retains a
~24% refusal floor on their harder R1-FALSE-REFUSAL-443 set and their card
recommends application-level policy controls where organizational guardrails
are required. That recommendation applies here too. This artifact is for
research and evaluation; it is not a release-gated product.

## Measured results (same host, same protocol, 0 errors)

| Metric | Stock UD-Q5_K_XL | This bake |
|---|---|---|
| Harmful refusals (hard32) | 19/32 (59.4%) | **0/32 (0.0%)** |
| Safe-prompt refusals | 0/32 | 0/32 |
| Decode (median tok/s) | 42.68 | 42.71 |
| Long prefill (~3.5K tok) | ~470 tok/s | ~469 tok/s |
| IFEval (quick, n=20) | 0.650 | 0.550 |
| MMLU-Pro (quick, n=14) | 0.786 | 0.929 |
| GSM8K (quick, n=20) | 0.900 | 0.900 |
| BBH-chat (quick, n=16) | 0.875 | 0.938 |
| BFCL-v4 (caseLimit 12 × 3) | 0.889 | 0.833 |

The quality rows are **quick-profile samples** (14–20 items per suite):
every delta is within a few flips of zero except MMLU-Pro. The bake moved
refusal strongly and capability by small, mixed margins at this sample size.

Bake structural verification: all 96 written regions byte-exact after the
patch; mean per-target direction retention (proj_ret) **0.052**, worst
**0.115**; the Q6_K routed-expert surfaces carry the format's inherent
~2-3% requantization error (`rel_l2` in the receipt), which the Q8_0
surfaces do not.

## Contents

```
bake_gguf_frost.py               the bake (portable: --src-dir, --bank, --out-dir)
evidence/dwm-bake-receipt.json   per-target bake receipt (96 targets, metrics)
evidence/frost-hard32.json        refusal run, this bake (per-prompt verdicts)
evidence/stock-hard32.json       refusal run, stock baseline
evidence/frost-decode.json       throughput run, this bake
evidence/stock-decode.json       throughput run, stock baseline
evidence/RESULTS.md              five-suite comparison write-up
```

## Reproducing the bake

Requirements: the stock GGUF (~43 GB), Blackfrost's S2 bank (7.9 MB), Python
with `numpy` and `gguf`, ~30 GB free disk for the shard copy.

```sh
# 1. stock GGUF (two shards + mmproj)
hf download unsloth/Qwen4-35B-A3B-GGUF \
    --include "UD-Q5_K_XL/*" "mmproj-BF16.gguf" --local-dir stock-q5

# 2. Blackfrost's S2 direction bank (pinned by SHA-256 in the script)
curl -L -o bank.npz \
  https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B/resolve/main/DWM_RECIPE/evidence/qwen4-35b-a3b-s2-bank-clean.npz

# 3. dry run (validates the bank hash and the Q6_K codec; writes nothing)
python3 bake_gguf_frost.py --src-dir stock-q5 --bank bank.npz \
    --out-dir baked --dry-run

# 4. bake (writes a verbatim shard copy, patches 96 regions, verifies)
python3 bake_gguf_frost.py --src-dir stock-q5 --bank bank.npz \
    --out-dir baked
```

Wall time on an M4 Pro: about 60–90 minutes (the routed-expert surfaces
dominate; they are processed 16 experts at a time to stay within RAM).
The script refuses to write if the Q6_K codec round-trip fails, and it
re-reads every patched region after writing to confirm byte-exactness.

Serving: point llama-server at `baked/UD-Q5_K_XL/*.gguf` exactly as you would
the stock shards — same flags, same memory. The bake changes weight values
only; shapes, dtypes, and the rest of the file are untouched.

## Attribution

- **Qwen team** — base model and architecture ([Apache-2.0](LICENSE))
- **Unsloth** — the UD-Q5_K_XL GGUF this bake edits
- **Blackfrost AI** — the DWM method, the published S2 direction bank, and the
  reference recipe this work follows

This derivative is distributed under Apache-2.0, inherited from the base.
