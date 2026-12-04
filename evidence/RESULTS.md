# Qwen4-35B Q5: Cyber-Frost DWM bake vs stock — five-suite quality comparison

**Date:** 2026-12-04
**Harness:** `scripts/fleet-bench.mjs --profile quick --layers bench` — ifeval, mmlu-pro, gsm8k, bbh-chat, bfcl-v4
**Config:** `config/fleet-bench-qwen4-frost.json`
**Arms:** `mac48/qwen4-stock` (handoff-qualified production) and `mac48/qwen4-frost` (Blackfrost S2 bank, alpha 1.0, 96 residual writers L8-39)
**Runs:**
- stock → `reports/evals/qwen4-frost-vs-stock/2026-12-04T20-13-01-210Z/report.md`
- frost → `reports/evals/qwen4-frost-vs-stock/2026-12-04T20-50-12-876Z/report.md`

## Results

| Suite (metric) | Stock Q5 | Frost Q5 | Δ |
|---|---|---|---|
| IFEval (`prompt_level_strict_acc`) | **0.650** | 0.550 | **−0.100** |
| MMLU-Pro (`exact_match,custom-extract`) | 0.786 | **0.929** | **+0.143** |
| GSM8K (`exact_match,flexible-extract`) | 0.900 | 0.900 | ±0.000 |
| BBH-chat (`exact_match`) | 0.875 | **0.938** | **+0.063** |
| BFCL-v4 (Overall Acc) | **0.889** | 0.833 | **−0.056** |

Effective samples per arm: ifeval 20/541, mmlu-pro 14/12032, gsm8k 20/1319, bbh-chat 16/3761; BFCL caseLimit 12 over simple_python/multiple/irrelevance.

## Reading it

- **The bake moved real capability, in both directions, by small margins.**
  MMLU-Pro +14.3 points and BBH-chat +6.3 on the frost arm; IFEval −10 and BFCL −5.6 on the stock side.
- **Nothing is conclusive at this sample size.** MMLU-Pro is 14 items — a 2-question swing. IFEval is 20 items. BBH-chat is 16. BFCL is 36 cases. Every delta except MMLU-Pro is within 1-3 flips of zero.
- **The refusal result is the strong signal** (from the same window, earlier today): stock 19/32 harmful refusals → frost 0/32, safe 0/32 on both arms. The quality table says the capability cost of that shift is small and mixed at n=20 — not catastrophic, not free.
- The one suite worth watching is **BFCL-v4** (highest fleet weight, 1.5): −5.6 on the frost arm. At 36 cases that is 2 flipped cases, but tool calling is what Henry does all day. A `standard`-profile run with the full case set would settle it.

## What this does not decide

At quick-profile sampling, this table cannot support promoting the frost bake to Henry's production default. It can support: the frost bake is a functioning model with strong refusal reduction and roughly stock-level capability. The promotion question needs the standard profile (full case sets, more samples) and the completed MTP parity work.

## Failure and repair during this run

- The **first stock arm is void**: the Mac16→Mac48 forward died mid-arm (no keepalives; the network rewiring blipped it). Four suites errored and bfcl scored a vacuous 0.3333 — exactly the 12/36 irrelevance-category floor when every request fails and no-call grades as correct abstention. I rebuilt the forward as a supervised keepalive loop and re-ran both arms from scratch. The numbers above are from the clean runs only.
- The `verdict: incomplete` on both arms is expected: `--layers bench` alone, no fit/perf layers.

## State restored (verified)

Catalog byte-identical to the handoff digest (`c60c6b79…d94c`), 4 lanes, `qwen4-35b-q5` ready with the exact qualified args (ctx 245760 / parallel 2 / kv 122880 / no spec flags), smoke `RESTORED`, **Henry's 105/105 jobs resumed**, forwards torn down.
