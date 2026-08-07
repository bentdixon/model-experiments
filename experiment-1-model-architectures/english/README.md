# Experiment 1 (English-only) — model-architecture sweep on the English subcohort

**What this is.** An exact replica of experiment 1 (the frozen-probe
model-architecture sweep) restricted to **English-language transcripts only**.
Same 9 classifier variants, same Gemma-4 sizes, same caching / training /
thresholding / metrics — the *only* difference is a cohort filter
(`--language en`). This isolates whether the CHR/HC biomarker and the
methodology ranking hold up on a single-language cohort, removing the
multilingual confound baked into the full experiment 1 (where the frozen
backbone sees Korean, Spanish, Italian, German, Chinese, etc. all pooled
together).

## Why

The full cohort is multilingual. A frozen LLM's pooled representation of a
Korean transcript and an English transcript live in different regions of the
embedding space, so a probe trained on the mixed cohort could be partly
exploiting **language identity** (which may correlate with site, and site may
correlate with CHR/HC prevalence) rather than a language-general psychosis
biomarker. Restricting to English removes that shortcut and asks the honest
question: *does the signal survive within one language?*

## Cohort (session001, verified on the cluster)

| language | n | | language | n |
|---|---|---|---|---|
| **en (English)** | **1533** | | de (German) | 45 |
| cn (Chinese\*) | 68 | | it (Italian) | 49 |
| es (Spanish) | 52 | | ko (Korean) | 46 |
| fr (French) | 15 | | da (Danish) | 9 |
| | | | UNKNOWN | 2 |

- **English subcohort: 1533 patients — CHR = 1188, HC = 345** (≈3.44:1, slightly
  more imbalanced than the full 1819-patient cohort's ≈3.28:1). Class-weighted
  BCE already handles this; `pos_weight = #HC/#CHR` is recomputed from whatever
  cohort loads, so no code change is needed for the shifted ratio.
- English is ≈84 % of the cohort, so the subcohort is still large enough for the
  80/20 split and 3-seed protocol.
- `cn` is `labl`'s temporary bucket for broken Chinese transcripts (not a valid
  Stanza code); `zh`/Mandarin did not appear in session001.

## How it's wired (no forked scripts)

The English filter is a first-class, cache-safe option threaded through the
shared code — there is **no** duplicated copy of the 9 scripts:

- `HFEmbedder`/loaders unchanged. Each `classifier_*.py` gained a module-level
  `LANGUAGE` (default `None` = all languages) set from a new `--language` flag,
  and one extra guard in the cohort loop:
  `if LANGUAGE and t.language.name != LANGUAGE: continue`
  (language comes from `Transcript.language`, a `labl` `Language` enum derived
  from the `Language.en/…` parent directory).
- **Caches don't collide.** `embedding_cache_dir(..., language)` appends
  `__lang-en`, and `cache_config()` carries `"language"`, so the English caches
  (`<model>__transcript__len8192__lang-en`, `…__utterance__len512__lang-en`) are
  distinct from the full-cohort caches and revalidate independently.
- **Results don't collide.** `results_dir(..., language)` routes English runs
  under a separate top-level tree **`results_en/`** (mirroring `results/`), and
  the per-model `summary.csv` follows automatically. `results_en/` is
  gitignored, same as `results/` (patient-derived).

Because it's the same code path with a different filter, English vs full
experiment-1 numbers are directly comparable cell-for-cell.

## Running (deferred until gpu3 is clear)

Blocked behind the Llama-3.1-70B full-cohort sweep currently on gpu3. Once that
finishes, run the English sweep — extraction is paid once per (model, kind) and
reused across seeds:

```bash
# one model per GPU; --seeds repeats the whole sweep (only seed 42 pays extraction)
.venv/bin/python experiment-1-model-architectures/english/run_english.py \
    --model google/gemma-4-E2B --seeds 42 43 44 --gpu 0
.venv/bin/python experiment-1-model-architectures/english/run_english.py \
    --model google/gemma-4-E4B --seeds 42 43 44 --gpu 1
.venv/bin/python experiment-1-model-architectures/english/run_english.py \
    --model google/gemma-4-31B --seeds 42 43 44 --gpu 3   # bf16, matches full-cohort 31B
```

`run_english.py` just forwards to the sibling `run_all.py` (one level up) with
`--language en` injected. Equivalent bare form:
`run_all.py --model … --language en --seeds …`.

Aggregate the English tree on its own:

```bash
.venv/bin/python experiment-1-model-architectures/compare_results.py --language en
# -> results_en/comparison.csv + plot (at the repo root)
```

## What to compare

For each (model, methodology): **English-only AUROC vs full-cohort AUROC**
(experiment 1).

- **Signal survives (English ≈ full or higher):** the biomarker is
  language-general within English; the full-cohort numbers were not just riding
  language identity. `mean_pool` / `mean_pool_ffn` expected to stay on top.
- **Signal drops on English:** part of the full-cohort AUROC came from
  cross-language separability — an important honesty finding, not a failure.
- Watch the HC honesty metrics (HC-AUPRC, HC recall/F1) — the shifted 3.44:1
  ratio makes an all-CHR collapse marginally easier, so verify the tuned
  threshold still gives real HC recall.
```
