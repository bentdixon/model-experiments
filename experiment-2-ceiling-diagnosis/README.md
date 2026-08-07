# Ceiling diagnosis

Diagnostic, not performance-tuning. Asks which of four constraints is binding on
CHR-vs-HC classification from frozen transcript embeddings: classifier capacity,
representation geometry, sample size, or confounding by site / language / length.

Each stage ends in a decision gate and stops if its exit condition is unmet.
Early termination is intended behavior, not failure.

## Stages

| Stage | Question | Decides |
|---|---|---|
| 0 `stage0_validate` | Is the cohort what we assume? | Validates alignment and labels, describes the cohort, carves the holdout |
| 1 `stage1_classifier_ladder` | Is boundary flexibility the constraint? | Six models from nearest-centroid to MLP on the shared folds |
| 2 `stage2_confounds` | Is the signal clinical, or site/language/length? | Nuisance decodability, Cramér's V, leave-one-site-out. Can stop the sequence |
| 3 `stage3_geometry` | Is anisotropy costing performance? | Whitening, ABTT, outlier-coordinate dropping, at fixed classifier |
| 4 `stage4_encoder_swap` | How encoder-specific is the result? | Four frozen encoders, identical folds and preprocessing |
| 5 `stage5_finetune` | Would a learned representation help? | Gated: refuses unless all three gate conditions hold |

## Invariants

Violating any one invalidates the result.

- **Subject-level splitting** everywhere. 30 subjects have more than one baseline
  transcript, so this is load-bearing.
- **Preprocessing inside the pipeline**, fit on training folds only.
- **Fixed folds** across all stages, generated once and cached.
- **Frozen encoders** in stages 1-4.
- **5 folds x 5 repeats**, reported `mean ± std`.

## Running

From this directory, with `TRANSCRIPT_DIR` set in the repo-root `.env`. Stage 0
must run first — it carves the holdout that stages 1-4 exclude and stage 5
depends on.

```
python stages/stage0_validate.py
python stages/stage1_classifier_ladder.py
python stages/stage2_confounds.py
python stages/stage3_geometry.py
python stages/stage4_encoder_swap.py
python stages/stage5_finetune.py
```

Re-running refuses to overwrite existing CSVs; `--force` versions them aside.
`src/rebuild_meta.py` regenerates cached metadata after a schema change without
re-extracting embeddings.

## Layout

- `src/data.py` — cohort, metadata, embedding caches (embeddings stored with the
  metadata that indexes them, so alignment is a cache property, not an assumption)
- `src/folds.py` — holdout carve-out, repeated grouped folds, leak check
- `src/models.py` — model zoo and the stage-3 transformers
- `src/evaluate.py` — the one CV loop every stage uses
- `src/report.py` — CSV writing and `RESULTS.md` assembly
- `src/supcon.py` — stage-5 trainer, imported only once the gate passes

## Outputs

`RESULTS.md`, `results/` and `cache/` are **not committed**. Result tables carry
per-transcript rows joining `subject_id` to clinical status, site and language;
the cache is transcript-derived. Both stay on the cluster.

## Deviations from the plan

- No attention-pooled matrix: attention pooling here is trained against labels,
  so it cannot supply a fixed view for a frozen-encoder diagnostic. The second
  view is `utterance_mean` — embed each utterance, then average.
- `svm_rbf` uses `probability=False`, scored by `decision_function`. AUROC is
  rank-based, so Platt scaling cannot change it but costs a refit on every fold.
- `interview_type` is constant in this cohort, so that probe is reported
  degenerate rather than run.
