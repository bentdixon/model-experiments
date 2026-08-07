"""
English-only counterpart to experiment 1 (the model-architecture sweep).

Thin wrapper over the sibling ``run_all.py`` (one level up, in
experiment-1-model-architectures/) that pins ``--language en`` so the whole
9-script sweep runs on the English-only subcohort. English runs get their own
embedding caches (``..._lang-en``) and their own results tree (``results_en/``
at the repo root), so they never collide with or overwrite the full-cohort
experiment-1 artifacts.

Everything else — models, pooling variants, caching, training, thresholding,
metrics — is byte-for-byte the same code path as experiment 1, so the two are
directly comparable. The only difference is the cohort filter.

Usage:
  # full Gemma-4 size sweep, English-only, three seeds (one model per GPU)
  .venv/bin/python experiment-1-model-architectures/english/run_english.py \
      --model google/gemma-4-E2B --seeds 42 43 44 --gpu 0
  .venv/bin/python experiment-1-model-architectures/english/run_english.py \
      --model google/gemma-4-E4B --seeds 42 43 44 --gpu 1
  .venv/bin/python experiment-1-model-architectures/english/run_english.py \
      --model google/gemma-4-31B --seeds 42 43 44 --gpu 3

  # aggregate afterwards:
  .venv/bin/python experiment-1-model-architectures/compare_results.py --language en

All flags are forwarded to run_all.py verbatim; --language en is injected (and
cannot be overridden here). See ../run_all.py for the full flag list.
"""
import os
import sys
import runpy

_HERE = os.path.dirname(os.path.abspath(__file__))
# run_all.py lives one level up, in experiment-1-model-architectures/
_EXP1_DIR = os.path.dirname(_HERE)


def main():
    if "--language" in sys.argv:
        sys.exit("run_english.py hard-codes --language en; drop the flag.")
    # forward every arg to run_all.py with --language en injected
    sys.argv = [os.path.join(_EXP1_DIR, "run_all.py")] + sys.argv[1:] + ["--language", "en"]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
