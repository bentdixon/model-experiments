"""
Truncation diagnostic: how much text the MAX_LENGTH limits actually cut.

Before spending an embedding-extraction pass on a longer MAX_LENGTH, this
answers whether a longer limit can even matter for a given backbone. It
tokenizes the cohort with the backbone's own tokenizer and reports token-length
percentiles and the fraction of items truncated at each candidate limit, for
BOTH featurizations:
  - transcript: one joined string per patient (mean_pool)
  - utterance:  one string per participant utterance (attention models)

If, say, the 95th-percentile utterance is well under 512 tokens and 0% are
truncated there, raising --max-length for the attention scripts cannot change
their embeddings, so those cells can be skipped.

Reads TRANSCRIPT_DIR from the environment (same as the classifier scripts).
No embeddings are computed and nothing is cached or written; it only prints.

Usage:
  python truncation_stats.py --model google/gemma-4-E2B-it
"""
import os
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'

import argparse
import numpy as np
from transformers import AutoTokenizer
from labl.transcripts import Transcript
from dotenv import load_dotenv

load_dotenv()

SESSION = "session001"
# candidate limits mirror the study grid in run_all
UTTERANCE_LIMITS = [512, 1024, 2048]
TRANSCRIPT_LIMITS = [8192, 16384, 32768]


def collect():
    transcript_dir = os.environ.get("TRANSCRIPT_DIR")
    if not transcript_dir:
        raise RuntimeError("TRANSCRIPT_DIR is not set (see .env.example).")
    Transcript.set_directory_path(transcript_dir)
    transcripts, utterances = [], []
    for t in Transcript.list_transcripts():
        if t.session != SESSION:
            continue
        utts = [line.text for line in t.participant_lines if line.text.strip()]
        if not utts:
            continue
        transcripts.append(" ".join(utts))
        utterances.extend(utts)
    return transcripts, utterances


def token_lengths(tokenizer, texts):
    # no truncation: we want the true lengths, then compare to the limits
    return np.array(
        [len(tokenizer(t, truncation=False)["input_ids"]) for t in texts]
    )


def report(name, lengths, limits):
    print(f"\n{name}  (n={len(lengths)})")
    pcts = [50, 90, 95, 99, 100]
    vals = np.percentile(lengths, pcts)
    print("  token-length percentiles: " +
          "  ".join(f"p{p}={int(v)}" for p, v in zip(pcts, vals)))
    print(f"  mean={lengths.mean():.0f}  max={lengths.max()}")
    for lim in limits:
        n_trunc = int((lengths > lim).sum())
        frac = 100.0 * n_trunc / len(lengths)
        lost = int(np.clip(lengths - lim, 0, None).sum())
        print(f"    limit {lim:>6}: {n_trunc:>6} truncated ({frac:5.1f}%), "
              f"{lost} tokens dropped total")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="google/gemma-4-E2B-it",
                   help="HF model id whose tokenizer defines token boundaries")
    args = p.parse_args()

    print(f"tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    transcripts, utterances = collect()
    report("TRANSCRIPT (mean_pool: one joined string per patient)",
           token_lengths(tokenizer, transcripts), TRANSCRIPT_LIMITS)
    report("UTTERANCE (attention models: one string per participant utterance)",
           token_lengths(tokenizer, utterances), UTTERANCE_LIMITS)


if __name__ == "__main__":
    main()
