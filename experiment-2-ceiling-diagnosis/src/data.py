"""
Cohort assembly, metadata, and frozen-encoder embedding caches.

Unlike the experiment-1 caches -- which store only (X, y) and therefore cannot be
realigned to per-transcript metadata after the fact -- every cache written here
stores the embedding matrix TOGETHER with the metadata table that indexes it, in
a fixed order (sorted transcript path). Alignment is a property of the cache, not
an assumption about filesystem traversal order.

Two label-free views of the same encoder:
  transcript      one masked-mean vector over the whole concatenated transcript
  utterance_mean  embed each utterance separately, then mean over utterances
"""
import os
import sys
import json
import hashlib
from pathlib import Path
from typing import Tuple

import numpy as np
import polars as pl
import torch
import yaml

def _find_repo_root(start: Path) -> Path:
    """Walk up to the directory holding the repo marker (pyproject.toml), so the
    experiment can be nested at any depth without breaking its imports."""
    for d in [start, *start.parents]:
        if (d / "pyproject.toml").exists():
            return d
    raise RuntimeError(f"no pyproject.toml above {start}")


EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = _find_repo_root(EXP_DIR)
CACHE_ROOT = EXP_DIR / "cache"

# The frozen embedder and the source fingerprint are shared with experiment-1 so
# both experiments extract features identically.
sys.path.insert(0, str(REPO_ROOT / "experiment-1-model-architectures"))
from shared.utils import HFEmbedder, dir_fingerprint  # noqa: E402


def load_config() -> dict:
    with open(EXP_DIR / "config.yaml") as f:
        return yaml.safe_load(f)


def transcript_dir() -> str:
    d = os.environ.get("TRANSCRIPT_DIR")
    if not d:
        raise RuntimeError(
            "TRANSCRIPT_DIR is not set. Copy .env.example to .env and set it to "
            "the absolute path of the sorted transcripts directory."
        )
    return d


# ----------------------------------------------------------------------
# Cohort
# ----------------------------------------------------------------------
def _collect(cfg: dict) -> Tuple[list, list]:
    """
    (transcripts, per-transcript utterance lists) for the configured cohort, in a
    deterministic order. Sorting by full path -- rather than trusting rglob order
    -- is what makes the embedding/metadata alignment reproducible across runs
    and machines.
    """
    from labl.transcripts import Transcript
    from labl.data.langs import Language

    Transcript.set_directory_path(transcript_dir())
    coh = cfg["cohort"]

    kept, utterances = [], []
    for t in sorted(Transcript.list_transcripts(), key=lambda x: str(x.full_path)):
        if t.session != coh["session"]:
            continue
        if coh["drop_unknown_group"] and t.group_status.name == "UNKNOWN":
            continue
        if coh["drop_unknown_language"] and t.language == Language.UNKNOWN:
            continue
        utts = [line.text for line in t.participant_lines if line.text.strip()]
        if not utts:
            continue
        kept.append(t)
        utterances.append(utts)
    return kept, utterances


def _reference_tokenizer(cfg: dict):
    """
    Tokenizer of the configured reference encoder, used for `n_tokens` in EVERY
    cache regardless of which encoder is being extracted.

    The metadata table has to be byte-identical across views and across encoders,
    since that identity is what licenses comparing their embeddings row-for-row.
    Tokenizing with each encoder's own tokenizer would make `n_tokens` mean
    something different in every cache and break that guarantee -- and would also
    make the stage-2 length analysis a different measurement per encoder.
    """
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(cfg["encoder"]["model_id"])


def _build_meta(cfg: dict, transcripts: list, utterances: list) -> pl.DataFrame:
    """
    One row per transcript, aligned by index to the embedding matrices.

    n_tokens is the UNTRUNCATED length under the reference tokenizer. Recording
    the truncated count instead would hide exactly the length effect stage 2c
    exists to detect, since every long transcript would report the same ceiling.
    """
    tokenizer = _reference_tokenizer(cfg)
    joined = [" ".join(u) for u in utterances]
    n_tokens = [len(tokenizer(t)["input_ids"]) for t in joined]
    return pl.DataFrame(
        {
            "transcript_id": [Path(t.full_path).name for t in transcripts],
            "subject_id": [t.patient_id for t in transcripts],
            "label": [1 if t.group_status.name == "CHR" else 0 for t in transcripts],
            "label_name": [t.group_status.name for t in transcripts],
            "site": [t.site if t.site else "UNKNOWN" for t in transcripts],
            "language": [t.language.name for t in transcripts],
            "session": [t.session for t in transcripts],
            "day": [t.day for t in transcripts],
            "interview_type": [t.transcript_type for t in transcripts],
            "n_tokens": n_tokens,
            "n_utterances": [len(u) for u in utterances],
            "n_chars": [len(t) for t in joined],
        }
    )


# ----------------------------------------------------------------------
# Embedding cache (embeddings + aligned metadata + validity manifest)
# ----------------------------------------------------------------------
def _cache_dir(model_id: str, view: str, max_length: int) -> Path:
    return CACHE_ROOT / f"{model_id.replace('/', '--')}__{view}__len{max_length}"


def _cache_config(cfg: dict, model_id: str, load_mode: str, view: str, max_length: int) -> dict:
    return {
        "model_id": model_id,
        "load_mode": load_mode,
        "view": view,
        "max_length": max_length,
        "cohort": cfg["cohort"],
    }


def _max_length(cfg: dict, view: str) -> int:
    key = "transcript_max_length" if view == "transcript" else "utterance_max_length"
    return cfg["encoder"][key]


def effective_max_length(model_id: str, requested: int) -> int:
    """
    The requested truncation limit clamped to what the model can actually attend
    over. Encoders differ here by more than an order of magnitude -- gemma takes
    8192 positions, an XLM-R-based sentence encoder 512 -- and feeding a model
    more positions than it has embeddings for is an error, not a long context.

    The clamped value is what goes in the cache directory name and the manifest,
    so a comparison across encoders can never silently compare a model that read
    a whole transcript against one that read its first 512 tokens.

    The tokenizer's own limit is consulted alongside the config's. They disagree
    for the RoBERTa family, where `max_position_embeddings` is 514 but only 512
    positions are usable -- the first two are reserved for the padding offset --
    and feeding it 514 trips a device-side assert deep in the attention mask
    rather than raising anything legible.
    """
    from transformers import AutoConfig, AutoTokenizer
    c = AutoConfig.from_pretrained(model_id)
    limits = [getattr(c, a, None) for a in ("max_position_embeddings", "n_positions")]
    tok_limit = AutoTokenizer.from_pretrained(model_id).model_max_length
    # Tokenizers with no real limit report a sentinel in the billions.
    limits.append(tok_limit if isinstance(tok_limit, int) and 0 < tok_limit < 10 ** 6 else None)
    limits = [x for x in limits if isinstance(x, int) and x > 0]
    return min([requested] + limits)


def build_or_load(cfg: dict, view: str, model_id: str = None, load_mode: str = None,
                  device: str = "cuda:0") -> Tuple[np.ndarray, pl.DataFrame]:
    """(X, meta) for one view, extracting and caching on first use."""
    enc = cfg["encoder"]
    model_id = model_id or enc["model_id"]
    load_mode = load_mode or enc["load_mode"]
    max_length = effective_max_length(model_id, _max_length(cfg, view))

    cdir = _cache_dir(model_id, view, max_length)
    config = _cache_config(cfg, model_id, load_mode, view, max_length)
    fingerprint = dir_fingerprint(transcript_dir())

    manifest = cdir / "manifest.json"
    if manifest.exists():
        m = json.loads(manifest.read_text())
        if m["config"] == config and m["dir_fingerprint"] == fingerprint:
            X = np.load(cdir / "embeddings.npy")
            meta = pl.read_parquet(cdir / "meta.parquet")
            print(f"[{view}] cache hit: {X.shape[0]} transcripts, d={X.shape[1]}")
            return X, meta
        print(f"[{view}] cache stale (config or source directory changed), rebuilding")

    print(f"[{view}] building cache for {model_id} (max_length={max_length})")
    transcripts, utterances = _collect(cfg)
    print(f"[{view}] cohort: {len(transcripts)} transcripts")

    meta = _build_meta(cfg, transcripts, utterances)
    embedder = HFEmbedder(model_id, device, max_length, load_mode=load_mode, pooling="mean")

    if view == "transcript":
        X = embedder.embed([" ".join(u) for u in utterances], enc["extract_batch"]).numpy()
    elif view == "utterance_mean":
        # One forward pass per transcript's utterance set, averaged immediately so
        # the ragged per-utterance tensors never have to be held or cached.
        rows = []
        for i, utts in enumerate(utterances):
            rows.append(embedder.embed(utts, enc["extract_batch"]).mean(dim=0).numpy())
            if (i + 1) % 100 == 0:
                print(f"[{view}] {i + 1}/{len(utterances)}")
        X = np.stack(rows)
    else:
        raise ValueError(f"unknown view: {view!r}")

    del embedder
    torch.cuda.empty_cache()

    # Data before manifest, so an interrupted build can never validate.
    cdir.mkdir(parents=True, exist_ok=True)
    np.save(cdir / "embeddings.npy", X.astype(np.float32))
    meta.write_parquet(cdir / "meta.parquet")
    manifest.write_text(json.dumps(
        {"config": config, "dir_fingerprint": fingerprint, "n_transcripts": X.shape[0]}, indent=2
    ))
    return X.astype(np.float32), meta


def load_views(cfg: dict, model_id: str = None) -> Tuple[dict, pl.DataFrame]:
    """
    {view: X} plus the single shared metadata table.

    The two views are extracted from the same ordered cohort, so their metadata
    must be identical. That is asserted rather than assumed -- a silent mismatch
    would misalign every label in the experiment.
    """
    Xs, metas = {}, {}
    for view in cfg["views"]:
        Xs[view], metas[view] = build_or_load(cfg, view, model_id=model_id)
    ref = metas[cfg["views"][0]]
    for view, m in metas.items():
        if not m.equals(ref):
            raise RuntimeError(f"metadata mismatch between views: {view} vs {cfg['views'][0]}")
    return Xs, ref


def fingerprint_arrays(*arrays: np.ndarray) -> str:
    """Short digest used to record which matrices a result CSV was produced from."""
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:12]
