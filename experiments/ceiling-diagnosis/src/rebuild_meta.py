"""
Rebuild meta.parquet for existing embedding caches, leaving embeddings.npy alone.

Row order is a deterministic function of the cohort (sorted transcript path), so
regenerating the metadata reproduces the same alignment the embeddings were
written under. Only run this when the metadata SCHEMA changed; if the cohort
itself changed, the manifest fingerprint will have invalidated the cache anyway
and the embeddings must be re-extracted.

    python -m src.rebuild_meta
"""
import json
from pathlib import Path

import numpy as np

from .data import CACHE_ROOT, _build_meta, _collect, dir_fingerprint, load_config, transcript_dir


def main():
    cfg = load_config()
    transcripts, utterances = _collect(cfg)
    meta = _build_meta(cfg, transcripts, utterances)
    fingerprint = dir_fingerprint(transcript_dir())
    print(f"rebuilt metadata for {len(meta)} transcripts: {meta.columns}")

    for cdir in sorted(Path(CACHE_ROOT).glob("*")):
        manifest = cdir / "manifest.json"
        if not manifest.exists():
            continue
        m = json.loads(manifest.read_text())
        if m["dir_fingerprint"] != fingerprint:
            print(f"SKIP {cdir.name}: source fingerprint differs; re-extract instead")
            continue
        n = np.load(cdir / "embeddings.npy", mmap_mode="r").shape[0]
        if n != len(meta):
            print(f"SKIP {cdir.name}: {n} embedding rows vs {len(meta)} metadata rows")
            continue
        meta.write_parquet(cdir / "meta.parquet")
        print(f"OK   {cdir.name}")


if __name__ == "__main__":
    main()
