"""
Make `src` importable and load TRANSCRIPT_DIR, so each stage runs as a plain
script from anywhere. The experiment directory name contains a hyphen and so
cannot itself be a package; `src` is put on the path directly instead.
"""
import sys
from pathlib import Path

from dotenv import load_dotenv

EXP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP_DIR))

# Repo root located by marker rather than by depth, so moving this experiment
# does not silently point .env lookup at the wrong directory.
REPO_ROOT = next(d for d in [EXP_DIR, *EXP_DIR.parents] if (d / "pyproject.toml").exists())
load_dotenv(REPO_ROOT / ".env")
