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

load_dotenv(EXP_DIR.parents[1] / ".env")
