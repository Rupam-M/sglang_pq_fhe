"""Locations shared by the installed client, demo and SGLang launcher."""
from pathlib import Path
import os
import shutil
import sysconfig

DATA = Path(__file__).resolve().parent / "data"


def native_path(override=None):
    if override:
        candidate = Path(override).expanduser().resolve()
    else:
        candidate = Path(sysconfig.get_path("scripts")) / "sglang-fhe-native"
        if not candidate.is_file():
            candidate = Path(shutil.which("sglang-fhe-native") or candidate)
    if not candidate.is_file() or not os.access(candidate, os.X_OK):
        raise ValueError("Native worker missing. Install the release wheel for your platform or supply --native PATH.")
    return candidate
