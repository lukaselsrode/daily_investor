"""Frozen V3 scope contract; historical worktree paths are not application inputs."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCOPE = "active_sleeve_compounding"
LOCK = ROOT / "docs/genetic-v3-manifest.json"
LOCK_SHA = "b5e389dcf7dc58b0628c3f5906437ee06ca2785b5fc396143079cbfd730534c9"


def require(value, label):
    if not value:
        raise ValueError(f"V3 evidence mismatch: {label}")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def locked():
    require(digest(LOCK) == LOCK_SHA, "pre-registration")
    return json.loads(LOCK.read_bytes())
