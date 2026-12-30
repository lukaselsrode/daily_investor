"""
tuning/checkpoint.py — crash-safe resume state for long-running parameter tunes.

Motivation (2026-08-07): `auto-tune-all --profile standard --days 730` ran for 39
hours without finishing its FIRST cluster and was killed. `run_staged_tune` persists
nothing until it returns, so every hour was lost. The standard run matrix costs 180
full-universe simulation runs per objective call (18 cells × 10 windows — weight_samples
is consumed only by the UI weight tuner, never the DE path), i.e. tens of thousands of
sim-runs per cluster across the DE budget, which makes a single stage longer than most
operators will leave a job alone.

So checkpointing lands at TWO granularities:

  stage level      — the frozen incumbent, its two scores and completed marginals.
  generation level — inside _tune_subset's differential_evolution loop, via its
                     `callback=`. Persists best-x-so-far so a stage that alone exceeds
                     a day is still resumable (warm-started through `x0=`).

Storage is one JSON file per run under data/tune_checkpoints/, written with
core.paths.atomic_write_text (crash-safe: tmp sibling → fsync → os.replace).
Param vectors are ~104 floats, so JSON keeps them human-inspectable rather than opaque.

STALENESS IS LOUD. Two identity guards, both of which RAISE rather than silently
reindex a mismatched vector:

  code_fingerprint — revision, actual working sources and resolved slot layout.
  identity         — full unsliced input, effective config, search space, objective
                     and acceptance policy. Computed once, never per generation.

Even a matching identity requires fresh, exact agreement on both incumbent scores.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import math
import subprocess
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

CHECKPOINT_SUBDIR = "tune_checkpoints"
SCHEMA_VERSION = 2


class CheckpointMismatch(RuntimeError):
    """A checkpoint exists but does not describe this run (or this code revision).

    Never downgraded to a warning: resuming onto a mismatched param layout or a
    different baseline silently produces a vector nobody validated.
    """


def checkpoint_dir() -> Path:
    from core.paths import DATA_DIRECTORY

    d = Path(DATA_DIRECTORY) / CHECKPOINT_SUBDIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def checkpoint_path(run_id: str) -> Path:
    safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(run_id))
    return checkpoint_dir() / f"{safe}.json"


def _json_value(value):
    if isinstance(value, np.ndarray):
        # Pointer bytes of object arrays are process-local. Numeric panels are large:
        # hash the buffer directly in logical C order, without a bytes/list copy.
        content = (
            value.tolist()
            if value.dtype.hasobject
            else hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()
        )
        return {"dtype": value.dtype.str, "shape": value.shape, "content": content}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, _dt.date):
        return value.isoformat()
    raise TypeError(f"Unsupported checkpoint input: {type(value).__name__}")


def _digest(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, default=_json_value, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def code_fingerprint() -> str:
    """Bind HEAD and the actual sources, including staged, unstaged and new files."""
    from .constants import _CONFIG_PATH_TO_PARAM_IDX, PARAM_NAMES

    src = Path(__file__).resolve().parents[1]
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=src.parent,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        packages = {"tuning", "backtesting", "strategy", "portfolio", "config", "core", "data"}
        sources = {
            path.relative_to(src).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in src.rglob("*.py")
            if path.relative_to(src).parts[0] in packages or path == src / "util.py"
        }
    except (OSError, subprocess.SubprocessError) as exc:
        raise CheckpointMismatch("Cannot verify checkpoint code revision or sources") from exc
    return _digest(
        {
            "revision": revision,
            "sources": sources,
            "names": PARAM_NAMES,
            "slots": _CONFIG_PATH_TO_PARAM_IDX,
        }
    )


def run_identity(
    *,
    run_matrix: list[dict],
    clusters,
    scope: str,
    regime_scope: str,
    maxiter: int,
    popsize: int,
    train_frac: float,
    baseline: np.ndarray | None,
    precomp=None,
    check_matrix: list[dict] | None = None,
    min_improve: float = 0.0,
    max_seconds: float | None = None,
    oc_enabled_override: bool | None = None,
) -> str:
    """Hash the entire load (including dates, mode and holdout) and exact run inputs."""
    import util
    from backtesting import random_walk, simulator

    from .constants import _effective_bounds, _get_active_indices

    # PrecomputedData is a NamedTuple; namespace fixtures use the same field names.
    panel = None
    if precomp is not None:
        panel = precomp._asdict() if hasattr(precomp, "_asdict") else vars(precomp)

    # The loaded YAML alone misses runtime overrides and constants derived at import.
    # Keep config values out of the checkpoint itself: persist only their digest.
    payload = {
        "panel": panel,
        "config": util._app,
        "resolved": {k: v for k, v in vars(util).items() if k.isupper() and isinstance(v, dict)},
        "simulator": {k: v for k, v in vars(simulator).items() if k.isupper()},
        "objective": {k: v for k, v in vars(random_walk).items() if k.isupper()},
        "oc_enabled_override": oc_enabled_override,
        "run_matrix": run_matrix,
        "check_matrix": check_matrix,
        "min_improve": min_improve,
        "clusters": list(clusters),
        "scope": scope,
        "regime_scope": regime_scope,
        "maxiter": maxiter,
        "popsize": popsize,
        "max_seconds": max_seconds,
        "train_frac": train_frac,
        "baseline": baseline,
        "active": {c: _get_active_indices(scope, preset=c) for c in clusters},
        "bounds": _effective_bounds(scope),
    }
    return _digest(payload)


@dataclass
class TuneCheckpoint:
    run_id: str
    identity: str
    code_fingerprint: str
    schema_version: int = SCHEMA_VERSION
    created_at: str = ""
    updated_at: str = ""
    # Stage-level state
    stage_index: int = 0  # completed stages
    baseline: list[float] = field(default_factory=list)
    cur_score: float = 0.0
    baseline_check: float = 0.0
    orig_score: float = 0.0
    stages: list[dict] = field(default_factory=list)
    joint_done: bool = False
    # Final result of a COMPLETED run (joint_done=True): the vector/score
    # run_staged_tune actually returned, AFTER the anti-ratchet check. Without
    # these a resume of a completed run rebuilt `best` from the incumbent, so the
    # anti-ratchet compared incumbent-vs-incumbent and printed a FALSE
    # "promotion blocked" while discarding the stored winner.
    final_params: list[float] | None = None
    final_score: float | None = None
    # Generation-level state for the stage currently in flight
    de_state: dict | None = None
    # Phase-1 marginals: cluster -> {"score": float, "params": [float, ...]}. Each is
    # tuned against the FROZEN incumbent, so a resume can rebuild the noise band and the
    # promotion decision without re-running completed clusters.
    marginals: dict = field(default_factory=dict)
    # A losing joint search cannot be reconstructed from the retained winner.
    joint_delta: float | None = None


def validate_anchors(
    orig_score: float, baseline_check: float, saved: TuneCheckpoint | None
) -> None:
    """Both fresh scores must be usable, even if a stored crash penalty matches."""
    for key, score in (("orig_score", orig_score), ("baseline_check", baseline_check)):
        if not math.isfinite(score) or score <= -1e6:  # _robust_score failure sentinel
            raise CheckpointMismatch(f"incumbent anchor {key} failed: {score}")
        if saved is not None and score != getattr(saved, key):
            raise CheckpointMismatch(
                f"checkpoint anchor {key} changed: {getattr(saved, key)} vs fresh {score}"
            )


def _valid_vector(values, size: int) -> bool:
    return (
        isinstance(values, list)
        and len(values) == size
        and all(isinstance(v, (float, int)) and math.isfinite(v) for v in values)
    )


def warm_start(state: dict | None, cluster: str, scope: str) -> list[float] | None:
    """Do not silently discard or misapply an incompatible reduced DE vector."""
    from .constants import _get_active_indices

    if state is None:
        return None
    if not (
        isinstance(state, dict)
        and state.get("cluster") == cluster
        and _valid_vector(state.get("best_x"), len(_get_active_indices(scope, preset=cluster)))
    ):
        raise CheckpointMismatch(f"incompatible checkpoint warm start for {cluster}")
    return list(state["best_x"])


def validate_restore(
    saved: TuneCheckpoint, baseline: np.ndarray, clusters: list[str], min_improve: float
) -> None:
    """Check the state actually consumed by the resume, not only its identity header."""
    if saved.baseline != baseline.tolist():
        raise CheckpointMismatch("checkpoint baseline differs from incumbent")
    if not isinstance(saved.joint_done, bool) or type(saved.stage_index) is not int:
        raise CheckpointMismatch("invalid checkpoint stage flags")
    if not 0 <= saved.stage_index <= len(clusters):
        raise CheckpointMismatch("invalid checkpoint stage index")
    if not isinstance(saved.marginals, dict) or not saved.marginals.keys() <= set(
        clusters[: saved.stage_index]
    ):
        raise CheckpointMismatch("checkpoint marginals do not match completed stages")
    try:
        for name, marginal in saved.marginals.items():
            check = marginal["check"]
            skipped = check is None and min_improve >= 0 and marginal["score"] <= saved.orig_score
            replicated = None if skipped else bool(check > saved.baseline_check + min_improve)
            if not (
                _valid_vector(marginal["params"], len(baseline))
                and math.isfinite(marginal["score"]) and marginal["score"] > -1e6
                and (skipped or (math.isfinite(check) and check > -1e6))
                and marginal["delta"] == marginal["score"] - saved.orig_score
                and marginal["replicated"] is replicated
            ):
                raise CheckpointMismatch(f"invalid checkpoint marginal {name}")
        if saved.joint_done and not (
            saved.stage_index == len(clusters)
            and saved.de_state is None
            and {s["cluster"] for s in saved.stages} == saved.marginals.keys()
            and _valid_vector(saved.final_params, len(baseline))
            and saved.final_score is not None
            and math.isfinite(saved.final_score)
            and saved.final_score == saved.cur_score
        ):
            raise CheckpointMismatch("invalid completed checkpoint result")
    except (TypeError, KeyError, OverflowError) as exc:
        raise CheckpointMismatch("invalid checkpoint result fields") from exc


def save(ckpt: TuneCheckpoint) -> Path:
    """Atomically persist a checkpoint. Never raises — losing a checkpoint write must
    not kill a tune that is otherwise progressing."""
    from core.paths import atomic_write_text

    path = checkpoint_path(ckpt.run_id)
    ckpt.updated_at = _dt.datetime.now().isoformat(timespec="seconds")
    if not ckpt.created_at:
        ckpt.created_at = ckpt.updated_at
    try:
        atomic_write_text(path, json.dumps(asdict(ckpt), indent=2, default=float))
    except Exception as exc:
        logger.warning("tune checkpoint write failed (%s): %s", path.name, exc)
    return path


def load(
    run_id: str,
    *,
    expected_identity: str | None = None,
    strict: bool = True,
) -> TuneCheckpoint | None:
    """Read a checkpoint, or None when absent.

    Raises CheckpointMismatch when the file describes a different code revision or a
    different run configuration — resuming across either is silent corruption.
    """
    path = checkpoint_path(run_id)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text())
    except Exception as exc:
        raise CheckpointMismatch(f"checkpoint {path} is unreadable: {exc}") from exc

    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
        raise CheckpointMismatch(
            f"checkpoint {path.name} requires schema v{SCHEMA_VERSION} — restart the tune."
        )
    # Constructor defaults are for new runs only. Never invent missing saved scores.
    if raw.keys() != {f.name for f in fields(TuneCheckpoint)} or raw["run_id"] != run_id:
        raise CheckpointMismatch(f"checkpoint {path.name} has incomplete or incompatible state")
    ckpt = TuneCheckpoint(**raw)
    if not strict:
        return ckpt
    if ckpt.code_fingerprint != code_fingerprint():
        raise CheckpointMismatch(
            f"checkpoint {path.name} has a different code revision, source or param layout. "
            "Use a new --checkpoint name."
        )
    if expected_identity is not None and ckpt.identity != expected_identity:
        raise CheckpointMismatch(
            f"checkpoint {path.name} belongs to a different run configuration "
            "— input panel, settings, objective, search space or acceptance policy changed. "
            "Use a new --checkpoint name."
        )
    return ckpt


def new_checkpoint(run_id: str, identity: str, baseline: np.ndarray) -> TuneCheckpoint:
    return TuneCheckpoint(
        run_id=run_id,
        identity=identity,
        code_fingerprint=code_fingerprint(),
        baseline=[float(v) for v in np.asarray(baseline).ravel()],
    )


def clear(run_id: str) -> bool:
    """Delete a checkpoint (used after a clean finish). True when a file was removed."""
    path = checkpoint_path(run_id)
    try:
        if path.exists():
            path.unlink()
            return True
    except Exception as exc:
        logger.warning("could not remove checkpoint %s: %s", path.name, exc)
    return False
