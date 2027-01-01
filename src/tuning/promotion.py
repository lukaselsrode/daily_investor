"""The only production writer for tuning results.

Integration contract for the trusted, in-process confirmation runner: call prepare
BEFORE evaluating the serialized arms. Record proposal.scan_binding(manifest,
train_stop) on each paired scan, including the losing challenger measurements,
using absolute window starts on the original panel, and retain the complete search
manifest (winner first). Pass those measurements and the same inputs to promote.
No file/CLI deserializer, persisted verdict, callback or caller-selected destination.
Fingerprints detect stale/mixed inputs; they do not authenticate untrusted producers.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import astuple, dataclass
from pathlib import Path
from statistics import median

import numpy as np
import yaml

import core.paths as paths
import util
from backtesting.regime_scope import FEATURE_WARMUP_DAYS
from backtesting.types import BacktestScope, PrecomputedData

from . import constants as tc
from . import reports
from .profiles import expand_run_matrix


def _require(condition, reason: str) -> None:
    if not condition:
        raise PermissionError(f"Promotion refused: {reason}")


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _panel_hash(panel: PrecomputedData) -> str:
    """Hash every input, not just dates, prices or a sample of the PIT panels."""
    _require(type(panel) is PrecomputedData, "missing evaluation data")
    fields = {}
    for name, value in panel._asdict().items():
        if isinstance(value, np.ndarray):
            # Object arrays contain pointers; hash their contents, not addresses.
            data = (_json(value.tolist()).encode() if value.dtype.hasobject
                    else memoryview(np.ascontiguousarray(value)).cast("B"))
            fields[name] = (value.dtype.str, value.shape, hashlib.sha256(data).hexdigest())
        else:
            fields[name] = value
    return _hash(_json(fields))


@dataclass(frozen=True, slots=True)
class Proposal:
    binding: str
    yaml: str
    incumbent: str
    training_incumbent: str  # OC-on for both arms if an OC search requires it
    control: str | None

    def scan_binding(self, manifest: tuple[str, ...], train_stop: int) -> str:
        """Pin the search family and split so a loser cannot be dropped post hoc."""
        return _hash(_json([self.binding, manifest, train_stop]))

    @property
    def candidate_hash(self) -> str:
        return _hash(self.yaml)

    @property
    def incumbent_hash(self) -> str:
        return _hash(self.incumbent)

    @property
    def training_hash(self) -> str:
        return _hash(self.training_incumbent)

    @property
    def control_hash(self) -> str | None:
        return _hash(self.control) if self.control else None


@dataclass(frozen=True, slots=True)
class Cell:
    """Robust scores on the same successful draws, never validation excess."""
    horizon: int
    seed: int
    starts: tuple[int, ...]
    challenger: float
    reference: float
    requested_windows: int


@dataclass(frozen=True, slots=True)
class PairedScan:
    stage: str
    binding: str
    candidate: str
    reference: str
    cells: tuple[Cell, ...]

    @property
    def gain(self) -> float:
        # Same aggregation as robust_scan._aggregate, separately on each arm.
        return median(c.challenger for c in self.cells) - median(c.reference for c in self.cells)


@dataclass(frozen=True, slots=True)
class Trial:
    train: PairedScan
    replica: PairedScan


@dataclass(frozen=True, slots=True)
class PromotionEvidence:
    manifest: tuple[str, ...]  # serialized candidate digests, including failed replications
    trials: tuple[Trial, ...]
    train_stop: int  # exclusive, includes ALL data used for selection
    holdout: PairedScan
    final: PairedScan
    control: PairedScan | None = None


@dataclass(frozen=True, slots=True)
class Distribution:
    population: str
    metric: str
    old: tuple[float, ...]
    new: tuple[float, ...]


# Conservative: a scoring change always needs measured distributions, not a
# caller-supplied 'scale unchanged' flag. Unchanged distributions preserve floors.
SCALE_GATES = {
    ("liquidity_eligible", "value_metric"): (
        "candidate_selection.entry_threshold_override", "candidate_selection.fallback_thresholds",
        "candidate_selection.absolute_score_floor",
    ),
    ("liquidity_eligible", "quality_score"): ("candidate_selection.min_quality_score",),
    ("liquidity_eligible", "momentum_score"): (
        "candidate_selection.min_momentum_score", "candidate_selection.min_conditional_momentum_score",
    ),
    ("exit", "value_metric"): (
        "metric_threshold", "sell_rules.sell_weak_value_below", "exit_decision.hard_exit_score_below",
        "exit_decision.review_score_below", "exit_decision.trim_score_below",
    ),
    ("exit", "quality_score"): ("sell_rules.sell_low_quality_below", "exit_decision.strong_quality_review_floor"),
    ("exit", "momentum_score"): ("exit_decision.positive_momentum_review_floor",
                                 "exit_decision.opportunity_cost.progress_momentum_floor"),
    ("exit", "thesis_score"): ("exit_decision.thesis_intact_review_floor", "exit_decision.thesis_intact_hard_exit_below"),
    **{("post_gate", f"{factor}_score"): (f"archetype_classifier.defensive_income.min_{factor}_score",)
       for factor in ("quality", "income", "momentum")},
}


def _get(cfg, path):
    for key in path.split("."):
        cfg = cfg[key]
    return cfg


def _frozen_value(cfg, path) -> str | None:
    """Keep an absent optional path distinct from an explicit YAML null."""
    try:
        return _json(_get(cfg, path))
    except KeyError:
        return None


def _remap(before, after, calibration):
    samples = {(s.population, s.metric): s for s in calibration}
    _require(samples.keys() == SCALE_GATES.keys() and len(samples) == len(calibration),
             "incomplete or wrong-population scale remap")
    for key, gates in SCALE_GATES.items():
        s = samples[key]
        _require(type(s) is Distribution and len(s.old) == len(s.new) > 1
                 and all(_finite(x) for x in (*s.old, *s.new)), "invalid remap samples")
        old, new = np.sort(s.old), np.sort(s.new)
        if np.array_equal(old, new):
            continue
        for path in gates:
            current = _get(before, path)
            values = current if isinstance(current, list) else [current]
            q = np.searchsorted(old, values, side="right") / len(old)
            mapped = [round(float(x), 4) for x in np.quantile(new, q)]
            reports._set_config_path(after, path, mapped if isinstance(current, list) else mapped[0])


def _production_path() -> Path:
    path = Path(paths.CFG_DIRECTORY, "config.yaml")
    _require(not path.is_symlink() and path.is_file() and path.stat().st_nlink == 1,
             "production target is missing or aliased")
    _require(all(Path(x) == path for x in (paths.CONFIG_FILE, reports.CONFIG_FILE, util.CONFIG_FILE,
                                           os.environ.get("DAILY_INVESTOR_CONFIG", path))),
             "config override is not a promotion destination")
    return path


def _dump(cfg) -> str:
    return yaml.safe_dump(cfg, sort_keys=False)


def _runtime_config():
    # Include effective simulator settings, not only the YAML file. In-process
    # experiments can override these without changing the file or param vector.
    from backtesting import simulator

    names = ("ARCHETYPE_PARAMS", "BACKTEST_PARAMS", "CANDIDATE_SELECTION_PARAMS",
             "CONTRIBUTION_TIMING_PARAMS", "ETF_ALLOCATION_PARAMS", "EXIT_DECISION_PARAMS",
             "HARVEST_PARAMS", "INDEX_PCT", "METRIC_THRESHOLD", "REGIME_PARAMS", "RISK_LIMITS",
             "SCORE_WEIGHTS", "SCORING_PARAMS", "SELL_RULES", "SLEEVE_VOL_OVERLAY")
    return {k: (getattr(util, k), getattr(simulator, k)) for k in names}


def prepare(params, precomp: PrecomputedData, *, etf=False, provenance=None,
            calibration: tuple[Distribution, ...] = (), enable_oc=False,
            scope: BacktestScope = "overall_strategy") -> Proposal:
    """Render, check bounds on both sides of serialization and freeze exact inputs."""
    source = _production_path().read_bytes().decode()
    before = yaml.safe_load(source)
    _require(_json(before) == _json(util._app), "loaded config differs from incumbent")
    if etf:
        scope = "etf_allocation"
    else:
        _require(scope in ("overall_strategy", "active_sleeve_compounding"), "invalid scope")
    original = tc._current_params()
    v = np.array(params, dtype=float, copy=True)
    _require(v.shape == original.shape and np.isfinite(v).all(), "invalid or legacy vector")
    bounds = tc._effective_bounds(scope)
    _require(all(lo <= a <= b <= hi for (lo, hi), (a, b) in zip(tc.BOUNDS, bounds, strict=True)),
             "invalid configured bounds")
    frozen = (
        *before["tuning"]["frozen_parameters"],
        *tc.typed_exit_level_frozen_paths(),
        *tc.one_sided_frozen_paths(),
    )
    scope_frozen = tc.ACTIVE_SLEEVE_FROZEN if scope == "active_sleeve_compounding" else frozenset()
    for path, idx in tc._CONFIG_PATH_TO_PARAM_IDX.items():
        lo, hi = bounds[idx]
        _require(lo <= v[idx] <= hi, f"{path} outside bounds")
        if v[idx] != original[idx]:
            _require(path not in frozen and path not in scope_frozen
                     and path.startswith("etf_allocation.") == etf,
                     f"frozen or out-of-scope parameter: {path}")
    if etf:
        _require(v[tc._ETF_ENABLED_SLOT] == 1 and not enable_oc and not calibration, "invalid ETF bundle")
        text = reports.render_etf_allocation_params(v, source, provenance)
    else:
        _require(v[:4].sum() > 0 and v[10:16].sum() + v[tc._REL_VOLUME_SLOT] > 0, "empty weight group")
        text = reports.render_config_params(v, source)
    after = yaml.safe_load(text)
    if etf:
        from .etf_tune import _is_valid_spec

        _require(_is_valid_spec(after["etf_allocation"]["regime_weights"]), "ETF allocation constraints")
    weights = after["score_weights"] != before["score_weights"]
    shifted = weights or any(after[k] != before[k] for k in ("scoring", "regime"))
    if shifted or calibration:
        _require(not etf, "ETF cannot remap stock scores")
        _remap(before, after, calibration)
        text = _dump(after)

    oc = after["exit_decision"]["opportunity_cost"]
    original_oc = before["exit_decision"]["opportunity_cost"]
    training = source
    if enable_oc is True:
        oc["enabled"] = True
        text = _dump(after)
    if oc != original_oc:
        _require(oc.get("enabled") is True, "opportunity cost thresholds require enabled bundle")
        if original_oc.get("enabled") is not True:
            forced = yaml.safe_load(source)
            forced["exit_decision"]["opportunity_cost"]["enabled"] = True
            training = _dump(forced)

    _require(before != after, "no change after serialization")
    # Passive allocation paths can exist in YAML without a tunable vector slot.
    for path in scope_frozen:
        _require(_frozen_value(after, path) == _frozen_value(before, path), f"serialized {path} frozen")
    for path, idx in tc._CONFIG_PATH_TO_PARAM_IDX.items():
        if not etf and path.startswith("etf_allocation.regime_weights."):
            continue  # stock render never edits the sleeve
        value = _get(after, path)
        lo, hi = bounds[idx]
        _require(lo <= value <= hi, f"serialized {path} outside bounds")
        _require(path not in frozen or value == _get(before, path), f"serialized {path} frozen")
    control = None
    if weights or etf:
        equal = yaml.safe_load(text)
        if etf:
            equal["etf_allocation"]["enabled"] = False  # historical equal-weight ETF sleeve
        else:
            equal["score_weights"] = dict.fromkeys(after["score_weights"], 0.25)
        control = _dump(equal)
        _require(equal != after, "candidate is its own control")
    binding = _hash(_json([_hash(source), _hash(text), _panel_hash(precomp), original.tolist(),
                           v.tolist(), tc.PARAM_NAMES, bounds, scope, _runtime_config(),
                           [astuple(s) for s in calibration]]))
    return Proposal(binding, text, source, training, control)


def _finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _check_scan(scan, stage, binding, candidate, reference, start, stop):
    _require(type(scan) is PairedScan and scan.stage == stage and scan.binding == binding
             and scan.candidate == candidate and scan.reference == reference,
             f"missing or mismatched {stage} evidence")
    _require(type(scan.cells) is tuple and scan.cells, f"empty {stage} scan")
    matrix = set()
    for c in scan.cells:
        _require(type(c) is Cell and _finite(c.reference) and _finite(c.challenger)
                 and min(c.reference, c.challenger) > -1e6,
                 f"invalid {stage} robust score")
        _require(type(c.seed) is int and c.seed >= 0 and type(c.horizon) is int and c.horizon > 0
                 and type(c.starts) is tuple and c.starts
                 and type(c.requested_windows) is int and c.requested_windows == len(c.starts) == len(set(c.starts))
                 and all(type(i) is int and max(start, FEATURE_WARMUP_DAYS) <= i <= stop - c.horizon for i in c.starts),
                 f"invalid or overlapping {stage} windows")
        matrix.add((c.horizon, c.seed, len(c.starts)))
    _require(len(matrix) == len(scan.cells) and math.isfinite(scan.gain), f"invalid {stage} matrix")
    return matrix


def _draws(scan):
    return [(c.horizon, c.seed, c.starts, c.reference) for c in scan.cells]


def _validate(proposal: Proposal, e: PromotionEvidence, days: int) -> None:
    winner = proposal.candidate_hash
    _require(type(e.train_stop) is int and 0 < e.train_stop < days, "missing temporal split")
    _require(type(e.manifest) is tuple and type(e.trials) is tuple and e.manifest and e.manifest[0] == winner
             and len(set(e.manifest)) == len(e.manifest) == len(e.trials), "incomplete search manifest")
    base = proposal.training_hash
    binding = proposal.scan_binding(e.manifest, e.train_stop)
    best = e.trials[0]
    noise_draws = []
    for digest, trial in zip(e.manifest, e.trials):
        _require(type(trial) is Trial and type(digest) is str and len(digest) == 64, "invalid trial")
        train = _check_scan(trial.train, "marginal", binding, digest, base, 0, e.train_stop)
        replica = _check_scan(trial.replica, "replication", binding, digest, base, 0, e.train_stop)
        _require(_draws(trial.train) == _draws(best.train) and _draws(trial.replica) == _draws(best.replica),
                 "marginals must share a frozen incumbent and paired draws")
        _require(not ({s for _, s, _ in train} & {s for _, s, _ in replica})
                 and {(c.horizon, c.starts) for c in trial.train.cells} != {(c.horizon, c.starts) for c in trial.replica.cells}
                 and sorted((h, n) for h, _, n in train) == sorted((h, n) for h, _, n in replica),
                 "replication requires a matching matrix on disjoint seeds")
        if trial.replica.gain <= 0:
            noise_draws.append(trial.train.gain)
    _require(noise_draws, "unmeasured noise band")
    noise = max(0.0, max(noise_draws))
    _require(best.train.gain > noise and best.replica.gain > 0, "marginal, replication or noise band")
    matrix = _check_scan(e.holdout, "holdout", binding, winner, proposal.incumbent_hash, e.train_stop, days)
    # Allow a common seed offset, never a smaller profile or dropped horizons.
    standard = expand_run_matrix("standard", "mixed")
    offset = min(s for _, s, _ in matrix) - min(c["seed"] for c in standard)
    _require(matrix == {(c["horizon_days"], c["seed"] + offset, c["n_windows"]) for c in standard}
             and e.holdout.gain > 0, "standard holdout robust win required")
    if proposal.control_hash is not None:
        control = _check_scan(e.control, "control", binding, winner, proposal.control_hash, e.train_stop, days)
        _require(control == matrix and e.control.gain > 0 and all(
            (a.horizon, a.seed, a.starts, a.challenger) == (b.horizon, b.seed, b.starts, b.challenger)
            for a, b in zip(e.holdout.cells, e.control.cells, strict=True)), "equal-weight control")
    _check_scan(e.final, "final", binding, winner, base, 0, e.train_stop)
    _require(_draws(e.final) == _draws(best.train) and e.final.gain > 0, "anti-ratchet")


def promote(params, precomp: PrecomputedData, evidence: PromotionEvidence, **options) -> None:
    """Rebuild the candidate at the write boundary; never publish caller-supplied bytes."""
    _publish(params=params, precomp=precomp, evidence=evidence, options=options)


def export_research_weights(weights: dict) -> Path:
    """Random-tuner export, fixed to the research file even under --config."""
    return _publish(weights=weights)


def _publish(*, params=None, precomp=None, evidence=None, options=None, weights=None) -> Path:
    """Neither the destination nor arbitrary YAML can be supplied to this sink."""
    import fcntl

    if weights is None:
        _require(type(evidence) is PromotionEvidence, "full promotion evidence required")
        proposal = prepare(params, precomp, **(options or {}))
        _validate(proposal, evidence, len(precomp.prices))
        path = _production_path()
        expected, text = proposal.incumbent, proposal.yaml
    else:
        path = Path(paths.CFG_DIRECTORY, "config_research_safe.yaml")
        _require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1,
                 "research file missing or aliased")
        expected = path.read_bytes().decode()
        cfg = yaml.safe_load(expected)
        values = {name.removeprefix("sw_"): round(float(weights[name]), 4) for name in tc.PARAM_NAMES[:4]}
        _require(all(0 <= x <= 1 for x in values.values()) and sum(values.values()) > 0, "invalid weights")
        cfg["score_weights"] = values
        text = _dump(cfg)

    # Unique sibling, never follow a pre-existing .tmp link. Serialize competing
    # promotions on the incumbent inode and recheck the bytes before replacement.
    with path.open("rb") as current:
        fcntl.flock(current, fcntl.LOCK_EX)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            name = Path(tmp.name)
            try:
                tmp.write(text.encode())
                tmp.flush()
                os.fsync(tmp.fileno())
                _require(not path.is_symlink() and path.read_bytes() == expected.encode(), "incumbent changed")
                os.replace(name, path)
            finally:
                name.unlink(missing_ok=True)
    return path
