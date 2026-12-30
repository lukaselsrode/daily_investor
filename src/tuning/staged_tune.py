"""
tuning/staged_tune.py — staged discovery ("Auto-tune All") + paired confirmation.

`run_staged_tune` tunes a chosen set of interaction clusters in a fixed leverage order
(scoring/momentum first — they change WHAT you hold — then exits, then breadth). Each
cluster is robust-tuned against the frozen original vector and accepted only if it
improves the robust (multi-window) score; a final DOF-bounded joint re-tune of the
accepted clusters captures residual cross-cluster gains. Per-stage DOF stays small, so
this is structurally far less overfit-prone than one giant joint tune.

`validate_full_windowed` compares both arms on the same standard/mixed terminal
holdout. Discovery scores are not promotion verdicts.

Both reuse the robust objective (robust_scan), preset composition, and the OOS gate.
RESEARCH ONLY — neither writes config.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from backtesting.random_walk import _slice_precomp as _slice_window_precomp
from backtesting.regime_scope import FEATURE_WARMUP_DAYS, eligible_window_starts
from backtesting.types import BacktestScope

from . import telemetry
from .profiles import expand_run_matrix, total_simulations
from .robust_scan import _reuse_window_slices

logger = logging.getLogger(__name__)

# Fixed leverage order: scoring/momentum first (change which stocks rank high), then
# the quality tilt, the buy gate, the exit ladder, and finally breadth/turnover.
_CLUSTER_ORDER: tuple[str, ...] = (
    "active_momentum_engine",
    "active_quality_stack",
    "active_buy_gate",
    "active_exit_ladder",
    "active_breadth_turnover",
)

# Seed offset separating the disjoint-seed acceptance check (and the windowed
# validation) from the tuning run-matrix: same horizons/window counts, but the
# random windows are sampled independently of the ones the optimizer fit.
_VALIDATION_SEED_OFFSET = 10_000
_FAILED_SCORE = -1e6


def _gain(score: float | None, baseline: float) -> float | None:
    """A scan penalty is a ranking sentinel, never an observed score."""
    if score is None or _FAILED_SCORE in (score, baseline):
        return None
    return float(score - baseline) if np.isfinite([score, baseline]).all() else None


def _shifted_run_matrix(
    run_matrix: list[dict], seed_offset: int = _VALIDATION_SEED_OFFSET
) -> list[dict]:
    """Copy of run_matrix with every cell's seed offset — disjoint random windows."""
    return [{**cell, "seed": int(cell["seed"]) + seed_offset} for cell in run_matrix]


@dataclass
class StageResult:
    cluster: str
    score_before: float
    score_after: float
    accepted: bool
    # Tier 3 diagnostics: the raw gain this stage proposed, and whether it cleared the
    # noise band measured from the stages that did NOT win.
    delta: float = 0.0
    noise_band: float = 0.0
    cleared_band: bool = True
    replicated: bool | None = None
    replication_delta: float | None = None
    clearance: float | None = None

    @property
    def search_gain(self) -> float | None:
        return _gain(self.score_after, self.score_before)

    @property
    def result(self) -> str:
        if self.search_gain is None:
            return "SEARCH FAILED"
        if self.replicated is not None and self.replication_delta is None:
            return "CHECK FAILED"
        if self.accepted:
            return "✅ accepted"
        if self.replicated is False:
            return "✗ did not replicate"
        if self.replicated is True:
            return "✗ replicated, at or below floor"
        return "— kept prior" if self.clearance is None else "NOT TESTED"


@dataclass
class StagedTuneResult:
    stages: list[StageResult] = field(default_factory=list)
    final_params: np.ndarray | None = None
    final_score: float = 0.0
    baseline_score: float = 0.0
    accepted_clusters: list[str] = field(default_factory=list)
    # Tier 3: the largest gain posted by a cluster that did NOT replicate — i.e. how big
    # "nothing" measures on this substrate. A promoted cluster must clear it.
    noise_band: float = 0.0
    # Anti-ratchet: the final vector re-scored against the ORIGINAL incumbent on the
    # disjoint-seed matrix. None when the run made no change (nothing to check).
    original_score: float | None = None
    final_vs_original: float | None = None
    beats_original: bool = True
    promotion_blocked_reason: str = ""
    original_params: np.ndarray | None = None
    oc_enabled_override: bool | None = None
    scope: BacktestScope = "active_sleeve_compounding"
    regime_scope: str = "all"
    train_frac: float = 0.70
    noise_count: int = 0
    min_improve: float = 0.0
    selection_floor: float = 0.0
    joint_delta: float | None = None

    def trace_df(self):
        import pandas as pd

        rows = [
            {
                "stage": i + 1,
                "cluster": s.cluster,
                "score before": round(s.score_before, 4),
                "score after": round(s.score_after, 4),
                "Δ": s.search_gain,
                "replication Δ": s.replication_delta,
                "noise band": self.noise_band if self.noise_count else "UNMEASURED",
                "noise draws": self.noise_count,
                "clearance": s.clearance,
                "result": s.result,
            }
            for i, s in enumerate(self.stages)
        ]
        return pd.DataFrame(rows).round(4)

    @property
    def promotable(self) -> bool:
        """Discovery winner eligible for paired confirmation, not a verdict."""
        return bool(self.accepted_clusters) and self.beats_original


def _checked_score(score, label: str) -> float:
    # Only the DE proposal objective may turn an exception into a penalty.
    if not np.isfinite(score) or score <= -1e6:
        raise ValueError(f"{label}: invalid robust score (non-finite or DE penalty)")
    return float(score)


def _require_starts(data, matrix, regime_scope, label):
    """The exploratory sampler can shorten draws or include cold rows. Never here."""
    days = len(data.prices) - FEATURE_WARMUP_DAYS
    specs = {(c["horizon_days"], c["n_windows"]) for c in matrix}
    if not specs or any(h <= 0 or count <= 0 for h, count in specs):
        raise ValueError(f"{label}: empty or invalid run matrix")
    for horizon, count in sorted(specs, reverse=True):
        required = horizon + count - 1
        if days < required:
            raise ValueError(
                f"{label}: {days} warmed days; need at least {required} for "
                f"{count} distinct {horizon}d starts per seed. Load more history."
            )
        starts, _ = eligible_window_starts(data, horizon, regime_scope)
        if len(starts) < count or starts[0] < FEATURE_WARMUP_DAYS:
            raise ValueError(
                f"{label}: need {count} warmed {horizon}d starts in {regime_scope}, "
                f"found {len(starts)}"
            )


def confirmation_preflight(precomp, regime_scope="all", train_frac=0.70):
    """Check the loaded rows, not the requested days. Never move the split to fit.

    Include exactly one warm-up prefix for the frozen regime classifier. The sampler
    excludes this context, so its first possible scored row is the original split.
    """
    n = len(precomp.prices)
    split = int(n * train_frac)
    if not FEATURE_WARMUP_DAYS < split < n:
        raise ValueError(f"Insufficient warmed train/holdout history: split={split}, loaded={n}")
    matrix = _shifted_run_matrix(expand_run_matrix("standard", "mixed"))
    if len(matrix) != 18 or total_simulations(matrix) != 180:
        raise ValueError("Incomplete standard/mixed matrix: expected 18 cells and 180 windows")
    holdout = _slice_window_precomp(precomp, slice(split - FEATURE_WARMUP_DAYS, n))
    _require_starts(holdout, matrix, regime_scope, "standard/mixed terminal holdout")
    bench = precomp.benchmark_prices
    if len(bench) != n or not np.isfinite(bench).all() or np.any(bench <= 0):
        raise ValueError("Missing or invalid benchmark prices for paired validation")
    return split, holdout, matrix


def _robust_score(
    precomp,
    params,
    run_matrix,
    scope,
    regime_scope: str = "all",
    *,
    capture=None,
    oc_enabled_override: bool | None = None,
) -> float:
    from .robust_scan import run_robust_scan

    scan = run_robust_scan(
        precomp,
        params=params,
        run_matrix=run_matrix,
        scope=scope,
        regime_scope=regime_scope,
        oc_enabled_override=oc_enabled_override,
    )
    _window_keys(scan, run_matrix, len(precomp.prices), scope)
    if capture is not None:
        with telemetry.diagnostic():
            capture.extend(w for cell in scan.cells for w in cell.summary.window_results)
    return float(scan.overall_robust_score)


@_reuse_window_slices()
def run_staged_tune(
    precomp,
    clusters,
    run_matrix: list[dict],
    scope: BacktestScope = "active_sleeve_compounding",
    maxiter: int = 8,
    popsize: int = 6,
    min_improve: float = 0.0,
    progress_callback=None,
    regime_scope: str = "all",
    train_frac: float = 0.70,
    checkpoint: str | None = None,
    resume: bool = False,
    max_seconds: float | None = None,
) -> StagedTuneResult:
    """Staged discovery over the selected clusters. progress_callback(done,total,label).

    Overfit guards:
      - Tuning only sees the FIRST `train_frac` of the history; the terminal segment is
        reserved for validate_full_windowed, whose windows are therefore temporally
        disjoint from everything the optimizer touched.
      - A stage (and the final joint pass) is accepted only when it improves the robust
        score on BOTH the tuning run-matrix AND a disjoint-seed re-evaluation of the same
        matrix (different random windows, same data). With min_improve=0.0, requiring the
        improvement to replicate across two independent window draws is the noise floor —
        previously a stage was accepted on a single window set, i.e. on seed noise.

    Durability (`checkpoint` = run id under data/tune_checkpoints/):
      - State is written after every stage and after the final joint pass, plus after
        each DE generation WITHIN a stage — a standard-profile cluster can outlast a
        day on its own, so between-stage checkpoints alone would not have saved the
        39-hour run that motivated this.
      - `resume=True` restarts from the last completed stage; the in-flight stage warm
        starts from its saved best-so-far. A checkpoint from a different code revision
        or run configuration RAISES (see tuning.checkpoint) rather than silently
        resuming onto a param layout its indices no longer describe.
      - `max_seconds` bounds each stage's DE, stopping it cleanly with its checkpoint
        intact instead of requiring a kill.
    """
    import time

    from .constants import _current_params
    from .interaction_screen import _tune_subset

    # Run selected clusters in the fixed leverage order; unknowns appended at the end.
    ordered = [c for c in _CLUSTER_ORDER if c in clusters]
    ordered += [c for c in clusters if c not in _CLUSTER_ORDER]

    check_matrix = _shifted_run_matrix(run_matrix)
    # OC slots in ANY selected cluster while the exit is disabled in config:
    # force-enable it for EVERY simulation of this run — marginals (all clusters,
    # so stage gains stay comparable), replication, joint pass, anti-ratchet —
    # otherwise the active_opportunity_cost dimensions are dead and the search is
    # theater. Shipping the result still requires enabled: true in the config
    # bundle, confirmed by a challenger-config A/B vs the OC-off incumbent.
    from .constants import _get_active_indices as _gai
    from .constants import oc_force_enable_for as _oc_force

    _oc_ov = _oc_force(_gai(scope, preset="+".join(clusters))) if clusters else None
    if _oc_ov:
        logger.warning(
            "staged tune: opportunity-cost slots are tuned with the exit DISABLED in "
            "config — force-enabling the OC exit for this entire run (both arms, "
            "every tier)."
        )
    baseline = _current_params().copy()

    ckpt = None
    saved = None
    if checkpoint:
        from . import checkpoint as ckpt_mod

        identity = ckpt_mod.run_identity(
            precomp=precomp,
            run_matrix=run_matrix,
            check_matrix=check_matrix,
            clusters=ordered,
            scope=str(scope),
            regime_scope=regime_scope,
            maxiter=maxiter,
            popsize=popsize,
            max_seconds=max_seconds,
            min_improve=min_improve,
            oc_enabled_override=_oc_ov,
            train_frac=train_frac,
            baseline=baseline,
        )
        if resume:
            saved = ckpt_mod.load(checkpoint, expected_identity=identity)
        ckpt = saved or ckpt_mod.new_checkpoint(checkpoint, identity, baseline)

    # Fingerprint the full history above; only the leading segment may be scored.
    split, _, _ = confirmation_preflight(precomp, regime_scope, train_frac)
    precomp = _slice_window_precomp(precomp, slice(0, split))
    _require_starts(precomp, run_matrix, regime_scope, "discovery train")

    out = StagedTuneResult(
        final_params=baseline,
        min_improve=min_improve,
        original_params=baseline.copy(),
        oc_enabled_override=_oc_ov,
        scope=scope,
        regime_scope=regime_scope,
        train_frac=train_frac,
    )

    # The ORIGINAL incumbent is frozen for the whole run: every cluster is a marginal
    # against IT, never against an evolving vector (see the docstring's path-bias note),
    # and the anti-ratchet check at the end re-scores against it too.
    original = baseline.copy()
    marginals: dict[str, dict] = {}

    study = telemetry.current()
    control: list | None = [] if study else None
    resumed_stages = 0
    # Never use stored scores as controls, even for a stage-zero warm start or a
    # completed run. Rebuild telemetry's paired control on the same fresh scan.
    try:
        orig_score = telemetry.measure(
            "baseline", _robust_score,
            precomp, original, run_matrix, scope, regime_scope, oc_enabled_override=_oc_ov
        )
        if ckpt is None:
            _checked_score(orig_score, "original incumbent")
        baseline_check = telemetry.measure(
            "replication baseline", _robust_score,
            precomp,
            original,
            check_matrix,
            scope,
            regime_scope,
            capture=control,
            oc_enabled_override=_oc_ov,
        )
    except Exception as exc:
        if saved is None:
            raise
        raise ckpt_mod.CheckpointMismatch("checkpoint anchor re-score failed") from exc
    if ckpt is not None:
        ckpt_mod.validate_anchors(orig_score, baseline_check, saved)
    else:
        _checked_score(baseline_check, "incumbent replication")
    if saved is not None:
        ckpt_mod.validate_restore(saved, original, ordered, min_improve)
        marginals = dict(saved.marginals)
        resumed_stages = saved.stage_index
        logger.info(
            "staged tune: resuming '%s' after %d completed marginal(s) (updated %s)",
            checkpoint,
            resumed_stages,
            saved.updated_at,
        )
    if study:
        study.anchor = orig_score
    out.baseline_score = orig_score
    out.final_score = orig_score

    def _persist(
        *,
        stage_index: int,
        de_state: dict | None = None,
        joint_done: bool = False,
        final_params=None,
        final_score: float | None = None,
    ) -> None:
        if ckpt is None:
            return
        ckpt.stage_index = stage_index
        ckpt.baseline = [float(v) for v in np.asarray(original).ravel()]
        ckpt.cur_score = float(out.final_score)
        ckpt.baseline_check = float(baseline_check)
        ckpt.orig_score = float(orig_score)
        ckpt.stages = [vars(s).copy() for s in out.stages]
        ckpt.marginals = marginals
        ckpt.de_state = de_state
        ckpt.joint_done = joint_done
        ckpt.joint_delta = out.joint_delta
        # The returned winner must be persisted with joint_done, or a resume of a
        # COMPLETED run rebuilds `best` from the incumbent and the anti-ratchet
        # falsely blocks a promotion it never re-measured.
        ckpt.final_params = (
            [float(v) for v in np.asarray(final_params).ravel()]
            if final_params is not None
            else None
        )
        ckpt.final_score = float(final_score) if final_score is not None else None
        ckpt_mod.save(ckpt)

    def _replicates(params) -> tuple[bool, float]:
        """Disjoint-seed re-evaluation: does the candidate also beat the incumbent there?"""
        check = telemetry.measure(
            "replication",
            _robust_score,
            precomp,
            params,
            check_matrix,
            scope,
            regime_scope,
            oc_enabled_override=_oc_ov,
        )
        _checked_score(check, "candidate replication")
        return bool(check > baseline_check + min_improve), check

    def _stage_hooks(cluster: str):
        """(checkpoint_cb, warm-start x0) for one cluster's DE run."""
        if ckpt is None:
            return None, None
        warm = ckpt_mod.warm_start(ckpt.de_state, cluster, scope)

        def _cb(generation: int, best_x, best_fun) -> None:
            _persist(
                stage_index=ckpt.stage_index,
                de_state={
                    "cluster": cluster,
                    "generation": int(generation),
                    "best_x": [float(v) for v in np.asarray(best_x).ravel()],
                    "best_fun": float(best_fun) if best_fun is not None else float("inf"),
                },
            )

        return _cb, warm

    # ── Phase 1: marginals, every cluster against the FROZEN incumbent ────────────
    total = len(ordered)  # marginal stages; the joint pass is conditional
    done = resumed_stages
    t_stage = time.time()
    for idx, c in enumerate(ordered):
        if idx < resumed_stages:
            continue
        cb, warm = _stage_hooks(c)
        m = _tune_subset(
            precomp,
            c,
            run_matrix,
            scope,
            maxiter,
            popsize,
            baseline=original,
            regime_scope=regime_scope,
            checkpoint_cb=cb,
            x0=warm,
            max_seconds=max_seconds,
            oc_enabled_override=_oc_ov,
        )
        done += 1
        if progress_callback:
            progress_callback(done, total, f"stage: {c}")
        if m is not None:
            _checked_score(m.score, c)
            # No nonpositive gain can clear a nonnegative hurdle or enlarge
            # the noise band. Untested is distinct from a failed replication.
            if min_improve >= 0 and m.score <= orig_score:
                replicated, check = None, None
            else:
                replicated, check = _replicates(m.params)
            marginals[c] = {
                "score": float(m.score),
                "delta": float(m.score - orig_score),
                "replicated": None if replicated is None else bool(replicated),
                "check": None if check is None else float(check),
                "params": [float(v) for v in np.asarray(m.params).ravel()],
            }
        _persist(stage_index=idx + 1, de_state=None)
        logger.info(
            "staged tune: marginal %d/%d (%s) done in %.0fs", done, total, c, time.time() - t_stage
        )
        t_stage = time.time()

    # ── Tier 3: noise band from the clusters that did NOT replicate ───────────────
    # A cluster that improved the tuning windows but failed the disjoint-seed re-draw is,
    # by construction, a measured noise draw. The largest such gain is how big "nothing"
    # looks on this substrate today, so a real winner must clear it. This is the price of
    # taking a max over N clusters — without it, promoting whichever cluster happens to
    # top the list promotes noise nearly every round.
    # Keep the existing conservative selection floor even if a scan crashed. Its
    # penalty is not evidence of noise. A skipped (None) check is neither kind.
    misses = [v for v in marginals.values() if v["replicated"] is False]
    floor = max((v["delta"] for v in misses if v["delta"] > 0.0), default=0.0)
    out.selection_floor = floor + min_improve
    noise_draws = [
        v["delta"]
        for v in misses
        if _gain(v["score"], orig_score) is not None
        and _gain(v.get("check"), baseline_check) is not None
    ]
    out.noise_count = len(noise_draws)
    out.noise_band = max([0.0, *noise_draws])
    if noise_draws:
        logger.info(
            "staged tune: noise band %.4f from %d non-replicating cluster(s) %s",
            out.noise_band,
            len(noise_draws),
            [round(d, 4) for d in noise_draws],
        )
    else:
        logger.info("staged tune: noise band UNMEASURED — no valid non-replicating draws")

    for c in ordered:
        v = marginals.get(c)
        if v is None:
            continue
        cleared = v["delta"] > out.selection_floor
        accepted = bool(v["replicated"]) and cleared
        gain = _gain(v["score"], orig_score)
        out.stages.append(
            StageResult(
                cluster=c,
                score_before=orig_score,
                score_after=v["score"],
                accepted=accepted,
                delta=v["delta"],
                noise_band=out.noise_band,
                cleared_band=cleared,
                replicated=v["replicated"],
                replication_delta=_gain(v.get("check"), baseline_check),
                clearance=gain - out.selection_floor if gain is not None else None,
            )
        )
        if v["replicated"] and not cleared:
            logger.info(
                "staged tune: %s replicated but its gain %.4f did not exceed the %.4f floor",
                c,
                v["delta"],
                out.selection_floor,
            )

    out.accepted_clusters = [s.cluster for s in out.stages if s.accepted]

    # ── Phase 2: joint re-tune over the promoted clusters (captures interactions) ──
    best = original.copy()
    best_score = orig_score
    if saved is not None and saved.joint_done:
        # Only a validated, complete result can stand in for the skipped joint pass.
        assert saved.final_score is not None
        best = np.asarray(saved.final_params, dtype=float)
        best_score = saved.final_score
        out.joint_delta = saved.joint_delta
    elif len(out.accepted_clusters) == 1:
        only = marginals[out.accepted_clusters[0]]
        best = np.asarray(only["params"], dtype=float)
        best_score = only["score"]
    elif len(out.accepted_clusters) >= 2:
        joint_name = "+".join(out.accepted_clusters)
        cb, warm = _stage_hooks(joint_name)
        joint = _tune_subset(
            precomp,
            joint_name,
            run_matrix,
            scope,
            maxiter,
            popsize,
            baseline=original,
            regime_scope=regime_scope,
            checkpoint_cb=cb,
            x0=warm,
            max_seconds=max_seconds,
            oc_enabled_override=_oc_ov,
        )
        # Start from the best single marginal, so a failed joint pass never loses ground.
        top = max((marginals[c] for c in out.accepted_clusters), key=lambda v: v["score"])
        best = np.asarray(top["params"], dtype=float)
        best_score = top["score"]
        if joint is not None:
            out.joint_delta = _gain(joint.score, best_score)
        if joint is not None and _checked_score(joint.score, joint_name) > best_score + min_improve:
            joint_ok, _ = _replicates(joint.params)
            if joint_ok:
                best = joint.params.copy()
                best_score = joint.score
        if progress_callback:
            progress_callback(done + 1, total + 1, "final joint re-tune")

    # ── Anti-ratchet: the result must beat the ORIGINAL incumbent, not a re-baselined
    # one. Without this, running rounds back-to-back walks uphill on noise — each round
    # compares against a vector that was itself selected as a maximum.
    if out.accepted_clusters:
        _checked_score(best_score, "final candidate")
        candidate = [] if study else None
        final_vs_orig = telemetry.measure(
            "anti-ratchet",
            _robust_score,
            precomp,
            best,
            check_matrix,
            scope,
            regime_scope,
            capture=candidate,
            oc_enabled_override=_oc_ov,
        )
        _checked_score(final_vs_orig, "anti-ratchet replication")
        if study and control and candidate and final_vs_orig > baseline_check + min_improve:
            with telemetry.diagnostic():
                study.pairs = telemetry.matched(candidate, control)
                study.pair_label = "Train · replication seeds"
        out.original_score = baseline_check
        out.final_vs_original = final_vs_orig
        out.beats_original = bool(final_vs_orig > baseline_check + min_improve)
        if not out.beats_original:
            out.promotion_blocked_reason = (
                f"final vector scores {final_vs_orig:.4f} on the disjoint-seed matrix vs the "
                f"ORIGINAL incumbent's {baseline_check:.4f} — promoted stages did not survive "
                "re-scoring against the starting config"
            )
            logger.warning("staged tune: %s", out.promotion_blocked_reason)
            best = original.copy()
            best_score = orig_score
            out.accepted_clusters = []

    out.final_params = best
    out.final_score = best_score
    if study is not None:
        study.staged = out
    _persist(
        stage_index=len(ordered),
        de_state=None,
        joint_done=True,
        final_params=best,
        final_score=best_score,
    )
    return out


def _uniform_weight_variant(params: np.ndarray) -> np.ndarray:
    """The same candidate with slots 0-3 set equal — its weighting claim, neutralized.

    Everything else (thresholds, momentum internals, exits) is held identical, so the
    comparison isolates "is this WEIGHTING worth anything?" rather than re-testing the
    whole vector.
    """
    control = np.asarray(params, dtype=float).copy()
    control[:4] = 0.25
    return control


def _window_keys(scan, matrix, n_days, scope):
    """Verify actual draws, not just common seeds or the requested window count."""
    if scan.failed_cells or len(scan.cells) != len(matrix) or scan.scope != scope:
        raise ValueError("incomplete robust matrix")
    active = scope == "active_sleeve_compounding"
    keys = []
    for cell, spec in zip(scan.cells, matrix, strict=True):
        h, seed, count = spec["horizon_days"], spec["seed"], spec["n_windows"]
        s = cell.summary
        if (
            (cell.horizon_days, cell.seed) != (h, seed)
            or s.n_failed_windows
            or not (s.requested_windows == s.n_windows == len(s.window_results) == count)
            or len({w.start_day for w in s.window_results}) != count
        ):
            raise ValueError(f"incomplete or mismatched cell {h}d seed={seed}")
        _checked_score(s.active_robust_score if active else s.robust_score, f"{h}d seed={seed}")
        for w in s.window_results:
            if not (FEATURE_WARMUP_DAYS <= w.start_day and w.start_day + h == w.end_day <= n_days):
                raise ValueError(f"invalid or cold window {h}d seed={seed}")
            excess = w.active_excess_return if active else w.excess_return
            if excess is None or not np.isfinite(excess):
                raise ValueError(f"missing excess vs SPY {h}d seed={seed}")
            keys.append((h, seed, w.start_day, w.end_day))
    return keys


def _report(precomp, params, split, scope, override):
    from backtesting.simulator import run_backtest_report

    report = run_backtest_report(
        precomp,
        params,
        slice(FEATURE_WARMUP_DAYS, split),
        slice(split, len(precomp.prices)),
        scope=scope,
        oc_enabled_override=override,
    )
    for result in (report.train_result, report.validation_result):
        if result is None:
            raise ValueError("missing train/validation result")
        metrics = [result.total_return, result.sharpe, result.max_drawdown, result.benchmark_twr]
        if not np.isfinite(metrics).all():
            raise ValueError("missing or non-finite train/validation metrics")
        if scope == "active_sleeve_compounding" and (
            result.active_excess_return is None or not np.isfinite(result.active_excess_return)
        ):
            raise ValueError("missing active excess vs SPY")
    if not np.isfinite(report.validation_benchmark_return):
        raise ValueError("invalid validation benchmark")
    return report


@_reuse_window_slices()
def validate_full_windowed(
    precomp,
    params: np.ndarray,
    run_matrix: list[dict] | None = None,
    scope: BacktestScope = "active_sleeve_compounding",
    regime_scope: str = "all",
    holdout_start_frac: float = 0.70,
    weight_control: bool = True,
    oc_enabled_override: bool | None = None,
    *,
    original: np.ndarray | None = None,
) -> dict:
    """Authoritative paired verdict. Legacy run_matrix describes discovery only.

    Both arms run the standard/mixed matrix regardless of discovery budget. The
    contiguous OOS gate uses the same chronological split, never a regime resplit.
    Only the challenger must pass absolute gates; controls must be measurable.
    Legacy weight_control cannot waive a required comparison.
    """
    from backtesting.validator import WalkForwardValidator
    from util import BACKTEST_PARAMS as bp

    from .constants import _current_params, oc_force_enable_for
    from .robust_scan import run_robust_scan

    reasons: list[str] = []
    out: dict = dict(
        verdict="INCONCLUSIVE",
        confirmed=False,
        oos_passed=False,
        oos_reasons=reasons,
        weight_control_passed=False,
    )
    phase = "confirmation preflight"
    try:
        split, holdout, matrix = confirmation_preflight(precomp, regime_scope, holdout_start_frac)
        params = np.asarray(params, dtype=float)
        base = np.asarray(_current_params() if original is None else original, dtype=float)
        if params.ndim != 1 or params.shape != base.shape or not np.isfinite([base, params]).all():
            raise ValueError("invalid or mismatched incumbent and candidate vectors")
        # A fixed-vector comparison has no preset. Infer forced OC from changed slots;
        # staged callers supply the run-wide override even if another cluster won.
        if oc_enabled_override is None:
            oc_enabled_override = oc_force_enable_for(np.flatnonzero(params != base).tolist())
        out["oc_enabled_override"] = oc_enabled_override
        out["validation_note"] = (
            f"standard/mixed: {total_simulations(matrix)} windows per arm, "
            f"terminal holdout [{split}, {len(precomp.prices)}), regime={regime_scope}, "
            f"seeds +{_VALIDATION_SEED_OFFSET}; no training windows included."
        )
        arms = [
            ("incumbent", base, oc_enabled_override),
            ("candidate", params, oc_enabled_override),
        ]
        if not np.array_equal(params[:4], base[:4]):
            if not weight_control:
                logger.warning("Ignoring weight_control=False: changed weights require a control")
            arms.append(("control", _uniform_weight_variant(params), oc_enabled_override))
        if oc_enabled_override:
            arms.append(("deployed", base, False))

        reference = None
        for label, vector, override in arms:
            prefix = "" if label == "candidate" else label + "_"
            # Both discovery arms share the same OC environment. Do not alias
            # the separate OC-off deployment control, even for an identical vector.
            if label == "candidate" and vector.tobytes() == base.tobytes():
                for key in ("report", "scan", "robust_score", "overfit_score"):
                    out[key] = out["incumbent_" + key]
                continue
            if label != "control":
                phase = f"{label} OOS report"
                out[prefix + "report"] = telemetry.measure(
                    phase, _report, precomp, vector, split, scope, override
                )
            phase = f"{label} scan"
            scan = telemetry.measure(
                "confirmation" if label == "candidate" else label,
                run_robust_scan,
                holdout,
                params=vector,
                run_matrix=matrix,
                scope=scope,
                regime_scope=regime_scope,
                oc_enabled_override=override,
            )
            score = _checked_score(scan.overall_robust_score, label)
            keys = _window_keys(scan, matrix, len(holdout.prices), scope)
            if reference is not None and keys != reference:
                raise ValueError("window spans differ from the original incumbent")
            reference = keys
            overfit = float(scan.overfit_warning_score())
            if not 0 <= overfit <= 1:
                raise ValueError("invalid overfit score")
            out[prefix + "robust_score"] = score
            out[prefix + "overfit_score"] = overfit
            out[prefix + "scan"] = scan
        out["horizon_df"] = out["scan"].horizon_heatmap_df()
        phase = "candidate OOS gate"
        passed, failures = WalkForwardValidator().validate_report(out["report"], bp)
        out["oos_passed"] = bool(passed)
        if not passed:
            reasons.extend(failures or ["OOS gate failed"])
    except Exception as exc:
        out["scan_error"] = f"{phase} failed: {exc}"
        reasons.append(out["scan_error"])
        return out

    score = out["robust_score"]
    if np.array_equal(params, base) or score <= out["incumbent_robust_score"]:
        reasons.append("Candidate does not beat the ORIGINAL incumbent on paired robust score.")
    if out["overfit_score"] > 0.5:
        reasons.append(f"Overfit warning score {out['overfit_score']:.0%} exceeds 50%.")
    if "deployed_robust_score" in out and score <= out["deployed_robust_score"]:
        reasons.append("OC-enabled candidate does not beat the deployed OC-off incumbent.")
    control = out.get("control_robust_score")
    out["weight_control_passed"] = control is None or score > control
    out["weight_control"] = "skipped (weights unchanged)"
    if control is not None:
        relation = "beats" if score > control else "does not beat"
        out["weight_control"] = f"candidate {score:.4f} {relation} equal weights {control:.4f}"
        if score <= control:
            reasons.append(out["weight_control"])
    out["confirmed"] = not reasons
    out["verdict"] = "REJECT" if reasons else "PASS"
    return out


def confirm_staged(precomp, staged: StagedTuneResult) -> dict:
    """Carry discovery's frozen incumbent, split, regime and OC environment across tiers."""
    if staged.original_params is None or staged.final_params is None or not staged.stages:
        reason = "No completed discovery comparison."
        return dict(
            verdict="INCONCLUSIVE",
            confirmed=False,
            oos_passed=False,
            scan_error=reason,
            oos_reasons=[reason],
        )
    verdict = validate_full_windowed(
        precomp,
        staged.final_params,
        original=staged.original_params,
        scope=staged.scope,
        regime_scope=staged.regime_scope,
        holdout_start_frac=staged.train_frac,
        oc_enabled_override=staged.oc_enabled_override,
    )
    if not staged.promotable and verdict["verdict"] != "INCONCLUSIVE":
        verdict.update(confirmed=False, verdict="REJECT")
        verdict["oos_reasons"].insert(
            0, staged.promotion_blocked_reason or "No cluster cleared replication and noise checks."
        )
    if (study := telemetry.current()) is not None and "report" in verdict:
        with telemetry.diagnostic():
            from types import SimpleNamespace

            from backtesting.regime_scope import regime_labels

            # Reports already exclude warm-up. Supply aligned display metadata without
            # recomputing a second incumbent or re-warming the labels in Study.compare.
            data = SimpleNamespace(
                dates=(precomp.dates or ())[FEATURE_WARMUP_DAYS:],
                regime_labels_daily=regime_labels(precomp)[FEATURE_WARMUP_DAYS:],
            )
            study.compare(
                "Staged" if staged.promotable else "Incumbent retained",
                staged.original_params,
                staged.final_params,
                data,
                verdict["incumbent_report"],
                verdict["report"],
                None if verdict["verdict"] == "INCONCLUSIVE" else verdict["confirmed"],
                verdict["oos_reasons"],
                note=verdict["validation_note"],
            )
    return verdict
