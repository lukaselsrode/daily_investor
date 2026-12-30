"""
tuning/reports.py — Display helpers, config writer, and LLM review utilities.
"""

from __future__ import annotations

import copy
import logging

import numpy as np
import yaml

from backtesting.types import SimResult
from util import CONFIG_FILE as CONFIG_FILE
from util import RISK_LIMITS

from .constants import (
    _ARCH_FIELDS,
    _ARCH_KEYS,
    _ARCH_SLOT_OFFSET,
    _CONFIG_PATH_TO_PARAM_IDX,
    _CS_FILTER_FIELDS,
    _CS_FILTER_SLOT_OFFSET,
    _REL_VOLUME_SLOT,
    PARAM_NAMES,
    _current_params,
    archetype_cfg_from_params,
)

logger = logging.getLogger(__name__)

_LLM_ALLOWED_PARAMS = frozenset(
    [
        "score_weights",
        "metric_threshold",
        "index_pct",
        "take_profit_pct",
        "trailing_stop_pct",
        "sell_weak_value_below",
        "value_pe_weight",
        "scoring_momentum_inputs_weights",
    ]
)
_LLM_FORBIDDEN_PARAMS = frozenset(
    [
        "max_single_position_pct",
        "max_sector_pct",
        "max_order_pct_of_cash",
        "min_order_amount",
        "min_liquidity_volume",
        "allow_whole_share_fallback",
        "max_whole_share_buys_per_run",
        "max_whole_share_allocation_multiplier",
        "stop_loss_pct",
        "weekly_investment",
    ]
)


# Tuned slots whose YAML values are integers (counts / day-counts); every other
# tail slot writes as a 4-decimal float. Kept in sync with the int coercions the
# simulator applies via the *_cfg_from_params extractors in constants.py.
_INT_CONFIG_PATHS = frozenset(
    {
        "risk.max_buys_per_rebalance",
        "candidate_selection.max_candidates",
        "exit_decision.opportunity_cost.stall_max_days",
        "backtest.rebalance_frequency_days",
        "backtest.cooldown_days_after_sell",
        "backtest.cooldown_days_after_stopout",
    }
)


def _set_config_path(cfg: dict, path: str, value) -> None:
    """Write `value` at a dotted config path, creating intermediate dicts."""
    parts = path.split(".")
    node = cfg
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def apply_config_params(params: np.ndarray, *, evidence=None, precomp=None,
                        calibration=(), enable_oc=False, scope="overall_strategy") -> None:
    """Only the promotion boundary can publish a rendered candidate."""
    from .promotion import promote

    promote(params, precomp, evidence, calibration=calibration, enable_oc=enable_oc, scope=scope)


def render_config_params(params: np.ndarray, source: str) -> str:
    """Build the exact YAML for evaluation without changing any file."""
    cfg = yaml.safe_load(source)

    # Score-weight normalization is GATE-EQUIVALENT without rescaling any threshold:
    # the simulator itself normalizes the four score weights before composing the
    # score (simulator._regime_tilted_weights divides by sum(raw_sw)) and likewise
    # normalizes the momentum sub-weights (_momentum_score_multifactor_vec), so the
    # composite the optimizer validated was ALREADY on the normalized-weight scale.
    # Thresholds compared against scores therefore write UNSCALED:
    #   - metric_threshold (slot 5) gates that normalized composite;
    #   - hard_exit_score_below + the DAE review floors (slots 50-53) gate the
    #     normalized composite / the unweighted quality / the normalized momentum
    #     factor scores;
    #   - archetype harvest/trim thresholds (and the opportunity-cost slots) compare
    #     against position P/L fractions and day counts, not scores.
    # None are on a raw-weight-sum scale, so none get rescaled here. Covered by
    # tests/test_tuning_fixes.py::test_score_weight_normalization_is_gate_equivalent.
    raw_sw = params[:4]
    sw = raw_sw / max(raw_sw.sum(), 1e-9)

    min_idx = RISK_LIMITS["min_index_pct"]
    cfg["index_pct"] = round(max(float(params[4]), min_idx), 4)
    cfg["metric_threshold"] = round(float(params[5]), 4)

    cfg.setdefault("score_weights", {})
    cfg["score_weights"]["value"] = round(float(sw[0]), 4)
    cfg["score_weights"]["quality"] = round(float(sw[1]), 4)
    cfg["score_weights"]["income"] = round(float(sw[2]), 4)
    cfg["score_weights"]["momentum"] = round(float(sw[3]), 4)

    cfg.setdefault("sell_rules", {})
    cfg["sell_rules"]["take_profit_pct"] = round(float(params[6]), 4)
    cfg["sell_rules"]["sell_weak_value_below"] = round(float(params[7]), 4)
    cfg["sell_rules"]["trailing_stop_pct"] = round(float(params[8]), 4)

    sc = cfg.setdefault("scoring", {})
    factors = sc.setdefault("factors", {}).setdefault("value", {})
    factors["pe_weight"] = round(float(params[9]), 4)
    factors["pb_weight"] = round(float(1.0 - params[9]), 4)

    # The momentum weight group normalizes as a WHOLE — including the appended
    # rel_volume slot when present (the simulator normalizes over all 7 together;
    # normalizing only the first 6 here would rescale them relative to rel_volume
    # and persist a different blend than the one the optimizer validated).
    mom_raw = np.abs(params[10:16])
    rel_raw = abs(float(params[_REL_VOLUME_SLOT])) if len(params) > _REL_VOLUME_SLOT else None
    mom_total = max(float(mom_raw.sum()) + (rel_raw or 0.0), 1e-9)
    mom_norm = mom_raw / mom_total
    mom_keys = ["rs_3m", "rs_6m", "risk_adj_3m", "trend_structure", "return_1m", "return_5d"]
    mi_w = sc.setdefault("momentum_inputs", {}).setdefault("weights", {})
    for k, v in zip(mom_keys, mom_norm):
        mi_w[k] = round(float(v), 4)
    if rel_raw is not None:
        mi_w["rel_volume"] = round(rel_raw / mom_total, 4)

    # Tail slots (16+) are written GENERICALLY off the canonical slot↔config-path
    # mapping, so EVERY tuned slot a preset can unfreeze (candidate filters 40-42,
    # sizing 43-45, regime/scoring blends 46-49, DAE exit floors 50-53,
    # opportunity-cost 54-56, rebalance/cooldowns 57-59, and any future group)
    # round-trips into config. The previous hand-written per-path writer silently
    # dropped most of these, so `auto-tune-preset --apply` validated one vector and
    # persisted another (live reverted to the untuned values). Archetype slots are
    # excluded here — they need the harvest>=trim sanity + bool/int coercion from
    # archetype_cfg_from_params, handled below.
    for _path, _idx in sorted(_CONFIG_PATH_TO_PARAM_IDX.items(), key=lambda kv: kv[1]):
        if _idx < _ARCH_SLOT_OFFSET or _idx >= len(params):
            continue  # base slots 0-15 handled above (normalization special cases)
        if _path.startswith("archetype_management."):
            continue
        if _path.startswith("etf_allocation."):
            continue  # ETF sleeve config is written ONLY by apply_etf_allocation_params
        if _path == "scoring.momentum_inputs.weights.rel_volume":
            continue  # written above, normalized with the 7-way momentum weight group
        _v = float(params[_idx])
        if _path in _INT_CONFIG_PATHS:
            _iv = max(0, round(_v))
            if _path == "backtest.rebalance_frequency_days":
                _iv = max(1, _iv)  # cadence >= 1 day (mirrors rebalance_cfg_from_params)
            _set_config_path(cfg, _path, _iv)
        else:
            _set_config_path(cfg, _path, round(_v, 4))

    # Archetype lifecycle slots — persist when the vector includes them (previously
    # dropped, so a tuned active_archetype_lifecycle run never reached config). Reuse the
    # canonical extractor so booleans become real bools, minimum_hold_days rounds to int,
    # and the harvest>=trim sanity is applied; untuned per-archetype keys are preserved.
    if len(params) > _ARCH_SLOT_OFFSET:
        _arch_cfg = archetype_cfg_from_params(params)
        _am = cfg.setdefault("archetype_management", {})
        for _label, _entry in _arch_cfg.items():
            if _label == "enabled" or not isinstance(_entry, dict):
                continue
            _dst = _am.setdefault(_label, {})
            for _k, _val in _entry.items():
                if _k == "minimum_hold_days":
                    _dst[_k] = int(_val)
                elif isinstance(_val, bool):
                    _dst[_k] = _val
                elif isinstance(_val, float):
                    _dst[_k] = round(_val, 4)
                else:
                    _dst[_k] = _val

    return yaml.safe_dump(cfg, default_flow_style=False, sort_keys=False)


def apply_etf_allocation_params(params: np.ndarray, provenance: dict | None = None,
                                *, evidence=None, precomp=None) -> None:
    from .promotion import promote

    promote(params, precomp, evidence, etf=True, provenance=provenance)


def render_etf_allocation_params(params: np.ndarray, source: str, provenance: dict | None = None) -> str:
    """Render ONLY the etf_allocation section from the tuned vector's ETF slots.

    Surgical block replacement: the rest of config.yaml (including all comments and the
    active-stock parameters) is left byte-for-byte untouched. Sets enabled:true,
    mode:regime_weights, and the per-regime bucket weights from the slots; preserves
    universe / constraints / buckets / default_weights. A provenance comment recording
    the candidate id, gate results, and current-vs-proposed weights is prepended.
    """
    from .constants import etf_alloc_params_from_params

    slot_p = etf_alloc_params_from_params(params)
    if slot_p is None:
        raise ValueError("vector lacks ETF slots — cannot write etf_allocation")

    full = yaml.safe_load(source)
    base = dict(full.get("etf_allocation", {}) or {})

    # Missing buckets reload with nonzero defaults in _current_params. Preserve zeros.
    regime_weights: dict[str, dict[str, float]] = {}
    for _r, _bw in slot_p["regime_weights"].items():
        regime_weights[_r] = {_b: round(float(_w), 4) for _b, _w in _bw.items()}
    base["enabled"] = True
    base["mode"] = "regime_weights"
    base["regime_weights"] = regime_weights

    # Serialize just the etf_allocation sub-tree and replace the existing block.
    block_body = yaml.safe_dump({"etf_allocation": base}, default_flow_style=False, sort_keys=False)
    prov_lines = ["# ── etf_allocation written by tune-etf-allocation ──"]
    for k, v in (provenance or {}).items():
        prov_lines.extend(f"#   {line}" for line in f"{k}: {v}".splitlines())
    new_block = "\n".join(prov_lines) + "\n" + block_body

    lines = source.splitlines(keepends=True)
    start = end = None
    for i, ln in enumerate(lines):
        if ln.startswith("etf_allocation:"):
            start = i
            # absorb an immediately-preceding comment header block
            while start > 0 and lines[start - 1].lstrip().startswith("#"):
                start -= 1
            # find the next top-level key (column-0, non-comment, non-blank)
            for j in range(i + 1, len(lines)):
                s = lines[j]
                if s.strip() and not s.startswith((" ", "\t", "#")):
                    end = j
                    break
            if end is None:
                end = len(lines)
            break
    if start is None:
        # No existing block (shouldn't happen) — append at EOF.
        lines.append("\n" + new_block)
    else:
        lines[start:end] = [new_block if new_block.endswith("\n") else new_block + "\n"]
    return "".join(lines)


def _diff_table(
    best_params: np.ndarray,
    label: str = "",
    sharpe_ref: SimResult | None = None,
    calmar_ref: SimResult | None = None,
    sharpe_params: np.ndarray | None = None,
    calmar_params: np.ndarray | None = None,
) -> None:
    cur = _current_params()
    raw_sw = best_params[:4]
    norm_sw = raw_sw / max(raw_sw.sum(), 1e-9)
    cur_sw_norm = cur[:4] / max(cur[:4].sum(), 1e-9)

    cur_mom_raw = np.abs(cur[10:16])
    cur_mom_norm = cur_mom_raw / max(cur_mom_raw.sum(), 1e-9)
    mom_raw = np.abs(best_params[10:16])
    mom_norm = mom_raw / max(mom_raw.sum(), 1e-9)

    header = f"PROPOSED SETTINGS ({label})" if label else "SUGGESTED CONFIG"
    print(f"\n{'=' * 64}")
    print(header)
    print("=" * 64)

    if sharpe_ref:
        print(
            f"  Sharpe run:  return {sharpe_ref.total_return:+.1%}  "
            f"Sharpe {sharpe_ref.sharpe:+.3f}  opens {sharpe_ref.trades_made:,}"
        )
    if calmar_ref:
        print(
            f"  Calmar run:  return {calmar_ref.total_return:+.1%}  "
            f"Calmar {calmar_ref.calmar:+.3f}  opens {calmar_ref.trades_made:,}"
        )
    print()

    mom_keys = ["rs_3m", "rs_6m", "risk_adj_3m", "trend_structure", "return_1m"]
    rows = [
        ("score_weights.value", cur_sw_norm[0], norm_sw[0]),
        ("score_weights.quality", cur_sw_norm[1], norm_sw[1]),
        ("score_weights.income", cur_sw_norm[2], norm_sw[2]),
        ("score_weights.momentum", cur_sw_norm[3], norm_sw[3]),
        ("index_pct", cur[4], best_params[4]),
        ("metric_threshold", cur[5], best_params[5]),
        ("sell_rules.take_profit", cur[6], best_params[6]),
        ("sell_rules.sell_weak", cur[7], best_params[7]),
        ("sell_rules.trailing_stop", cur[8], best_params[8]),
        ("scoring.value_pe_weight", cur[9], best_params[9]),
        ("scoring.momentum_inputs.weights.rs_3m", cur_mom_norm[0], mom_norm[0]),
        ("scoring.momentum_inputs.weights.rs_6m", cur_mom_norm[1], mom_norm[1]),
        ("scoring.momentum_inputs.weights.risk_adj_3m", cur_mom_norm[2], mom_norm[2]),
        ("scoring.momentum_inputs.weights.trend", cur_mom_norm[3], mom_norm[3]),
        ("scoring.momentum_inputs.weights.return_1m", cur_mom_norm[4], mom_norm[4]),
    ]
    # peer-2 add-on slots (raw values; rel_volume renormalizes with the momentum
    # group at write time).
    if len(best_params) > _REL_VOLUME_SLOT and len(cur) > _REL_VOLUME_SLOT:
        rows.append(
            (
                "scoring.momentum_inputs.weights.rel_volume",
                cur[_REL_VOLUME_SLOT],
                best_params[_REL_VOLUME_SLOT],
            )
        )
    _vb_slot = _REL_VOLUME_SLOT + 1
    if len(best_params) > _vb_slot and len(cur) > _vb_slot:
        rows.append(
            (
                "scoring.factors.value.benchmark_blend",
                cur[_vb_slot],
                best_params[_vb_slot],
            )
        )

    # Append archetype lifecycle rows when the params vector includes them.
    if len(best_params) > _ARCH_SLOT_OFFSET and len(cur) > _ARCH_SLOT_OFFSET:
        for _ai, _alabel in enumerate(_ARCH_KEYS):
            for _fi, (_field, _, _) in enumerate(_ARCH_FIELDS):
                _idx = _ARCH_SLOT_OFFSET + _ai * len(_ARCH_FIELDS) + _fi
                if _idx >= len(best_params):
                    continue
                rows.append(
                    (
                        f"archetype_management.{_alabel}.{_field}",
                        float(cur[_idx]),
                        float(best_params[_idx]),
                    )
                )

    # Append candidate-filter rows when the params vector includes them (slots 40-42).
    if len(best_params) > _CS_FILTER_SLOT_OFFSET and len(cur) > _CS_FILTER_SLOT_OFFSET:
        for _i, (_, _cs_field, _) in enumerate(_CS_FILTER_FIELDS):
            _idx = _CS_FILTER_SLOT_OFFSET + _i
            if _idx >= len(best_params):
                continue
            rows.append(
                (f"candidate_selection.{_cs_field}", float(cur[_idx]), float(best_params[_idx]))
            )

    print("Settings changing by more than 1%  ·  Current → Proposed")
    print("-" * 64)
    any_change = False
    for lbl, old, new in rows:
        rel = abs(new - old) / max(abs(old), 1e-9)
        if rel > 0.01:
            arrow = "▲" if new > old else "▼"
            print(f"  {lbl:<42}  {old:+.4f}  →  {new:+.4f}  {arrow}")
            any_change = True
    if not any_change:
        print("  (no meaningful changes)")

    if sharpe_params is not None and calmar_params is not None:
        print("\nStability: absolute difference between Sharpe and Calmar settings")
        print("-" * 64)
        for i, name in enumerate(PARAM_NAMES):
            spread = abs(float(sharpe_params[i]) - float(calmar_params[i]))
            if spread > 0.05:
                print(f"  {name:<36}  spread={spread:.4f}  ⚠ unstable")

    print("\nConfiguration excerpt (values only, not a write confirmation)")
    print("-" * 64)
    print("score_weights:")
    for key, val in zip(["value", "quality", "income", "momentum"], norm_sw):
        print(f"  {key}: {val:.4f}")
    print(f"index_pct: {best_params[4]:.4f}")
    print(f"metric_threshold: {best_params[5]:.4f}")
    print("sell_rules:")
    print(f"  take_profit_pct: {best_params[6]:.4f}")
    print(f"  sell_weak_value_below: {best_params[7]:.4f}")
    print(f"  trailing_stop_pct: {best_params[8]:.4f}")
    print("scoring:")
    print(f"  value_pe_weight: {best_params[9]:.4f}")
    print(f"  value_pb_weight: {1.0 - best_params[9]:.4f}")
    print("scoring.momentum_inputs:")
    print("  weights:")
    for k, v in zip(mom_keys, mom_norm):
        print(f"    {k}: {v:.4f}")

    if len(best_params) > _ARCH_SLOT_OFFSET:
        print("archetype_management:")
        for _ai, _alabel in enumerate(_ARCH_KEYS):
            entry_lines = []
            for _fi, (_field, _, _) in enumerate(_ARCH_FIELDS):
                _idx = _ARCH_SLOT_OFFSET + _ai * len(_ARCH_FIELDS) + _fi
                if _idx >= len(best_params):
                    continue
                _v = float(best_params[_idx])
                if _field == "minimum_hold_days":
                    entry_lines.append(f"    {_field}: {round(_v)}")
                else:
                    entry_lines.append(f"    {_field}: {_v:.4f}")
            if entry_lines:
                print(f"  {_alabel}:")
                for line in entry_lines:
                    print(line)
    print("=" * 64)


def staged_lines(staged, *, compact=False):
    """The same score evidence for plain output and the scrollable Reliability view."""

    def signed(value):
        return "—" if value is None else f"{value:+.4f}"

    yield "Staged score gains vs frozen incumbent (not returns)"
    if staged.noise_count:
        yield f"Noise band: {staged.noise_band:.4f} · measured n={staged.noise_count} (max non-replicating gain)"
    else:
        yield "Noise band: UNMEASURED · promotion blocked (no noise draws)"
    if staged.selection_floor > staged.noise_band + staged.min_improve:
        yield "Failed checks raised the selection floor, not the noise band."
    yield (
        f"Clearance = search − {staged.selection_floor:.4f} floor "
        f"(incl. min_improve {staged.min_improve:.4f})"
    )
    for i, stage in enumerate(staged.stages, 1):
        scores = ""
        if not compact and stage.search_gain is not None:
            scores = f"  {stage.score_before:.4f} → {stage.score_after:.4f}"
        yield f"{i}. {stage.cluster}{scores} · {stage.result}"
        replication = "NOT TESTED" if stage.replicated is None else signed(stage.replication_delta)
        yield (
            f"  Search {signed(stage.search_gain)}  Replication {replication}  "
            f"Clearance {signed(stage.clearance)}"
        )
    joint = signed(staged.joint_delta) if staged.joint_delta is not None else "UNMEASURED"
    yield f"Joint search Δ vs best marginal: {joint}"


def print_config_diff(best_params: np.ndarray, best_result: SimResult) -> None:
    """Display diff for a single-objective tune run."""
    print(f"\n{'=' * 64}")
    print("TUNER RESULTS")
    print("=" * 64)
    print(
        f"  Sharpe:      {best_result.sharpe:+.3f}\n"
        f"  Calmar:      {best_result.calmar:+.3f}\n"
        f"  Total return:{best_result.total_return:+.1%}\n"
        f"  Max drawdown:{best_result.max_drawdown:.1%}\n"
        f"  New positions: {best_result.trades_made:,}\n"
    )
    _diff_table(best_params)


def build_llm_review_payload(
    candidates: list[dict],
    mode: str,
    universe_selection: str,
    benchmark_symbol: str,
    validation_cfg: dict,
) -> dict:
    safe_candidates = []
    for c in candidates:
        safe = {
            "candidate_id": c.get("candidate_id", ""),
            "alpha_params": {
                k: v for k, v in c.get("alpha_params", {}).items() if k in _LLM_ALLOWED_PARAMS
            },
            "train": {
                "total_return": c.get("train_return"),
                "sharpe": c.get("train_sharpe"),
                "calmar": c.get("train_calmar"),
                "max_drawdown": c.get("train_max_drawdown"),
                "trades": c.get("train_trades"),
                "avg_positions": c.get("train_avg_positions"),
                "max_positions": c.get("train_max_positions"),
                "avg_cash_pct": c.get("train_avg_cash_pct"),
                "turnover": c.get("train_turnover"),
                "friction_cost": c.get("train_friction_cost"),
            },
            "validation": {
                "total_return": c.get("val_return"),
                "sharpe": c.get("val_sharpe"),
                "max_drawdown": c.get("val_max_drawdown"),
            },
            "benchmark": {
                "symbol": benchmark_symbol,
                "total_return": c.get("bench_return"),
                "sharpe": c.get("bench_sharpe"),
                "max_drawdown": c.get("bench_max_drawdown"),
            },
            "excess_return": c.get("excess_return"),
            "lookahead_bias_level": c.get("lookahead_bias_level"),
            "notes": c.get("notes", []),
        }
        safe_candidates.append(safe)

    return {
        "task": "review_auto_tune_candidates",
        "mode": mode,
        "universe_selection": universe_selection,
        "n_candidates": len(safe_candidates),
        "validation_gates": {
            "min_validation_excess_return": validation_cfg.get("min_validation_excess_return"),
            "max_validation_drawdown": validation_cfg.get("max_validation_drawdown"),
            "min_validation_sharpe": validation_cfg.get("min_validation_sharpe"),
        },
        "candidates": safe_candidates,
        "instructions": (
            "You are reviewing parameter optimization candidates for a core-satellite "
            "investment strategy. Recommend the best candidate or propose minor adjustments "
            "to alpha parameters only. Safety parameters are off-limits. "
            "Respond with valid JSON matching the specified schema exactly."
        ),
    }


def request_llm_tune_review(payload: dict) -> dict:
    import json
    import os

    try:
        import anthropic
    except ImportError as exc:
        raise RuntimeError("anthropic package required. Install: pip install anthropic") from exc

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set in environment")

    from util import BACKTEST_PARAMS

    model = BACKTEST_PARAMS.get("llm_review_model", "claude-sonnet-4-6")

    schema = (
        '{"recommended_candidate_id": "candidate_N", '
        '"apply_candidate_as_is": true, '
        '"proposed_adjustments": {}, '
        '"rationale": "...", '
        '"risk_warnings": [], '
        '"confidence": 0.0}'
    )

    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model=model,
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": (
                    f"{payload['instructions']}\n\n"
                    f"Candidate data (JSON):\n{json.dumps(payload, indent=2)}\n\n"
                    f"Respond with valid JSON matching this schema:\n{schema}"
                ),
            }
        ],
    )

    block = message.content[0]
    raw = block.text.strip() if hasattr(block, "text") else ""
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"LLM returned invalid JSON: {e}\nRaw: {raw[:500]}") from e


def validate_llm_review_response(
    response: dict,
    candidates: list[dict],
) -> tuple[bool, list[str]]:
    errors: list[str] = []

    required = [
        "recommended_candidate_id",
        "apply_candidate_as_is",
        "proposed_adjustments",
        "rationale",
        "risk_warnings",
        "confidence",
    ]
    for key in required:
        if key not in response:
            errors.append(f"Missing required key: {key}")

    if errors:
        return False, errors

    candidate_ids = {c.get("candidate_id") for c in candidates}
    rec_id = response.get("recommended_candidate_id")
    if rec_id not in candidate_ids:
        errors.append(f"recommended_candidate_id '{rec_id}' not in candidate list")

    adjustments = response.get("proposed_adjustments", {})
    if not isinstance(adjustments, dict):
        errors.append("proposed_adjustments must be a dict")
    else:
        for k in adjustments:
            if k in _LLM_FORBIDDEN_PARAMS:
                errors.append(f"LLM proposed forbidden safety param: {k}")
            elif k not in _LLM_ALLOWED_PARAMS:
                errors.append(f"LLM proposed unknown param: {k}")

    conf = response.get("confidence", -1)
    if not isinstance(conf, (int, float)) or not (0.0 <= conf <= 1.0):
        errors.append(f"confidence must be float in [0, 1], got {conf!r}")

    return len(errors) == 0, errors


def merge_llm_recommendation_with_config(
    base_config: dict,
    llm_response: dict,
) -> dict:
    cfg = copy.deepcopy(base_config)
    adjustments = llm_response.get("proposed_adjustments", {})

    for key, value in adjustments.items():
        if key in _LLM_FORBIDDEN_PARAMS:
            logger.warning("LLM merge: skipping forbidden param %s", key)
            continue
        if key == "score_weights" and isinstance(value, dict):
            cfg.setdefault("score_weights", {}).update(
                {k: round(float(v), 4) for k, v in value.items()}
            )
        elif key == "scoring_momentum_inputs_weights" and isinstance(value, dict):
            cfg.setdefault("scoring", {}).setdefault("momentum_inputs", {}).setdefault(
                "weights", {}
            ).update({k: round(float(v), 4) for k, v in value.items()})
        elif key == "value_pe_weight":
            cfg.setdefault("scoring", {})["value_pe_weight"] = round(float(value), 4)
            cfg["scoring"]["value_pb_weight"] = round(1.0 - float(value), 4)
        elif key in ("take_profit_pct", "trailing_stop_pct", "sell_weak_value_below"):
            cfg.setdefault("sell_rules", {})[key] = round(float(value), 4)
        elif key in ("metric_threshold", "index_pct"):
            cfg[key] = round(float(value), 4)

    return cfg
