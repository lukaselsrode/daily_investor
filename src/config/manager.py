"""
config/manager.py — ConfigManager: typed, singleton config access.

Usage:
    from config import ConfigManager
    cfg = ConfigManager.get()
    print(cfg.risk.max_single_position_pct)
    print(cfg.sell_rules.trailing_stop_pct)

For tests, use from_dict() to avoid touching the filesystem:
    cfg = ConfigManager.from_dict({"metric_threshold": 0.75, ...})

All section properties are cached after first access.
"""

from __future__ import annotations

from dataclasses import fields
from functools import cached_property
from typing import Any, ClassVar

import yaml

from .schema import (
    AnalystConfig,
    ArchetypeEntryConfig,
    ArchetypeManagementConfig,
    BacktestConfig,
    ConcentrationLimitsConfig,
    EtfRiskConfig,
    HarvestConfig,
    MomentumInputsConfig,
    MomentumInputsPenaltiesConfig,
    MomentumInputsWeightsConfig,
    MomentumWarmupConfig,
    PeerBlendConfig,
    PeerStandardizationConfig,
    QualityChecklistConfig,
    RegimeConfig,
    RegimeDefensiveConfig,
    RegimeNeutralConfig,
    ReliabilityConfig,
    ResearchConfig,
    RiskConfig,
    ScoreWeightsConfig,
    ScoringConfig,
    SellRulesConfig,
    SocialNewsConfig,
    StabilityConfig,
    TuningConfig,
    ValuationGuardrailsConfig,
    from_mapping,
)


class ConfigManager:
    """
    Singleton config accessor.

    Load once at startup; expose all YAML sections as typed, immutable
    dataclass instances. Callers never parse YAML directly.
    """

    _instance: ClassVar[ConfigManager | None] = None

    def __init__(
        self,
        config_path: str | None = None,
        _data: dict | None = None,
    ) -> None:
        self._raw: dict[str, Any]
        if _data is not None:
            self._raw = _data
        else:
            if config_path is None:
                # The SAME file every other consumer uses (util, tuning, the
                # backtest loaders): core.paths.CONFIG_FILE honors the
                # DAILY_INVESTOR_CONFIG override. Hardcoding cfg/config.yaml
                # here gave challenger-YAML runs incumbent regime labels while
                # every other knob followed the challenger (split-brain).
                from core.paths import CONFIG_FILE

                config_path = CONFIG_FILE
            with open(config_path) as f:
                self._raw = yaml.safe_load(f) or {}

        self._warn_deprecated()

    # ── Deprecation warnings ─────────────────────────────────────────────────

    def _warn_deprecated(self) -> None:
        if "bear_market" in self._raw:
            import warnings

            warnings.warn(
                "Config key 'bear_market' is deprecated — use 'regime' instead. "
                "The bear_market section is ignored.",
                DeprecationWarning,
                stacklevel=3,
            )
        self._validate_exit_thresholds()

    def _validate_exit_thresholds(self) -> None:
        """Emit warnings for any exit-threshold ordering violations at load time."""
        from .validation import warn_if_invalid

        mt = float(self._raw.get("metric_threshold", 0.75))
        sw = float(self._raw.get("sell_rules", {}).get("sell_weak_value_below", 0.45))
        ed = self._raw.get("exit_decision", {})
        hard = float(ed.get("hard_exit_score_below", 0.20))
        rev = float(ed.get("review_score_below", 0.45))

        if "trim_score_below" in ed:
            trim = float(ed["trim_score_below"])
        else:
            delta = float(ed.get("trim_score_delta_threshold", -0.15))
            trim = mt * (1.0 + delta)

        warn_if_invalid(
            metric_threshold=mt,
            sell_weak_value_below=sw,
            trim_score_below=trim,
            hard_exit_score_below=hard,
            review_score_below=rev,
        )

    # ── Singleton lifecycle ───────────────────────────────────────────────────

    @classmethod
    def get(cls, *, reload: bool = False) -> ConfigManager:
        """Return the singleton, creating it from disk on first call."""
        if cls._instance is None or reload:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def from_dict(cls, data: dict) -> ConfigManager:
        """Create a ConfigManager from a plain dict — for testing."""
        return cls(_data=data)

    @classmethod
    def _reset(cls) -> None:
        """Clear singleton — test teardown only."""
        cls._instance = None

    # ── Scalar top-level values ───────────────────────────────────────────────

    @cached_property
    def etfs(self) -> list[str]:
        return list(self._raw.get("etfs", ["SPY", "VOO", "VTI", "QQQ", "SCHD"]))

    @cached_property
    def index_pct(self) -> float:
        return float(self._raw.get("index_pct", 0.70))

    @cached_property
    def metric_threshold(self) -> float:
        return float(self._raw.get("metric_threshold", 0.75))

    @cached_property
    def weekly_investment(self) -> float:
        return float(self._raw.get("weekly_investment", 400))

    @cached_property
    def auto_approve(self) -> bool:
        return bool(self._raw.get("auto_approve", False))

    @cached_property
    def use_sentiment_analysis(self) -> bool:
        return bool(self._raw.get("use_sentiment_analysis", False))

    @cached_property
    def confidence_threshold(self) -> float:
        return float(self._raw.get("confidence_threshold", 65))

    @cached_property
    def sell_sentiment_override_confidence(self) -> float:
        return float(self._raw.get("sell_sentiment_override_confidence", 85))

    @cached_property
    def max_iterations(self) -> int:
        return int(self._raw.get("max_iterations", 10))

    @cached_property
    def dividend_threshold(self) -> float:
        return float(self._raw.get("dividend_threshold", 0.03))

    @cached_property
    def selloff_threshold(self) -> float:
        return float(self._raw.get("selloff_threshold", 30))

    @cached_property
    def ignore_negative_pe(self) -> bool:
        return bool(self._raw.get("ignore_negative_pe", True))

    @cached_property
    def ignore_negative_pb(self) -> bool:
        return bool(self._raw.get("ignore_negative_pb", False))

    # ── Section properties ────────────────────────────────────────────────────

    @cached_property
    def risk(self) -> RiskConfig:
        return from_mapping(RiskConfig, self._raw.get("risk", {}))

    @cached_property
    def sell_rules(self) -> SellRulesConfig:
        return from_mapping(SellRulesConfig, self._raw.get("sell_rules", {}))

    @cached_property
    def score_weights(self) -> ScoreWeightsConfig:
        cfg = from_mapping(ScoreWeightsConfig, self._raw.get("score_weights", {}))
        if not cfg.is_valid:
            import warnings

            warnings.warn(
                f"score_weights sum to {cfg.value + cfg.quality + cfg.income + cfg.momentum:.3f}"
                " — should be 1.0",
                stacklevel=2,
            )
        return cfg

    @cached_property
    def valuation_guardrails(self) -> ValuationGuardrailsConfig:
        return from_mapping(ValuationGuardrailsConfig, self._raw.get("valuation_guardrails", {}))

    @cached_property
    def scoring(self) -> ScoringConfig:
        """Unified scoring config parsed from the raw ``scoring:`` YAML section.

        ``factors`` keeps its field defaults — per-factor parsing lives in
        util.SCORING_PARAMS["factors"].
        """
        sc = self._raw.get("scoring", {})
        ps = sc.get("peer_standardization", {})
        mi = sc.get("momentum_inputs", {})
        return from_mapping(
            ScoringConfig,
            sc,
            peer_standardization=from_mapping(
                PeerStandardizationConfig,
                ps,
                blend=from_mapping(PeerBlendConfig, ps.get("blend", {})),
            ),
            momentum_inputs=from_mapping(
                MomentumInputsConfig,
                mi,
                weights=from_mapping(MomentumInputsWeightsConfig, mi.get("weights", {})),
                penalties=from_mapping(MomentumInputsPenaltiesConfig, mi.get("penalties", {})),
            ),
            momentum_warmup=from_mapping(MomentumWarmupConfig, sc.get("momentum_warmup", {})),
            quality_checklist=from_mapping(QualityChecklistConfig, sc.get("quality_checklist", {})),
        )

    @cached_property
    def analyst(self) -> AnalystConfig:
        return from_mapping(AnalystConfig, self._raw.get("analyst_ratings", {}))

    @cached_property
    def regime(self) -> RegimeConfig:
        rg = self._raw.get("regime", {})
        # An absent override means "no override" (None), not the dataclass default.
        no_override = {"index_pct_override": None, "max_buys_override": None}
        return from_mapping(
            RegimeConfig,
            rg,
            defensive=from_mapping(
                RegimeDefensiveConfig, {**no_override, **rg.get("defensive", {})}
            ),
            neutral=from_mapping(RegimeNeutralConfig, rg.get("neutral", {})),
        )

    @cached_property
    def harvest(self) -> HarvestConfig:
        return from_mapping(HarvestConfig, self._raw.get("harvest", {}))

    @cached_property
    def etf_risk(self) -> EtfRiskConfig:
        return from_mapping(EtfRiskConfig, self._raw.get("etf_risk", {}))

    @cached_property
    def backtest(self) -> BacktestConfig:
        return from_mapping(BacktestConfig, self._raw.get("backtest", {}))

    @cached_property
    def tuning(self) -> TuningConfig:
        return from_mapping(TuningConfig, self._raw.get("tuning", {}))

    @cached_property
    def reliability(self) -> ReliabilityConfig:
        return from_mapping(ReliabilityConfig, self._raw.get("reliability", {}))

    @cached_property
    def social_news(self) -> SocialNewsConfig:
        return SocialNewsConfig.from_config(self._raw)

    @cached_property
    def stability(self) -> StabilityConfig:
        return from_mapping(StabilityConfig, self._raw.get("stability", {}))

    @cached_property
    def research(self) -> ResearchConfig:
        return from_mapping(ResearchConfig, self._raw.get("research", {}))

    @cached_property
    def archetype_management(self) -> ArchetypeManagementConfig:
        am = self._raw.get("archetype_management", {})
        # Only the exit-policy keys are typed here; the behavioural controls
        # (enabled, score_multiplier, ...) are read from the raw dict by their consumers.
        exit_keys = [f.name for f in fields(ArchetypeEntryConfig)][:6]
        entries = {}
        for name in [f.name for f in fields(ArchetypeManagementConfig)][1:]:
            sub = am.get(name, {}) or {}
            entries[name] = from_mapping(
                ArchetypeEntryConfig, {k: sub[k] for k in exit_keys if k in sub}
            )
        return from_mapping(ArchetypeManagementConfig, am, **entries)

    @cached_property
    def concentration_limits(self) -> ConcentrationLimitsConfig:
        return from_mapping(ConcentrationLimitsConfig, self._raw.get("concentration_limits", {}))

    # ── Convenience helpers ───────────────────────────────────────────────────

    def effective_index_pct(self, regime: str) -> float:
        """Return index_pct adjusted for the current market regime."""
        if regime == "defensive":
            ovr = self.regime.defensive.index_pct_override
            return ovr if ovr is not None else self.index_pct
        if regime == "neutral":
            ovr = self.regime.neutral.index_pct_override
            return ovr if ovr is not None else self.index_pct
        return self.index_pct

    def effective_max_buys(self, regime: str) -> int:
        """Return max_buys_per_rebalance adjusted for the current market regime."""
        if regime == "defensive":
            ovr = self.regime.defensive.max_buys_override
            return ovr if ovr is not None else self.risk.max_buys_per_rebalance
        if regime == "neutral":
            ovr = self.regime.neutral.max_buys_override
            return ovr if ovr is not None else self.risk.max_buys_per_rebalance
        return self.risk.max_buys_per_rebalance

    def __repr__(self) -> str:
        return (
            f"ConfigManager(metric_threshold={self.metric_threshold}, "
            f"index_pct={self.index_pct}, "
            f"score_weights={self.score_weights})"
        )
