"""Priority-ordered hazmat rule arbiter immune to input rule shuffling."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from ..core.hazmat_wal import HazmatWalPool, canonical_digest
from ..flashpoint_ban_repo.contracts import EmbargoRuleEntry, PortEmbargoEdition
from ..resin_lex_retriever.contracts import PaintBatchRecord
from .contracts import (
    BuyerDegradedRetention,
    HazmatInterceptRecord,
    PortGuardEvaluation,
    RuleConflictTrace,
)

#: Either side may exceed its configured limit by at most this ratio and still
#: qualify for soft degradation retention instead of a hard buyer-metric block.
DEFAULT_BUYER_TOLERANCE_RATIO = 0.05
#: Only micro-exceeding scarce stock above this volume is retained.
DEFAULT_SCARCE_STOCK_MIN_LITERS = 500.0


def _is_triggered(rule: EmbargoRuleEntry, batch: PaintBatchRecord) -> tuple[bool, tuple[str, ...]]:
    """Evaluate all three hazard facets together and return each breach condition.

    Flashpoint, VOC, and UN class are always judged jointly regardless of the
    declared ``rule_kind``; the kind only documents intent. Conditions are
    reported so the intercept voucher shows exactly which facets breached
    instead of a single generic reason.
    """
    # Every rule judges flashpoint, VOC, and UN class together. ``rule_kind``
    # only documents intent; it must never narrow the evaluated facets, or a
    # single port rule silently misses one of the three hazard dimensions.
    conditions: list[str] = []
    if batch.flashpoint_c < rule.min_flashpoint_c:
        conditions.append("FLASHPOINT")
    if batch.voc_g_per_l > rule.max_voc_g_per_l:
        conditions.append("VOC")
    if batch.un_class in rule.blocked_un_classes:
        conditions.append("UN_CLASS")
    return (bool(conditions), tuple(conditions))


def _fallback_rules(
    berth_class: str,
    sea_flashpoint_c: float,
    hot_berth_flashpoint_c: float,
    max_voc_g_per_l: float,
    blocked_un: Sequence[str],
    hot_berth_voc_g_per_l: float | None = None,
) -> list[EmbargoRuleEntry]:
    """Build default fallback rules when no embargo edition is active.

    A ``HOT_BERTH`` query keeps BOTH the flashpoint floor and the VOC ceiling in
    force (never silently falling back to flashpoint-only), so the hot-berth
    policy configured in ``hazmat_defaults`` actually applies.
    """
    is_hot = str(berth_class).upper() == "HOT_BERTH"
    if is_hot:
        # When no embargo edition is active, hot-berth policy takes over BOTH
        # the flashpoint floor and the VOC ceiling from configuration. Do not
        # silently degrade to a flashpoint-only fallback.
        voc_max = max_voc_g_per_l if hot_berth_voc_g_per_l is None else hot_berth_voc_g_per_l
        return [
            EmbargoRuleEntry(
                rule_id="DEFAULT-HOT-BERTH-FP",
                priority=10,
                rule_kind="MIN_FLASHPOINT",
                min_flashpoint_c=hot_berth_flashpoint_c,
                max_voc_g_per_l=1e9,  # VOC handled by the dedicated rule below
                blocked_un_classes=tuple(blocked_un),
                reason_code="FLASHPOINT_BELOW_PORT_MIN",
            ),
            EmbargoRuleEntry(
                rule_id="DEFAULT-HOT-BERTH-VOC",
                priority=20,
                rule_kind="MAX_VOC",
                min_flashpoint_c=0.0,
                max_voc_g_per_l=voc_max,
                blocked_un_classes=(),
                reason_code="BERTH_VOC_EXCEEDED",
            ),
        ]
    return [
        EmbargoRuleEntry(
            rule_id="DEFAULT-SEA-FP",
            priority=10,
            rule_kind="MIN_FLASHPOINT",
            min_flashpoint_c=sea_flashpoint_c,
            max_voc_g_per_l=1e9,  # sea-hold fallback judges flashpoint + UN only
            blocked_un_classes=tuple(blocked_un),
            reason_code="FLASHPOINT_BELOW_PORT_MIN",
        )
    ]


class PortRuleArbiter:
    """Arbitrates overlapping hazmat rules via explicit (priority, rule_id) ordering."""

    def __init__(
        self,
        default_sea_flashpoint_c: float = 23.0,
        default_blocked_un: Sequence[str] = (),
        default_hot_berth_flashpoint_c: float = 28.0,
        default_max_voc_g_per_l: float = 420.0,
        default_hot_berth_voc_g_per_l: float | None = None,
        buyer_metric_limits: Mapping[str, float] | None = None,
        buyer_tolerance_ratio: float = DEFAULT_BUYER_TOLERANCE_RATIO,
        scarce_stock_min_liters: float = DEFAULT_SCARCE_STOCK_MIN_LITERS,
    ) -> None:
        self.default_sea_flashpoint_c = float(default_sea_flashpoint_c)
        self.default_blocked_un = tuple(default_blocked_un)
        self.default_hot_berth_flashpoint_c = float(default_hot_berth_flashpoint_c)
        self.default_max_voc_g_per_l = float(default_max_voc_g_per_l)
        self.default_hot_berth_voc_g_per_l = (
            None if default_hot_berth_voc_g_per_l is None else float(default_hot_berth_voc_g_per_l)
        )
        self.buyer_metric_limits = {str(k): float(v) for k, v in (buyer_metric_limits or {}).items()}
        self.buyer_tolerance_ratio = max(0.0, float(buyer_tolerance_ratio))
        self.scarce_stock_min_liters = max(0.0, float(scarce_stock_min_liters))

    def evaluate(
        self,
        request_id: str,
        port_code: str,
        batches: Sequence[PaintBatchRecord],
        edition: PortEmbargoEdition | None,
        berth_class: str = "SEA_HOLD",
        buyer_metrics: Mapping[str, Any] | None = None,
    ) -> PortGuardEvaluation:
        if edition is not None:
            sorted_rules = sorted(edition.rules, key=lambda r: (r.priority, r.rule_id))
            edition_id = edition.edition_id
            edition_digest = edition.edition_digest
        else:
            sorted_rules = _fallback_rules(
                berth_class=berth_class,
                sea_flashpoint_c=self.default_sea_flashpoint_c,
                hot_berth_flashpoint_c=self.default_hot_berth_flashpoint_c,
                max_voc_g_per_l=self.default_max_voc_g_per_l,
                blocked_un=self.default_blocked_un,
                hot_berth_voc_g_per_l=self.default_hot_berth_voc_g_per_l,
            )
            edition_id = "DEFAULT-FALLBACK"
            edition_digest = "fallback"

        # Buyer metric hard limits are evaluated *after* port embargo rules. A
        # micro exceedance on scarce stock is retained with a degradation
        # voucher instead of hard-blocked; any other breach stays a hard
        # BUYER_METRIC intercept.
        buyer_cfg: dict[str, Any] = dict(buyer_metrics or {})
        buyer_limits = dict(self.buyer_metric_limits)
        for key, value in (buyer_cfg.get("limits") or {}).items():
            buyer_limits[str(key)] = float(value)
        tolerance = max(0.0, float(buyer_cfg.get("tolerance_ratio", self.buyer_tolerance_ratio)))
        scarce_min = max(0.0, float(buyer_cfg.get("scarce_stock_min_liters", self.scarce_stock_min_liters)))
        buyer_active = bool(buyer_limits)
        # Digest the *effective* buyer thresholds (policy defaults merged with
        # request overrides) so any metric change invalidates stale fusion order.
        config_digest = canonical_digest(
            {
                "buyer_limits": {k: buyer_limits[k] for k in sorted(buyer_limits)},
                "buyer_tolerance_ratio": tolerance,
                "scarce_stock_min_liters": scarce_min,
                "berth_class": str(berth_class).upper(),
                "active_edition": edition_id,
                "edition_digest": edition_digest,
            }
        )

        allowed: list[str] = []
        intercepted: list[HazmatInterceptRecord] = []
        degraded: list[BuyerDegradedRetention] = []
        conflicts: list[RuleConflictTrace] = []

        for batch in batches:
            verifications = [(rule, _is_triggered(rule, batch)) for rule in sorted_rules]
            triggered = [(rule, conditions) for rule, (is_breach, conditions) in verifications if is_breach]
            if triggered:
                winner, winner_conditions = triggered[0]
                intercept_seed = f"{request_id}:{edition_id}:{batch.batch_id}:{winner.rule_id}"
                intercept_id = "INT-" + hashlib.sha256(intercept_seed.encode("utf-8")).hexdigest()[:12].upper()
                intercepted.append(
                    HazmatInterceptRecord(
                        intercept_id=intercept_id,
                        batch_id=batch.batch_id,
                        port_code=port_code,
                        edition_id=edition_id,
                        triggered_rule_id=winner.rule_id,
                        rule_priority=winner.priority,
                        reason_code=winner.reason_code,
                        flashpoint_c=batch.flashpoint_c,
                        voc_g_per_l=batch.voc_g_per_l,
                        un_class=batch.un_class,
                        source="PORT_EMBARGO",
                        triggered_conditions=winner_conditions,
                    )
                )
                if len(triggered) > 1:
                    conflicts.append(
                        RuleConflictTrace(
                            batch_id=batch.batch_id,
                            winning_rule_id=winner.rule_id,
                            winning_priority=winner.priority,
                            all_triggered_rules=tuple(rule.rule_id for rule, _ in triggered),
                        )
                    )
                continue

            buyer_breach = self._buyer_breach(batch, buyer_limits, tolerance, scarce_min) if buyer_active else None
            if buyer_breach is None:
                allowed.append(batch.batch_id)
                continue

            reason_code, metric, limit_value, actual_value, ratio, degrade = buyer_breach
            if degrade:
                degraded.append(
                    BuyerDegradedRetention(
                        voucher_id="DEG-"
                        + hashlib.sha256(
                            f"{request_id}:{batch.batch_id}:{metric}:{edition_id}".encode("utf-8")
                        ).hexdigest()[:12].upper(),
                        batch_id=batch.batch_id,
                        port_code=port_code,
                        buyer_id=str(buyer_cfg.get("buyer_id", "BUYER-UNSPECIFIED")),
                        reason_code=reason_code,
                        metric=metric,
                        limit_value=round(limit_value, 6),
                        actual_value=round(actual_value, 6),
                        exceed_ratio=round(ratio, 6),
                        stock_liters=round(batch.stock_liters, 6),
                        source="BUYER_METRIC",
                        retained=True,
                    )
                )
                allowed.append(batch.batch_id)
                continue

            intercept_id = "INT-" + hashlib.sha256(
                f"{request_id}:{edition_id}:{batch.batch_id}:{metric}:{reason_code}".encode("utf-8")
            ).hexdigest()[:12].upper()
            intercepted.append(
                HazmatInterceptRecord(
                    intercept_id=intercept_id,
                    batch_id=batch.batch_id,
                    port_code=port_code,
                    edition_id=edition_id,
                    triggered_rule_id=f"BUYER-{metric}",
                    rule_priority=1000,
                    reason_code=reason_code,
                    flashpoint_c=batch.flashpoint_c,
                    voc_g_per_l=batch.voc_g_per_l,
                    un_class=batch.un_class,
                    source="BUYER_METRIC",
                    triggered_conditions=(metric,),
                )
            )

        return PortGuardEvaluation(
            request_id=request_id,
            port_code=port_code,
            edition_id=edition_id,
            edition_digest=edition_digest,
            allowed_batch_ids=tuple(allowed),
            intercepted_records=tuple(intercepted),
            conflict_traces=tuple(conflicts),
            degraded_records=tuple(degraded),
            berth_class=str(berth_class).upper(),
            buyer_metrics=buyer_cfg or None,
            config_digest=config_digest,
        )

    def _buyer_breach(
        self,
        batch: PaintBatchRecord,
        limits: Mapping[str, float],
        tolerance: float,
        scarce_min: float,
    ) -> tuple[str, str, float, float, float, bool] | None:
        """Return first buyer-metric breach with degradation eligibility.

        Currently supports a buyer minimum flashpoint plain ratio and a buyer
        maximum VOC ceiling. A micro exceedance (ratio <= tolerance) on scarce
        stock (>= ``scarce_min`` liters) is eligible for soft degradation.
        """
        if "min_flashpoint_c" in limits:
            limit_fp = float(limits["min_flashpoint_c"])
            if batch.flashpoint_c < limit_fp:
                ratio = (limit_fp - batch.flashpoint_c) / max(limit_fp, 1e-9)
                degrade = (ratio <= tolerance) and (batch.stock_liters >= scarce_min)
                return ("BUYER_FLASHPOINT_BELOW_METRIC", "min_flashpoint_c", limit_fp, batch.flashpoint_c, ratio, degrade)
        if "max_voc_g_per_l" in limits:
            limit_voc = float(limits["max_voc_g_per_l"])
            if batch.voc_g_per_l > limit_voc:
                ratio = (batch.voc_g_per_l - limit_voc) / max(limit_voc, 1e-9)
                degrade = (ratio <= tolerance) and (batch.stock_liters >= scarce_min)
                return ("BUYER_VOC_EXCEEDED_METRIC", "max_voc_g_per_l", limit_voc, batch.voc_g_per_l, ratio, degrade)
        return None


def persist_intercept_records(wal: HazmatWalPool, evaluation: PortGuardEvaluation) -> None:
    """Persist intercept tickets to SQLite WAL port_intercept_logs table.

    Degradation retention vouchers are written to the same ledger with
    ``triggered_rule_id`` prefixed ``DEGRADED:`` so the voucher can be
    reconciled per source (``PORT_EMBARGO`` vs ``BUYER_METRIC``) without
    colliding with hard intercepts.
    """
    if not evaluation.intercepted_records and not evaluation.degraded_records:
        return
    now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    with wal.write_tx() as conn:
        for rec in evaluation.intercepted_records:
            conn.execute(
                """
                INSERT OR REPLACE INTO port_intercept_logs (
                    intercept_id, request_id, edition_id, batch_id, port_code,
                    reason_code, triggered_rule_id, rule_priority, detail_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.intercept_id,
                    evaluation.request_id,
                    rec.edition_id,
                    rec.batch_id,
                    rec.port_code,
                    rec.reason_code,
                    rec.triggered_rule_id,
                    rec.rule_priority,
                    json.dumps(rec.to_dict(), ensure_ascii=False),
                    now_iso,
                ),
            )
        for voucher in evaluation.degraded_records:
            conn.execute(
                """
                INSERT OR REPLACE INTO port_intercept_logs (
                    intercept_id, request_id, edition_id, batch_id, port_code,
                    reason_code, triggered_rule_id, rule_priority, detail_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    voucher.voucher_id,
                    evaluation.request_id,
                    evaluation.edition_id,
                    voucher.batch_id,
                    voucher.port_code,
                    voucher.reason_code,
                    f"DEGRADED:{voucher.metric}",
                    1000,
                    json.dumps(voucher.to_dict(), ensure_ascii=False),
                    now_iso,
                ),
            )
