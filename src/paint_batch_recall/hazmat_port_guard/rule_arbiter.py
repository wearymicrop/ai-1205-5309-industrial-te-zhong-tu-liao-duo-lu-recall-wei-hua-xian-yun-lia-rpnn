"""Priority-ordered hazmat rule arbiter immune to input rule shuffling."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Sequence

from ..core.hazmat_wal import HazmatWalPool
from ..flashpoint_ban_repo.contracts import EmbargoRuleEntry, PortEmbargoEdition
from ..resin_lex_retriever.contracts import PaintBatchRecord
from .contracts import HazmatInterceptRecord, PortGuardEvaluation, RuleConflictTrace


def _evaluate_single_rule(rule: EmbargoRuleEntry, batch: PaintBatchRecord) -> bool:
    kind = rule.rule_kind.upper()
    if kind == "MIN_FLASHPOINT":
        if batch.flashpoint_c < rule.min_flashpoint_c:
            return True
        if rule.blocked_un_classes and batch.un_class in rule.blocked_un_classes:
            return True
        return False
    if kind == "MAX_VOC":
        return batch.voc_g_per_l > rule.max_voc_g_per_l
    if kind == "UN_CLASS_BLOCK":
        return batch.un_class in rule.blocked_un_classes
    # Composite rule check for custom port directives
    return (
        batch.flashpoint_c < rule.min_flashpoint_c
        or batch.voc_g_per_l > rule.max_voc_g_per_l
        or batch.un_class in rule.blocked_un_classes
    )


class PortRuleArbiter:
    """Arbitrates overlapping hazmat rules via explicit (priority, rule_id) ordering."""

    def __init__(self, default_sea_flashpoint_c: float = 23.0, default_blocked_un: Sequence[str] = ()) -> None:
        self.default_sea_flashpoint_c = float(default_sea_flashpoint_c)
        self.default_blocked_un = tuple(default_blocked_un)

    def evaluate(
        self,
        request_id: str,
        port_code: str,
        batches: Sequence[PaintBatchRecord],
        edition: PortEmbargoEdition | None,
    ) -> PortGuardEvaluation:
        if edition is not None:
            sorted_rules = sorted(edition.rules, key=lambda r: (r.priority, r.rule_id))
            edition_id = edition.edition_id
            edition_digest = edition.edition_digest
        else:
            sorted_rules = [
                EmbargoRuleEntry(
                    rule_id="DEFAULT-SEA-FP",
                    priority=10,
                    rule_kind="MIN_FLASHPOINT",
                    min_flashpoint_c=self.default_sea_flashpoint_c,
                    max_voc_g_per_l=9999.0,
                    blocked_un_classes=self.default_blocked_un,
                    reason_code="FLASHPOINT_BELOW_PORT_MIN",
                )
            ]
            edition_id = "DEFAULT-FALLBACK"
            edition_digest = "fallback"

        allowed: list[str] = []
        intercepted: list[HazmatInterceptRecord] = []
        conflicts: list[RuleConflictTrace] = []

        for batch in batches:
            triggered: list[EmbargoRuleEntry] = [
                rule for rule in sorted_rules if _evaluate_single_rule(rule, batch)
            ]
            if not triggered:
                allowed.append(batch.batch_id)
                continue

            winner = triggered[0]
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
                )
            )
            if len(triggered) > 1:
                conflicts.append(
                    RuleConflictTrace(
                        batch_id=batch.batch_id,
                        winning_rule_id=winner.rule_id,
                        winning_priority=winner.priority,
                        all_triggered_rules=tuple(r.rule_id for r in triggered),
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
        )


def persist_intercept_records(wal: HazmatWalPool, evaluation: PortGuardEvaluation) -> None:
    """Persist intercept tickets to SQLite WAL port_intercept_logs table."""
    if not evaluation.intercepted_records:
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
