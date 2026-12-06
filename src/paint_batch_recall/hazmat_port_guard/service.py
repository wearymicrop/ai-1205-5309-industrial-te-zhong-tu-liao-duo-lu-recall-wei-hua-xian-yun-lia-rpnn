"""Service facade for hazmat port restriction arbitration."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..core.hazmat_wal import HazmatWalPool
from ..flashpoint_ban_repo.contracts import PortEmbargoEdition
from ..flashpoint_ban_repo.service import FlashpointBanRepoService
from ..resin_lex_retriever.contracts import PaintBatchRecord
from .contracts import PortGuardEvaluation
from .rule_arbiter import (
    DEFAULT_BUYER_TOLERANCE_RATIO,
    DEFAULT_SCARCE_STOCK_MIN_LITERS,
    PortRuleArbiter,
    persist_intercept_records,
)


class HazmatPortGuardService:
    """Evaluates candidate batches against active port embargo editions and logs blocks."""

    def __init__(
        self,
        wal_pool: HazmatWalPool,
        ban_repo: FlashpointBanRepoService,
        policy: dict[str, Any] | None = None,
    ) -> None:
        self.wal = wal_pool
        self.ban_repo = ban_repo
        policy = policy or {}
        defaults = policy.get("hazmat_defaults", {})
        buyer_defaults = policy.get("buyer_metrics", {})
        self.arbiter = PortRuleArbiter(
            default_sea_flashpoint_c=float(defaults.get("sea_hold_flashpoint_min_c", 23.0)),
            default_blocked_un=defaults.get("un_class_blocked", ["UN1263-PGI"]),
            default_hot_berth_flashpoint_c=float(defaults.get("hot_berth_flashpoint_min_c", 28.0)),
            default_max_voc_g_per_l=float(defaults.get("max_voc_g_per_l", 420.0)),
            default_hot_berth_voc_g_per_l=(
                None
                if defaults.get("hot_berth_max_voc_g_per_l") is None
                else float(defaults["hot_berth_max_voc_g_per_l"])
            ),
            buyer_metric_limits=buyer_defaults.get("limits"),
            buyer_tolerance_ratio=float(
                buyer_defaults.get("tolerance_ratio", DEFAULT_BUYER_TOLERANCE_RATIO)
            ),
            scarce_stock_min_liters=float(
                buyer_defaults.get("scarce_stock_min_liters", DEFAULT_SCARCE_STOCK_MIN_LITERS)
            ),
        )

    def evaluate_batches(
        self,
        request_id: str,
        port_code: str,
        query_time_utc: str,
        batches: Sequence[PaintBatchRecord],
        edition_override: PortEmbargoEdition | None = None,
        persist: bool = True,
        berth_class: str = "SEA_HOLD",
        buyer_metrics: Mapping[str, Any] | None = None,
    ) -> PortGuardEvaluation:
        edition = (
            edition_override
            if edition_override is not None
            else self.ban_repo.resolve_active_for_port(port_code, query_time_utc)
        )
        evaluation = self.arbiter.evaluate(
            request_id=request_id,
            port_code=port_code,
            batches=batches,
            edition=edition,
            berth_class=berth_class,
            buyer_metrics=buyer_metrics,
        )
        if persist:
            persist_intercept_records(self.wal, evaluation)
        return evaluation

    def list_recent_intercepts(self, port_code: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self.wal.read_conn() as conn:
            if port_code:
                rows = conn.execute(
                    "SELECT detail_json FROM port_intercept_logs WHERE port_code = ? ORDER BY created_at DESC LIMIT ?",
                    (port_code, max(1, int(limit))),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT detail_json FROM port_intercept_logs ORDER BY created_at DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
        import json

        return [json.loads(str(r["detail_json"])) for r in rows]
