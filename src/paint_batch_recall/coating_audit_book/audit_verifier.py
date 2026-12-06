"""Conservation verifier, safe recall metrics, and WAL audit ledger writer."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from typing import Any, Sequence

from ..coating_rrf_merger.contracts import FusionExecutionResult
from ..core.hazmat_wal import HazmatWalPool, canonical_digest
from .contracts import AuditEntryRecord, RecallEvaluationMetrics


def compute_safe_recall_metrics(
    ranked_batch_ids: Sequence[str],
    relevant_batch_ids: Sequence[str],
    k: int = 10,
) -> RecallEvaluationMetrics:
    """Compute Recall@K, NDCG@K, and MRR safely when relevant_batch_ids is empty."""
    rel_set = {str(x) for x in relevant_batch_ids if str(x)}
    if not rel_set:
        return RecallEvaluationMetrics(
            recall_at_k=0.0,
            ndcg_at_k=0.0,
            mrr=0.0,
            relevant_count=0,
            status_code="EMPTY_RELEVANT_SET",
        )
    cutoff = list(ranked_batch_ids[: max(1, int(k))])
    if not cutoff:
        return RecallEvaluationMetrics(
            recall_at_k=0.0,
            ndcg_at_k=0.0,
            mrr=0.0,
            relevant_count=len(rel_set),
            status_code="EMPTY_RANKED_RESULTS",
        )

    hits = sum(1 for bid in cutoff if bid in rel_set)
    recall = hits / len(rel_set)
    dcg = math.fsum(
        1.0 / math.log2(idx + 2)
        for idx, bid in enumerate(cutoff)
        if bid in rel_set
    )
    ideal_hits = min(len(rel_set), len(cutoff))
    idcg = math.fsum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0
    mrr = next((1.0 / (idx + 1) for idx, bid in enumerate(cutoff) if bid in rel_set), 0.0)
    return RecallEvaluationMetrics(
        recall_at_k=round(recall, 6),
        ndcg_at_k=round(ndcg, 6),
        mrr=round(mrr, 6),
        relevant_count=len(rel_set),
        status_code="OK",
    )


class CoatingAuditBookVerifier:
    """Verifies candidate conservation and persists recall audit records in SQLite WAL."""

    def __init__(self, wal_pool: HazmatWalPool, policy_digest: str) -> None:
        self.wal = wal_pool
        self.policy_digest = policy_digest

    def record_execution(
        self,
        fusion: FusionExecutionResult,
        catalog_count: int,
        relevant_ids: Sequence[str],
        top_k: int = 10,
    ) -> AuditEntryRecord:
        ranked_ids = [c.batch_id for c in fusion.candidates]
        metrics = compute_safe_recall_metrics(ranked_ids, relevant_ids, k=top_k)
        blocked_count = len(fusion.intercepted)
        allowed_count = max(0, catalog_count - blocked_count)
        conserved = (allowed_count + blocked_count) == catalog_count

        # Reconcile fused candidate and audit counts so each delivered verdict
        # traces back to exactly one catalog batch. Buyer-metric intercepts and
        # degradation vouchers are counted by source, separately from port
        # embargo blocks, so one stream cannot mask the other.
        port_embargo_count = sum(1 for rec in fusion.intercepted if rec.source == "PORT_EMBARGO")
        buyer_metric_intercept_count = sum(1 for rec in fusion.intercepted if rec.source == "BUYER_METRIC")
        degraded_count = len(fusion.degraded)
        unretrieved_allowed_count = max(0, allowed_count - fusion.fused_candidate_count)
        reconciled = (
            allowed_count + port_embargo_count + buyer_metric_intercept_count == catalog_count
            and blocked_count == port_embargo_count + buyer_metric_intercept_count
            and fusion.total_candidates == catalog_count
            and fusion.fused_candidate_count <= allowed_count
            and fusion.fused_candidate_count + unretrieved_allowed_count == allowed_count
        )

        now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        seed = f"{fusion.request_id}:{fusion.query_id}:{fusion.edition_id}:{fusion.cache_key}:{now_iso}"
        audit_id = "AUD-" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12].upper()

        payload = fusion.to_dict()
        payload["metrics"] = metrics.to_dict()
        payload["conserved"] = conserved
        payload["reconciled"] = reconciled
        payload["degraded_count"] = degraded_count
        payload["unretrieved_allowed_count"] = unretrieved_allowed_count
        metrics_json = json.dumps(metrics.to_dict(), ensure_ascii=False, sort_keys=True)
        payload_json = json.dumps(payload, ensure_ascii=False, sort_keys=True)

        with self.wal.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO recall_audit_entries (
                    audit_id, query_id, port_code, edition_id, edition_digest,
                    policy_digest, allowed_count, blocked_count, total_candidates,
                    conserved, metrics_json, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    audit_id,
                    fusion.query_id,
                    fusion.port_code,
                    fusion.edition_id,
                    fusion.edition_digest,
                    self.policy_digest,
                    allowed_count,
                    blocked_count,
                    catalog_count,
                    1 if conserved else 0,
                    metrics_json,
                    payload_json,
                    now_iso,
                ),
            )

        return AuditEntryRecord(
            audit_id=audit_id,
            query_id=fusion.query_id,
            port_code=fusion.port_code,
            edition_id=fusion.edition_id,
            edition_digest=fusion.edition_digest,
            policy_digest=self.policy_digest,
            allowed_count=allowed_count,
            blocked_count=blocked_count,
            total_candidates=catalog_count,
            conserved=conserved,
            metrics=metrics,
            created_at=now_iso,
            degraded_count=degraded_count,
            port_embargo_count=port_embargo_count,
            buyer_metric_intercept_count=buyer_metric_intercept_count,
            reconciled=reconciled,
        )

    def fetch_audit_entries(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.wal.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT audit_id, query_id, port_code, edition_id, edition_digest,
                       policy_digest, allowed_count, blocked_count, total_candidates,
                       conserved, metrics_json, payload_json, created_at
                  FROM recall_audit_entries
                 ORDER BY rowid DESC
                 LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            payload = json.loads(str(row["payload_json"]))
            degraded_count = int(payload.get("degraded_count", len(payload.get("degraded", []))))
            counts_by_source = payload.get("intercept_counts_by_source", {})
            results.append(
                {
                    "audit_id": str(row["audit_id"]),
                    "query_id": str(row["query_id"]),
                    "port_code": str(row["port_code"]),
                    "edition_id": str(row["edition_id"]),
                    "edition_digest": str(row["edition_digest"]),
                    "policy_digest": str(row["policy_digest"]),
                    "allowed_count": int(row["allowed_count"]),
                    "blocked_count": int(row["blocked_count"]),
                    "degraded_count": degraded_count,
                    "port_embargo_count": int(counts_by_source.get("PORT_EMBARGO", 0)),
                    "buyer_metric_intercept_count": int(counts_by_source.get("BUYER_METRIC", 0)),
                    "total_candidates": int(row["total_candidates"]),
                    "conserved": bool(row["conserved"]),
                    "reconciled": bool(payload.get("reconciled", False)),
                    "metrics": json.loads(str(row["metrics_json"])),
                    "created_at": str(row["created_at"]),
                }
            )
        return results

    def replay_check(self, audit_id: str) -> dict[str, Any]:
        with self.wal.read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM recall_audit_entries WHERE audit_id = ?",
                (audit_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown audit_id: {audit_id}")
        payload = json.loads(str(row["payload_json"]))
        recomputed_digest = canonical_digest(
            {
                "query_id": payload["query_id"],
                "port_code": payload["port_code"],
                "edition_id": payload["edition_id"],
                "candidates": [c["batch_id"] for c in payload.get("candidates", [])],
                "intercepted": [i["batch_id"] for i in payload.get("intercepted", [])],
            }
        )
        counts_by_source = payload.get("intercept_counts_by_source", {})
        return {
            "audit_id": audit_id,
            "conserved": bool(row["conserved"]),
            "reconciled": bool(payload.get("reconciled", False)),
            "edition_id": str(row["edition_id"]),
            "replay_digest": recomputed_digest,
            "candidate_count": len(payload.get("candidates", [])),
            "intercepted_count": len(payload.get("intercepted", [])),
            "degraded_count": len(payload.get("degraded", [])),
            "port_embargo_count": int(counts_by_source.get("PORT_EMBARGO", 0)),
            "buyer_metric_intercept_count": int(counts_by_source.get("BUYER_METRIC", 0)),
        }
