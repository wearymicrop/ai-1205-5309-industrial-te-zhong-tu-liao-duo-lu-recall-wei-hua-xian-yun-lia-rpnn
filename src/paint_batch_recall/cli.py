"""Structured JSON CLI for paint_batch_recall."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .coating_audit_book.service import CoatingAuditBookService
from .core.hazmat_wal import WalConflictError, load_policy_config
from .flashpoint_ban_repo.contracts import EmbargoWindowOverlapError
from .spec_pos_debias.ips_calibrator import stable_logsumexp, stable_softmax
from .substrate_embed_lane.dense_projector import standardize_matrix_welford


def _sample_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "sample_data"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_demo(db_path: str | None = None) -> dict[str, Any]:
    sdir = _sample_dir()
    catalog_data = _load_json(sdir / "shipyard_coating_catalog.json")
    rollout_data = _load_json(sdir / "hazmat_ban_rollout.json")
    policy = load_policy_config()

    if db_path is None:
        with tempfile.TemporaryDirectory() as tmpdir:
            svc = CoatingAuditBookService(db_path=str(Path(tmpdir) / "demo.db"), policy=policy)
            try:
                return _execute_demo(svc, catalog_data, rollout_data)
            finally:
                svc.close()
    svc = CoatingAuditBookService(db_path=db_path, policy=policy)
    try:
        return _execute_demo(svc, catalog_data, rollout_data)
    finally:
        svc.close()


def _execute_demo(
    svc: CoatingAuditBookService,
    catalog_data: dict[str, Any],
    rollout_data: dict[str, Any],
) -> dict[str, Any]:
    seeded = svc.seed_embargo_editions(rollout_data["editions"])
    query = catalog_data["queries"][0]
    first_run = svc.run_recall_pipeline(
        catalog_rows=catalog_data["catalog"],
        exposure_rows=catalog_data["exposure_logs"],
        query_payload=query,
    )
    second_run = svc.run_recall_pipeline(
        catalog_rows=catalog_data["catalog"],
        exposure_rows=catalog_data["exposure_logs"],
        query_payload=query,
        lex_scale=50.0,
    )
    replay = svc.replay_audit(first_run.audit_id)
    return {
        "mode": "demo",
        "seeded_editions": [e["edition_id"] for e in seeded],
        "recall_result": first_run.to_dict(),
        "scale_50x_order": [c["batch_id"] for c in second_run.candidates],
        "scale_invariant": [c["batch_id"] for c in first_run.candidates]
        == [c["batch_id"] for c in second_run.candidates],
        "replay_check": replay,
        "wal_status": svc.wal.wal_status(),
    }


def run_degraded(db_path: str | None = None) -> dict[str, Any]:
    sdir = _sample_dir()
    catalog_data = _load_json(sdir / "shipyard_coating_catalog.json")
    rollout_data = _load_json(sdir / "hazmat_ban_rollout.json")
    degraded_data = _load_json(sdir / "degraded_hazmat_cases.json")["scenarios"]
    policy = load_policy_config()

    with tempfile.TemporaryDirectory() as tmpdir:
        target_db = db_path or str(Path(tmpdir) / "degraded.db")
        svc = CoatingAuditBookService(db_path=target_db, policy=policy)
        try:
            svc.seed_embargo_editions(rollout_data["editions"])

            overlap_error = ""
            try:
                ov_cfg = degraded_data["overlapping_embargo_window"]
                svc.ban_repo.register_from_dict(
                    {
                        "edition_id": ov_cfg["edition_id"],
                        "port_code": ov_cfg["port_code"],
                        "effective_start": ov_cfg["effective_start"],
                        "effective_end": ov_cfg["effective_end"],
                        "status": "ACTIVE",
                        "lock_version": 1,
                        "rules": [],
                    }
                )
            except EmbargoWindowOverlapError as exc:
                overlap_error = str(exc)

            stale_error = ""
            try:
                svc.ban_repo.promote_edition("EMB-2026-12-B", "ACTIVE", expected_lock_version=99)
            except WalConflictError as exc:
                stale_error = str(exc)

            logits = degraded_data["extreme_logits"]
            lse = stable_logsumexp(logits)
            probs = stable_softmax(logits)

            norm_rows, stats = standardize_matrix_welford(degraded_data["large_offset_features"])
            empty_res = svc.run_recall_pipeline(
                catalog_rows=catalog_data["catalog"],
                exposure_rows=catalog_data["exposure_logs"],
                query_payload=degraded_data["empty_relevant_query"],
            )
            hot_berth_res = svc.run_recall_pipeline(
                catalog_rows=catalog_data["catalog"],
                exposure_rows=catalog_data["exposure_logs"],
                query_payload=degraded_data["hot_berth_fallback_query"],
            )
            buyer_res = svc.run_recall_pipeline(
                catalog_rows=catalog_data["catalog"],
                exposure_rows=catalog_data["exposure_logs"],
                query_payload=degraded_data["buyer_metric_degradation_query"],
            )
            return {
                "mode": "degraded",
                "overlap_guard": overlap_error,
                "stale_cas_guard": stale_error,
                "extreme_logsumexp": lse,
                "extreme_softmax_sum": sum(probs),
                "welford_constant_dims": list(stats.constant_dims),
                "welford_finite": all(all(abs(x) < 1e6 for x in r) for r in norm_rows),
                "empty_relevant_metrics": empty_res.metrics.to_dict(),
                "hot_berth_fallback": {
                    "edition_id": hot_berth_res.edition_id,
                    "berth_class": hot_berth_res.berth_class,
                    "intercepted": [i["batch_id"] for i in hot_berth_res.intercepted],
                },
                "buyer_metric_degradation": {
                    "reconciled": buyer_res.reconciled,
                    "port_embargo_count": buyer_res.port_embargo_count,
                    "buyer_metric_intercept_count": buyer_res.buyer_metric_intercept_count,
                    "degraded_count": buyer_res.degraded_count,
                    "degraded": [d["batch_id"] for d in buyer_res.degraded],
                },
            }
        finally:
            svc.close()


def run_recall_query(
    query_text: str,
    port_code: str,
    top_k: int,
    berth_class: str = "SEA_HOLD",
) -> dict[str, Any]:
    sdir = _sample_dir()
    catalog_data = _load_json(sdir / "shipyard_coating_catalog.json")
    rollout_data = _load_json(sdir / "hazmat_ban_rollout.json")
    with tempfile.TemporaryDirectory() as tmpdir:
        svc = CoatingAuditBookService(db_path=str(Path(tmpdir) / "recall.db"))
        try:
            svc.seed_embargo_editions(rollout_data["editions"])
            res = svc.run_recall_pipeline(
                catalog_rows=catalog_data["catalog"],
                exposure_rows=catalog_data["exposure_logs"],
                query_payload={
                    "query_id": "Q-CLI",
                    "text": query_text,
                    "target_port": port_code,
                    "target_substrate": query_text,
                    "query_time_utc": "2026-12-10T08:00:00Z",
                    "top_k": top_k,
                    "berth_class": berth_class,
                },
            )
            return res.to_dict()
        finally:
            svc.close()


def run_guard_check(
    port_code: str,
    at_time_utc: str,
    berth_class: str = "SEA_HOLD",
    buyer_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sdir = _sample_dir()
    catalog_data = _load_json(sdir / "shipyard_coating_catalog.json")
    rollout_data = _load_json(sdir / "hazmat_ban_rollout.json")
    from .resin_lex_retriever.contracts import PaintBatchRecord

    with tempfile.TemporaryDirectory() as tmpdir:
        svc = CoatingAuditBookService(db_path=str(Path(tmpdir) / "guard.db"))
        try:
            svc.seed_embargo_editions(rollout_data["editions"])
            records = [PaintBatchRecord.from_dict(r) for r in catalog_data["catalog"]]
            ev = svc.port_guard.evaluate_batches(
                request_id="REQ-CLI-GUARD",
                port_code=port_code,
                query_time_utc=at_time_utc,
                batches=records,
                berth_class=berth_class,
                buyer_metrics=buyer_metrics,
            )
            return ev.to_dict()
        finally:
            svc.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="paint_batch_recall", description="Paint batch recall & hazmat guard CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run full sample recall and hazmat audit workflow")
    sub.add_parser("degraded", help="Run degraded inputs & numerical trap verification")

    p_recall = sub.add_parser("recall", help="Execute calibrated multi-lane coating recall")
    p_recall.add_argument("--query", default="epoxy ballast tank")
    p_recall.add_argument("--port", default="CN-NGB-DRY3")
    p_recall.add_argument("--top-k", type=int, default=6)
    p_recall.add_argument("--berth-class", default="SEA_HOLD", choices=["SEA_HOLD", "HOT_BERTH"])

    p_guard = sub.add_parser("guard-check", help="Evaluate hazmat port embargo rules")
    p_guard.add_argument("--port", default="CN-NGB-DRY3")
    p_guard.add_argument("--at", default="2026-12-10T08:00:00Z")
    p_guard.add_argument("--berth-class", default="SEA_HOLD", choices=["SEA_HOLD", "HOT_BERTH"])

    args = parser.parse_args(argv)
    db_override = os.environ.get("PAINT_DB_PATH")
    if args.command == "demo":
        payload = run_demo(db_override)
    elif args.command == "degraded":
        payload = run_degraded(db_override)
    elif args.command == "recall":
        payload = run_recall_query(args.query, args.port, args.top_k, berth_class=args.berth_class)
    elif args.command == "guard-check":
        payload = run_guard_check(args.port, args.at, berth_class=args.berth_class)
    else:
        parser.error(f"Unknown command: {args.command}")
        return 2
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
