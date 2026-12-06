# 架构与核心设计 · paint_batch_recall — 工业特种涂料多路召回与危化限运禁售库位联动引擎

- **运行栈**：Python 3.11 标准库（CLI + HTTP JSON API + SQLite WAL）
- **核心机制**：围绕船厂涂装树脂词法 BM25 召回与 Welford 标准化理化向量召回，联动 SQLite WAL 连接池维护的 `[start, end)` 半开危化闪点限运与口岸禁运版本，完成优先级规则仲裁、max-shifted IPS 位置纠偏、分位数/RRF 异构分数校准融合与摘要失效缓存，并落盘核验候选守恒与历史重放。
- **业务场景**：船厂涂装工程师在靠泊口岸与闪点环保约束下检索特种防腐涂料批号，系统输出合规排序候选单并记录禁运危化批号拦截凭证。

## 子系统与模块边界

| 子系统 | 核心职责 | 核心源码 | 单元测试 |
| --- | --- | --- | --- |
| 树脂词法检索 (`resin_lex_retriever`) | 检索树脂体系、防腐规范与底材词元并执行多字段 BM25 打分 | `src/paint_batch_recall/resin_lex_retriever/contracts.py` `src/paint_batch_recall/resin_lex_retriever/bm25_indexer.py` `src/paint_batch_recall/resin_lex_retriever/service.py` | `tests/test_resin_lex_retriever.py` |
| 底材向量召回 (`substrate_embed_lane`) | 通过 Welford 单趟标准化理化特征与哈希语义投影计算稠密向量匹配 | `src/paint_batch_recall/substrate_embed_lane/contracts.py` `src/paint_batch_recall/substrate_embed_lane/dense_projector.py` `src/paint_batch_recall/substrate_embed_lane/service.py` | `tests/test_substrate_embed_lane.py` |
| 闪点限运仓储 (`flashpoint_ban_repo`) | 在 SQLite WAL 内注册与 CAS 推进口岸限运版本并校验半开时间窗 | `src/paint_batch_recall/flashpoint_ban_repo/contracts.py` `src/paint_batch_recall/flashpoint_ban_repo/embargo_ledger.py` `src/paint_batch_recall/flashpoint_ban_repo/service.py` | `tests/test_flashpoint_ban_repo.py` |
| 口岸规则仲裁 (`hazmat_port_guard`) | 按确定性规则优先级仲裁闭杯闪点、VOC 与 UN 等级并持久化拦截单 | `src/paint_batch_recall/hazmat_port_guard/contracts.py` `src/paint_batch_recall/hazmat_port_guard/rule_arbiter.py` `src/paint_batch_recall/hazmat_port_guard/service.py` | `tests/test_hazmat_port_guard.py` |
| 位置倾向纠偏 (`spec_pos_debias`) | 估计展示位逆倾向权重 IPS 并用 max-shifted Softmax 稳定极端 logits | `src/paint_batch_recall/spec_pos_debias/contracts.py` `src/paint_batch_recall/spec_pos_debias/ips_calibrator.py` `src/paint_batch_recall/spec_pos_debias/service.py` | `tests/test_spec_pos_debias.py` |
| 异构融合校准 (`coating_rrf_merger`) | 执行分位数/RRF 校准融合与 IPS 加权并按版本摘要自动失效旧缓存 | `src/paint_batch_recall/coating_rrf_merger/contracts.py` `src/paint_batch_recall/coating_rrf_merger/fusion_calibrator.py` `src/paint_batch_recall/coating_rrf_merger/service.py` | `tests/test_coating_rrf_merger.py` |
| 召回审计台账 (`coating_audit_book`) | 编排端到端联动流水线、计算安全召回指标并核验 WAL 守恒重放 | `src/paint_batch_recall/coating_audit_book/contracts.py` `src/paint_batch_recall/coating_audit_book/audit_verifier.py` `src/paint_batch_recall/coating_audit_book/service.py` | `tests/test_coating_audit_book.py` |

## 关键工程约束与不变量

| 约束编号 | 边界场景与工程实现 | 实现位置 | 回归测试 |
| --- | --- | --- | --- |
| INV-01 | 同一危化涂料批号同时命中 UN 类别、闪点与 VOC 多条规则：按 `(priority, rule_id)` 确定性排序仲裁并输出冲突轨迹 | `src/paint_batch_recall/hazmat_port_guard/rule_arbiter.py:43` | `tests/test_hazmat_port_guard.py::TestHazmatPortGuard::test_shuffling_rule_order_preserves_winner_and_conflict_trace` |
| INV-02 | 同口岸两个限运版本 UTC 生效窗口重叠或边界粘连：采用半开区间 `[effective_start, effective_end)` 精确判交并抛 `EmbargoWindowOverlapError` | `src/paint_batch_recall/flashpoint_ban_repo/embargo_ledger.py:31` | `tests/test_flashpoint_ban_repo.py::TestFlashpointBanRepo::test_overlapping_half_open_window_rejected` |
| INV-03 | 并发换版或陈旧提交试图覆盖最新限运版本：SQLite WAL `BEGIN IMMEDIATE` 事务内 CAS 校验 `lock_version` 并拒绝陈旧写 | `src/paint_batch_recall/flashpoint_ban_repo/embargo_ledger.py:223` | `tests/test_flashpoint_ban_repo.py::TestFlashpointBanRepo::test_cas_optimistic_lock_rejects_stale_promotion` |
| INV-04 | 倾向或亲和 logits 达 `±500` 极端区间：`stable_logsumexp` 与 `stable_softmax` 先平移最大值 `max(z)` 再归约 | `src/paint_batch_recall/spec_pos_debias/ips_calibrator.py:12` | `tests/test_spec_pos_debias.py::TestSpecPosDebias::test_extreme_logits_logsumexp_matches_decimal_oracle` |
| INV-05 | 理化特征含 `1e5` 大偏置或某列在批次内全为常数：Welford 单趟在线归约并将 `eps` 置于 `sqrt(var + eps)` 内 | `src/paint_batch_recall/substrate_embed_lane/dense_projector.py:46` | `tests/test_substrate_embed_lane.py::TestSubstrateEmbedLane::test_welford_large_offset_and_constant_column_stability` |
| INV-06 | 查询无相关标准批号或曝光日志全负无点击：显式判定空正样本并返回 `EMPTY_RELEVANT_SET` / `EMPTY_POSITIVE_SIGNALS` | `src/paint_batch_recall/coating_audit_book/audit_verifier.py:16` | `tests/test_coating_audit_book.py::TestCoatingAuditBook::test_empty_relevant_ids_returns_safe_zero_metrics` |
| INV-07 | BM25 分数 `[0..35]` 与向量余弦 `[-1..1]` 直接相加且首屏偏置严重：经验分位数校准 + RRF 秩融合 + clipped IPS 纠偏，保持尺度不变 | `src/paint_batch_recall/coating_rrf_merger/fusion_calibrator.py:17` | `tests/test_coating_rrf_merger.py::TestCoatingRrfMerger::test_heterogeneous_score_scaling_does_not_alter_fusion_order` |
| INV-08 | 限运版本换版、`rrf_k` 或买家指标调整后仍命中陈旧融合缓存：以 `SHA-256(code_version, query_id, edition_id, edition_digest, rrf_k, berth_class, buyer_metric_digest, candidate_signature)` 作缓存键 | `src/paint_batch_recall/coating_rrf_merger/fusion_calibrator.py:62` | `tests/test_coating_rrf_merger.py::TestCoatingRrfMerger::test_cache_invalidates_when_embargo_edition_changes` |
