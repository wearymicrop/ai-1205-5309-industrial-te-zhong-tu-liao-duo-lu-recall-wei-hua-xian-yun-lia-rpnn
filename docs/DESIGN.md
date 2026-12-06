# 系统设计文档 · 工业特种涂料多路召回与危化限运联动（`paint_batch_recall`）

## 1. 系统定位与架构概览

- 领域：AI/ML - 搜索与推荐
- 核心机制：围绕船厂涂装树脂词法 BM25 召回与 Welford 标准化理化向量召回，联动 SQLite WAL 连接池维护的 `[start, end)` 半开危化闪点限运与口岸禁运版本，完成优先级规则仲裁、max-shifted IPS 位置纠偏、分位数/RRF 异构分数校准融合与摘要失效缓存，并落盘核验候选守恒与历史重放。
- 使用者与场景：船厂涂装工程师在靠泊口岸与闪点环保约束下检索特种防腐涂料批号，系统输出合规排序候选单并记录禁运危化批号拦截凭证。
- **业务对象与输出**：对象：船厂涂装工程师涂料检索与危化闪点限运及禁运口岸台账；结果：多路校准适配涂料候选单与禁运危化批号拦截记录
- **运行与存储基线**：零第三方运行时依赖；持久化采用本地 SQLite WAL 事务与原子 JSON 快照写入，支持只读目录挂载下自动回退临时运行目录。

## 2. 子系统职责与模块边界

各功能子系统采用物理子包隔离，仅通过公开契约（`contracts.py` / `service.py` / `__init__.py`）交互，模块依赖保持严格有向无环图（DAG）。

| 子系统 | 核心职责 | 调用入口 | 关键源码 | 对应测试 |
| --- | --- | --- | --- | --- |
| 树脂词法检索 (`resin_lex_retriever`) | 检索树脂体系、防腐规范与底材词元并执行多字段 BM25 打分 | `POST /api/lex/search` | `src/paint_batch_recall/resin_lex_retriever/contracts.py` `src/paint_batch_recall/resin_lex_retriever/bm25_indexer.py` `src/paint_batch_recall/resin_lex_retriever/service.py` | `tests/test_resin_lex_retriever.py` |
| 底材向量召回 (`substrate_embed_lane`) | 通过 Welford 单趟标准化理化特征与哈希语义投影计算稠密向量匹配 | `POST /api/dense/search` | `src/paint_batch_recall/substrate_embed_lane/contracts.py` `src/paint_batch_recall/substrate_embed_lane/dense_projector.py` `src/paint_batch_recall/substrate_embed_lane/service.py` | `tests/test_substrate_embed_lane.py` |
| 闪点限运仓储 (`flashpoint_ban_repo`) | 在 SQLite WAL 内注册与 CAS 推进口岸限运版本并校验半开时间窗 | `POST /api/bans/promote` | `src/paint_batch_recall/flashpoint_ban_repo/contracts.py` `src/paint_batch_recall/flashpoint_ban_repo/embargo_ledger.py` `src/paint_batch_recall/flashpoint_ban_repo/service.py` | `tests/test_flashpoint_ban_repo.py` |
| 口岸规则仲裁 (`hazmat_port_guard`) | 按确定性规则优先级仲裁闭杯闪点、VOC 与 UN 等级并持久化拦截单 | `POST /api/guard/evaluate` | `src/paint_batch_recall/hazmat_port_guard/contracts.py` `src/paint_batch_recall/hazmat_port_guard/rule_arbiter.py` `src/paint_batch_recall/hazmat_port_guard/service.py` | `tests/test_hazmat_port_guard.py` |
| 位置倾向纠偏 (`spec_pos_debias`) | 估计展示位逆倾向权重 IPS 并用 max-shifted Softmax 稳定极端 logits | `POST /api/recall` | `src/paint_batch_recall/spec_pos_debias/contracts.py` `src/paint_batch_recall/spec_pos_debias/ips_calibrator.py` `src/paint_batch_recall/spec_pos_debias/service.py` | `tests/test_spec_pos_debias.py` |
| 异构融合校准 (`coating_rrf_merger`) | 执行分位数/RRF 校准融合与 IPS 加权并按版本摘要自动失效旧缓存 | `POST /api/recall` | `src/paint_batch_recall/coating_rrf_merger/contracts.py` `src/paint_batch_recall/coating_rrf_merger/fusion_calibrator.py` `src/paint_batch_recall/coating_rrf_merger/service.py` | `tests/test_coating_rrf_merger.py` |
| 召回审计台账 (`coating_audit_book`) | 编排端到端联动流水线、计算安全召回指标并核验 WAL 守恒重放 | `GET /api/audit/records` | `src/paint_batch_recall/coating_audit_book/contracts.py` `src/paint_batch_recall/coating_audit_book/audit_verifier.py` `src/paint_batch_recall/coating_audit_book/service.py` | `tests/test_coating_audit_book.py` |

## 3. 边界条件与可靠性设计

下表汇总系统在数值计算、时间窗口、并发版本、数据隔离及状态同步等关键边界上的工程保护策略：

| 边界场景 | 异常风险与背景 | 工程实现方案 | 代码位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| 规则优先级冲突仲裁 | 同一危化涂料批号同时命中 UN 类别、闪点与 VOC 多条规则；直觉处理易导致：依输入规则列表顺序覆盖，打乱顺序结果漂移 | 按 `(priority, rule_id)` 确定性排序仲裁并输出冲突轨迹 | `src/paint_batch_recall/hazmat_port_guard/rule_arbiter.py:43` | `tests/test_hazmat_port_guard.py::TestHazmatPortGuard::test_shuffling_rule_order_preserves_winner_and_conflict_trace` |
| 版本生效时间窗重叠控制 | 同口岸两个限运版本 UTC 生效窗口重叠或边界粘连；直觉处理易导致：重叠区间随机命中某一版或把相邻边界误报重叠 | 采用半开区间 `[effective_start, effective_end)` 精确判交并抛 `EmbargoWindowOverlapError` | `src/paint_batch_recall/flashpoint_ban_repo/embargo_ledger.py:31` | `tests/test_flashpoint_ban_repo.py::TestFlashpointBanRepo::test_overlapping_half_open_window_rejected` |
| 并发更新乐观锁冲突拦截 | 并发换版或陈旧提交试图覆盖最新限运版本；直觉处理易导致：后写入无条件覆盖导致高优先级闪点禁令回退 | SQLite WAL `BEGIN IMMEDIATE` 事务内 CAS 校验 `lock_version` 并拒绝陈旧写 | `src/paint_batch_recall/flashpoint_ban_repo/embargo_ledger.py:223` | `tests/test_flashpoint_ban_repo.py::TestFlashpointBanRepo::test_cas_optimistic_lock_rejects_stale_promotion` |
| 极端得分数值溢出稳定性 | 倾向或亲和 logits 达 `±500` 极端区间；直觉处理易导致：直接 `exp(z)` 上溢为 `inf`/`nan` 或全负下溢 `0/0` | `stable_logsumexp` 与 `stable_softmax` 先平移最大值 `max(z)` 再归约 | `src/paint_batch_recall/spec_pos_debias/ips_calibrator.py:12` | `tests/test_spec_pos_debias.py::TestSpecPosDebias::test_extreme_logits_logsumexp_matches_decimal_oracle` |
| 单趟方差归约与零方差保护 | 理化特征含 `1e5` 大偏置或某列在批次内全为常数；直觉处理易导致：`E[x^2]-E[x]^2` 抵消出负方差或方差为零除零崩 | Welford 单趟在线归约并将 `eps` 置于 `sqrt(var + eps)` 内 | `src/paint_batch_recall/substrate_embed_lane/dense_projector.py:46` | `tests/test_substrate_embed_lane.py::TestSubstrateEmbedLane::test_welford_large_offset_and_constant_column_stability` |
| 空集与零正样本安全评测 | 查询无相关标准批号或曝光日志全负无点击；直觉处理易导致：计算 `Recall/NDCG` 或 `rank_1_clicks` 时发生 `0/0` 除零 | 显式判定空正样本并返回 `EMPTY_RELEVANT_SET` / `EMPTY_POSITIVE_SIGNALS` | `src/paint_batch_recall/coating_audit_book/audit_verifier.py:16` | `tests/test_coating_audit_book.py::TestCoatingAuditBook::test_empty_relevant_ids_returns_safe_zero_metrics` |
| 多路异构分数融合与位置纠偏 | BM25 分数 `[0..35]` 与向量余弦 `[-1..1]` 直接相加且首屏偏置严重；直觉处理易导致：单路放大 100 倍即垄断融合排序，尾部高质批号被淹没 | 经验分位数校准 + RRF 秩融合 + clipped IPS 纠偏，保持尺度不变 | `src/paint_batch_recall/coating_rrf_merger/fusion_calibrator.py:17` | `tests/test_coating_rrf_merger.py::TestCoatingRrfMerger::test_heterogeneous_score_scaling_does_not_alter_fusion_order` |
| 版本与参数变更缓存自动失效 (限运版本换版或 `rrf_k` 调整后仍命中陈旧融合缓存) | 继续放行新版本已禁运的低闪点涂料 | 以 `SHA-256(code_version, edition_id, edition_digest, rrf_k, signature)` 作缓存键 | `src/paint_batch_recall/coating_rrf_merger/fusion_calibrator.py:62` | `tests/test_coating_rrf_merger.py::TestCoatingRrfMerger::test_cache_invalidates_when_embargo_edition_changes` |

## 4. 核心不变式与一致性约束

- 守恒不变量：每次全链路召回满足 `total_candidates == allowed_count + blocked_count`，即所有输入目录批号非放行即进入拦截台账。
- 数值精度不变量：`stable_logsumexp` 在 `±500` 极值下相对 50 位 `Decimal` Oracle 误差 `< 1e-6`，`stable_softmax` 概率和严格为 `1.0`。
- 尺度与换版不变量：任一召回通道整体乘以正数常数倍率不改变最终融合排序；任意限运版本变更自动切换 `edition_digest` 并失效陈旧缓存。

## 5. 运行边界与非目标范围

- 当前危化限运规则聚焦闭杯闪点、VOC 含量与 UN 包装类别，不包含混装化学反应矩阵（如强氧化剂与有机过氧化物隔舱配载）。
- 买家指标硬拦采用「微超标 + 紧缺库存」降级保留策略：超出上限不超过 `buyer_metrics.tolerance_ratio` 且 `stock_liters` 不低于 `scarce_stock_min_liters` 的批号进入可施工排序单，同时出具 `source=BUYER_METRIC` 的降级保留凭证；其余买家指标违规仍硬拦为 `BUYER_METRIC` 拦截记录。买家指标阈值摘入融合缓存键，任何改动都会失效旧排序并强制重算。
- 无生效限运版本时，`hot_berth` 泊位按 `hazmat_defaults.hot_berth_flashpoint_min_c` 与 `hot_berth_max_voc_g_per_l` 同时接管闪点与 VOC 上限，不回退为只校验闪点。
