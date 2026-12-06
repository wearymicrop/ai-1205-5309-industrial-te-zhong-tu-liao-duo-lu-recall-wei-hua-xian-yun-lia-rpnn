# 规格契约 · `paint_batch_recall`

## 1. 模块输入输出与 DAG 依赖边界

模块依赖保持严格单向无环（DAG），跨子包导入仅通过 `__init__.py`、`contracts.py` 或 `service.py`：

1. `resin_lex_retriever`：无内部业务模块依赖。接收 `PaintBatchRecord` 语料与 `LexQueryRequest`，输出 `LexLaneOutput`（按 `(bm25_score, batch_id)` 降序）。
2. `substrate_embed_lane`：无内部业务模块依赖。接收 `PaintBatchRecord` 与 `DenseQueryRequest`，通过 Welford 在线方差标准化理化向量并与哈希语义投影拼接，输出 `DenseLaneOutput`。
3. `flashpoint_ban_repo`：依赖 `core.hazmat_wal`。管理 `PortEmbargoEdition` 与 `EmbargoRuleEntry` 的持久化、半开生效时间窗 `[effective_start, effective_end)` 重叠检查及 `lock_version` CAS 乐观锁推进。
4. `hazmat_port_guard`：依赖 `core.hazmat_wal`、`flashpoint_ban_repo.contracts`、`flashpoint_ban_repo.service`。对候选涂料批号执行固定优先级顺序 `(priority, rule_id)` 规则仲裁，输出 `PortGuardVerdict` 与 `HazmatInterceptRecord`。
5. `spec_pos_debias`：无下游模块依赖。从展示日志计算位置倾向分数，采用 max-shifted Softmax/LogSumExp（`±500` 安全平移）计算 clipped IPS 权重，并对空相关集输出显式 `EMPTY_RELEVANT_SET` 诊断码。
6. `coating_rrf_merger`：依赖 `core.hazmat_wal`、`resin_lex_retriever.contracts`、`substrate_embed_lane.contracts`、`flashpoint_ban_repo.contracts`、`flashpoint_ban_repo.service`、`hazmat_port_guard.contracts`、`hazmat_port_guard.service`、`spec_pos_debias.contracts`、`spec_pos_debias.service`。执行异构分数 RRF+分位数校准、IPS 纠偏、危化拦截联动，并以 `SHA-256(code_version, policy_hash, ban_edition_id, ban_digest, query_key)` 隔离陈旧缓存。
7. `coating_audit_book`：依赖 `core.hazmat_wal` 及上述 6 个子包的 `contracts` / `service`。执行端到端编排、Recall@K / NDCG@K 计算、守恒校验与审计落盘。

## 2. 核心数学模型与数值约束

- **多字段 BM25**：
  $$S_{\text{BM25}}(q, d) = \sum_{f} w_f \sum_{t \in q} \text{IDF}(t) \cdot \frac{\text{tf}_{t,d,f} \cdot (k_1 + 1)}{\text{tf}_{t,d,f} + k_1 (1 - b + b \cdot |d_f| / \text{avgdl}_f)}$$
- **Welford 稳定标准化**：单趟计算均值与二阶中心矩 $M_2$，方差 $\sigma^2 = M_2 / n$，特征标准化输出 $(x - \mu) / \sqrt{\sigma^2 + \varepsilon}$，当输入全为常数或含 `1e5` 大偏置时保证无 `NaN` 且不发生灾难性抵消。
- **Max-shifted LogSumExp / Softmax**：给定对数几率 $z \in [-500, 500]$，令 $m = \max(z)$，计算 $m + \log \sum_i \exp(z_i - m)$，与 50 位 `Decimal` 基线误差 `< 1e-6`。
- **异构分数校准与 RRF + IPS 融合**：
  $$S_{\text{fuse}}(d) = \alpha \cdot \text{Quantile}_{\text{lex}}(d) + \beta \cdot \text{Quantile}_{\text{dense}}(d) + \gamma \cdot \left(\frac{1}{k + r_{\text{lex}}(d)} + \frac{1}{k + r_{\text{dense}}(d)}\right) \cdot \text{clip}(\text{IPS}(d), 1, w_{\max})$$
  对任一路原始打分乘以正数常数倍率，排序结果保持完全不变。
- **守恒不变量**：任意请求均满足 `total_candidates == len(allowed_candidates) + len(intercepted_records)`。

## 3. 退化与拦截原因码

| 原因码 | 语义说明 |
|---|---|
| `EMB_WINDOW_OVERLAP` | 同口岸及危化类别存在重叠的 `[start, end)` 限运生效窗 |
| `STALE_LOCK_VERSION` | 限运版本提交的 `expected_lock_version` 与库内当前版本不匹配 |
| `FLASHPOINT_BELOW_PORT_MIN` | 批号闭杯闪点低于口岸或船舱最低允许闪点阈值 |
| `PORT_UN_CLASS_EMBARGO` | 批号 UN 危化包装等级处于目标口岸禁运清单 |
| `BERTH_VOC_EXCEEDED` | 批号 VOC 含量超出靠泊涂装区环保上限 |
| `EMPTY_RELEVANT_SET` | 评测查询无关联正样本或曝光日志全负，跳过除零并记空集码 |
| `CACHE_CONFIG_STALE` | 限运版本或融合超参发生变更，旧融合缓存键已自动失效 |
