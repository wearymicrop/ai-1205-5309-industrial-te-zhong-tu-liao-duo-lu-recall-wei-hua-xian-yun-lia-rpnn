> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# paint_batch_recall — 工业特种涂料多路召回与危化限运禁售库位联动引擎

面向船厂涂装工程师与危化品物流调度台的纯 Python 3.11 标准库多路召回引擎，围绕树脂化学体系、底材防腐规格与危化闪点/口岸禁运台账开展多路检索、位置纠偏融合与可溯源禁运拦截。

## 架构与模块职责

- `resin_lex_retriever`: 基于树脂类型、防腐标准号、底材词元与固化配比字段加权 BM25 倒排检索。
- `substrate_embed_lane`: 融合字符哈希投影与理化属性（闪点、VOC、干膜厚度、耐温上限）的 Welford 标准化稠密向量检索。
- `flashpoint_ban_repo`: 管理 SQLite WAL 危化闪点限运与口岸禁运台账，校验 `[start, end)` 半开时间窗重叠及 CAS 乐观锁换版。
- `hazmat_port_guard`: 依据确定性规则优先级仲裁船用涂料批号的闭杯闪点、VOC、UN 危险品类别与口岸禁运约束，单条规则同时判定三维危化条件；无生效限运时按泊位类型（`SEA_HOLD` / `HOT_BERTH`）接管配置默认上限；买家指标硬拦对微超标紧缺库存出具降级保留凭证，并按来源（`PORT_EMBARGO` / `BUYER_METRIC`）与口岸禁运分记。
- `spec_pos_debias`: 基于展示位置曝光日志估计逆倾向权重（IPS），采用 max-shifted LogSumExp/Softmax 稳定数值并处理空相关集。
- `coating_rrf_merger`: 执行分位数/RRF 异构分数校准与 IPS 纠偏融合，结合 `SHA-256` 策略与限运版本摘要实现缓存自动失效。
- `coating_audit_book`: 编排端到端检索与危化联动核验，落盘审计账本并检验守恒指标与历史重放一致性。

## 快速运行

```bash
# 运行标准全链路演示（输出 JSON）
PYTHONPATH=src python3 -m paint_batch_recall.cli demo

# 运行脏数据与退化场景演示（异构尺度放大、极值 logits、陈旧乐观锁、重叠限运窗、热泊位兜底、买家指标降级）
PYTHONPATH=src python3 -m paint_batch_recall.cli degraded

# 启动标准库 HTTP API 服务（默认端口 18409）
PYTHONPATH=src python3 -m paint_batch_recall.server --host 0.0.0.0 --port 18409

# 运行单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

## HTTP 路由清单

- `GET /healthz`: 服务探针与 WAL 池状态
- `GET /routes`: 路由清单
- `POST /api/lex/search`: 树脂词法 BM25 召回
- `POST /api/dense/search`: 底材理化向量召回
- `POST /api/bans/register`: 注册危化限运版本（校验半开时间窗与乐观锁）
- `POST /api/bans/promote`: 推进限运版本生效状态（CAS 乐观锁）
- `POST /api/guard/evaluate`: 危化口岸规则仲裁与批号拦截
- `POST /api/recall`: 多路校准融合召回与禁运批号联动输出
- `GET /api/audit/records`: 查询审计台账与守恒校验记录
