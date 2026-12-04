# 测量口径与验收计划

正式性能与精度评测走 rsi-eval MCP，遵循 RSI 的测量口径铁律：同会话 A/B、冻结模板与负载、保留 raw JSON 与 server.log、降级 counter 为 0。

## 主指标

| 指标 | 定义 | 目标 |
|---|---|---|
| TTFT | 首 token 到达时间（ms），P50/P95 | ≤ 0.5 × 基线 |
| TPOT | 每输出 token 时间（ms），P50/P95 | ≤ 0.5 × 基线 |
| 吞吐 | 总输出 token/s（固定并发） | ≥ 2 × 基线 |

基线：同机同权重的最新 vLLM 与 SGLang，取两者较优值。

## 验收门

1. 数值：8K 贪心生成与 transformers 参考实现逐 token 一致（前 64 token）。
2. 质量：GSM8K 5-shot 不退化（≤0.5 pp）。
3. 资源：8 卡显存峰值 < 78 GiB/卡，无 OOM。
4. 稳定性：连续 30 分钟压测无崩溃、无泄漏。

## 证据

- 每臂：`run_id`、`eval_get_result`、raw JSON、`server.log`、构建身份（外层 commit + 引擎 commit + binary SHA256）。
- 落盘：`bench/results/<date>-<engine>-<workload>.json`。
- 容器：镜像 digest + `owner=will` 标签。

## 阶段

- M0：权重加载与校验（当前）。
- M1：单卡 8K 贪心与 transformers 对齐。
- M2：TP=8 + 连续批处理，跑通 C1-8K。
- M3：自定义 kernel，C1-8K 达到 2×。
- M4：C8/C32 吞吐达到 2×。
- M5：64K / 1M 长上下文。
