# 模型输入与报价比较

当前已接入独立比赛数据的 Elo 赛前研究基准，见 `SPORTSDATAVERSE.md`；尚未验证交易收益。历史 Elo 基准见 `ELO_BASELINE.md`。这个模块只接收外部预测，不会从市场价格制造独立预测。

## 无模型运行

```bash
python3 nba_readonly.py
python3 nba_signals.py
```

比较工具默认读取 `data/` 中文件名最新的 moneyline CSV，并将逐场结果保存到本机 `data/nba_comparison_*.json`。没有预测的比赛为 `NOT_EVALUATED / NO_MODEL_PREDICTION`。

## 接入模型

模型输出 JSON 数组，每项含以下字段：

| 字段 | 含义 |
|---|---|
| market_id | 对应市场 ID，使用字符串 |
| event_slug | 与该市场比赛完全对应的事件 slug |
| team | 被预测球队的标准缩写，必须与该行 outcome_0_team 相同 |
| probability | 0 到 1 的数值，不是百分数；必须来自真实模型输出 |
| model_id | 可追踪的模型版本名称 |
| generated_at_utc | 预测生成时间，含时区 |
| data_cutoff_utc | 模型所用数据的最晚时间，含时区 |

```bash
python3 nba_signals.py --quotes data/nba_moneyline_TIMESTAMP.csv --predictions data/model_predictions.json
```

上面的 TIMESTAMP 是文件名占位符。先生成预测，再采集报价；要求 `data_cutoff <= generated <= fetched_at <= 当前时间`。预测与本机报价观察时间默认都不能早于当前时间 300 秒。可通过 `--max-age-seconds` 明确调整研究窗口，不能把这个设置当作上游行情新鲜度证明。

程序仅比较第一个结果对应球队的 `probability - outcome_0_ask`，输出每份合约的毛差值。没有建模手续费、滑点、结算取消条款或模型误差，不等于预期净收益。第二支球队的真实买价尚未接入，因此不推导其买入建议。

`MODEL_ABOVE_ASK` 只是数值比较结果，不是自动买入指令。所有结果都固定 `execution_allowed=false`；没有资金分配或订单接口。

## 已验证与尚未完成

- 离线测试涵盖缺少模型、错误球队、无效概率、输入过期、时间顺序错误和使用卖价而非展示价的计算。
- 用户提供的 2026-11-12 终端结果显示，官方身份与 mirror 联赛订单簿读取成功，`orders_submitted=0`。这是用户运行输出，未提取其密钥或在代理中重跑认证。
- 已完成截至 2015 年的历史评估，并通过 SportsDataverse 当前数据运行现代 Elo 基准；尚未验证市场交易收益。
- 认证订单簿检查目前是独立工具，不会自动写入公共报价 CSV。比较模块当前使用公共目录报价；即使认证工具读取成功，也不能声称比较用到了认证深度。
