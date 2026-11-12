# NBA Quant

NBA 胜率研究与 Polymates 模拟交易接入项目。

当前阶段：**只读市场数据采集**。尚未实现胜率模型、交易信号或下单。

## 运行

需要 Python 3.10+，无需第三方依赖或 API key：

```bash
python3 nba_readonly.py
```

程序从 Polymates 官方公开 REST API 获取 NBA 事件，读取完整事件详情，仅导出未结束比赛的全场胜负盘（moneyline），排除总冠军、MVP、让分、大小分和球员数据盘。

输出保存在 `data/`：原始 JSON 快照和 UTF-8 CSV。每次运行生成独立快照。

## 数据解释

- `outcome_0` / `outcome_1` 保留接口返回的球队顺序；价格与买卖报价对应 `outcome_0`，不要假定它一定是主队或客队。
- `fetched_at_utc` 是本机获取时间，不是交易所报价时间；`quote_timestamp_utc` 暂留空。
- `game_start_utc` 来自 `game.startTime`，不是事件创建时间。
- 这些是市场目录报价，尚未验证订单簿深度、行情新鲜度或可成交性。
- 没有模型时，`model_probability` 为空，`signal` 为 `NOT_EVALUATED`。
- 完整订单簿和联赛持仓接入需要另行验证官方 API key 与联赛权限。不要把密钥写入代码、聊天或提交记录。
- 网站后端公开代码存在旧订单簿缓存及合成报价回退，后续模拟交易验证应检查数据降级。

## 已验证

2026-11-12：成功扫描 11 个 NBA 事件，筛出 7 场未结束比赛的全场胜负盘。此数量是当次采集结果，不代表完整 NBA 赛程或未来运行结果。

## 后续

1. 将市场与独立 NBA 赛程、球队及比赛状态匹配。
2. 接入并验证胜率模型，记录训练与评估方法。
3. 读取联赛订单簿、持仓与成交，增加行情过期和重复订单保护。
4. 经单独授权后测试小额模拟订单；当前不执行任何交易。

## 官方资料

- [Polymates Agents & API](https://poly.floatingkeys.com/developers)
- [REST / MCP / scripts 文档](https://github.com/acashmoney-aura/polymates/blob/main/docs/API.md)

市场数据来自 Polymarket，经 Polymates 提供；本项目与两者无关联。运行产生的数据默认仅保存在本机。
