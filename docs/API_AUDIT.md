# Polymates 接口核查

检查日期：2026-11-12，纽约时间约 11:22。全部线上探测为匿名 GET，没有读取会话、创建密钥或提交订单。

部署地址：`https://polymates-api-3px2gz5ida-ue.a.run.app`

## 线上实测

| 路径 | HTTP | 结论 |
|---|---|---|
| `/api/events?tag=nba&limit=1` | 200 | 对象 `{total, events}`，当时 total=11 |
| `/api/events/nba-tor-phi-2026-11-12` | 200 | 完整事件，含比赛及 markets |
| `/api/markets/6428668` | 200 | 单个市场，不是订单簿 |
| `/api/markets/6428668/history?range=1h` | 200 | 返回 60 个 `{t,p}` 点 |
| `/api/markets/6428668/book` | 400 | 匿名调用被拒绝，提示没有联赛 |
| `/api/me` | 401 | 需要官方 API key 或会话 |
| `/api/stream` | 401 | 未认证时空错误响应 |
| `/api/live/status` | 200 | 当时 3000 个订阅市场，8 个连接均打开 |
| `/api/live` | SSE | 匿名连接三秒收到 `: connected` 与行情更新；主动限时断开 |

原始检查结果保存在本机 `data/api_audit_*.json`。重跑：

```bash
python3 tools/audit_public_api.py
```

此脚本探测 JSON 端点，不持续订阅 SSE。不要以某一次 200 视为持续可用保证。

## 字段与身份的准确解释

1. 网站内部 `yes` 指 `outcomes[0]`，`no` 指 `outcomes[1]`，即使标签是球队名。猛龙/76人的该市场中 `yes` 是猛龙；不表示主队。
2. `price` / `polymarketPrice` 为展示价格：价差不超过 0.10 且双边存在时取中点，否则取最近成交价，再退回目录价格。不是可保证成交的买入报价。
3. 未传 `league` 时，`enabled=true` 与 `settled=false` 不能证明某个特定联赛允许交易或尚未结算。
4. `/book` 在实现中始终解析联赛；有身份但不传 league 时选择首个联赛。实际接入应显式传自己的 league ID，不能默选。无效 ID 不能用来测试权限。
5. `exchange` 联赛的 price、买卖价与订单簿来自联赛，`polymarketPrice` 和历史仍来自 Polymarket，不能混作同一成交场所。
6. API key 代表用户在其全部联赛中的权限，未发现只读 scope。只读限制必须由本机连接器自行执行，不能声称密钥自身只读。采用 Authorization header，不在 URL 中放凭证。

## 数据来源与新鲜度

公开后端通过 Gamma 获取目录，通过 CLOB HTTP 获取订单簿和价格历史，通过 Polymarket public market WebSocket 更新部分市场的最佳报价与成交价。网站向客户端提供 SSE，不是直接提供该上游 WebSocket。

`/api/live` 的普通消息：`{t, u}`，其中 `t` 是网站批次生成时间（毫秒），`u` 每项为 `[marketId, displayedPrice, bestBid, bestAsk, lastTrade]`。它不是完整订单簿；某市场没有更新也不代表报价仍新鲜。代码最多订阅 3000 个市场；实际返回数量与部署配置可能变化。批次时间不是交易所事件时间。

历史的 `t` 为 Unix 秒，`p` 为第一个结果的历史价格。代码请求 1h/6h 时 fidelity=1，1d=5，1w=30，1m=180，all=720（分钟）；这不是 tick 级数据或历史深度。历史获取失败时会返回旧缓存或空数组，200 不能证明上游正常。

## 模拟成交的限制

以下来自公开代码，未对线上账户进行成交测试：

- mirror 按选定结果 token 的订单簿逐档模拟成交，市场买单的 amount 是支出预算，size 用于份数；限价单用 price 和 size。
- 市价单可只花掉部分预算，但订单状态仍标记 filled；必须检查 fills、filled、notional，不能仅凭 status 判断预算全部成交。
- 另一结果的报价不能仅靠目录中点直接计算成交；mirror 成交会读取该结果自己的 token 订单簿。
- 订单簿获取失败时，后端可以返回没有过期上限的旧缓存，或以目录价 ±0.01 生成每侧 1000 份的合成盘口。
- `/book` 仍会返回 `source=polymarket`，没有 fetchedAt、stale 或 synthetic 标识。**仅靠该响应无法可靠识别降级，不能承诺本机适配器能检测所有合成盘口。**
- 代码没有向上游提交真实交易或占用上游流动性；多个模拟订单可能重复利用同一市场深度。因此它适合前向模拟，不是严格的可实现成交证明。
- 未看到下单幂等键或市价单自定义滑点上限的实现；网络超时后不应盲目重发，应先核对订单和成交。

正式模拟执行前，应优先使用限价与明确的 league ID，核对资金、份数、tick、成交明细；若要求严格真实深度，需独立交叉验证上游盘口或由网站增加新鲜度与降级标记。

## 使用支持与证据边界

网站开发者页面和官方文档明确提供 REST、MCP、托管机器人，支持这些渠道的程序化模拟交易。未确认单独允许网页自动点击交易的规则；不需要依赖该方式。公开接口可用不等于获得数据再分发许可，本项目采集数据继续保存在本机。

公开代码基准：`acashmoney-aura/polymates` commit `308059aa7ce7db838fc369e54b46715b53377727`。公开仓库代码不等于部署版本证明；上面的 HTTP 结果是本次部署实测，成交及缓存细节是代码审阅结论。

- [官方 Agents & API](https://poly.floatingkeys.com/developers)
- [行情来源、展示价、缓存与回退](https://github.com/acashmoney-aura/polymates/blob/308059aa7ce7db838fc369e54b46715b53377727/server/src/polymarket.ts)
- [序列化、结果顺序与订单簿联赛要求](https://github.com/acashmoney-aura/polymates/blob/308059aa7ce7db838fc369e54b46715b53377727/server/src/agent-api.ts)
- [鉴权与 SSE 路由](https://github.com/acashmoney-aura/polymates/blob/308059aa7ce7db838fc369e54b46715b53377727/server/src/index.ts)
- [模拟成交实现](https://github.com/acashmoney-aura/polymates/blob/308059aa7ce7db838fc369e54b46715b53377727/server/src/engine.ts)

## 后续网页只读核验

2026-11-12：已登录浏览器的联赛页面与比赛交易面板均显示 mirror 模式。猛龙对76人事件显示比赛时间及交易面板；深度面板部分最佳买卖价显示为横线，不能据此声称完整盘口健康。没有提交金额、订单或创建密钥；也未提取会话以调用认证 API。认证 Python 检查仍待用户在本机隐藏输入官方 API key 后运行。

后续用户提供的终端输出显示：官方密钥认证成功，指定 mirror 联赛订单簿返回21个买档与30个卖档，订单数为0。代理未取得密钥，也未在代理环境重跑认证。此更新取代上段当时“待用户运行”的状态，不改变盘口新鲜度和合成回退仍不可验证的限制。

2026-11-13：通过匿名 `/api/markets/{id}` 对四场已结束比赛核对 `resolved` 与 `payout`，与独立赛果4/4一致。新增全场类型、球队和事件日期检查；不证明 mirror 联赛余额结算或任何成交。细节见 [结算核验说明](RESOLUTION_AUDIT.md)。
