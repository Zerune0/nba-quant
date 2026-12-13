# 盘中退出和仓位风控前向模拟

## 冻结协议

纽约时间 2026 年 12 月 13 日冻结。12 月 14–19 日，每天使用已独立赛前登记的场中研究比赛，最多六场。首三节末各为一个决策机会。数据源缺口保留记录，不在赛后替换比赛。现有模型实验规则保持原样。交易只读取其既有冻结全场模型的概率。

每次最多投入 10 单位，单场未平仓成本上限 10，组合未平仓成本加待成交占用上限 30，初始现金 1,000。扣费后概率减卖价至少 0.03 才开仓，已开仓时，在后续节间净买价高于模型概率至少 0.02 才尝试退出。一次成交后不再开仓。未售的份额继续持有到核验后的兑付。使用情景延迟 1 秒，在随后 12 秒内首份新鲜盘口上模拟主动 IOC。报价发布和本机接收时间必须在相应窗口内。每档最多使用显示深度的 25%，同一盘口版本的深度不得重复记为可用。收费基于赛前读到的市场费率字段，无法确认时不登记该交易市场。

成交率分母为生成的模拟 IOC 指令，分子为有任意数量成交的指令。单列无信号、订单未成交、部分成交和退出成交。最大盘中回撤按有足够实时买盘时的扣费后清算权益估值，另列按成本计未平仓时的实现回撤、无法完整估值的时点数、资金占用和期末未平仓。若仍有未结算持仓，净收益保持缺失。无合格盘口的机会没有模拟成交。公开盘口用于本地回放，无法证明实盘会获得相同的成交。

Polymates 的公开 NBA 接口检查返回 HTTP 503，因此该批只在合法可读取的 Polymarket 公开盘口上验证本地引擎。两平台的费率和成交不可互换。历史测试单和单元测试全部排除。当前发布的是冻结规则与运行代码，实际比赛结果以后续结算记录为准。

## 运行

```bash
python nba_portfolio_capture.py prepare SPORTS_DIR MARKET_DIR experiments/portfolio-forward/protocol.json GAMMA_EVENT_SLUG
python nba_portfolio_capture.py capture SPORTS_DIR MARKET_DIR experiments/portfolio-forward/protocol.json
python nba_portfolio_capture.py settle-market MARKET_DIR
python nba_portfolio_capture.py assemble experiments/portfolio-forward/protocol.json INPUT.json --pair SPORTS_DIR MARKET_DIR
python nba_portfolio_forward.py experiments/portfolio-forward/protocol.json INPUT.json REPORT.json
```

采集与独立的 ESPN 直播流程同时运行。在组合汇总时，以多个 `--pair` 同时传入多场目录。未能登记的预定日期或比赛 ID 以 `--gap` 加入。原始快照保留在本地。按同一输入重新运行将重建相同的组合账本，不跨进程追加交易。每次输出另存新文件。
