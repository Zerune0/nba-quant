# 公开市场结算与独立赛果核对

```bash
python3 nba_resolution_audit.py --markets 6428668 6428670 6428671 6428673
```

仅 GET 官方公开的指定市场详情，不登录、不使用密钥、不下单。输出 `data/resolution_audit.json`。

检查返回市场 ID、事件日期、双方球队、全场 moneyline 类型以及 question 与 eventTitle 一致。只有独立比赛明确 final、比分合法且非平局，市场明确 resolved，二元 payout 合法时才比较胜者。`[0.5, 0.5]` 单独列为退款或均分；未结束、未结算、身份不确定和结果分歧分别标记，不能当成核对成功。

2026-11-13只读实测：11月12日 TOR–PHI、DET–WAS、DAL–MIN、CHA–PHX 四场，独立比分胜者与市场 payout 均一致。这只是四场回顾性接口核验，不是预测命中率。

市场全局 payout 不证明指定 mirror 联赛的余额已正确结算，也没有验证下单、成交或盈利。工具始终保留 `league_cash_settlement_verified=false` 和 `orders_submitted=0`。独立数据导入另检查其主客胜标记与比分冲突；冲突数据停止发布。
