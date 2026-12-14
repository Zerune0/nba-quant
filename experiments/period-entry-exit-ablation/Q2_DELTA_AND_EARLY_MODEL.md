# 第二节盘口增量与早期模型增量实验

两个实验独立于冻结四组交易验收。盘口实验只读已登记的 30 场第二节到达盘口缺口。模型实验只用 2026 年 10 月 27 日至 11 月 1 日的数据。已合格的 60 场、此前的 129 场和冻结交易参数均未用于模型拟合或选择。

## Q2 到达盘口重建

固定上一轮的 30 场缺口，使用相同的体育源 5 秒延迟、订单到达 1 秒延迟和 12 秒等待。以同一 token 的原生完整快照为起点，逐档应用价格与新数量，零数量删除价位。验证原生文件和 provenance SHA-256。对归档明示的镜像，用二元合约的互补 token、反向价格与买卖方向、记录的到达偏移和序列偏移重建。仅在源时间与接收时间均不早于模拟到达、且重建最优买卖价与交易所消息一致时认定恢复。遇到无法确认的镜像、时钟、同毫秒顺序、跳档或报价冲突时中断重建。

| 核验结果 | 场数 |
| --- | ---: |
| 原 Q2 有信号盘口 | 81 |
| 原 Q2 有同侧到达后原生快照 | 51 |
| 缺口 | 30 |
| 只用直接保留的原生增量通过 | 0 |
| 加入已校验 provenance 后，找到到达后的同侧重建状态 | **9** |
| 尚无通过校验的到达后重建状态 | **21** |

原生快照和重建证据合计覆盖 60/81 场。有 1 场还在到达前用另一个原生快照完整复核了之前的重建链。到达候选的逐档数量来自重建链，交易所最优报价只独立核对了价格，归档也没有逐小时连续性的证明。9 场不计为成交或新比赛。有一场原来已因节末比分修订被拒绝，盘口恢复也不改变该资格。

[仅原生增量审计](q2-native-delta-coverage.json) · [含 provenance 的逐档审计](q2-provenance-delta-coverage.json) · [归档及镜像规则](https://archive.pendulumflow.com/formats/v3.1) · [交易所事件结构](https://docs.polymarket.com/market-data/realtime-data)

## 在纯盘口之上加篮球特征

按日期顺序，10 月 27–29 日拟合固定惩罚系数的 logistic 残差模型，19 场、54 个节间。10 月 30 日至 11 月 1 日在同一批 19 场、47 个节间上验证。以原生盘口中间价的 logit 为偏置，按比赛等权评分。研究的是全场胜率。分差按剩余时间尺度调整。节末阵容由开场首发、已发生换人和场上动作推断，球员评分只来自上一赛季收缩后的每 36 分钟得分。已推断阵容只代表节末时点。没有使用下节阵容或本场终场球员数据计算评分。

| 模型 | 准确率 | Log Loss | Brier |
| --- | ---: | ---: | ---: |
| 纯盘口 | 82.46% | 0.3866 | 0.1208 |
| 盘口＋分差、剩余时间 | 84.21% | 0.3809 | 0.1187 |
| 盘口＋分差、剩余时间、阵容 | 82.46% | 0.4164 | 0.1344 |

分差与剩余时间在三个验证日都略有改善，但数据量不足以确立可重复优势。当前阵容评分在两个验证日明显变差，暂缓采用。47 个时点均推断出阵容，未知阵容组为空，未获得对未知阵容填充策略的验证。比赛逐回合数据来自赛后档案，仍缺原始体育消息接收时间和修订历史。

## 新样本补充

12 月 13 日手动核对 4 场新完赛，4 场结算均可核对，4 场三节结束时间可复核。有原赛前窗口盘口的 1 场三个节间均缺合格盘口。归档在本次请求时对 12 月 13 日 23 UTC 与 12 月 14 日 00 UTC 返回 404。此次新增合格场次为 0，累计仍为 60/100。冻结四组净收益、成交率与最大回撤留空。自动采集保持暂停。

[早期逐节模型结果](early-basketball-incremental.json) · [新增场次资格](manual-supplement-20261213.json) · [新增归档收据](manual-supplement-books-20261213.json) · [冻结规则](policy-lock.json)

## 复现

先按[覆盖核验说明](COVERAGE.md)准备 91 场的完整盘口归档，再另行准备[早期开发档案](REPORT.md)。PyArrow 26 用于读取盘口。可用已校验本地缓存运行，只有显式添加 one-shot 选项才会读取缺失的 provenance 文件。

    python26env nba_q2_delta_audit.py HOLDOUT_COVERAGE.json HOLDOUT_BOUNDARIES.json HOLDOUT_ARCHIVE HOLDOUT_PRIORS.csv.gz HOLDOUT_BOOK_OUTPUT Q2_NATIVE.json
    python26env nba_q2_delta_audit.py HOLDOUT_COVERAGE.json HOLDOUT_BOUNDARIES.json HOLDOUT_ARCHIVE HOLDOUT_PRIORS.csv.gz HOLDOUT_BOOK_OUTPUT Q2_PROVENANCE.json --with-provenance --fetch-provenance
    modelpython nba_early_market_features.py EARLY_ARCHIVE EARLY_PRIORS.csv.gz EARLY_BOOK_OUTPUT HISTORICAL_SCHEDULE.json PLAYER_BOX_2026.parquet PLAYER_BOX_MANIFEST.json EARLY_RESULT.json
