# 当前赛季：从独立比赛数据到只读比较

## 默认运行：无需密钥

已找到并验证 SportsDataverse 发布的 CC BY 4.0 NBA 结果与赛程，当前赛季流程不再被 BDL 密钥阻塞：

```bash
python3 run_nba.py --refresh-data
```

本机已经完成一次真实数据端到端运行。数据来源、SHA-256 核验和现代评估结果见 [SportsDataverse 说明](SPORTSDATAVERSE.md)。下文 BDL 路线保留为可选替代。

## 当前状态

- Polymates 匿名市场读取已实测。
- 用户本机终端结果已显示官方 API key、mirror 联赛和订单簿读取成功；没有下单。
- 历史 Elo 基准已在 2013–2015 赛季真实结果上验证。
- 当前赛季 BDL 连接器、独立赛程匹配、Elo 前向更新和完整只读研究流程已实现。
- 已通过 SportsDataverse 真实当前赛季数据运行；不需要 BDL key。离线端到端测试另用明确标记的合成夹具，不与真实评估混淆。

## 第一步：独立数据

来源：[BALLDONTLIE 官方 NBA API 文档](https://docs.balldontlie.io/)。文档列出 Teams、Players、Games 为免费端点，免费额度 5 次/分钟。使用者仍需自己的 BDL 账号和 key；本项目不自动注册、接受服务条款、购买套餐或开通收费试用。

BDL key 只发往 `https://api.balldontlie.io/v1/games`，采用 `Authorization: KEY`（没有 Bearer）。Polymates key 不能用在这里。程序在终端隐藏输入，凭证不保存、不进入网址、日志或仓库；重定向被拒绝。

```bash
python3 bdl_data.py --start-season 2022 --end-season 2026
```

这里 2026 是 BDL 的赛季开始年份，指 2026–27 赛季。默认收集日期到本机纽约日期之后七天，包含未来赛程。免费额度下每次请求间隔至少 12.1 秒；首次收集多个赛季可能需十几分钟。它只读取 Games，不需要付费的球员统计或伤病接口。

输出到本机 `data/bdl/games.json` 和 `data/bdl/raw/`。分页失败、重复 ID 或异常比分会停止，不把失败运行发布为新的完整数据。旧的 games.json 可能仍保留，使用前核对完成时间。结束的赛季可复用相同查询条件下的本机页缓存；当前赛季每次重新请求。原始页保留获取时间和 SHA-256 以便审计。

程序正常翻页不等于保证数据商覆盖了全部比赛。接口异常、状态缺失或数据完整性问题仍需检查。

## 第二步：一条命令完成只读研究

```bash
python3 run_nba.py
```

流程：

1. 读取独立比赛数据（默认 data/sdv/games.json；BDL 可用 --games data/bdl/games.json 指定）；没有文件就停止，不编造模型概率。
2. 从 Polymates 获取比赛市场，按**双方球队与 UTC 开赛时间**匹配独立赛程。不从 market 的结果顺序推断主客场。
3. 只使用纽约当天之前、状态明确为 final 的已结束比赛建立 Elo；当天比分一律不用于更新。
4. 为匹配唯一、尚未开赛、七天内的比赛生成第一个结果球队的概率。独立赛程数据超过 24 小时、最近历史缺失超过 14 天、球队样本少于 20 场等条件会阻止预测。
5. **生成预测后再获取一次新报价**，避免伪造预测时间或用旧报价展示当前机会。
6. 比较模型概率与第一个结果的卖价，输出本机 JSON 和中文 Markdown 报告。

目录：`data/runs/run_TIMESTAMP/`。文件包括 `report.md`、`report.json`、`predictions.json`、`schedule_checks.json` 和两次报价原始记录。若历史跨度支持，还生成 `validation.json`，使用固定 2025 赛季结束年作为前向评估起点。

`generated_at_utc` 是实际本机生成时刻，`data_cutoff_utc` 保守使用所消费快照的获取/完成时间。没有交易所报价原始时间，不能保证其新鲜度。模型输入与特征观察是当前快照，不是历史时间点的数据版本。

## 模型与结算限制

- 固定 Elo：K=20、主场100分、跨赛季偏差保留75%；未根据当前结果调参。
- 未提供明确中立场标记时，将数据商命名的 home 当作主场建模，并标记 `NAMED_HOME_ASSUMED`；NBA Cup Championship 已识别为中立场。该近似可能影响海外/中立场比赛。
- 不使用阵容、伤病、休息日或比分差；没有概率校准或统计显著性保证。
- 当前流程仅限**赛前**，不是比赛中途、第四节模型；已开赛或独立状态为进行中的市场不输出赛前比较。
- 只比较 `outcomes[0]`；没有用 `1 - 中点` 伪造另一球队的买入报价。
- 没有估计手续费、滑点、结算取消条款、仓位或资金曲线。`probability - ask` 是每份毛差值，不是净利润。
- 独立赛程匹配不能证明 Polymates 盘口上游实时。订单簿回退仍可能被服务器隐藏。
- Polymates 认证订单簿工具仍是独立验证模块；这个研究流程使用公开目录报价，不声称使用了认证深度。
- **所有输出的 execution_allowed 都为 false，orders_submitted 都为 0。没有自动下单代码。**

## 验证

```bash
python3 -m unittest discover -s tests -v
```

测试不使用真实 API key，不访问外部网络。覆盖赛季年份转换、生命周期、主客场与结果顺序、分页、重复游标、认证头、过期赛程、同日结果隔离、时间顺序，以及“预测后重读报价”的完整链路。

仓库 CI 在 Python 3.10 / 3.12 / 3.13 运行离线测试；本机通过不代表远程 CI 已完成，需查看 GitHub Actions。
