# 历史比赛逐事件重放

使用 ESPN 逐回合的原始事件时钟，按事件序号更新累计比分、本节比分及球队出手、命中、罚球、篮板、抢断和失误。相同计时点内保留事件先后顺序。输出最多最近 20 条事件增量。球队技术统计由事件类型推导，需进一步与正式技术统计核对。比分和状态生成只读取到当前事件。

```bash
python nba_event_replay.py /path/to/play_by_play_2026.parquet /path/to/schedule/games.json /path/to/new-replay.json --limit 24
python -m unittest discover -s tests -p test_nba_event_replay.py
```

使用项目的研究依赖。首轮对固定排序的 24 场回放，5 场共 2,603 条事件通过，19 场因节内时钟异常被隔离。通过的比赛均与独立赛程提供的终场比分核对。该批样本用于工程检查。进入模型比较前，需要审计异常时钟与技术统计覆盖率。下一阶段分别拟合全场胜率与单节胜平负，参数只在早期赛季选择，再锁定用于后期检验。
