"""Run a read-only research pass: independent games -> forecast -> fresh quote comparison."""
import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from bdl_data import write_json, write_bytes
from nba_readonly import collect_snapshot
from nba_forecast import forecast, historical_report
from nba_signals import compare

CALCULATION_FILES=('run_nba.py','nba_forecast.py','nba_games.py','nba_identity.py','nba_elo_baseline.py','nba_signals.py')


def calculation_hashes():
    root=Path(__file__).resolve().parent
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in CALCULATION_FILES}


def comparisons(rows, predictions, checks, now):
    lookup={p['market_id']:p for p in predictions}
    results=[compare(row,lookup.get(row['market_id']),now) for row in rows]
    rejected={c['market_id']:c['reason'] for c in checks if c['status']!='PREDICTED'}
    for result in results:
        if result['reason']=='NO_MODEL_PREDICTION' and result['market_id'] in rejected:
            result['reason']=rejected[result['market_id']]
    return results,sorted(set(lookup)-{r['market_id'] for r in rows})


def run(games_path, output_root, fetch=collect_snapshot, clock=lambda: datetime.now(timezone.utc)):
    if not games_path.exists():
        raise ValueError('Independent game data missing. Run sdv_data.py (no key) or bdl_data.py with your own BDL key; no probabilities invented.')
    dataset_bytes = games_path.read_bytes()
    dataset = json.loads(dataset_bytes)
    run_dir = output_root / clock().strftime('run_%Y%m%dT%H%M%S%fZ')
    run_dir.mkdir(parents=True, exist_ok=False)
    code_hashes=calculation_hashes()
    write_bytes(run_dir/'independent_games.json',dataset_bytes)
    discovery = fetch(run_dir / 'discovery')
    write_json(run_dir/'discovery_rows.json',discovery['rows'])
    generated_at = clock()
    preds, checks, history = forecast(discovery['rows'], dataset, generated_at)
    write_json(run_dir / 'predictions.json', preds)
    write_json(run_dir / 'schedule_checks.json', checks)
    validation = None
    if any(g['season'] < 2025 for g in history) and any(g['season'] >= 2025 for g in history):
        validation, _ = historical_report(history, source=dataset['source'])
        write_json(run_dir / 'validation.json', validation)
    # Always acquire fresh quotes AFTER predictions. Do not backdate model timestamps.
    observed = fetch(run_dir / 'quotes')
    write_json(run_dir/'quote_rows.json',observed['rows'])
    now = clock()
    results,removed=comparisons(observed['rows'],preds,checks,now)
    if calculation_hashes()!=code_hashes:raise ValueError('Calculation source files changed during run; do not publish report')
    artifact_names=['independent_games.json','discovery_rows.json','quote_rows.json','predictions.json','schedule_checks.json']
    if validation is not None:artifact_names.append('validation.json')
    report = dict(created_at_utc=now.isoformat(), orders_submitted=0, execution_allowed=False,
                  independent_data_sha256=hashlib.sha256(dataset_bytes).hexdigest(),
                  independent_data_file='independent_games.json',forecast_generated_at_utc=generated_at.isoformat(),
                  calculation_code_sha256=code_hashes,
                  artifacts_sha256={name:hashlib.sha256((run_dir/name).read_bytes()).hexdigest() for name in artifact_names},
                  dataset_completed_at_utc=dataset['completed_at_utc'], source=dataset['source'],
                  discovery_markets=len(discovery['rows']), forecast_count=len(preds),
                  comparison_count=len(results), no_longer_listed_market_ids=removed,
                  statuses=dict(Counter(r['comparison'] for r in results)),
                  results=results, validation_available=validation is not None)
    write_json(run_dir / 'report.json', report)
    lines = ['# NBA Quant 只读研究结果', '', f'生成时间（UTC）：{now.isoformat()}',
             '', '订单数：0。所有结果仅用于研究，禁止自动执行。', '',
             '| 比赛 | 第一个结果球队 | 模型概率 | 卖价 | 每份毛差值 | 状态 |',
             '|---|---|---:|---:|---:|---|']
    def val(x):
        return '—' if x is None else f'{x:.4f}'
    for r in results:
        # Keep website text from injecting Markdown structure into the local report.
        title = str(r['game']).replace('|', '/').replace('\n', ' ')
        lines.append(f"| {title} | {r['team']} | {val(r['model_probability'])} | {val(r['ask'])} | {val(r['gross_edge_per_share'])} | {r['comparison']}: {r['reason']} |")
    lines += ['', '盘口上游时间与合成回退无法确认；未建模手续费、滑点、伤病、阵容或取消结算条款。',
              '本工具只使用赛前 Elo。没有提供比赛中途胜率或盈利保证。',
              '', '详情见 report.json、schedule_checks.json；独立数据的当前性和模型泛化能力仍需验证。']
    write_bytes(run_dir/'report.md',('\n'.join(lines)+'\n').encode('utf-8'))
    return run_dir, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games', type=Path, default=Path('data/sdv/games.json'))
    p.add_argument('--output', type=Path, default=Path('data/runs'))
    p.add_argument('--record-forward',action='store_true',help='Freeze newly generated eligible pregame forecasts in the local journal')
    p.add_argument('--shadow-calibration',type=Path,help='Optional frozen calibration assessment for shadow comparison only')
    p.add_argument('--refresh-data', action='store_true', help='Download verified SportsDataverse releases first; no key required')
    args = p.parse_args()
    if args.refresh_data:
        if args.games != Path('data/sdv/games.json'):
            p.error('--refresh-data uses data/sdv/games.json; omit --games')
        from sdv_data import collect
        from nba_games import ET
        current = datetime.now(ET)
        collect(2023, current.year + (current.month >= 10), Path('data/sdv'))
    if args.shadow_calibration and not args.record_forward:
        p.error('--shadow-calibration requires --record-forward')
    directory, report = run(args.games, args.output)
    if args.record_forward:
        from nba_forward import freeze_run
        frozen=freeze_run(directory,Path('data/forward'),args.shadow_calibration)
        write_json(directory/'forward_receipt.json',frozen)
        eligibility=str(frozen['eligible_for_primary']) if frozen.get('entry') else 'not applicable (no new record)'
        print(f'Pregame records frozen: {frozen["recorded"]}; primary eligible: {eligibility}')
    print(f'Finished: {directory.resolve()}')
    print(f'Forecasts: {report["forecast_count"]}; comparisons: {report["comparison_count"]}; orders: 0')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        raise SystemExit('Read-only pipeline stopped: ' + str(exc))
