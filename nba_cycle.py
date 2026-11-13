"""One read-only research cycle: optional source refresh, results, forecasts, freeze, local page."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from bdl_data import write_json, write_bytes
from nba_forward import locked, verified, reconcile, freeze_run
from nba_status import status_snapshot, render
from run_nba import run


def cycle(data, games, shadow=None, refresh=False):
    started=datetime.now(timezone.utc)
    receipt=dict(started_at_utc=started.isoformat(),execution_allowed=False,orders_submitted=0,stages=[])
    def stage(name, operation):
        try:
            value=operation()
            receipt['stages'].append(dict(name=name,status='OK',result=value))
            return True,value
        except (ValueError,RuntimeError,OSError,KeyError,TypeError) as exc:
            receipt['stages'].append(dict(name=name,status='FAILED',reason=str(exc)))
            return False,None

    def integrity():
        with locked(data/'forward'):records=verified(data/'forward')
        return dict(verified_entries=len(records))
    ready,_=stage('record_integrity',integrity)
    if ready and refresh:
        def refresh_source():
            from sdv_data import collect
            from nba_games import ET
            today=datetime.now(ET)
            dataset=collect(2023,today.year+(today.month>=10),data/'sdv')
            return dict(source=dataset['source'],games=len(dataset['games']),completed_at_utc=dataset['completed_at_utc'])
        ready,_=stage('source_refresh',refresh_source)
    if ready:
        # An old or corrupt source is never silently replaced with invented results.
        ready,_=stage('result_reconciliation',lambda:reconcile(games,data/'forward'))
    if ready:
        def forecast_stage():
            directory,report=run(games,data/'runs')
            return dict(directory=str(directory),forecast_count=report['forecast_count'],
                        comparison_count=report['comparison_count'])
        ready,forecast=stage('pregame_forecasts',forecast_stage)
        if ready:
            def freeze_stage():
                directory=Path(forecast['directory'])
                result=freeze_run(directory,data/'forward',shadow)
                write_json(directory/'forward_receipt.json',result)
                return result
            stage('pregame_freeze',freeze_stage)
    # A market failure must not hide independently reconciled results. An invalid
    # journal stops this stage as well, rather than displaying unchecked metrics.
    def page_stage():
        snapshot=status_snapshot(data,datetime.now(timezone.utc))
        write_bytes(data/'status.html',render(snapshot).encode('utf-8'))
        write_json(data/'status.json',snapshot)
        return dict(page=str((data/'status.html').resolve()),
                    frozen=snapshot['score']['qualified_frozen_games'],
                    scored=snapshot['score']['qualified_scored_games'],pending=snapshot['score']['pending_games'])
    stage('local_status',page_stage)
    receipt['completed_at_utc']=datetime.now(timezone.utc).isoformat()
    receipt['success']=all(s['status']=='OK' for s in receipt['stages'])
    target=data/'cycles'/started.strftime('cycle_%Y%m%dT%H%M%S%fZ.json')
    write_json(target,receipt)
    return receipt,target


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--games',type=Path,help='Independent games; defaults to DATA/sdv/games.json')
    parser.add_argument('--refresh-data',action='store_true',help='Refresh public SDV source first; no key')
    parser.add_argument('--shadow-calibration',type=Path,help='Optional pre-existing calibration assessment')
    args=parser.parse_args()
    games=args.games or args.data/'sdv/games.json'
    if args.refresh_data and games!=args.data/'sdv/games.json':
        parser.error('--refresh-data requires the default SDV games path')
    receipt,target=cycle(args.data,games,args.shadow_calibration,args.refresh_data)
    labels=dict(record_integrity='记录完整性',source_refresh='独立数据更新',result_reconciliation='赛果核对',
                pregame_forecasts='赛前研究',pregame_freeze='首次冻结',local_status='本机状态页')
    for stage in receipt['stages']:
        label=labels[stage['name']]
        print(label+'：'+('完成' if stage['status']=='OK' else '失败，详见运行回执'))
        if stage['name']=='pregame_freeze' and stage['status']=='OK':
            result=stage['result']
            print(f'  新增记录 {result["recorded"]} 场；跳过 {len(result["skipped"])} 场。')
            if result['recorded'] and not result['eligible_for_primary']:
                print('  当前代码尚未提交，这些新增记录不进入主样本。')
        if stage['name']=='local_status' and stage['status']=='OK':
            result=stage['result']
            print(f'  合格冻结 {result["frozen"]} 场；已核对 {result["scored"]} 场；待核对 {result["pending"]} 场。')
    print('运行回执：'+str(target.resolve()))
    if not receipt['success']:raise SystemExit(1)


if __name__=='__main__':
    try:main()
    except (ValueError,RuntimeError,OSError,KeyError,TypeError) as exc:raise SystemExit('Read-only cycle stopped: '+str(exc))
