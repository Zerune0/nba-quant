"""Read-only ESPN live snapshots with immutable source receipts and paired forecasts."""
import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError

import numpy as np
from scipy.special import logit

from nba_event_predict import predict
from nba_event_replay import replay
from nba_event_models import score
from nba_games import parse_time
from nba_result_snapshot import finals
from nba_identity import team_code
from sdv_data import read_public
from study_sources import digest, record, save

URL='https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event='
FAMILIES=('baseline','selected','possession')


def normalize(raw, gid):
    data=json.loads(raw)
    header=data['header']
    game,=header['competitions']
    if str(header['id'])!=gid or str(game['id'])!=gid:
        raise ValueError('Wrong scoreboard event')
    teams={r['homeAway']:r for r in game['competitors']}
    status=game['status']['type']
    start=parse_time(game['date'])
    seen=set()
    source=[]
    for index,row in enumerate(data.get('plays',[]),1):
        pid=str(row['id'])
        if pid in seen:
            raise ValueError('Duplicate event ID within snapshot')
        seen.add(pid)
        clock=row['clock']['displayValue']
        if ':' not in clock:
            clock='0:'+clock
        source.append(dict(game_id=gid,sequence_number=index,period_number=row['period']['number'],
            clock_display_value=clock,home_team_id=teams['home']['id'],away_team_id=teams['away']['id'],
            team_id=(row.get('team') or {}).get('id'),home_score=row['homeScore'],away_score=row['awayScore'],
            type_text=row['type']['text'],shooting_play=row['shootingPlay'],scoring_play=row['scoringPlay']))
    states=list(replay(source,allow_score_corrections=True))
    final_score=tuple(int(teams[k]['score']) for k in ('home','away')) if status['state']=='post' else None
    if final_score is not None and (not states or states[-1]['score']!=final_score):
        raise ValueError('Final score conflicts with events')
    identity={k:str(v['team']['abbreviation']) for k,v in teams.items()}
    return status,start,identity,states,source,final_score


def model_files(models, possession):
    return {(target,family): (possession if family=='possession' else models)/f'{target}-{family}-model.json'
            for target in ('game','quarter') for family in FAMILIES}


def evaluate_snapshot(directory, models, possession, advanced=None):
    receipt=json.loads((directory/'receipt.json').read_bytes())
    raw=(directory/'source.json').read_bytes()
    if receipt['url']!=URL+receipt['game_id'] or digest(raw)!=receipt['source_sha256']:
        raise ValueError('Snapshot hash mismatch')
    files=model_files(models,possession)
    pinned={}
    for (kind,family),path in files.items():
        model_bytes=path.read_bytes()
        if digest(model_bytes)!=receipt['model_sha256'][path.name]:
            raise ValueError('Model changed since snapshot')
        pinned[(kind,family)]=json.loads(model_bytes)
    status,start,teams,states,source,final=normalize(raw,receipt['game_id'])
    requested=parse_time(receipt['requested_at'])
    observed=parse_time(receipt['received_at'])
    if requested>observed or observed>datetime.now(timezone.utc):
        raise ValueError('Invalid receipt window')
    if receipt['pregame_sha256']:
        frozen=(directory/'pregame.json').read_bytes()
        issued=json.loads(frozen)
        if (digest(frozen)!=receipt['pregame_sha256'] or str(issued['game_id'])!=receipt['game_id']
                or parse_time(issued['start_utc'])!=start or parse_time(issued['issued_at'])>=start
                or issued['logistic']!=receipt['pregame_home']
                or any(team_code(teams[side])!=issued[side] for side in ('home','away'))):
            raise ValueError('Frozen pregame record mismatch')
    prospect=(status['state']=='in' and not status.get('completed') and start<=observed and bool(states)
              and bool(receipt['pregame_sha256']))
    result=dict(received_at=receipt['received_at'],status=status['state'],prospective=prospect,
                start=start.isoformat(),teams=teams,event_count=len(states),event_sha256=digest(json.dumps(source,sort_keys=True).encode()))
    if not states:
        return result
    corrections=[s['sequence'] for s in states if s['score_correction']]
    if corrections:
        result['score_corrections']=corrections
    last=states[-1]
    result.update(period=last['period'],seconds_left=last['seconds_left'],score=last['score'],period_score=last['period_score'])
    if prospect:
        prior=float(logit(receipt['pregame_home']))
        result['predictions']={}
        for kind in ('game','quarter'):
            if kind=='quarter' and not last['seconds_left']:
                continue
            result['predictions'][kind]={family:predict(pinned[kind,family],last,prior,kind=='quarter')
                                         for family in FAMILIES}
    if receipt.get('layer_context_sha256'):
        from nba_three_layer_live import forecast
        encoded=(directory/'layer-context.json').read_bytes()
        context=json.loads(encoded)
        if (digest(encoded)!=receipt['layer_context_sha256']
                or context['pregame_sha256']!=receipt['pregame_sha256']
                or context['game_id']!=receipt['game_id']):
            raise ValueError('Three-layer context changed')
        config=None
        if receipt.get('advanced_enrollment_sha256'):
            from nba_advanced_period_live import verified_lock
            enrollment=(directory/'advanced-enrollment.json').read_bytes()
            meta=json.loads(enrollment)
            if (advanced is None or digest(enrollment)!=receipt['advanced_enrollment_sha256']
                    or meta['game_id']!=receipt['game_id']
                    or meta['pregame_sha256']!=receipt['pregame_sha256']
                    or meta['context_sha256']!=receipt['layer_context_sha256']
                    or not parse_time(meta['enrolled_at'])<=requested
                    or parse_time(meta['enrolled_at'])>=start):
                raise ValueError('Invalid pre-tip advanced enrollment')
            verified_lock(advanced,meta['lock_sha256'],start)
            config=(advanced,meta['lock_sha256'])
        if prospect:
            # A following-period event in the same response disqualifies a boundary.
            result['layers']=forecast(raw,source,context,prior,pinned,config)
    if final is not None and status.get('completed'):
        result['final_score']=final
        result['period_finals']={s['period']:s['period_score'] for s in states if not s['seconds_left']}
    return result


def capture(gid, out, models, possession, prior, pregame_path=None, advanced=None):
    files=model_files(models,possession)
    fingerprint={p.name:digest(p.read_bytes()) for p in files.values()}
    prior_bytes=pregame_path.read_bytes() if pregame_path else None
    locked=json.loads(prior_bytes) if prior_bytes else None
    if locked and (str(locked['game_id'])!=gid or not 0<float(locked['logistic'])<1):
        raise ValueError('Invalid frozen pregame forecast')
    context_path=pregame_path.with_name('three-layer-context.json') if pregame_path else None
    context_bytes=context_path.read_bytes() if context_path and context_path.exists() else None
    enrollment=(pregame_path.with_name('advanced-enrollment.json').read_bytes()
                if advanced is not None else None)
    started=datetime.now(timezone.utc)
    raw=read_public(URL+gid,limit=12_000_000)
    observed=datetime.now(timezone.utc)
    dest=out/observed.strftime('%Y%m%dT%H%M%S%fZ')
    dest.mkdir(parents=True,exist_ok=False)
    save(dest/'source.json',raw)
    start=parse_time(json.loads(raw)['header']['competitions'][0]['date'])
    if locked and (parse_time(locked['start_utc'])!=start or parse_time(locked['issued_at'])>=start):
        raise ValueError('Pregame forecast does not precede the matching game')
    record(dest/'receipt.json',dict(game_id=gid,requested_at=started.isoformat(),received_at=observed.isoformat(),
        url=URL+gid,pregame_home=float(locked['logistic']) if locked else prior,
        pregame_sha256=digest(prior_bytes) if locked else None,source_sha256=digest(raw),model_sha256=fingerprint,
        layer_context_sha256=digest(context_bytes) if context_bytes else None,
        **({'advanced_enrollment_sha256':digest(enrollment)} if enrollment else {})))
    if enrollment:
        save(dest/'advanced-enrollment.json',enrollment)
    if context_bytes:
        save(dest/'layer-context.json',context_bytes)
    if locked:
        save(dest/'pregame.json',prior_bytes)
    try:
        row=evaluate_snapshot(dest,models,possession,advanced)
        siblings=sorted(p for p in out.iterdir() if p!=dest and (p/'observation.json').exists())
        if siblings:
            old=json.loads((siblings[-1]/'observation.json').read_bytes())
            row['unchanged']=old['event_sha256']==row['event_sha256'] and old['status']==row['status']
            if old['event_count']:
                prev=json.loads((siblings[-1]/'source.json').read_bytes())['plays']
                current=json.loads(raw).get('plays',[])
                row['revised_prefix']=prev!=current[:len(prev)]
        record(dest/'observation.json',row)
    except (ValueError,KeyError,TypeError) as exc:
        record(dest/'failure.json',dict(error=str(exc)))
        raise
    print(dest,row['status'],row['event_count'],flush=True)
    return row


def verify(out,models,possession,advanced=None):
    rows=[]
    for p in sorted(out.iterdir()):
        if not (p/'observation.json').exists():
            continue
        saved=json.loads((p/'observation.json').read_bytes())
        actual=json.loads(json.dumps(evaluate_snapshot(p,models,possession,advanced)))
        original=saved.get('layers',{}).get('advanced')
        rebuilt=actual.get('layers',{}).get('advanced')
        if original and rebuilt and original.keys()==rebuilt.keys() and all(
                original[target].keys()==rebuilt[target].keys()
                and all(len(values)==len(rebuilt[target][method])
                        and np.allclose(values,rebuilt[target][method],rtol=0,atol=1e-12)
                        for method,values in original[target].items())
                for target in original):
            actual['layers']['advanced']=original
        if saved!={**actual,**{k:saved[k] for k in ('unchanged','revised_prefix') if k in saved}}:
            raise ValueError(f'Replay differs: {p}')
        rows.append(saved)
    return rows


def settle(rows, gid, receipt, out, capture_root=None, advanced=None):
    result=finals(receipt)
    game=next((g for g in result['games'] if g['game_id']==gid),None)
    last=next((r for r in reversed(rows) if 'final_score' in r),None)
    if not game or not last:
        raise ValueError('Awaiting complete summary and independent final scoreboard')
    if (tuple(last['final_score'])!=(game['home_score'],game['away_score'])
            or parse_time(last['start'])!=parse_time(game['start_utc'])
            or any(team_code(last['teams'][side])!=game[side] for side in ('home','away'))):
        raise ValueError('Independent terminal result mismatch')
    metrics={}
    for kind,labels in [('game',('away','home')),('quarter',('away','tie','home'))]:
        y,p,seen=[],{k:[] for k in FAMILIES},set()
        for row in rows:
            key=row['event_sha256']
            if kind not in row.get('predictions',{}) or key in seen:
                continue
            if not parse_time(game['start_utc'])<=parse_time(row['received_at'])<parse_time(last['received_at']):
                raise ValueError('Prediction falls outside verified observation window')
            seen.add(key)
            if kind=='game':
                h,a=last['final_score']
                y.append(int(h>a))
            else:
                h,a=last['period_finals'][str(row['period'])]
                y.append(int(h>a)+int(h>=a))
            for family in FAMILIES:
                p[family].append([row['predictions'][kind][family][label] for label in labels])
        metrics[kind]={k:score(np.asarray(y),np.asarray(v),np.repeat(gid,len(y)))
                       for k,v in p.items()} if y else None
    layer_metrics=score_layers(rows,last,gid)
    advanced_results={}
    if advanced is not None:
        from nba_advanced_period_live import paired_rows
        board=json.loads((receipt.parent/'scoreboard.json').read_bytes())
        event=next(e for e in board['events'] if str(e['id'])==gid)
        contestants={c['homeAway']:c for c in event['competitions'][0]['competitors']}
        for quarter,scoreline in last['period_finals'].items():
            try:
                scores=tuple(int(next(s['value'] for s in contestants[side]['linescores']
                                      if int(s['period'])==int(quarter))) for side in ('home','away'))
            except (KeyError,StopIteration) as exc:
                raise ValueError('Independent final scoreboard lacks period scores') from exc
            if scores!=tuple(scoreline):
                raise ValueError('Independent period score mismatch')
        advanced_results=dict(advanced_boundary_rows=paired_rows(rows,last,gid),
                              advanced_lock_sha256=digest((advanced/'lock.json').read_bytes()))
    record(out,dict(game_id=gid,checked_final=last['final_score'],metrics=metrics,layer_metrics=layer_metrics,
                    **advanced_results,
                    coverage=coverage_audit(capture_root) if capture_root else None,
                    result_receipt_sha256=digest(receipt.read_bytes())))


def coverage_audit(root):
    """Compare verified live snapshots with final event IDs, not inferred arrival times."""
    snapshots=[]
    for path in sorted(root.glob('*/observation.json')):
        row=json.loads(path.read_bytes())
        snapshots.append((row,path.parent))
    live=[(row,p) for row,p in snapshots if row['prospective']]
    post=next(((row,p) for row,p in reversed(snapshots) if 'final_score' in row),None)
    if not post:
        raise ValueError('Final snapshot required for coverage audit')
    final,final_path=post
    final_plays=json.loads((final_path/'source.json').read_bytes())['plays']
    final_swaps={str(p['id']):p['period']['number'] for p in final_plays
                 if p['type']['text'].casefold()=='substitution'}
    observed=set()
    for _,p in live:
        observed.update(str(e['id']) for e in json.loads((p/'source.json').read_bytes())['plays'])
    missing=sorted(set(final_swaps)-observed)
    boundaries=sorted({r['layers']['next_period']-1 for r,_ in live
                       if 'next_period' in r.get('layers',{})})
    expected=list(range(1,max(map(int,final['period_finals']))))
    stamps=[parse_time(r['received_at']) for r,_ in snapshots]
    period_coverage={}
    for period in map(int,final['period_finals']):
        period_live=[r for r,_ in live if r['period']==period]
        distinct={r['event_sha256']:r for r in reversed(period_live)}
        confirmed=sum(r.get('layers',{}).get('lineup')=='confirmed' for r in distinct.values())
        swaps={key for key,value in final_swaps.items() if value==period}
        period_coverage[str(period)]=dict(live_polls=len(period_live),unique_live_states=len(distinct),
            lineup_confirmed_states=confirmed,final_substitutions=len(swaps),
            substitutions_seen_live=len(swaps & observed))
    return dict(verified_snapshots=len(snapshots),live_snapshots=len(live),
                first_live=live[0][0]['received_at'] if live else None,
                last_live=live[-1][0]['received_at'] if live else None,
                final_received_at=final['received_at'],
                max_successful_poll_gap_seconds=max(((b-a).total_seconds() for a,b in zip(stamps,stamps[1:])),default=0),
                failed_polls=len(list(root.glob('poll-failure-*.json'))),
                revised_live_prefixes=sum(bool(r.get('revised_prefix')) for r,_ in live),
                observed_periods=sorted({r['period'] for r,_ in live}),by_period=period_coverage,
                captured_boundaries=boundaries,missing_boundaries=sorted(set(expected)-set(boundaries)),
                final_substitutions=len(final_swaps),substitutions_seen_live=len(set(final_swaps)&observed),
                substitutions_missing_live=[dict(id=k,period=final_swaps[k]) for k in missing],
                confirmed_live_lineup_snapshots=sum(r.get('layers',{}).get('lineup')=='confirmed' for r,_ in live))


def score_layers(rows, final, gid):
    cohorts={}
    seen=set()
    for row in rows:
        layers=row.get('layers',{})
        for target, models in layers.get('prediction',{}).items():
            stage=layers['stage']
            q=layers.get('next_period',row['period'])
            stamp=(stage,target,row['event_sha256'])
            if stamp in seen:
                continue
            seen.add(stamp)
            if target=='game':
                h,a=final['final_score']
                outcome=int(h>a)
                labels=('away','home')
            else:
                h,a=final['period_finals'][str(q)]
                outcome=int(h>a)+int(h>=a)
                labels=('away','tie','home')
            key=f'{stage}-{target}'
            cohorts.setdefault(key,[]).append((outcome,labels,models))
    report={}
    for key,items in cohorts.items():
        for matched, required in [('all',('old','team','period')),('all_layers',('old','team','period','player')),
                                  ('season_weight_comparison',('old','period','player_equal','player_recent'))]:
            common=[(y,labels,models) for y,labels,models in items if all(k in models for k in required)]
            if not common:
                continue
            report.setdefault(key,{})[matched]={
                k:score(np.asarray([y for y,_,_ in common]),
                        np.asarray([[m[k][label] for label in labels] for _,labels,m in common]),
                        np.repeat(gid,len(common))) for k in required}
    return report


def poll(gid, out, models, possession, prior, pregame, polls, interval, advanced=None):
    """Record invalid individual polls and continue until a verified final snapshot."""
    out.mkdir(parents=True,exist_ok=True)
    for index in range(polls):
        try:
            row=capture(gid,out,models,possession,prior,pregame,advanced)
        except (ValueError, KeyError, TypeError, URLError, TimeoutError) as exc:
            stamp=datetime.now(timezone.utc)
            record(out/('poll-failure-'+stamp.strftime('%Y%m%dT%H%M%S%fZ')+'.json'),
                   dict(game_id=gid,at=stamp.isoformat(),type=type(exc).__name__,error=str(exc)))
            print(f'Poll failed: {exc}',flush=True)
        else:
            if 'final_score' in row:
                return
        if index+1<polls:
            time.sleep(interval)
    if polls>1:
        raise RuntimeError('Polling window ended before a verified final snapshot')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('game')
    for name in ('out','models','possession'):
        p.add_argument(name,type=Path)
    p.add_argument('--pregame-record',type=Path)
    p.add_argument('--advanced-lock',type=Path)
    p.add_argument('--pregame-home',type=float,default=.5)
    p.add_argument('--polls',type=int,default=1)
    p.add_argument('--interval',type=int,default=30)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--settle',nargs=2,type=Path,metavar=('RESULT_RECEIPT','OUTPUT'))
    a=p.parse_args()
    if not re.fullmatch(r'[0-9]+',a.game) or not 0<a.pregame_home<1 or a.polls<1 or a.interval<15:
        p.error('Invalid game, probability or polling cadence')
    if a.advanced_lock and not (a.pregame_record or a.verify or a.settle):
        p.error('An advanced live capture requires the enrolled pregame record')
    if a.settle:
        settle(verify(a.out,a.models,a.possession,a.advanced_lock),a.game,*a.settle,capture_root=a.out,
               advanced=a.advanced_lock)
    elif a.verify:
        print(f'Verified {len(verify(a.out,a.models,a.possession,a.advanced_lock))} snapshots')
    else:
        poll(a.game,a.out,a.models,a.possession,a.pregame_home,a.pregame_record,a.polls,a.interval,a.advanced_lock)
