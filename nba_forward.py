"""Local pregame freeze journal and independent-result evaluation. No trading endpoints."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from nba_games import parse_time, validate_games
from nba_signals import probability
from nba_calibration import calibrate
from nba_elo_baseline import metrics
from bdl_data import write_json

PROTOCOL = 'pregame-first-valid-freeze-v1'
CODE_FILES = ('nba_forward.py', 'nba_forecast.py', 'nba_games.py', 'nba_identity.py',
              'nba_readonly.py', 'nba_signals.py', 'run_nba.py', 'nba_cycle.py', 'sdv_data.py', 'bdl_data.py', 'nba_calibration.py', 'nba_elo_baseline.py')


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def provenance():
    root = Path(__file__).resolve().parent
    def git(*args):
        result = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True, timeout=10)
        return result.stdout.strip() if result.returncode == 0 else None
    head, status = git('rev-parse', 'HEAD'), git('status', '--porcelain')
    return {'git_commit': head, 'working_tree_clean': status == '' if status is not None else False,
            'code_sha256': {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in CODE_FILES}}


@contextmanager
def locked(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def verified(directory):
    index = directory / 'journal.jsonl'
    if not index.exists():
        if any(directory.glob('[0-9]*_freeze.json')) or any(directory.glob('[0-9]*_result.json')):
            raise ValueError('Unindexed journal payload: possible interrupted write; no automatic removal')
        return []
    records, previous = [], '0'*64
    with index.open(encoding='utf-8') as handle:
        for sequence, line in enumerate(handle, 1):
            entry = json.loads(line)
            recorded_hash = entry.pop('entry_sha256')
            if entry['sequence'] != sequence or entry['previous_sha256'] != previous or digest(entry) != recorded_hash:
                raise ValueError('Journal sequence/hash mismatch; stop before scoring')
            if not re.fullmatch(r'\d{8}_(freeze|result)\.json', entry['file']):
                raise ValueError('Unexpected journal file path')
            path = directory / entry['file']
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != entry['payload_sha256']:
                raise ValueError('Recorded payload modified; stop before scoring')
            payload = json.loads(raw)
            records.append({'entry': {**entry, 'entry_sha256': recorded_hash}, 'payload': payload})
            previous = recorded_hash
    expected={r['entry']['file'] for r in records}
    actual={p.name for pattern in ('[0-9]*_freeze.json','[0-9]*_result.json') for p in directory.glob(pattern)}
    if actual!=expected:
        raise ValueError('Unindexed journal payload: possible truncated index; stop before scoring')
    return records


def append(directory, kind, payload):
    if kind not in ('freeze', 'result'):
        raise ValueError('Unknown journal record type')
    # Caller must hold the ledger lock so verification and append are one transaction.
    records = verified(directory)
    sequence = len(records)+1
    name = f'{sequence:08d}_{kind}.json'
    data = encoded(payload)
    with (directory/name).open('xb') as handle:
        handle.write(data); handle.flush(); os.fsync(handle.fileno())
    entry = dict(sequence=sequence, previous_sha256=records[-1]['entry']['entry_sha256'] if records else '0'*64,
                 kind=kind, file=name, payload_sha256=hashlib.sha256(data).hexdigest())
    entry['entry_sha256'] = digest(entry)
    with (directory/'journal.jsonl').open('ab') as handle:
        handle.write(encoded(entry)+b'\n'); handle.flush(); os.fsync(handle.fileno())
    return entry


def freeze_run(run_dir, directory, shadow_path=None, now=None, provenance_fn=provenance):
    now = now or datetime.now(timezone.utc)
    report_bytes = (run_dir/'report.json').read_bytes()
    report = json.loads(report_bytes)
    if not 0 <= (now-parse_time(report['created_at_utc'])).total_seconds() <= 300:
        raise ValueError('Only a newly generated report may be recorded prospectively; old runs are not backfilled')
    if report.get('independent_data_file')!='independent_games.json':
        raise ValueError('Retained independent input required for new freeze; generate a new run, never backfill an old run')
    if hashlib.sha256((run_dir/'independent_games.json').read_bytes()).hexdigest()!=report['independent_data_sha256']:
        raise ValueError('Retained independent input differs from consumed source digest')
    required = {'independent_games.json', 'discovery_rows.json', 'quote_rows.json', 'predictions.json', 'schedule_checks.json'}
    hashes = report.get('artifacts_sha256')
    if not isinstance(hashes, dict) or set(hashes) not in (required, required | {'validation.json'}):
        raise ValueError('Incomplete or unexpected retained artifact manifest')
    retained = {}
    for name, expected in hashes.items():
        content = (run_dir / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError('Retained run artifact changed before freeze')
        if name in ('quote_rows.json', 'predictions.json'):
            retained[name] = json.loads(content)
    predictions = retained['predictions.json']
    quote_rows = retained['quote_rows.json']
    quotes = {str(row['market_id']): row for row in quote_rows}
    if len(quotes) != len(quote_rows):
        raise ValueError('Duplicate retained market quotes')
    acceptable = {r['market_id'] for r in report['results'] if r['reason'] == 'INFORMATIONAL_ONLY'}
    shadow = None
    if shadow_path:
        shadow_bytes = shadow_path.read_bytes()
        document = json.loads(shadow_bytes)
        if document['parameters'].get('converged') is not True:
            raise ValueError('Shadow calibration must be converged')
        shadow = {k: document['parameters'][k] for k in ('intercept', 'slope', 'ridge')}
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in shadow.values()):
            raise ValueError('Invalid frozen shadow parameters')
        shadow = {'parameters': shadow, 'calibration_end': document['calibration_end'],
                  'fit_artifact_sha256': hashlib.sha256(shadow_bytes).hexdigest(),
                  'calibration_season': document['calibration_season']}
        if document['calibration_end'] >= now.date().isoformat():
            raise ValueError('Shadow calibration must predate prospective recording')
    source = report['source']
    if source not in ('sportsdataverse_espn','balldontlie'):
        raise ValueError('Unrecognized independent source')
    code = provenance_fn()
    if shadow:
        shadow['calibration_code_sha256']=code['code_sha256'].get('nba_calibration.py')
    with locked(directory):
        records = verified(directory)
        already = {(r['payload']['source'], x['source_game_id']) for r in records if r['entry']['kind']=='freeze'
                   and r['payload']['eligible_for_primary'] for x in r['payload']['forecasts']}
        chosen, skipped = [], []
        for pred in predictions:
            game_id = pred['source_game_id']
            if (source, game_id) in already:
                skipped.append({'market_id':pred['market_id'],'reason':'PRIMARY_GAME_ALREADY_FROZEN'}); continue
            if pred['market_id'] not in acceptable or pred['market_id'] not in quotes:
                skipped.append({'market_id':pred['market_id'],'reason':'NO_VALID_COMPARISON'}); continue
            q = quotes[pred['market_id']]
            start = parse_time(pred['game_start_utc'])
            generated, observed = parse_time(pred['generated_at_utc']), parse_time(q['fetched_at_utc'])
            if not parse_time(pred['data_cutoff_utc']) <= generated <= observed <= now < start:
                skipped.append({'market_id':pred['market_id'],'reason':'NOT_A_VALID_PREGAME_RECORD'}); continue
            if (now-generated).total_seconds() > 300:
                skipped.append({'market_id':pred['market_id'],'reason':'MODEL_OBSERVATION_TOO_OLD'}); continue
            if (now-observed).total_seconds() > 300:
                skipped.append({'market_id':pred['market_id'],'reason':'QUOTE_OBSERVATION_TOO_OLD'}); continue
            if pred['team'] not in (pred['home_team'],pred['away_team']) or q['outcome_0_team']!=pred['team']:
                raise ValueError('Outcome/team mismatch in record')
            p = probability(pred['probability'])
            display, ask = probability(float(q['outcome_0_price'])), probability(float(q['outcome_0_ask']))
            item = {key:pred[key] for key in ('market_id','event_slug','source_game_id','team','home_team','away_team',
                    'model_id','game_start_utc','generated_at_utc','data_cutoff_utc')}
            item.update(probability=p, displayed_market_probability=display, ask=ask,
                        quote_observed_at_utc=q['fetched_at_utc'], lead_seconds=(start-now).total_seconds(),
                        upstream_freshness='UNVERIFIABLE', execution_allowed=False)
            if shadow:
                # The calibrator was fit to named HOME probabilities; map back to market orientation.
                home_p = p if pred['team']==pred['home_team'] else 1-p
                calibrated_home = calibrate(home_p, shadow['parameters'])
                item['shadow_probability'] = calibrated_home if pred['team']==pred['home_team'] else 1-calibrated_home
            chosen.append(item); already.add((source,game_id))
        if not chosen:
            return {'recorded':0,'skipped':skipped,'entry':None}
        payload = dict(protocol=PROTOCOL,recorded_at_utc=now.isoformat(),source=source,
                       source_dataset_sha256=report['independent_data_sha256'],
                       run_report_sha256=hashlib.sha256(report_bytes).hexdigest(),
                       retained_input_file='independent_games.json',
                       provenance=code,eligible_for_primary=bool(code['working_tree_clean'] and code['git_commit']),
                       shadow=shadow,forecasts=chosen,skipped=skipped,orders_submitted=0)
        entry = append(directory,'freeze',payload)
        return {'recorded':len(chosen),'skipped':skipped,'entry':entry,
                'eligible_for_primary':payload['eligible_for_primary']}


def reconcile(games_path,directory,now=None):
    now = now or datetime.now(timezone.utc)
    dataset_bytes=games_path.read_bytes()
    dataset = json.loads(dataset_bytes)
    if dataset.get('pagination_complete') is not True:
        raise ValueError('Independent source ingestion incomplete')
    games = {g['game_id']:g for g in validate_games(dataset['games'])}
    sha = hashlib.sha256(dataset_bytes).hexdigest()
    with locked(directory):
        records = verified(directory)
        resolved = {x['freeze_payload_sha256']+':'+x['source_game_id'] for r in records if r['entry']['kind']=='result'
                    for x in r['payload']['outcomes']}
        outcomes, pending = [], []
        for record in records:
            if record['entry']['kind']!='freeze': continue
            freeze = record['payload']
            for pred in freeze['forecasts']:
                reference = record['entry']['payload_sha256']
                key = reference+':'+pred['source_game_id']
                if key in resolved: continue
                game = games.get(pred['source_game_id']) if dataset['source']==freeze['source'] else None
                reason = None
                if game is None: reason='SOURCE_GAME_NOT_FOUND'
                elif game['status']!='final': reason='INDEPENDENT_GAME_NOT_FINAL'
                elif {game['home'],game['away']}!={pred['home_team'],pred['away_team']}: reason='MATCHUP_CHANGED_REVIEW_REQUIRED'
                elif not game.get('start_utc'): reason='MISSING_ACTUAL_START'
                elif abs((parse_time(game['start_utc'])-parse_time(pred['game_start_utc'])).total_seconds())>900:
                    reason='RESCHEDULED_REVIEW_REQUIRED'
                elif not parse_time(freeze['recorded_at_utc']) < parse_time(game['start_utc']) <= now:
                    reason='NOT_RECORDED_BEFORE_ACTUAL_START'
                elif parse_time(game['fetched_at_utc']) > now:
                    reason='RESULT_SNAPSHOT_IN_FUTURE'
                elif parse_time(game['fetched_at_utc']) < parse_time(game['start_utc']):
                    reason='RESULT_SNAPSHOT_PREDATES_GAME'
                elif game.get('source_updated_at_utc') and parse_time(game['source_updated_at_utc']) > now:
                    reason='RESULT_ASSET_IN_FUTURE'
                elif game.get('source_updated_at_utc') and parse_time(game['source_updated_at_utc']) < parse_time(game['start_utc']):
                    reason='RESULT_ASSET_PREDATES_GAME'
                if reason:
                    pending.append({'source_game_id':pred['source_game_id'],'reason':reason}); continue
                hs,vs = game['home_score'],game['away_score']
                if any(isinstance(v,bool) or not isinstance(v,int) or v<0 for v in (hs,vs)) or hs==vs:
                    raise ValueError('Invalid final score; no outcomes appended')
                winner = game['home'] if hs>vs else game['away']
                outcomes.append(dict(freeze_payload_sha256=reference,source_game_id=pred['source_game_id'],
                                     market_id=pred['market_id'],observed_at_utc=now.isoformat(),winner=winner,
                                     outcome_0_won=int(pred['team']==winner),home_score=hs,away_score=vs,
                                     market_resolution_verified=False))
        if outcomes:
            append(directory,'result',dict(recorded_at_utc=now.isoformat(),source=dataset['source'],
                                         independent_data_sha256=sha,outcomes=outcomes,
                                         note='NBA game results only, not Polymarket settlement or trading P&L.'))
        return {'new_results':len(outcomes),'pending':pending}


def score_ledger(directory):
    with locked(directory): records=verified(directory)
    return score_records(records)


def score_records(records):
    """Score one already-verified immutable snapshot of journal records."""
    outcomes = {x['freeze_payload_sha256']+':'+x['source_game_id']:x for r in records if r['entry']['kind']=='result' for x in r['payload']['outcomes']}
    rows=[]; unqualified=0; primary=0
    for record in records:
        if record['entry']['kind']!='freeze': continue
        payload=record['payload']
        if not payload['eligible_for_primary']:
            unqualified+=len(payload['forecasts']);continue
        primary+=len(payload['forecasts'])
        for pred in payload['forecasts']:
            key=record['entry']['payload_sha256']+':'+pred['source_game_id']
            if key not in outcomes: continue
            version=digest({'model_id':pred['model_id'], 'code':{k:payload['provenance']['code_sha256'].get(k)
                           for k in ('nba_forecast.py','nba_elo_baseline.py','nba_games.py','nba_identity.py')}})
            rows.append((pred,outcomes[key]['outcome_0_won'],version,payload['shadow']))
    report=dict(protocol=PROTOCOL,qualified_scored_games=len(rows),qualified_frozen_games=primary,
                pending_games=primary-len(rows),unqualified_records=unqualified,orders_submitted=0,
                market_settlement_or_profit_verified=False,
                note='First valid clean-code freeze per independent game. Display reference is not executable price; model versions are not pooled.')
    versions={}
    for version in sorted({v for _,_,v,_ in rows}):
        subset=[(p,y,s) for p,y,v,s in rows if v==version]
        result=dict(raw_model=metrics([(p['probability'],y) for p,y,_ in subset]),
                    displayed_market_reference=metrics([(p['displayed_market_probability'],y) for p,y,_ in subset]))
        shadows={}
        for p,y,shadow in subset:
            if shadow and 'shadow_probability' in p:
                shadow_id=digest({'parameters':shadow['parameters'],'calibration_end':shadow['calibration_end'],
                                  'calibration_code_sha256':shadow.get('calibration_code_sha256')})
                shadows.setdefault(shadow_id,[]).append((p,y))
        result['shadow_versions']={s:dict(calibrated=metrics([(p['shadow_probability'],y) for p,y in group]),
                                             paired_raw=metrics([(p['probability'],y) for p,y in group])) for s,group in shadows.items()}
        versions[version]=result
    report['model_versions']=versions
    report['evidence_status']='NO_FINISHED_GAMES' if not rows else 'INSUFFICIENT_SAMPLE' if len(rows)<100 else 'DESCRIPTIVE_ONLY'
    report['lead_time_buckets']=dict(Counter('24h_plus' if p['lead_seconds']>=86400 else '6_to_24h' if p['lead_seconds']>=21600 else 'under_6h' for p,_,_,_ in rows))
    return report


def anchor_ledger(directory, output):
    with locked(directory):
        records=verified(directory)
    freezes=[r for r in records if r['entry']['kind']=='freeze' and r['payload']['eligible_for_primary']]
    if not freezes: raise ValueError('No qualified pregame record to anchor')
    value=dict(protocol=PROTOCOL,created_at_utc=datetime.now(timezone.utc).isoformat(),
               note='Hash commitments only. Local creation time is not a trusted external timestamp.',
               freezes=[dict(sequence=r['entry']['sequence'],payload_sha256=r['entry']['payload_sha256'],
                             entry_sha256=r['entry']['entry_sha256'],recorded_at_utc=r['payload']['recorded_at_utc'],
                             git_commit_at_freeze=r['payload']['provenance']['git_commit'],
                             games=len(r['payload']['forecasts'])) for r in freezes])
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('xb') as handle: handle.write(encoded(value)+b'\n')
    return {'anchor_file':str(output),'frozen_games':sum(x['games'] for x in value['freezes']),
            'file_sha256':hashlib.sha256(output.read_bytes()).hexdigest()}


def verify_anchor(records, path):
    """Compare a verified journal to an independently retained earlier commitment."""
    raw=path.read_bytes();anchor=json.loads(raw)
    if anchor.get('protocol')!=PROTOCOL or not isinstance(anchor.get('freezes'),list) or not anchor['freezes']:
        raise ValueError('Invalid/empty anchor document')
    indexed={record['entry']['sequence']:record for record in records}
    seen=set();games=0
    for frozen in anchor['freezes']:
        sequence=frozen['sequence']
        if sequence in seen:raise ValueError('Repeated anchor sequence')
        seen.add(sequence);record=indexed.get(sequence)
        if record is None:raise ValueError('Anchored record missing from local journal')
        entry,payload=record['entry'],record['payload']
        if (entry['kind']!='freeze' or entry['payload_sha256']!=frozen['payload_sha256']
                or entry['entry_sha256']!=frozen['entry_sha256'] or not payload['eligible_for_primary']
                or len(payload['forecasts'])!=frozen['games']
                or payload['recorded_at_utc']!=frozen['recorded_at_utc']
                or payload['provenance']['git_commit']!=frozen['git_commit_at_freeze']):
            raise ValueError('Local record differs from retained anchor; stop before interpretation')
        games+=len(payload['forecasts'])
    return dict(anchored_freezes=len(seen),anchored_games=games,anchor_file_sha256=hashlib.sha256(raw).hexdigest(),
                note='Matches this supplied anchor only; authenticity and external publication require separate verification.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ledger',type=Path,default=Path('data/forward'))
    commands=parser.add_subparsers(dest='command',required=True)
    f=commands.add_parser('freeze');f.add_argument('--run',type=Path,required=True);f.add_argument('--shadow',type=Path)
    r=commands.add_parser('reconcile');r.add_argument('--games',type=Path,default=Path('data/sdv/games.json'));r.add_argument('--refresh-data',action='store_true')
    commands.add_parser('score')
    v=commands.add_parser('verify');v.add_argument('--anchor',type=Path,help='Optionally compare to a retained earlier hash commitment')
    a=commands.add_parser('anchor');a.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='freeze': result=freeze_run(args.run,args.ledger,args.shadow)
    elif args.command=='reconcile':
        if args.refresh_data:
            if args.games!=Path('data/sdv/games.json'): parser.error('--refresh-data uses data/sdv/games.json')
            from sdv_data import collect
            from nba_games import ET
            current=datetime.now(ET)
            collect(2023,current.year+(current.month>=10),Path('data/sdv'))
        result=reconcile(args.games,args.ledger)
    elif args.command=='score': result=score_ledger(args.ledger)
    elif args.command=='anchor': result=anchor_ledger(args.ledger,args.output)
    else:
        with locked(args.ledger): records=verified(args.ledger)
        result={'verified_entries':len(records),'integrity':'LOCAL_HASH_CHAIN_OK'}
        if args.anchor:result['anchor_check']=verify_anchor(records,args.anchor)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))


if __name__=='__main__':
    try: main()
    except (ValueError,OSError,KeyError,TypeError) as exc: raise SystemExit('Forward validation stopped: '+str(exc))
