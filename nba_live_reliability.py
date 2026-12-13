"""Audit capture coverage against planned games and calculate game-level sample needs."""
import argparse
import json
from collections import Counter, defaultdict
from gzip import open as gzip_open
from math import ceil, log
from pathlib import Path
from statistics import NormalDist, stdev

from nba_games import parse_time
from study_sources import digest, record


def audit(runs, planned_ids):
    if len(planned_ids)!=len(set(planned_ids)):
        raise ValueError('Duplicate planned game')
    by_id = {root.name.removeprefix('advanced-live-'):root for root in runs}
    if set(by_id)-set(planned_ids) or len(by_id)!=len(runs):
        raise ValueError('Unexpected or duplicate capture directory')
    games = {}
    for gid in planned_ids:
        root = by_id.get(gid)
        if root is None:
            games[gid] = {'status':'no_directory'}
            continue
        received = []
        live_received = []
        first_event = {}
        period_audit = defaultdict(Counter)
        state_hashes = set()
        settlements = root/'settlement.json'
        settlement = json.loads(settlements.read_bytes()) if settlements.exists() else None
        boundary = set()
        for path in sorted(root.glob('polls/*/observation.json')):
            receipt = json.loads(path.with_name('receipt.json').read_bytes())
            observation = json.loads(path.read_bytes())
            raw = path.with_name('source.json').read_bytes()
            stamp = parse_time(receipt['received_at'])
            if (receipt['game_id']!=gid or digest(raw)!=receipt['source_sha256']
                    or parse_time(receipt['requested_at'])>stamp
                    or receipt['received_at']!=observation['received_at']):
                raise ValueError(f'Capture provenance mismatch: {path}')
            received.append(stamp)
            if not observation['prospective']:
                continue
            live_received.append(stamp)
            plays = json.loads(raw)['plays']
            for play in plays:
                first_event.setdefault(str(play['id']),dict(
                    observed_at=receipt['received_at'],period=play['period']['number'],
                    game_clock=play['clock']['displayValue']))
            layers = observation.get('layers',{})
            if layers.get('advanced'):
                boundary.add(observation['period'])
            key = observation['event_sha256']
            if key not in state_hashes:
                counts = period_audit[str(observation['period'])]
                counts['unique_live'] += 1
                counts['lineup_confirmed'] += layers.get('lineup')=='confirmed'
                state_hashes.add(key)
        expected = None
        if settlement is not None:
            coverage = settlement['coverage']
            expected = sorted(coverage['captured_boundaries']+coverage['missing_boundaries'])
            scored = {x['period'] for x in settlement['advanced_boundary_rows']}
            if scored != boundary:
                raise ValueError('Settlement and persisted forecasts differ')
        late = [counts for q,counts in period_audit.items() if int(q)>=2]
        games[gid] = dict(status='settled' if settlement is not None else 'unsettled',
            enrolled=(root/'advanced-enrollment.json').is_file(),successful_polls=len(received),
            failed_polls=len(list(root.glob('polls/poll-failure-*.json'))),
            live_captured=bool(state_hashes), first_received=received[0].isoformat() if received else None,
            max_poll_gap_seconds=max(((b-a).total_seconds() for a,b in zip(received,received[1:])),default=None),
            max_live_poll_gap_seconds=max(((b-a).total_seconds() for a,b in zip(live_received,live_received[1:])),default=None),
            expected_boundaries=expected,live_boundaries=sorted(boundary),observed_live_events=len(first_event),
            first_seen_event_sha256=digest(json.dumps(first_event,sort_keys=True).encode()),
            by_period=period_audit,second_or_later_lineup_confirmed=sum(x['lineup_confirmed'] for x in late),
            second_or_later_unique_live=sum(x['unique_live'] for x in late))
    return games


def sample_sizes(path, candidate, baseline, target, effects, coverage):
    with gzip_open(path,'rt') as reader:
        rows = json.load(reader)[target]
    losses = defaultdict(list)
    for row in rows:
        label = row['label']
        losses[row['game_id']].append(log(max(row[baseline][label],1e-15))-log(max(row[candidate][label],1e-15)))
    sd = stdev(sum(x)/len(x) for x in losses.values())
    normal = NormalDist()
    multiplier = (normal.inv_cdf(.975)+normal.inv_cdf(.80))*sd
    return dict(target=target,candidate=candidate,baseline=baseline,historical_games=len(losses),
        per_game_delta_sd=sd,planning_complete_game_fraction=coverage,
        scenarios=[dict(minimum_log_loss_gain=effect,
            complete_games=ceil((multiplier/effect)**2),
            scheduled_games=ceil(ceil((multiplier/effect)**2)/coverage)) for effect in effects])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('historical_predictions',type=Path)
    parser.add_argument('--planned',nargs='+',required=True)
    parser.add_argument('--runs',nargs='+',type=Path,required=True)
    args = parser.parse_args()
    games = audit(args.runs,args.planned)
    power = [sample_sizes(args.historical_predictions,candidate,'logistic',target,(.005,.01,.02),coverage)
             for candidate,target in [('lightgbm','game'),('gru','next_period')]
             for coverage in (.95,.8,.5)]
    record(args.out,dict(games=games,planned=len(games),
        enrolled=sum(x.get('enrolled',False) for x in games.values()),
        live_captured=sum(x.get('live_captured',False) for x in games.values()),
        known_expected_boundaries=sum(len(x.get('expected_boundaries') or ()) for x in games.values()),
        eligible_boundaries=sum(len(x.get('live_boundaries',())) for x in games.values()),sample_sizes=power))
