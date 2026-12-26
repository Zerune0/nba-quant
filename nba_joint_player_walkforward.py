"""Offline joint player-weight grid, chronological sports folds and early execution grid."""
import argparse
import csv
import gzip
from collections import Counter, defaultdict, deque
from itertools import groupby, product
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from nba_event_models import score
from nba_player_market_sensitivity import check_file, read
from nba_three_layer import box_rows
from study_sources import digest, record

YEARS = (2023, 2024, 2025, 2026)
GRID = tuple(product((.25, .5, .75, 1.), (0., .25, .5), (5, 10, 20)))


def key(config):
    return '/'.join(map(str, config))


def boundaries(path):
    columns = ['game_id', 'game_play_number', 'period_number', 'home_score', 'away_score', 'type_text', 'clock_display_value']
    output = defaultdict(list)
    for row in pq.read_table(path, columns=columns).to_pylist():
        if str(row['type_text']).lower() in ('end period', 'end game'):
            output[str(row['game_id'])].append(row)
    return output


def verified_periods(rows, game):
    ordered = sorted(rows, key=lambda r: r['game_play_number'])
    if not ordered or (ordered[-1]['home_score'], ordered[-1]['away_score']) != (game['home_score'], game['away_score']):
        return None
    ends = {r['period_number']: r for r in ordered if r['clock_display_value'] in ('0:00', '0.0', '0:00.0', '0:0.0')}
    if set(ends) != set(range(1, ordered[-1]['period_number'] + 1)) or len(ends) < 4:
        return None
    return [ends[q]['home_score'] - ends[q]['away_score'] for q in (1, 2, 3)]


def build(args, excluded):
    games = read(args.schedule)['games']
    player_index = {r['name']: r for r in read(args.players / 'manifest.json')['files']}
    context_index = {r['file']: r for r in read(args.context / 'manifest.json')['files'] if r['state'] == 'verified'}
    bank = defaultdict(lambda: defaultdict(lambda: np.zeros(3)))
    recent = defaultdict(lambda: deque(maxlen=20))
    rotation = defaultdict(lambda: deque(maxlen=20))
    corpus, coverage, hashes = {}, {}, {}
    for year in (2022, *YEARS):
        name = f'player_box_{year}.parquet'
        boxes = box_rows(check_file(args.players, player_index[name], name))
        hashes[name] = player_index[name]['sha256']
        if year in YEARS:
            name = f'play_by_play_{year}.parquet'
            ends = boundaries(check_file(args.context, context_index[name], name))
            hashes[name] = context_index[name]['sha256']
            path = args.pregame / f'predictions-{year}.csv.gz'
            hashes[path.name] = digest(path.read_bytes())
            with gzip.open(path, 'rt') as handle:
                priors = {r['game_id']: float(r['all_reference']) for r in csv.DictReader(handle)}
        rows, audit = [], Counter()
        fixtures = sorted((g for g in games if g['season'] == year and g['status'] == 'final'), key=lambda g: (g['date'], g['game_id']))
        for day, group in groupby(fixtures, key=lambda g: g['date']):
            daily = list(group)
            weights_cache, rating_cache = {}, {}
            def team_features(team, config):
                decay, weight, window = config
                wk = team, window
                if wk not in weights_cache:
                    weights = Counter()
                    for roster in list(rotation[team])[-window:]:
                        weights.update(roster)
                    weights_cache[wk] = weights
                weights = weights_cache[wk]
                value = np.zeros(2)
                for pid, minutes in weights.items():
                    rk = pid, config
                    if rk not in rating_cache:
                        total = sum((v * decay ** (year - season) for season, v in bank[pid].items()), np.zeros(3))
                        local = sum(list(recent[pid])[-window:], np.zeros(3))
                        rating_cache[rk] = (1-weight)*36*total[1:]/(total[0]+120) + weight*36*local[1:]/(local[0]+120)
                    value += minutes * rating_cache[rk]
                return value / max(1, sum(weights.values()))
            for g in daily if year in YEARS else ():
                gid = g['game_id']
                if gid in excluded:
                    audit['reserved'] += 1
                    continue
                if gid not in priors or gid not in ends:
                    audit['missing'] += 1
                    continue
                margins = verified_periods(ends[gid], g)
                if margins is None:
                    audit['rejected'] += 1
                    continue
                values = np.array([team_features(g['home'], c)-team_features(g['away'], c) for c in GRID]).flatten()
                for q, margin in enumerate(margins, 1):
                    t = (4-q)*12
                    base = [logit(np.clip(priors[gid], 1e-6, 1-1e-6)), margin, t/36, margin/np.sqrt(t)]
                    rows.append((gid, int(g['home_score'] > g['away_score']), base, values.tolist()))
                audit['games'] += 1
            # The entire day's labels/box scores are withheld until all forecasts are constructed.
            for g in daily:
                if g['game_id'] in excluded:
                    continue
                teams = defaultdict(dict)
                for pid, team, mins, margin, points in boxes.get(g['game_id'], ()):
                    v = np.array([mins, points, margin])
                    bank[pid][year] += v
                    recent[pid].append(v)
                    teams[team][pid] = mins
                for team, roster in teams.items():
                    rotation[team].append(roster)
        if year in YEARS:
            corpus[year] = rows
            coverage[year] = dict(audit)
            print(year, coverage[year], flush=True)
    return corpus, coverage, hashes


def arrays(rows, index):
    ids = np.array([r[0] for r in rows])
    labels = np.array([r[1] for r in rows])
    features = np.array([r[2] if index is None else r[2]+r[3][2*index:2*index+2] for r in rows])
    return ids, labels, features


def evaluate(train, test, index):
    ids, y, x = arrays(train, index)
    counts = Counter(ids)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=500))
    model.fit(x, y, logisticregression__sample_weight=[1/counts[gid] for gid in ids])
    ids, y, x = arrays(test, index)
    p = model.predict_proba(x)
    return score(y, p, ids)


def main(args):
    excluded = {str(r['game_id']) for r in read(args.holdout)['rows']}
    excluded.update(map(str, read(args.previous)['expanded_coverage_delay_scenarios']['5']['combined']['planned_games']))
    with threadpool_limits(limits=2):
        corpus, coverage, hashes = build(args, excluded)
        selection = {}
        for year in (2024, 2025):
            train = sum((corpus[y] for y in YEARS if y < year), [])
            selection[year] = {key(c): evaluate(train, corpus[year], i) for i, c in enumerate(GRID)}
            selection[year]['score_time'] = evaluate(train, corpus[year], None)
        chosen = min((key(c) for c in GRID), key=lambda k: sum(selection[y][k]['log_loss'] for y in selection)/len(selection))
        train = sum((corpus[y] for y in YEARS if y < 2026), [])
        # Only the previously locked winner, baseline and previous reference are scored in 2026.
        index = {key(c): i for i, c in enumerate(GRID)}
        forward = {k: evaluate(train, corpus[2026], index[k]) for k in {chosen, key((.5,.25,10))}}
        forward['score_time'] = evaluate(train, corpus[2026], None)
    record(args.out, dict(scope='Retrospective sports development; 2026 temporal evaluation previously explored; no market prices', coverage=coverage, hashes=hashes, selection=selection, chosen=chosen, forward=forward, reserved_ids=len(excluded), schedule_sha256=digest(args.schedule.read_bytes()), orders_submitted=0))
    print(chosen, forward, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('schedule','context','players','pregame','holdout','previous','out'):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
