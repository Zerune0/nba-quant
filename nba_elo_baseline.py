"""Historical NBA pregame Elo baseline. Offline, standard library only."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path

SOURCE = 'https://github.com/fivethirtyeight/data/tree/master/nba-elo'


def load_games(path):
    games, seen = [], set()
    with path.open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            if row['lg_id'] != 'NBA' or row['_iscopy'] != '0':
                continue
            game_id = row['game_id']
            if game_id in seen:
                raise ValueError('Duplicate game ID: ' + game_id)
            seen.add(game_id)
            a, b = row['fran_id'], row['opp_fran']
            score_a, score_b = int(row['pts']), int(row['opp_pts'])
            venue = row['game_location']
            if venue not in ('H', 'A', 'N') or a == b or score_a == score_b:
                raise ValueError('Invalid completed-game record')
            if venue == 'A':
                a, b, score_a, score_b = b, a, score_b, score_a
            games.append(dict(game_id=game_id, date=datetime.strptime(row['date_game'], '%m/%d/%Y').date().isoformat(),
                              season=int(row['year_id']), a=a, b=b, neutral=venue == 'N',
                              result=int(score_a > score_b)))
    return sorted(games, key=lambda g: (g['date'], g['game_id']))


def win_probability(rating_a, rating_b, home_advantage=100):
    return 1 / (1 + 10 ** ((rating_b - rating_a - home_advantage) / 400))


def metrics(predictions):
    if not predictions:
        raise ValueError('No evaluation games')
    n = len(predictions)
    return dict(games=n, accuracy=sum(.5 if p == .5 else float((p > .5) == bool(y)) for p, y in predictions) / n,
                brier=sum((p-y)**2 for p, y in predictions) / n,
                log_loss=-sum(y*math.log(max(p, 1e-15)) + (1-y)*math.log(max(1-p, 1e-15)) for p, y in predictions) / n)


def evaluate(games, first_test_season=2013, k=20, home_advantage=100, retention=.75):
    if not games or not any(g['season'] < first_test_season for g in games):
        raise ValueError('Training history before holdout is required')
    training = [g for g in games if g['season'] < first_test_season and not g['neutral']]
    home_rate = sum(g['result'] for g in training) / len(training) if training else .5
    ratings, team_seasons = defaultdict(lambda: 1500.), {}
    predictions = []
    # Same-day outcomes never affect another prediction on that date.
    for day, group in groupby(games, key=lambda g: g['date']):
        daily = list(group)
        pending = []
        for g in daily:
            for team in (g['a'], g['b']):
                previous = team_seasons.get(team)
                if previous is not None and previous != g['season']:
                    ratings[team] = 1500 + retention ** (g['season'] - previous) * (ratings[team] - 1500)
                team_seasons[team] = g['season']
            p = win_probability(ratings[g['a']], ratings[g['b']], 0 if g['neutral'] else home_advantage)
            pending.append((g, p))
            if g['season'] >= first_test_season:
                predictions.append(dict(**g, probability=p,
                                        home_baseline=.5 if g['neutral'] else home_rate))
        for g, p in pending:
            change = k * (g['result'] - p)
            ratings[g['a']] += change
            ratings[g['b']] -= change
    pairs = lambda key: [(r[key], r['result']) for r in predictions]
    report = dict(source=SOURCE, train_games=sum(g['season'] < first_test_season for g in games),
                  test_start_season=first_test_season, first_date=games[0]['date'], last_date=games[-1]['date'],
                  parameters=dict(k=k, home_advantage=home_advantage, offseason_retention=retention),
                  evaluation='Chronological prequential: predict each day, then update using its completed results; no holdout tuning.',
                  elo=metrics(pairs('probability')), home_only=metrics(pairs('home_baseline')),
                  coin_flip=metrics([(.5, r['result']) for r in predictions]),
                  training_home_win_rate=home_rate,
                  current_season_ready=False, orders_submitted=0)
    report['by_season'] = {str(season): metrics([(r['probability'], r['result']) for r in predictions if r['season'] == season])
                           for season in sorted({r['season'] for r in predictions})}
    return report, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', required=True, type=Path, help='FiveThirtyEight nbaallelo.csv')
    parser.add_argument('--test-start-season', type=int, default=2013)
    parser.add_argument('--output', type=Path, default=Path('data/elo_baseline'))
    args = parser.parse_args()
    games = load_games(args.games)
    report, rows = evaluate(games, args.test_start_season)
    report['input_sha256'] = hashlib.sha256(args.games.read_bytes()).hexdigest()
    report['generated_at_utc'] = datetime.now(timezone.utc).isoformat()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    with (args.output / 'predictions.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
