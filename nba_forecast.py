"""Current pregame Elo forecasts from independently obtained game results and schedules."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from itertools import groupby
from pathlib import Path
from nba_games import ET, match_market, parse_time, validate_games
from nba_elo_baseline import win_probability, evaluate
from bdl_data import write_json

MODEL_ID = 'elo-modern-v1-k20-h100-r075'


class EloState:
    def __init__(self):
        self.ratings = defaultdict(lambda: 1500.)
        self.seasons = {}
        self.counts = Counter()
        self.last_dates = {}

    def enter_season(self, team, season):
        previous = self.seasons.get(team)
        if previous is not None:
            if season < previous:
                raise ValueError('Chronology went backwards')
            if season > previous:
                self.ratings[team] = 1500 + .75 ** (season - previous) * (self.ratings[team] - 1500)
        self.seasons[team] = season

    def predict_home(self, game):
        self.enter_season(game['home'], game['season'])
        self.enter_season(game['away'], game['season'])
        return win_probability(self.ratings[game['home']], self.ratings[game['away']],
                               0 if game.get('neutral') is True else 100)

    def fit(self, games):
        for day, group in groupby(sorted(games, key=lambda g: (g['date'], g['game_id'])), key=lambda g: g['date']):
            pending = [(g, self.predict_home(g)) for g in group]
            for game, p in pending:
                result = int(game['home_score'] > game['away_score'])
                change = 20 * (result - p)
                self.ratings[game['home']] += change
                self.ratings[game['away']] -= change
                for team in (game['home'], game['away']):
                    self.counts[team] += 1
                    self.last_dates[team] = day
        return self


def historical_report(games, first_test_season=2025, source='balldontlie'):
    rows = [dict(game_id=g['game_id'], date=g['date'], season=g['season'], a=g['home'], b=g['away'],
                 neutral=g.get('neutral') is True, result=int(g['home_score'] > g['away_score'])) for g in sorted(games, key=lambda x: (x['date'], x['game_id']))]
    report, predictions = evaluate(rows, first_test_season)
    report['source'] = source + '; unknown venues treated as named-home advantage'
    report['current_season_ready'] = False
    return report, predictions


def forecast(rows, dataset, now, min_team_games=20, max_source_age_hours=24):
    if dataset.get('source') not in ('balldontlie', 'sportsdataverse_espn') or dataset.get('pagination_complete') is not True:
        raise ValueError('Complete recognized independent dataset required')
    if min_team_games < 1 or max_source_age_hours <= 0:
        raise ValueError('Invalid data-quality thresholds')
    games = validate_games(dataset['games'])
    completed = parse_time(dataset['completed_at_utc'])
    if completed > now:
        raise ValueError('Independent dataset timestamp is in the future')
    today_et = now.astimezone(ET).date().isoformat()
    # Results from the current local date are never used, even if marked final.
    history = [g for g in games if g['status'] == 'final' and g['date'] < today_et]
    if not history:
        raise ValueError('No eligible completed history before today')
    latest_result_date = datetime.fromisoformat(max(g['date'] for g in history)).date()
    if (now.astimezone(ET).date() - latest_result_date).days > 14:
        raise ValueError('History has no completed games in the past 14 days; current predictions blocked')
    state = EloState().fit(history)
    forecasts, checks = [], []
    for row in rows:
        check = {'market_id': row['market_id'], 'event_slug': row['event_slug'], 'status': 'SKIPPED'}
        game, reason = match_market(row, games)
        if row.get('identity_status') != 'PASS':
            reason, game = 'MARKET_IDENTITY_REQUIRES_REVIEW', None
        if game is None:
            check['reason'] = reason
            checks.append(check)
            continue
        start = parse_time(game['start_utc'])
        source_at = parse_time(game.get('source_updated_at_utc', game['fetched_at_utc']))
        if not now < start:
            reason = 'PREGAME_ONLY_GAME_ALREADY_STARTED'
        elif not now <= start <= now + timedelta(days=7):
            reason = 'GAME_OUTSIDE_SEVEN_DAY_HORIZON'
        elif source_at > now or (now - source_at).total_seconds() > max_source_age_hours * 3600:
            reason = 'SCHEDULE_SNAPSHOT_STALE'
        elif any(state.counts[t] < min_team_games for t in (game['home'], game['away'])):
            reason = 'INSUFFICIENT_TEAM_HISTORY'
        elif any(game['date'][:4] > str(int(state.last_dates[t][:4]) + 1) for t in (game['home'], game['away'])):
            reason = 'TEAM_HISTORY_TOO_OLD'
        elif any(game['season'] - state.seasons[t] > 1 for t in (game['home'], game['away'])):
            reason = 'MISSING_RECENT_SEASONS'
        elif any((now - parse_time(g['fetched_at_utc'])).total_seconds() < 0 for g in history):
            reason = 'HISTORY_SNAPSHOT_IN_FUTURE'
        else:
            reason = 'ELIGIBLE'
        if reason != 'ELIGIBLE':
            check['reason'] = reason
            checks.append(check)
            continue
        p_home = state.predict_home(game)
        team = row['outcome_0_team']
        p = p_home if team == game['home'] else 1 - p_home
        consumed_at = max([completed, source_at] + [parse_time(g['fetched_at_utc']) for g in history])
        forecasts.append(dict(market_id=row['market_id'], event_slug=row['event_slug'], team=team,
                              probability=p, model_id=MODEL_ID, generated_at_utc=now.isoformat(),
                              data_cutoff_utc=consumed_at.isoformat(), source_game_id=game['game_id'],
                              schedule_verified=True, game_start_utc=game['start_utc'],
                              home_team=game['home'], away_team=game['away'],
                              home_history_games=state.counts[game['home']], away_history_games=state.counts[game['away']],
                              venue_assumption='NEUTRAL_CONFIRMED' if game.get('neutral') is True else
                                               'HOME_CONFIRMED' if game.get('neutral') is False else 'NAMED_HOME_ASSUMED',
                              validation='RESEARCH_BASELINE_NOT_VALIDATED_FOR_TRADING', execution_allowed=False))
        check.update(status='PREDICTED', reason='PREGAME_BASELINE_ONLY')
        checks.append(check)
    return forecasts, checks, history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games', type=Path, required=True)
    p.add_argument('--quotes', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('data/forecast'))
    args = p.parse_args()
    dataset = json.loads(args.games.read_text(encoding='utf-8'))
    with args.quotes.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    preds, checks, history = forecast(rows, dataset, datetime.now(timezone.utc))
    write_json(args.output / 'predictions.json', preds)
    write_json(args.output / 'checks.json', {'checks': checks, 'orders_submitted': 0,
                                          'dataset_sha256': hashlib.sha256(args.games.read_bytes()).hexdigest()})
    if any(g['season'] < 2025 for g in history) and any(g['season'] >= 2025 for g in history):
        report, _ = historical_report(history, source=dataset['source'])
        write_json(args.output / 'validation.json', report)
    print(f'Predictions: {len(preds)} / markets: {len(rows)}. Orders: 0. See {args.output}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise SystemExit('Forecast stopped: ' + str(exc))
