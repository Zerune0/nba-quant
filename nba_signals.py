"""Offline model-versus-quote comparisons. No authentication, network or orders."""
import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path


def timestamp(value):
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('Timestamps must include a UTC offset')
    return parsed.astimezone(timezone.utc)


def probability(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Probability must be a finite number in 0..1')
    return value


def load_predictions(path):
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, list):
        raise ValueError('Predictions must be a JSON list')
    result = {}
    for item in data:
        key = str(item['market_id'])
        if key in result:
            raise ValueError('Duplicate market_id in predictions')
        result[key] = item
    return result


def compare(row, prediction, now, max_age_seconds=300):
    result = {'market_id': row['market_id'], 'game': row['game'],
              'team': row['outcome_0_team'], 'observed_at_utc': row['fetched_at_utc'],
              'model_id': None, 'model_probability': None, 'ask': None,
              'gross_edge_per_share': None, 'comparison': 'NOT_EVALUATED',
              'reason': 'NO_MODEL_PREDICTION', 'execution_allowed': False,
              'limitations': ['UPSTREAM_FRESHNESS_UNVERIFIED', 'DEPTH_UNVERIFIED',
                              'SCHEDULE_UNVERIFIED', 'FEES_AND_SLIPPAGE_NOT_MODELED']}
    if prediction is None:
        return result
    try:
        if row['identity_status'] != 'PASS' or row['quote_status'] != 'PASS':
            raise ValueError('MARKET_REQUIRES_REVIEW')
        if str(prediction.get('market_id')) != str(row['market_id']):
            raise ValueError('MARKET_ID_MISMATCH')
        if row.get('live') in (True, 'True', 'true', '1'):
            raise ValueError('PREGAME_MODEL_NOT_FOR_LIVE_GAME')
        if row.get('game_start_utc') and now >= timestamp(row['game_start_utc']):
            raise ValueError('PREGAME_MODEL_GAME_ALREADY_STARTED')
        if prediction.get('schedule_verified') is True:
            if not prediction.get('source_game_id') or not prediction.get('game_start_utc') or not row.get('game_start_utc'):
                raise ValueError('VERIFIED_SCHEDULE_FIELDS_MISSING')
            independent_start=timestamp(prediction['game_start_utc'])
            if now>=independent_start:
                raise ValueError('INDEPENDENT_GAME_ALREADY_STARTED')
            if abs((independent_start-timestamp(row['game_start_utc'])).total_seconds())>900:
                raise ValueError('SCHEDULE_CHANGED_AFTER_FORECAST')
        if not row['outcome_0_team'] or prediction['team'] != row['outcome_0_team']:
            raise ValueError('PREDICTED_TEAM_DOES_NOT_MATCH_OUTCOME_0')
        if prediction['event_slug'] != row['event_slug']:
            raise ValueError('EVENT_MISMATCH')
        if not isinstance(prediction['model_id'], str) or not prediction['model_id'].strip():
            raise ValueError('MODEL_ID_REQUIRED')
        p = probability(prediction['probability'])
        generated = timestamp(prediction['generated_at_utc'])
        cutoff = timestamp(prediction['data_cutoff_utc'])
        observed = timestamp(row['fetched_at_utc'])
        if not cutoff <= generated <= observed <= now:
            raise ValueError('INVALID_TIME_ORDER')
        if max((now - observed).total_seconds(), (now - generated).total_seconds()) > max_age_seconds:
            raise ValueError('INPUT_TOO_OLD')
        ask = probability(float(row['outcome_0_ask']))
        edge = round(p - ask, 8)
        result.update(model_id=prediction['model_id'], model_probability=p, ask=ask,
                      gross_edge_per_share=edge,
                      comparison='MODEL_ABOVE_ASK' if edge > 0 else 'MODEL_NOT_ABOVE_ASK',
                      reason='INFORMATIONAL_ONLY')
        if prediction.get('schedule_verified') is True and prediction.get('source_game_id'):
            result['limitations'].remove('SCHEDULE_UNVERIFIED')
        if prediction.get('venue_assumption') == 'NAMED_HOME_ASSUMED':
            result['limitations'].append('NEUTRAL_VENUE_UNVERIFIED')
        if prediction.get('validation'):
            result['limitations'].append(prediction['validation'])
    except (ValueError, KeyError, TypeError) as exc:
        result['reason'] = str(exc)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quotes', type=Path, help='CSV exported by nba_readonly.py; defaults to newest local file')
    parser.add_argument('--predictions', type=Path, help='Model prediction JSON; omitted means no probabilities are assumed')
    parser.add_argument('--max-age-seconds', type=int, default=300, help='Local observation/model age limit, not an exchange freshness guarantee')
    parser.add_argument('--output', type=Path, default=Path('data'))
    args = parser.parse_args()
    if args.max_age_seconds <= 0:
        parser.error('--max-age-seconds must be positive')
    quotes = args.quotes
    if quotes is None:
        files = sorted(Path('data').glob('nba_moneyline_*.csv'))
        if not files:
            parser.error('No quotes found. Run python3 nba_readonly.py first.')
        quotes = files[-1]
    with quotes.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    predictions = load_predictions(args.predictions)
    unknown = set(predictions) - {r['market_id'] for r in rows}
    if unknown:
        raise ValueError('Predictions contain market IDs absent from the selected quote file')
    now = datetime.now(timezone.utc)
    results = [compare(row, predictions.get(row['market_id']), now, args.max_age_seconds) for row in rows]
    output = {'created_at_utc': now.isoformat(), 'quotes_file': quotes.name,
              'orders_submitted': 0, 'results': results}
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / ('nba_comparison_' + now.strftime('%Y%m%dT%H%M%SZ') + '.json')
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    for r in results:
        print(f"{r['game']} | {r['team']} | {r['comparison']} | {r['reason']}")
    print('Saved:', path.resolve())


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit('Comparison stopped: ' + str(exc))
