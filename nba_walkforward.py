"""Nested season-by-season selection and point-in-time audits for the expanded NBA corpus."""
import argparse
import json
import platform
from collections import defaultdict
from datetime import date, timedelta
from importlib.metadata import version
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from nba_accuracy_study import PARAMETERS, add_history, inputs, load_boxes, pair_check, probabilities
from nba_study import CODE, span, write_table
from study_features import build
from study_models import Config, calibrated, calibrator, estimator, metrics
from study_sources import digest, record

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / 'experiments/2026-11-28-expanded/protocol.json'
# Explicit input contract, independent of the fields present in an archived final record.
PREDICTORS = ('elo','elo_logit','rest','b2b','neutral','form10','player1','roster1','team_history')


def pregame(rows):
    return [{key: r[key] for key in PREDICTORS} for r in rows]


def inputs_for_fit(root, spec):
    doc = json.loads((root/'schedule/games.json').read_bytes())
    years = set(range(spec['data_first_season'], spec['last_outer_season']+1))
    if {a['season'] for a in doc['assets']} != years or any(g['season'] not in years for g in doc['games']):
        raise ValueError('Build a feature view containing only the prescribed completed seasons')
    games = {g['game_id']:g for g in doc['games'] if g['status']=='final' and g['date']<=spec['data_through']}
    rows = build(root, spec['data_through'])
    if len(rows)!=len(games) or set(games)!={r['game_id'] for r in rows}:
        raise ValueError('Final schedule and feature population differ')
    boxes = load_boxes(root, years, games)
    coverage = add_history(rows, games, boxes)
    return rows, games, boxes, coverage


def masked_audit(root, rows, games, boxes, day):
    """Replay with all finals on the decision day replaced by upcoming games, and no later games."""
    previous = (date.fromisoformat(day)-timedelta(days=1)).isoformat()
    targets = [dict(g,status='scheduled',home_score=None,away_score=None)
               for g in games.values() if g['date']==day]
    if not targets:
        raise ValueError(f'Missing audit day {day}')
    replay = build(root,previous,targets)
    past_games = {gid:g for gid,g in games.items() if g['date']<day}
    known_boxes = {gid:boxes[gid] for gid in past_games if gid in boxes}
    # add_history emits a training-only margin label. An arbitrary sentinel score on the
    # target date cannot enter the state without a matching box and is never a predictor.
    audit_games = past_games | {g['game_id']:dict(g,home_score=999,away_score=0) for g in targets}
    add_history(replay,audit_games,known_boxes)
    lhs = [r for r in rows if r['date']==day]
    rhs = [r for r in replay if r['date']==day]
    if [r['game_id'] for r in lhs]!=[r['game_id'] for r in rhs] or any(r['result'] is not None or r['quarter_margins'] for r in rhs):
        raise ValueError('Unmasked outcome in audit')
    for key in PREDICTORS:
        np.testing.assert_array_equal([r[key] for r in lhs],[r[key] for r in rhs])
    return dict(date=day,games=len(lhs),verified_fields=list(PREDICTORS))


def select(prior, year, length, keys):
    allowed = range(year-length,year)
    if set(prior)!=set(allowed):
        raise ValueError('Selection requires exactly the preceding completed folds')
    rows = [r for s in allowed for r in prior[s]]
    if any(r['season']!=s for s in allowed for r in prior[s]):
        raise ValueError('Validation row in wrong season')
    scores = {k:summarize(rows,k) for k in keys}
    winner = min(keys,key=lambda k:(-scores[k]['hits'],scores[k]['log_loss'],k))
    calibration = calibrator(np.array([r[winner] for r in rows]),[r['result'] for r in rows])
    return dict(season=year,selected=winner,validation_years=list(allowed),validation=span(rows),
                ranking=scores,platt_intercept=float(calibration.intercept_[0]),
                platt_slope=float(calibration.coef_[0,0])), calibration


def summarize(rows, key):
    y = np.array([r['result'] for r in rows])
    p = np.array([r[key] for r in rows])
    result = metrics(y,p)
    return {k:result[k] for k in ('n','accuracy','brier','log_loss','ece')} | {'hits':int(((p>=.5)==y).sum())}


def fold(train, test, spec, year):
    first = min(r['date'] for r in test)
    if any(r['season']>=year or r['date']>=first for r in train) or any(r['season']!=year for r in test):
        raise ValueError('Overlapping training and evaluation')
    # Build a view without outcomes, margins, or current-game observations for all prediction APIs.
    current = pregame(test)
    probability = {'elo':np.array([r['elo'] for r in current])}
    spans = {}
    for window, length in spec['window_years'].items():
        fitting = [r for r in train if length is None or r['season']>=year-length]
        spans[window] = span(fitting)
        model_keys = [k for k in spec['models'] if k!='lightgbm']
        probs = probabilities(fitting,current,model_keys)
        lgb = estimator(Config('lightgbm',depth=spec['lightgbm_depth']))
        lgb.fit(inputs(fitting)[2],[r['result'] for r in fitting])
        # Booster avoids a feature-name mismatch warning for plain numpy arrays.
        probs['lightgbm'] = lgb.booster_.predict(inputs(current)[2],num_threads=1)
        probability.update({window+'_'+k:p for k,p in probs.items()})
    return [dict(game_id=r['game_id'],date=r['date'],season=year,result=r['result'],
                 **{k:float(p[i]) for k,p in probability.items()}) for i,r in enumerate(test)], spans


def run(root, out):
    spec = json.loads(PROTOCOL.read_bytes())
    rows,games,boxes,coverage = inputs_for_fit(root,spec)
    dates = sorted({r['date'] for r in rows})
    audit = [masked_audit(root,rows,games,boxes,dates[i]) for i in (len(dates)//5, -45)]
    record(out/'leakage_checks.json',audit)
    keys = ['elo']+[w+'_'+m for w in spec['window_years'] for m in spec['models']]
    past, decisions, outer, histories = {}, [], [], []
    for year in range(spec['first_inner_season'],spec['last_outer_season']+2):
        if year>=spec['first_outer_season']:
            years = range(year-spec['selection_years'],year)
            decision,cal = select({s:past[s] for s in years},year,spec['selection_years'],keys)
            record(out/f'decision-{year}.json',decision)
            decisions.append(decision)
        if year>spec['last_outer_season']:
            break
        train = [r for r in rows if r['season']<year]
        test = [r for r in rows if r['season']==year]
        current,training = fold(train,test,spec,year)
        print(f'{year}: {len(current)}',flush=True)
        histories.append(dict(season=year,training=training,test=span(test)))
        if year>=spec['first_outer_season']:
            if decision['validation']['last']>=span(test)['first']:
                raise ValueError('Selection reached evaluation date')
            chosen = decision['selected']
            ps = calibrated(cal,np.array([r[chosen] for r in current]))
            for r,p in zip(current,ps,strict=True):
                r.update(chosen=chosen,selected_raw=r[chosen],selected_platt=float(p))
            outer.extend(current)
        past[year] = current
        write_table(out/f'predictions-{year}.csv.gz',current)
    scores = {k:summarize(outer,k) for k in keys+['selected_raw','selected_platt']}
    comparison = [dict(r,reference=r['all_reference']) for r in outer]
    last_year = past[spec['last_outer_season']]
    recipe = decisions[-1]
    hashes = {p:digest((ROOT/p).read_bytes()) for p in CODE+['nba_history_data.py','nba_walkforward.py',
              'nba_accuracy_study.py','requirements-history.txt']}
    record(out/'results.json',dict(protocol_sha256=digest(PROTOCOL.read_bytes()),code=hashes,
           manifests={f:digest((root/f).read_bytes()) for f in ('derivation.json','schedule/games.json',
                    'players/manifest.json','context/manifest.json')},
           python=platform.python_version(),packages={line.split('==')[0]:version(line.split('==')[0])
                       for line in (ROOT/'requirements-history.txt').read_text().splitlines() if line},
           fixed_parameters=PARAMETERS,lightgbm=estimator(Config('lightgbm',depth=spec['lightgbm_depth'])).get_params(),
           coverage=coverage,history=span(rows),folds=histories,outer_population=span(outer),scores=scores,
           selection_by_season=[dict(season=d['season'],chosen=d['selected'],
                score=summarize(past[d['season']],'selected_raw')) for d in decisions[:-1]],
           paired_vs_logistic=pair_check(comparison,'selected_raw'),
           paired_full_vs_recent5_rating=pair_check([dict(r,reference=r['recent5_rating_logistic']) for r in outer],'all_rating_logistic'),
           last_season_scores={k:summarize(last_year,k) for k in ('selected_raw','selected_platt','all_rating_logistic','all_reference','elo')},
           future_candidate=recipe['selected'],future_train=span([r for r in rows if not recipe['selected'].startswith('recent5_') or r['season']>=recipe['season']-5]),
           calibration_bins=metrics([r['result'] for r in outer],[r['selected_platt'] for r in outer])['bins'],
           failure=None))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    try:
        with threadpool_limits(limits=1):
            run(args.data,args.out)
    except Exception as exc:
        record(args.out/'failure.json',dict(error=str(exc),type=type(exc).__name__,data=str(args.data),
                                           protocol_sha256=digest(PROTOCOL.read_bytes())))
        raise
