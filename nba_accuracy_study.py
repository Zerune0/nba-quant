"""Compare pregame winner models on expanding seasons and transfer only the selected rule."""
import argparse
import json
import platform
import warnings
from collections import Counter, defaultdict
from datetime import date, timedelta
from importlib.metadata import version
from itertools import groupby
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import ndtr
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from nba_identity import team_code
from nba_study import span, write_table
from study_features import build, verified_bytes
from study_models import Config, SEED, matrix, metrics
from study_sources import digest, record


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / 'experiments/2026-11-27-accuracy/protocol.json'
BASE = Config('logistic', minutes=1)
STAT_COLS = ('field_goals_attempted','field_goals_made','three_point_field_goals_made',
             'free_throws_attempted','offensive_rebounds','defensive_rebounds','total_turnovers')
PARAMETERS = {
    'logistic': {'C': 1., 'max_iter': 500},
    'margin_ridge': {'alpha': 50.},
    'random_forest': {'n_estimators': 250, 'min_samples_leaf': 30, 'max_depth': 6, 'max_features': .8,
                      'n_jobs': 1, 'random_state': SEED},
    'xgboost': {'n_estimators': 120, 'max_depth': 2, 'learning_rate': .035, 'min_child_weight': 15,
                'tree_method': 'hist', 'objective': 'binary:logistic', 'n_jobs': 1, 'random_state': SEED},
    'mlp': {'hidden_layer_sizes': (8,), 'activation': 'tanh', 'alpha': 25., 'solver': 'lbfgs',
            'max_iter': 800, 'random_state': SEED},
    'blend': {'box_logistic': 1/3, 'margin_ridge': 1/3, 'mlp': 1/3},
}


def load_boxes(root, seasons, eligible):
    assets = json.loads((root/'context/manifest.json').read_bytes())['files']
    boxes = defaultdict(dict)
    for year in sorted(seasons):
        asset, = [a for a in assets if a['season']==year and a['table']=='team_boxscores' and a['state']=='verified']
        path = root/'context'/asset['file']
        verified_bytes(path, asset['sha256'])
        table = pq.read_table(path, columns=['game_id','team_abbreviation','team_score',*STAT_COLS])
        for line in table.to_pylist():
            gid = str(line['game_id'])
            if gid not in eligible:
                continue
            team = team_code(line['team_abbreviation'])
            if team in boxes[gid]:
                raise ValueError(f'Duplicate team box {gid}/{team}')
            boxes[gid][team] = line
    return boxes


def box_performance(game, pair):
    sides = (game['home'], game['away'])
    if not pair or set(pair)!=set(sides):
        return None
    h,a = (pair[t] for t in sides)
    if (h['team_score'],a['team_score'])!=(game['home_score'],game['away_score']):
        return None
    for t in (h,a):
        if any(t[k] is None or not np.isfinite(t[k]) or t[k]<0 for k in STAT_COLS):
            return None
    def team_values(t, other):
        fga,fgm,threes,fta,orb,_,turnovers = (t[k] for k in STAT_COLS)
        poss = fga+.44*fta-orb+turnovers
        available_rebounds = orb+other['defensive_rebounds']
        if min(poss,available_rebounds,fga)<=0 or not threes<=fgm<=fga:
            return None
        return poss, np.array([(fgm+.5*threes)/fga,turnovers/poss,orb/available_rebounds,fta/fga])
    home,away = team_values(h,a),team_values(a,h)
    if home is None or away is None:
        return None
    rate = 200*(game['home_score']-game['away_score'])/(home[0]+away[0])
    return rate,home[1]-away[1]


def add_history(rows, games, boxes):
    states = defaultdict(lambda: np.zeros(5))
    last_season = {}
    coverage = Counter()
    for day, group in groupby(rows, key=lambda r:r['date']):
        pending = []
        for r in group:
            gid,season = r['game_id'],r['season']
            home,away = r['home'],r['away']
            for t in (home,away):
                if t in last_season and last_season[t]!=season:
                    states[t] *= .60**(season-last_season[t])
                last_season[t] = season
            difference = states[home]-states[away]
            r['team_history'] = difference.copy()
            g = games[gid]
            r['margin_label'] = g['home_score']-g['away_score']
            observation = box_performance(g,boxes.get(gid))
            if observation is None:
                coverage['missing_or_inconsistent_box'] += 1
                continue
            coverage['matched_box'] += 1
            net, factors = observation
            residual = net-difference[0]-(0 if r['neutral'] else 2.4)
            pending.append((home,away,.055*np.clip(residual,-35,35),factors))
        for home,away,change,factors in pending:
            states[home][0] += change
            states[away][0] -= change
            for team,observed in ((home,factors),(away,-factors)):
                states[team][1:] += .07*(observed-states[team][1:])
    return dict(coverage)


def inputs(rows):
    old = matrix(rows,BASE)
    history = np.stack([r['team_history'] for r in rows])
    # Bring team ratings / percentage-point differences to roughly comparable scales.
    rating = np.column_stack((old, history[:,0]/10))
    full = np.column_stack((rating,history[:,1:]*10))
    return old,rating,full


def probabilities(train, test, requested):
    old,rating,full = inputs(train)
    test_old,test_rating,test_full = inputs(test)
    y = np.array([r['result'] for r in train])
    required = set(requested)
    if 'blend' in required:
        required.update(PARAMETERS['blend'])
    predictions = {}
    for name, x, tx in [('reference',old,test_old),('rating_logistic',rating,test_rating),
                        ('box_logistic',full,test_full)]:
        if name in required:
            estimator = LogisticRegression(**PARAMETERS['logistic']).fit(x,y)
            predictions[name] = estimator.predict_proba(tx)[:,1]
    if 'margin_ridge' in required:
        target = np.array([r['margin_label'] for r in train])
        model = make_pipeline(StandardScaler(),Ridge(**PARAMETERS['margin_ridge'])).fit(full,target)
        sigma = np.sqrt(np.mean((target-model.predict(full))**2))
        predictions['margin_ridge'] = ndtr(model.predict(test_full)/sigma)
    estimators = {'random_forest':RandomForestClassifier(**PARAMETERS['random_forest']),
                  'xgboost':XGBClassifier(**PARAMETERS['xgboost']),
                  'mlp':make_pipeline(StandardScaler(),MLPClassifier(**PARAMETERS['mlp']))}
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        for name,model in estimators.items():
            if name in required:
                predictions[name] = model.fit(full,y).predict_proba(test_full)[:,1].astype(float)
    if 'blend' in required:
        predictions['blend'] = sum(predictions[k]*w for k,w in PARAMETERS['blend'].items())
    return {k:predictions[k] for k in requested}


def evaluate(train,test,names):
    if span(train)['last']>=span(test)['first']:
        raise ValueError('Overlapping time periods')
    probs = probabilities(train,test,names)
    return [dict(game_id=r['game_id'],date=r['date'],season=r['season'],result=r['result'],
                 **{k:float(p[i]) for k,p in probs.items()}) for i,r in enumerate(test)]


def score(rows,key):
    y = np.array([r['result'] for r in rows])
    p = np.array([r[key] for r in rows])
    m = metrics(y,p)
    return {k:m[k] for k in ('n','accuracy','brier','log_loss')} | {'hits':int(((p>=.5)==y).sum())}


def pair_check(rows,name):
    weeks=defaultdict(list)
    gained=lost=0
    for r in rows:
        d=date.fromisoformat(r['date'])
        delta=int((r[name]>=.5)==r['result'])-int((r['reference']>=.5)==r['result'])
        weeks[d-timedelta(days=d.weekday())].append(delta)
        gained+=int(delta==1)
        lost+=int(delta==-1)
    totals=np.array([[sum(v),len(v)] for v in weeks.values()])
    rng=np.random.default_rng(SEED)
    sums=totals[rng.integers(len(totals),size=(2000,len(totals)))].sum(axis=1)
    return dict(gained=gained,lost=lost,weeks=len(weeks),bootstrap_draws=2000,
                accuracy_difference_95=np.quantile(sums[:,0]/sums[:,1],[.025,.975]).tolist())


def run(root,out):
    spec=json.loads(PROTOCOL.read_bytes())
    limit=spec['data_through']
    rows=build(root,limit)
    games={g['game_id']:g for g in json.loads((root/'schedule/games.json').read_bytes())['games']
           if g['status']=='final' and g['date']<=limit}
    if set(games)!={r['game_id'] for r in rows}:
        raise ValueError('Study sample differs from eligible schedule')
    boxes=load_boxes(root,{r['season'] for r in rows},games)
    coverage=add_history(rows,games,boxes)
    names=spec['models']
    discovery=[]
    folds=[]
    for season in spec['selection_seasons']:
        train=[r for r in rows if r['season']<season]
        test=[r for r in rows if r['season']==season]
        fold=evaluate(train,test,names)
        folds.append(dict(train=span(train),test=span(test),scores={k:score(fold,k) for k in names}))
        discovery.extend(fold)
    scores={k:score(discovery,k) for k in names}
    selected=min(names,key=lambda k:(-scores[k]['hits'],scores[k]['log_loss'],k))
    write_table(out/'discovery.csv.gz',discovery)
    record(out/'selection.json',dict(selected=selected,discovery=scores,folds=folds,parameters=PARAMETERS,
                                     protocol_sha256=digest(PROTOCOL.read_bytes())))
    year=spec['transfer_season']
    train=[r for r in rows if r['season']<year]
    test=[r for r in rows if r['season']==year]
    finalists=list(dict.fromkeys(['reference',selected]))
    transfer=evaluate(train,test,finalists)
    write_table(out/'transfer.csv.gz',transfer)
    bins={}
    for lo,hi in ((.5,.6),(.6,.7),(.7,1.01)):
        group=[r for r in discovery if lo<=max(r['reference'],1-r['reference'])<hi]
        bins[str(lo)]=dict(n=len(group),reference=score(group,'reference')['hits'],candidate=score(group,selected)['hits'])
    record(out/'results.json',dict(selected=selected,training=span(train),transfer=span(test),
           scores={k:score(transfer,k) for k in finalists},paired=pair_check(transfer,selected),
           discovery_by_reference_confidence=bins,box_coverage=coverage,
           selection_sha256=digest((out/'selection.json').read_bytes()),code_sha256={
           f:digest((HERE/f).read_bytes()) for f in ['nba_accuracy_study.py','study_models.py','study_features.py','nba_forecast.py','nba_study.py']},
           manifests={f:digest((root/f).read_bytes()) for f in ('schedule/games.json','players/manifest.json','context/manifest.json')},
           python=platform.python_version(),packages={p:version(p) for p in ('numpy','scipy','scikit-learn','xgboost','pyarrow')},
           failure=None))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data/study-20261127'))
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    try:
        with threadpool_limits(limits=1):
            run(args.data,args.out)
    except Exception as exc:
        record(args.out/'failure.json',dict(error=str(exc),type=type(exc).__name__))
        raise
