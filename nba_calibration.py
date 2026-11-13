"""Exploratory temporal calibration assessment; never changes live forecasts."""
import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from bdl_data import write_json
from nba_forecast import historical_report
from nba_games import ET, validate_games
from nba_elo_baseline import metrics


def logit(p):
    if isinstance(p, bool) or not isinstance(p, (float, int)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError('Invalid probability')
    p = min(1-1e-6, max(1e-6, p))
    return math.log(p / (1-p))


def sigmoid(x):
    return 1/(1+math.exp(-x)) if x >= 0 else math.exp(x)/(1+math.exp(x))


def calibrate(p, parameters):
    return sigmoid(parameters['intercept'] + parameters['slope'] * logit(p))


def fit_platt(pairs, ridge=.001):
    if len(pairs) < 100 or min(sum(y == c for _, y in pairs) for c in (0, 1)) < 10:
        raise ValueError('Need at least 100 calibration games and ten examples of each class')
    x = [logit(p) for p, _ in pairs]
    if max(x) - min(x) < .001:
        raise ValueError('Calibration probabilities have insufficient variation')
    if any(y not in (0, 1) for _, y in pairs):
        raise ValueError('Invalid outcome label')
    def objective(a, b):
        loss = 0.
        for z, (_, y) in zip(x, pairs):
            v = a+b*z
            loss += max(v, 0) + math.log1p(math.exp(-abs(v))) - y*v
        return loss/len(x) + ridge/2 * (a*a + (b-1)**2)
    a, b = 0., 1.
    for iteration in range(100):
        ga, gb, haa, hab, hbb = 0., 0., 0., 0., 0.
        for z, (_, y) in zip(x, pairs):
            p = sigmoid(a+b*z)
            e, w = p-y, p*(1-p)
            ga += e; gb += e*z
            haa += w; hab += w*z; hbb += w*z*z
        n = len(x)
        ga, gb = ga/n+ridge*a, gb/n+ridge*(b-1)
        haa, hab, hbb = haa/n+ridge, hab/n, hbb/n+ridge
        if max(abs(ga), abs(gb)) < 1e-9:
            return dict(intercept=a, slope=b, ridge=ridge, iterations=iteration, converged=True)
        determinant = haa*hbb-hab*hab
        da, db = (hbb*ga-hab*gb)/determinant, (haa*gb-hab*ga)/determinant
        before, step = objective(a,b), 1.
        for _ in range(30):
            na, nb = a-step*da, b-step*db
            if objective(na, nb) <= before - 1e-4*step*(ga*da+gb*db):
                a, b = na, nb
                break
            step /= 2
        else:
            raise ValueError('Calibration line search failed; do not use fitted parameters')
    raise ValueError('Calibration failed to converge')


def reliability(pairs, bins=10):
    groups = [[] for _ in range(bins)]
    for p,y in pairs:
        logit(p)
        if y not in (0,1): raise ValueError('Invalid outcome')
        groups[min(int(p*bins), bins-1)].append((p,y))
    result, ece = [], 0.
    for i,g in enumerate(groups):
        if not g:
            result.append(dict(lower=i/bins, upper=(i+1)/bins, games=0))
            continue
        n = len(g); mean = sum(p for p,_ in g)/n; rate = sum(y for _,y in g)/n
        z = 1.96; denominator = 1+z*z/n
        center = (rate+z*z/(2*n))/denominator
        half = z*math.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/denominator
        ece += n*abs(mean-rate)/len(pairs)
        result.append(dict(lower=i/bins, upper=(i+1)/bins, games=n, mean_probability=mean,
                           observed_rate=rate, rate_wilson_95=[center-half, center+half]))
    return dict(ece=ece, bins=result,
                note='Wilson ranges assume independent games; descriptive only. ECE depends on binning.')


def loss(p,y,kind):
    return (p-y)**2 if kind == 'brier' else -(y*math.log(max(p,1e-15)) + (1-y)*math.log(max(1-p,1e-15)))


def paired_day_bootstrap(rows, parameters, repetitions=1000):
    if repetitions < 100: raise ValueError('Use at least 100 replicates')
    groups = defaultdict(list)
    for r in rows: groups[r['date']].append(r)
    if len(groups) < 20: raise ValueError('Need at least 20 distinct test dates')
    days = list(groups.values())
    rng = random.Random(20261112)
    output = {}
    for kind in ('brier','log_loss'):
        sums = [(len(g),sum(loss(calibrate(r['probability'],parameters),r['result'],kind)-
                               loss(r['probability'],r['result'],kind) for r in g)) for g in days]
        samples=[]
        for _ in range(repetitions):
            chosen = [sums[rng.randrange(len(sums))] for _ in sums]
            samples.append(sum(s for _,s in chosen)/sum(n for n,_ in chosen))
        samples.sort()
        output[kind]=dict(delta_calibrated_minus_raw=sum(s for _,s in sums)/sum(n for n,_ in sums),
                          percentile_95=[samples[int(.025*(repetitions-1))],samples[int(.975*(repetitions-1))]])
    return dict(repetitions=repetitions, seed=20261112, date_clusters=len(days), metrics=output,
                note='Paired resampling of whole dates; no adjustment for between-date dependence or refitting uncertainty.')


def assess(rows, calibration_season=2025):
    calibration = [r for r in rows if r['season'] == calibration_season]
    test = [r for r in rows if r['season'] > calibration_season]
    if not calibration or not test or max(r['date'] for r in calibration) >= min(r['date'] for r in test):
        raise ValueError('Need strictly separated chronological calibration and test windows')
    params = fit_platt([(r['probability'],r['result']) for r in calibration])
    raw = [(r['probability'],r['result']) for r in test]
    fitted = [(calibrate(p,params),y) for p,y in raw]
    return dict(calibration_season=calibration_season, calibration_games=len(calibration),
                calibration_end=max(r['date'] for r in calibration),test_start=min(r['date'] for r in test),
                test_end=max(r['date'] for r in test), parameters=params,
                raw=metrics(raw), calibrated=metrics(fitted), raw_reliability=reliability(raw),
                calibrated_reliability=reliability(fitted), paired_date_uncertainty=paired_day_bootstrap(test,params),
                exploratory=True, prior_test_results_already_viewed=True,
                live_model_changed=False, orders_submitted=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games',type=Path,default=Path('data/sdv/games.json'))
    parser.add_argument('--output',type=Path,default=Path('data/calibration'))
    args=parser.parse_args()
    dataset_bytes=args.games.read_bytes();dataset=json.loads(dataset_bytes)
    today=datetime.now(ET).date().isoformat()
    if dataset.get('pagination_complete') is not True:raise ValueError('Complete independent dataset required')
    games=[g for g in validate_games(dataset['games']) if g['status']=='final' and g['date'] < today]
    _, rows=historical_report(games,source=dataset['source'])
    report=assess(rows)
    report['input_sha256']=hashlib.sha256(dataset_bytes).hexdigest()
    report['generated_at_utc']=datetime.now(timezone.utc).isoformat()
    write_json(args.output/'assessment.json',report)
    print(json.dumps({k:report[k] for k in ('calibration_games','parameters','raw','calibrated','paired_date_uncertainty','live_model_changed')},indent=2))


if __name__=='__main__':
    try: main()
    except (ValueError,KeyError,OSError) as exc: raise SystemExit('Calibration assessment stopped: '+str(exc))
