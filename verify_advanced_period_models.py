"""Independently recompute game-weighted accuracy, Log Loss and Brier from saved predictions."""
import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

from study_sources import digest, record

TARGET_CLASSES = {'game': 2, 'next_period': 3}
METHODS = {'logistic', 'forest', 'lightgbm', 'xgboost', 'gru', 'remaining_margin'}
# XGBoost emits float32. The original vectorized log and this double-precision
# replay can round differently even when both use identical saved probabilities.
METRIC_TOLERANCES = {'accuracy': 1e-11, 'log_loss': 1e-8, 'brier': 1e-11}


def verify(folder, schedule=None):
    evidence=folder/'predictions.json.gz'
    rows=json.loads(gzip.decompress(evidence.read_bytes()))
    results=json.loads((folder/'results.json').read_bytes())
    if set(rows) != set(TARGET_CLASSES) or set(results['metrics']) != set(TARGET_CLASSES):
        raise ValueError('Missing or unexpected forecast targets')
    cohorts = [[(row['game_id'], row['ordinal']) for row in rows[target]] for target in TARGET_CLASSES]
    if cohorts[0] != cohorts[1]:
        raise ValueError('Targets use different forecast cohorts')
    if schedule is not None:
        raw = schedule.read_bytes()
        if digest(raw) != results['schedule_sha256']:
            raise ValueError('Schedule hash mismatch')
        games = {game['game_id'] for game in json.loads(raw)['games']
                 if game['season'] == 2026 and game['status'] == 'final'}
        if not {game_id for game_id, _ in cohorts[0]} <= games:
            raise ValueError('Evaluation contains games outside the held-out season')
    report={}
    for target, states in rows.items():
        groups=defaultdict(list)
        for ordinal,row in enumerate(states):
            if row['ordinal']!=ordinal:
                raise ValueError('Inconsistent forecast ordering')
            groups[row['game_id']].append(row)
        methods=results['metrics'][target]['metrics']
        if set(methods) != METHODS:
            raise ValueError('Missing or unexpected model')
        selections = json.loads((folder/f'{target}-selection.json').read_bytes())
        if set(selections) != METHODS:
            raise ValueError('Missing validation records')
        for selection in selections.values():
            trials = selection['validation']
            if (any(row['events'] != results['coverage']['2025']['boundary']
                    or row['games'] != results['coverage']['2025']['counts']['verified'] for row in trials)
                    or selection['setting'] != min(trials, key=lambda row: row['log_loss'])['setting']):
                raise ValueError('Invalid validation selection')
        for name, expected in methods.items():
            totals=[0.,0.,0.]
            for group in groups.values():
                weight=1/(len(groups)*len(group))
                for state in group:
                    p=state[name]
                    y=state['label']
                    if (len(p) != TARGET_CLASSES[target] or not 0<=y<len(p)
                            or not all(math.isfinite(v) and 0<=v<=1 for v in p)
                            or abs(sum(p)-1)>1e-6):
                        raise ValueError(f'Invalid forecast: {name}')
                    totals[0]+=weight*(max(range(len(p)),key=p.__getitem__)==y)
                    totals[1]-=weight*math.log(max(p[y],1e-15))
                    totals[2]+=weight*sum((v-(i==y))**2 for i,v in enumerate(p))/(2 if len(p)==2 else 1)
            if (expected['games']!=len(groups) or expected['events']!=len(states)
                    or any(abs(a-expected[k])>tolerance
                           for a,(k,tolerance) in zip(totals,METRIC_TOLERANCES.items()))):
                raise ValueError(f'Metric mismatch: {target}/{name}')
        report[target]=dict(games=len(groups),states=len(states),models=len(methods))
    return dict(predictions_sha256=digest(evidence.read_bytes()),independent_metric_checks=report,
                common_ordered_cohort=True, validation_selections_verified=True,
                metric_absolute_tolerances=METRIC_TOLERANCES,
                schedule_season_verified=2026 if schedule is not None else None)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--schedule',type=Path)
    a=p.parse_args()
    record(a.out,verify(a.folder,a.schedule))
