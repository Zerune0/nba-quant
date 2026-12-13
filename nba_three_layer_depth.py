"""Chronological, paired NBA information and player-exposure ablations."""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict, deque
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.special import logit
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from nba_event_comparison import paired_interval
from nba_event_feature_rounds import opening_lineups
from nba_event_models import outcome, score
from nba_event_replay import COUNTS, ordered, replay
from nba_three_layer import accumulate, box_rows, game_rows, rating
from study_sources import digest, record

YEARS = (2023, 2024, 2025, 2026)
VARIANTS = {
    'baseline': ('base',), 'efficiency': ('base','eff'),
    'sequence_only': ('base','eff','seq'),
    'rotation_equal': ('base','eff','rotation'),
    'rotation_recent': ('base','eff','recent'),
    'current_lineup': ('base','eff','rotation','lineup'),
    'remaining_minutes': ('base','eff','rotation','minutes'),
    'remaining_minutes_rapm': ('base','eff','rotation','minutes','rapm'),
    'rapm_replaces_raw': ('base','eff','exposure','rapm'),
    'combined': ('base','eff','rotation','minutes','lineup','rapm','seq'),
}


def adjusted_ratings(stints):
    if not stints:
        return {}
    lineups, seconds, margins = zip(*stints)
    vectorizer = DictVectorizer()
    design = vectorizer.fit_transform(
        {str(pid): side for lineup, side in zip(sides,(1.,-1.)) for pid in lineup}
        for sides in lineups)
    duration = np.asarray(seconds)/2880
    model = Ridge(alpha=25.,solver='lsqr')
    model.fit(design,np.asarray(margins)/duration,sample_weight=duration)
    return dict(zip(vectorizer.feature_names_,model.coef_,strict=True))


def update_exposure(state, previous, elapsed, stints):
    if not previous or previous['period']!=state['period'] or not previous['on_court']:
        return
    seconds = previous['seconds_left']-state['seconds_left']
    lineup = previous['on_court']
    for side in lineup:
        for player in side:
            elapsed[player] += seconds/60
    stint = stints[lineup]
    stint[0] += seconds
    stint[1] += (state['score'][0]-previous['score'][0])-(state['score'][1]-previous['score'][1])


def player_inputs(state, sides, rotations, elapsed, totals, recent, adjusted, next_period):
    known = state['on_court']
    groups = {key:[] for key in ('rotation','recent','lineup','minutes','rapm','exposure')}
    budget = 12. if next_period else (state['seconds_left']+720*max(0,4-state['period']))/60
    if next_period and state['period']>=4:
        budget = 5.
    for i, team in enumerate(sides):
        prior = Counter()
        for past in rotations[team]:
            prior.update(past)
        prior = {p:m/max(1,len(rotations[team])) for p,m in prior.items()}
        active = set(known[i]) if known else set()
        remaining = {}
        for p in prior.keys() | active:
            typical = prior.get(p,12.)
            proportional = typical*budget/48
            unused = min(budget,max(0.,typical-elapsed[p]))
            remaining[p] = .65*proportional+.35*unused+.25*min(3.,budget)*(p in active)
        def average(weights, values, width):
            return sum((w*values(p) for p,w in weights.items()),start=np.zeros(width))/max(1,sum(weights.values()))
        groups['rotation'].append(average(prior,lambda p:rating(p,totals),2))
        groups['recent'].append(average(prior,lambda p:rating(p,recent),2))
        groups['lineup'].append(average(dict.fromkeys(active,1.),lambda p:rating(p,totals),2))
        groups['minutes'].append(average(remaining,lambda p:rating(p,totals),2))
        groups['rapm'].append(average(remaining,lambda p:np.array([adjusted.get(str(p),0.)]),1))
        groups['exposure'].append(np.array([sum(remaining.values()),sum(elapsed[p] for p in active)]))
    result = {k:(h-a).tolist() for k,(h,a) in groups.items()}
    for k in ('lineup','minutes','exposure'):
        result[k].append(float(bool(known)))
    return result


def information(state, prior, history, target):
    q = state['period']
    t = state['seconds_left']+720*max(0,4-q)
    h,a = state['score']
    if target=='game':
        base = [prior,h-a,t/720,(h-a)/np.sqrt(1+t/60)]
    else:
        home,away = history
        base = [prior,min(q+1,5),*((home+1)/(home.sum()+3)),*((away+1)/(away.sum()+3))]
    eff = []
    for stats in state['game_stats']:
        possessions = max(1,stats['field_goal_attempts']+.44*stats['free_throw_attempts']
                          -stats['offensive_rebounds']+stats['turnovers'])
        eff.append([stats['points']/possessions,possessions,stats['turnovers']/possessions,
                    stats['offensive_rebounds']/possessions])
    sequence = [event[side].get(key,0) for event in state['recent_events'][-10:]
                for side in ('home','away') for key in COUNTS]
    width = 20*len(COUNTS)
    return dict(base=base,eff=(np.asarray(eff[0])-eff[1]).tolist()+[sum(x[1] for x in eff)],
                seq=[0.]*(width-len(sequence))+sequence)


def build(schedule, context, players, pregame, historical_state=None, observer=None):
    fixtures = json.loads(schedule.read_bytes())['games']
    totals = defaultdict(lambda:np.zeros(3))
    banks = {}
    standings = defaultdict(lambda:np.zeros(3))
    stints = []
    output, counts, sources = {}, {}, {}
    for year in YEARS:
        season = defaultdict(lambda:np.zeros(3))
        rotations = defaultdict(lambda:deque(maxlen=5))
        adjusted = adjusted_ratings(stints)
        games = sorted((g for g in fixtures if g['season']==year and g['status']=='final'),
                       key=lambda g:(g['date'],g['game_id']))
        files = (context/f'play_by_play_{year}.parquet',context/f'game_rosters_{year}.parquet',
                 players/f'player_box_{year}.parquet',pregame/f'predictions-{year}.csv.gz')
        sources[year] = [digest(p.read_bytes()) for p in files]
        with gzip.open(files[3],'rt') as handle:
            prior = {r['game_id']:float(logit(np.clip(float(r['all_reference']),1e-6,1-1e-6)))
                     for r in csv.DictReader(handle)}
        events = game_rows(files[0],{g['game_id'] for g in games if g['game_id'] in prior})
        starters, boxes = opening_lineups(files[1]), box_rows(files[2])
        rows = defaultdict(list)
        audit = Counter(rapm_training_stints=len(stints),rapm_players=len(adjusted))
        for _, day in groupby(games,key=lambda g:g['date']):
            updated = []
            daily = list(day)
            weighted = defaultdict(lambda:np.zeros(3))
            for old_year, bank in banks.items():
                for pid, value in bank.items():
                    weighted[pid] += value*.5**(year-old_year)
            for pid,value in season.items():
                weighted[pid] += value
            for g in daily:
                gid = g['game_id']
                if gid not in events:
                    audit['missing_events_or_prior'] += 1
                    continue
                try:
                    plays = list(ordered(events[gid]))
                    states = list(replay(plays,starters.get(gid),
                                         recover_lineups=True,actor_evidence=True))
                    ends = {s['period']:s for s in states if s['seconds_left']==0
                            and s['event_kind'] in ('end period','end game')}
                    if (states[-1]['score']!=(g['home_score'],g['away_score'])
                            or states[-1]['seconds_left'] or states[-1]['period']<4
                            or len(ends)!=states[-1]['period']):
                        raise ValueError('Incomplete terminal events')
                except (ValueError,TypeError,IndexError,KeyError):
                    audit['rejected'] += 1
                    continue
                sides = (g['home'],g['away'])
                audit['games'] += 1
                elapsed, game_stints = Counter(), defaultdict(lambda:np.zeros(2))
                previous = None
                used = set()
                for s in states:
                    update_exposure(s,previous,elapsed,game_stints)
                    previous = s
                    q,t = s['period'],s['seconds_left']
                    if q not in ends or (not t and q+1 not in ends):
                        continue
                    if t and (q>4 or t>360):
                        continue
                    if not t and s is not ends[q]:
                        continue
                    checkpoint = 'midperiod' if t else 'boundary'
                    if (q,checkpoint) in used:
                        continue
                    used.add((q,checkpoint))
                    known = bool(s['on_court'])
                    audit[f'{checkpoint}_q{q}_total'] += 1
                    audit[f'{checkpoint}_q{q}_known'] += known
                    history = [standings[team,q+1] for team in sides]
                    for target in (('game',) if t else ('game','next_period')):
                        label = int(g['home_score']>g['away_score']) if target=='game' else outcome(ends[q+1]['period_score'])
                        data = information(s,prior[gid],history,target)
                        data.update(player_inputs(s,sides,rotations,elapsed,totals,weighted,adjusted,target!='game'))
                        rows[(target,checkpoint)].append((gid,q,known,label,data))
                        if observer is not None:
                            observer(year,target,checkpoint,gid,s,label,data,sides,rotations,
                                     elapsed,weighted,plays,states)
                stints.extend((lineup,*values) for lineup,values in game_stints.items() if values[0]>=24)
                updated.extend((team,q,lab) for q,end in ends.items()
                               for team,lab in zip(sides,(outcome(end['period_score']),2-outcome(end['period_score']))))
            for team,q,lab in updated:
                standings[team,q][lab] += 1
            for g in daily:
                minutes = defaultdict(dict)
                for line in boxes.get(g['game_id'],()):
                    pid,team,mins,*_ = line
                    minutes[team][pid] = mins
                    accumulate(totals,line)
                    accumulate(season,line)
                for team in (g['home'],g['away']):
                    rotations[team].append(minutes[team])
        banks[year] = season
        output[year],counts[year] = rows,audit
        print(year,dict(audit),flush=True)
    if historical_state is not None:
        historical_state.update(totals=totals,banks=banks,standings=standings)
    return output,counts,sources


def matrix(rows, columns):
    return np.asarray([sum((r[4][k] for k in columns),[]) for r in rows])


def compare(corpus):
    result, evidence = {}, {}
    for year in (2025,2026):
        result[year],evidence[year] = {},{}
        for case,test in corpus[year].items():
            train = sum((corpus[y][case] for y in YEARS if y<year),[])
            ids = np.asarray([r[0] for r in test])
            y = np.asarray([r[3] for r in test])
            known = np.asarray([r[2] for r in test])
            frequencies = Counter(r[0] for r in train)
            probabilities = {}
            for method,columns in VARIANTS.items():
                model = make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500))
                weights = [1/frequencies[r[0]] for r in train]
                model.fit(matrix(train,columns),[r[3] for r in train],logisticregression__sample_weight=weights)
                probabilities[method] = model.predict_proba(matrix(test,columns))
            key = ':'.join(case)
            result[year][key] = dict(
                strata={name:{m:score(y[mask],p[mask],ids[mask]) for m,p in probabilities.items()}
                        for name,mask in [('all',np.ones(len(y),bool)),('known',known),('unknown',~known)] if mask.any()},
                paired={m:paired_interval(y,ids,p,probabilities['baseline'])
                        for m,p in probabilities.items() if m!='baseline'},
                player_pairs={m:paired_interval(y,ids,probabilities[a],probabilities[b]) for m,a,b in (
                    ('recent_vs_equal','rotation_recent','rotation_equal'),
                    ('lineup_vs_rotation','current_lineup','rotation_equal'),
                    ('minutes_vs_rotation','remaining_minutes','rotation_equal'),
                    ('rapm_increment','remaining_minutes_rapm','remaining_minutes'),
                    ('rapm_vs_raw','rapm_replaces_raw','remaining_minutes'))})
            if year==2026:
                evidence[year][key] = [
                    [gid,int(q),bool(k),int(l),*[p[i].tolist() for p in probabilities.values()]]
                    for i,(gid,q,k,l,_) in enumerate(test)]
        print('Scored',year,flush=True)
    return result,evidence


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('schedule','context','players','pregame','out'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    with threadpool_limits(limits=2):
        rows,counts,sources = build(args.schedule,args.context,args.players,args.pregame)
        result,evidence = compare(rows)
    record(args.out/'results.json',dict(metrics=result,coverage=counts,sources=sources,
        schedule_sha256=digest(args.schedule.read_bytes()),code_sha256=digest(Path(__file__).read_bytes()),model_columns=VARIANTS))
    (args.out/'predictions.json.gz').write_bytes(gzip.compress(json.dumps(evidence,separators=(',',':')).encode(),mtime=0))
