"""Development-only simultaneous uncertainty audit of selected trading rules."""
import argparse
from pathlib import Path
import numpy as np
from nba_early_market_features import read
from study_sources import digest, record


def audit(trials, seed=2711, draws=5000):
    games=sorted(trials[0]['normal']['risk']['game_profit'])
    for t in trials:
        for scenario in ('normal','stress'):
            if set(t[scenario]['risk']['game_profit'])!=set(games):raise ValueError('Different game cohorts')
    pnl=np.array([[[t[s]['risk']['game_profit'][g] for g in games] for s in ('normal','stress')] for t in trials])
    observed=pnl.sum(axis=2)
    rng=np.random.default_rng(seed);counts=rng.multinomial(len(games),np.ones(len(games))/len(games),size=draws)
    boot=np.einsum('tsg,bg->bts',pnl,counts)
    # A common game resample preserves both cross-strategy and scenario dependence.
    correction=float(np.quantile(np.max(observed[None,:,:]-boot,axis=(1,2)),.95))
    lower=observed-correction
    rows=[]
    for i,t in enumerate(trials):
        rows.append(dict(config=t['config'],normal_profit=float(observed[i,0]),stress_profit=float(observed[i,1]),simultaneous_lower=lower[i].tolist(),minimum_filled_games=min(int(np.count_nonzero(pnl[i,s])) for s in (0,1)),stake=float(t['config'][1])))
    return dict(games=len(games),trials=len(trials),bootstrap_draws=draws,simultaneous_correction=correction,positive_simultaneous_candidates=sum(min(r['simultaneous_lower'])>0 for r in rows),sensitivity=[dict(stake_cap=cap,minimum_nonzero_games=n,eligible=sum(r['stake']<=cap and r['minimum_filled_games']>=n and min(r['simultaneous_lower'])>0 for r in rows)) for cap in (5,10,20,50) for n in (2,3,5,8,10)],rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args();x=read(a.source);result=audit(x['trials']);record(a.out,dict(scope='Early development diagnostic; no later scoring or production selection',source_sha256=digest(a.source.read_bytes()),**result));print({k:v for k,v in result.items() if k not in ('rows','sensitivity')})
