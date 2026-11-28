"""Fixed grids, rolling probability metrics and model fitting. No holdout-driven selections."""
from dataclasses import asdict, dataclass, replace

import numpy as np
from lightgbm import LGBMClassifier
from scipy.special import logit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

SEED = 2711


@dataclass(frozen=True)
class Config:
    family: str
    decay: float = 1.
    recent: int = 10
    player_weight: float = .35
    minutes: int = 3
    position: bool = False
    depth: int = 3

    def name(self):
        # Config is stored with every result; this key is stable across processes.
        return '_'.join(str(v) for v in asdict(self).values())


def candidates():
    base = Config('logistic')
    out = [Config('home_prior'), Config('elo'), Config('blend')]
    for weight in (0., .35, .70):
        for recent in (3,10):
            for decay in (1., .70):
                for minutes in ((1,3) if weight else (3,)):
                    for position in ((False,True) if weight else (False,)):
                        out.append(replace(base,player_weight=weight,recent=recent,decay=decay,
                                           minutes=minutes,position=position))
    for kind in ('random_forest','xgboost','lightgbm'):
        for depth in (2,4):
            for decay in (1., .70):
                out.append(Config(kind, depth=depth, decay=decay))
    return out


def matrix(rows, cfg):
    X = []
    for row in rows:
        n = cfg.minutes
        weight = cfg.player_weight * row[f'roster{n}']
        form = row[f'form{cfg.recent}']
        combined = (1-weight)*form + weight*row[f'player{n}']
        x = [row['elo_logit'], row['rest']/3, row['b2b'], row['neutral'], combined/20]
        if cfg.player_weight:
            x.append(row[f'roster{n}'])
        if cfg.position:
            x.extend(weight * row[f'{pos}{n}']/20 for pos in ('guard','center'))
        X.append(x)
    return np.asarray(X)


def estimator(cfg):
    params = dict(n_estimators=90, max_depth=cfg.depth, random_state=SEED, n_jobs=1)
    if cfg.family == 'random_forest':
        return RandomForestClassifier(**params, min_samples_leaf=25, max_features=1.)
    if cfg.family == 'lightgbm':
        return LGBMClassifier(**params, num_leaves=2**cfg.depth, learning_rate=.04, verbosity=-1,
                              min_child_samples=30, deterministic=True, force_col_wise=True)
    if cfg.family == 'xgboost':
        return XGBClassifier(**params, learning_rate=.04, min_child_weight=10,
                             objective='binary:logistic', tree_method='hist')
    return LogisticRegression(C=1., max_iter=500, random_state=SEED)


def train(rows, cfg):
    if not rows:
        raise ValueError('Empty training set')
    y = np.array([r['result'] for r in rows])
    if cfg.family == 'elo':
        return None
    if cfg.family == 'home_prior':
        return float(y.mean())
    last_season = max(r['season'] for r in rows)
    w = [cfg.decay**(last_season-r['season']) for r in rows]
    return estimator(cfg).fit(matrix(rows,cfg),y,sample_weight=w)


def predict(rows,cfg,model):
    elo = np.array([r['elo'] for r in rows])
    if cfg.family == 'elo':
        return elo
    if cfg.family == 'home_prior':
        return np.full(len(rows),model)
    prob = model.predict_proba(matrix(rows,cfg))[:,1]
    return (elo+prob)/2 if cfg.family == 'blend' else prob


def calibrator(probs, y):
    return LogisticRegression(C=10.,max_iter=500).fit(logit(np.clip(probs,1e-8,1-1e-8)).reshape(-1,1),y)


def calibrated(model, probs):
    return model.predict_proba(logit(np.clip(probs,1e-8,1-1e-8)).reshape(-1,1))[:,1]


def live_x(rows, q):
    return np.array([[r['elo_logit'],r['quarter_margins'][q-1]/10] for r in rows])


def train_live(rows, q):
    valid = [r for r in rows if len(r['quarter_margins'])>=q]
    return LogisticRegression(C=10.,max_iter=500).fit(live_x(valid,q),[r['result'] for r in valid])


def metrics(y,p):
    y,p = np.asarray(y),np.asarray(p)
    if len(y)==0 or len(y)!=len(p) or not np.all(np.isin(y,[0,1])) or not np.all(np.isfinite(p) & (p>=0) & (p<=1)):
        raise ValueError('Invalid scoring population or probability')
    p = np.clip(p,1e-12,1-1e-12)
    bins = []
    for k in range(10):
        mask=(p>=k/10)&(p<(k+1)/10)
        if mask.any():
            bins.append(dict(lower=k/10,n=int(mask.sum()),mean_probability=float(p[mask].mean()),
                             observed_rate=float(y[mask].mean())))
    return dict(n=len(y),accuracy=float(np.mean((p>=.5)==y)),brier=float(np.mean((p-y)**2)),
                log_loss=float(-np.mean(np.where(y,np.log(p),np.log1p(-p)))),
                auc=float(roc_auc_score(y,p)) if len(set(y))==2 else None,
                ece=sum(b['n']*abs(b['mean_probability']-b['observed_rate']) for b in bins)/len(y),bins=bins)


def date_intervals(rows,probs):
    # Resample whole ET dates, preserving within-date dependence and pairing against Elo.
    dates = np.array([r['date'] for r in rows])
    y = np.array([r['result'] for r in rows])
    p = np.clip(np.asarray(probs),1e-12,1-1e-12)
    elo = np.array([r['elo'] for r in rows])
    losses = -np.where(y,np.log(p),np.log1p(-p))
    base = -np.where(y,np.log(elo),np.log1p(-elo))
    ix = np.unique(dates,return_inverse=True)[1]
    stats = np.column_stack([np.bincount(ix,weights=x) for x in (np.ones(len(p)),losses,losses-base,(p-y)**2)])
    rng = np.random.default_rng(SEED)
    draws = stats[rng.integers(len(stats),size=(2000,len(stats)))].sum(axis=1)
    intervals = np.quantile(draws[:,1:]/draws[:,:1],[.025,.975],axis=0)
    return dict(dates=len(stats),draws=2000,seed=SEED,intervals=dict(zip(
        ('log_loss','log_loss_minus_elo','brier'),intervals.T.tolist())))
