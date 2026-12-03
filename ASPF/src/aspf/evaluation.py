"""Per-run / per-seed error metrics and dependence-preserving paired intervals."""
import numpy as np
import pandas as pd
import time

def metrics(error):
    e=np.asarray(error,float)
    if not len(e) or not np.isfinite(e).all():
        raise ValueError('Expected a complete non-empty matched evaluation')
    x=np.abs(e); q=np.quantile(x,.9)
    return {'mae':x.mean(),'rmse':np.sqrt(np.mean(e**2)),'p90':q,'cvar90':x[x>=q].mean(),'me':e.mean(),'maximum':x.max()}

def equal_run_seed(frame):
    grouped=frame.groupby(['run','seed','horizon'],sort=False).signed_error.apply(metrics).unstack()
    return grouped.groupby(['run','horizon']).mean().groupby('horizon').mean()

def paired_block_interval(reference,treatment,issue,draws=2500,block_seconds=60,seed=2026):
    """R5 mismatch descriptive interval for mean paired MAE gain."""
    a,b,t=map(np.asarray,(reference,treatment,issue))
    if len(a)!=len(b) or len(a)!=len(t) or not len(a):
        raise ValueError('Matched issue keys are required')
    delta=np.abs(a)-np.abs(b)
    t=t-t.min()
    blocks=[delta[t//block_seconds==v] for v in np.unique(t//block_seconds)]
    rng=np.random.default_rng(seed)
    sample=[np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))]).mean()
            for _ in range(draws)]
    return {'gain':delta.mean(),'lower':np.quantile(sample,.025),'upper':np.quantile(sample,.975)}

def time_calls(predict,rows):
    calls=[]
    for row in rows:
        tick=time.perf_counter()
        predict(row)
        calls.append(1000*(time.perf_counter()-tick))
    return {'mean_ms':np.mean(calls),'p95_ms':np.quantile(calls,.95)}


def position_metrics(projected, observed):
    """Per-horizon absolute and quadratic position errors in metres."""
    delta=np.asarray(projected)-np.asarray(observed)
    return pd.DataFrame([{'horizon':h,**metrics(x[np.isfinite(x)])} for h,x in zip((10,20,30),delta.T)])

def run_balanced_block_interval(frame, draws=2500, block_seconds=60, seed=2026):
    """Resample nonoverlapping contiguous blocks independently within each run."""
    rng=np.random.default_rng(seed)
    sampled=[]
    points=[]
    shares=[]
    blocks=0
    for _,run in frame.groupby('run'):
        run=run.sort_values('issue')
        errors=abs(run['reference'].to_numpy())-abs(run['treatment'].to_numpy())
        boundaries=np.flatnonzero(np.diff(run.issue)>1)+1
        parts=[seg[i:i+block_seconds] for seg in np.split(errors,boundaries)
               for i in range(0,len(seg),block_seconds)]
        counts=np.array([len(block) for block in parts])
        sums=np.array([block.sum() for block in parts])
        ix=rng.integers(len(parts),size=(draws,len(parts)))
        sampled.append(sums[ix].sum(1)/counts[ix].sum(1))
        points.append(errors.mean())
        shares.append(np.mean(errors>0))
        blocks+=len(parts)
    lower,upper=np.quantile(np.mean(sampled,axis=0),[.025,.975])
    return dict(gain=np.mean(points),lower=lower,upper=upper,improved_share=np.mean(shares),blocks=blocks)
