"""Run a formal comparison on one user-supplied held-out run."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .preprocessing import read_observations,HORIZONS,reference_roles
from .features import RadioMap,build_features
from .motion import forecast,select_imm_noise
from .experiment import combine,take,folds
from .models import fit_branch,EXTENDED,SIX
from .evaluation import equal_run_seed,common_prediction_mask

def prepare_fold(runs,settings,held):
    ref=folds(settings['core'],[held])[held]
    bounds,direction=settings['bounds'],settings.get('direction',-1)
    ref_runs=[runs[k] for k in ref]
    q=select_imm_noise(ref_runs,bounds,direction)
    def inputs(k,others):
        m=RadioMap.fit([runs[r] for r in others],bounds)
        d=build_features(runs[k],m,forecast(runs[k],q,bounds,direction),bounds)
        d['run']=np.full(len(d['issue']),k)
        return d
    parts=[inputs(k,[j for j in ref if j!=k]) for k in ref]
    roles=[reference_roles(d['issue']) for d in parts]
    raw={role:combine([take(d,r[i]) for d,r in zip(parts,roles)]) for i,role in enumerate(('fit','validation'))}
    raw['test']=inputs(held,ref)
    return raw

def compare(raw,kind,config=None,arrivals=None):
    if kind in {'tide','proceed'}:
        from .temporal import compare as temporal
        if arrivals is not None:
            raw={**raw,'test':{**raw['test'],'arrival':np.asarray(arrivals)}}
        return temporal(raw,kind)
    if kind.startswith(('D0','D1','D2','H0','H1','H2')):
        from .advanced import native_s2
        if config is None:
            raise ValueError('Supply a native S2 candidate pool JSON, or a one-candidate JSON for a fixed control')
        return native_s2(raw,kind,config)
    if kind in ('MLP','TimeXer','OLinear','XLinear','CrossLinear'):
        from .advanced import fit_f3_neural
        return fit_f3_neural(raw,kind,fixed=config)
    pool=config if config is not None else EXTENDED if kind=='extended' else SIX
    branch=fit_branch(raw['fit'],raw['validation'],kind,pool)
    return {2026:branch.predict(raw['test'])}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for a in ('data','settings','held','method','output'):
        p.add_argument('--'+a,required=True)
    p.add_argument('--model-config',help='Path to JSON containing the pool or fixed configuration')
    p.add_argument('--arrivals',help='Optional CSV with issue,arrival indices for Proceed; one row per common issue.')
    args=p.parse_args()
    settings=json.loads(Path(args.settings).read_text('utf8'))
    cfg=json.loads(Path(args.model_config).read_text('utf8')) if args.model_config else None
    if isinstance(cfg,dict) and args.method.startswith(('D0','D1','D2','H0','H1','H2')):
        key='dag_pool' if args.method.startswith('D') else 'hgb_pool'
        cfg=cfg[key]
    with threadpool_limits(limits=1):
        raw=prepare_fold(read_observations(args.data),settings,args.held)
        ref=raw['test']
        arrival=None
        if args.arrivals:
            records=pd.read_csv(args.arrivals).set_index('issue',verify_integrity=True)
            arrival=records.loc[ref['issue'],'arrival'].to_numpy()
        scored=compare(raw,args.method,cfg,arrival)
    collection=[]
    good=common_prediction_mask(ref['y'],scored)
    for seed,pred in scored.items():
        collection.append(pd.DataFrame({'run':args.held,'seed':seed,
            'horizon':np.tile(HORIZONS,good.sum()),'signed_error':(pred[good]-ref['y'][good]).ravel()}))
    equal_run_seed(pd.concat(collection)).to_csv(args.output)
if __name__=='__main__':
    main()
