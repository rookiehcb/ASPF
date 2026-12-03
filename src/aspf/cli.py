"""Command-line entry points for independent synthetic and authorized user data."""
import argparse,json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .preprocessing import HORIZONS,read_observations
from .experiment import fit_reference,errors,folds
from .evaluation import equal_run_seed

def synthetic(output,config=None):
    """Generate an independent analytic corridor with seeded noise."""
    rng=np.random.default_rng(8)
    rows=[]
    t=np.arange(440)
    for i in range(1,6):
        x=3530-7.1*t+2*np.sin(t/27+i)
        radio=-80+6*np.sin(x/380)+2*np.sin(x/63)+rng.normal(0,.35,len(t))
        pci=np.where(x>1900,10,23)
        if i==5:
            radio=radio+14
            pci[:]=101
        rows.append(pd.DataFrame(dict(run=f'example-{i}',time=pd.Timestamp('2000-01-01')+pd.to_timedelta(t,unit='s'),
            rsrp=radio,position=x,speed=7.1,pci=pci)))
    pd.concat(rows).to_csv(output,index=False)
    if config:
        Path(config).write_text(json.dumps(dict(bounds=[250,3600],direction=-1,
            core=['example-1','example-2','example-3'],evaluate=['example-4','example-5']),indent=2),encoding='utf8')

def settings(path):
    return json.loads(Path(path).read_text('utf8'))

def one_fit(runs,c,ids):
    return fit_reference({k:runs[k] for k in ids},c['bounds'],c.get('direction',-1),noise=c.get('imm_noise'))

def main(argv=None):
    parser=argparse.ArgumentParser(prog='aspf')
    sub=parser.add_subparsers(dest='task',required=True)
    gen=sub.add_parser('synthetic')
    gen.add_argument('--output',required=True);gen.add_argument('--config')
    for command in ('train','predict','evaluate','paper-evaluation'):
        p=sub.add_parser(command);p.add_argument('--data',required=True)
        if command in ('train','paper-evaluation'):
            p.add_argument('--config',required=True)
        if command in ('train','predict','evaluate'):
            p.add_argument('--model',required=True)
        if command in ('predict','evaluate','paper-evaluation'):
            p.add_argument('--output',required=True)
        if command in ('predict','evaluate'):
            p.add_argument('--run',required=True)
    a=parser.parse_args(argv)
    if a.task=='synthetic':
        synthetic(a.output,a.config);return
    runs=read_observations(a.data)
    with threadpool_limits(limits=1):
        if a.task=='train':
            c=settings(a.config)
            ids=c.get('reference',c.get('core'))
            joblib.dump(one_fit(runs,c,ids),a.model)
            return
        if a.task=='paper-evaluation':
            c=settings(a.config)
            out=[]
            for held,refs in folds(c['core'],c['evaluate']).items():
                model=one_fit(runs,c,refs)
                out.extend(errors(model,held,runs[held]))
            data=pd.concat(out)
        else:
            # Use only model files generated locally from trusted inputs.
            model=joblib.load(a.model)
            if a.task=='predict':
                d=model.prepare(runs[a.run],labels=False)
                pred=model.predict_features(d)['aspf']
                pd.DataFrame({'issue':np.repeat(d['issue'],3),'horizon':np.tile(HORIZONS,len(pred)),
                              'rsrp_dbm':pred.ravel()}).to_csv(a.output,index=False)
                return
            data=pd.concat(errors(model,a.run,runs[a.run]))
    tab=pd.concat([equal_run_seed(g).assign(method=m) for m,g in data.groupby('method')])
    tab.to_csv(a.output)
if __name__=='__main__':
    main()
