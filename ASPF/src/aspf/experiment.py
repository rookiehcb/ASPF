"""Reference-only fitting, aligned baselines, and ASPF prediction."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.special import expit
from .features import RadioMap,build_features
from .motion import forecast,select_imm_noise
from .models import fit_branch,pci_reference,select
from .preprocessing import reference_roles,HORIZONS,issue_indices

def combine(items):
    return {k:np.concatenate([d[k] for d in items]) for k in items[0]}

def take(d,mask):
    return {k:v[mask] for k,v in d.items()}

def folds(core,evaluate):
    if len(set(core))!=3:
        raise ValueError('This protocol requires three distinct core runs')
    return {r:[k for k in core if k!=r] for r in evaluate}

def correction_coefficients(blocks):
    b=np.concatenate([v['bias'] for v in blocks])
    q=np.quantile(abs(b),.95)
    return q,max(np.quantile(abs(b),.99)-q,.5)

def baseline_predictions(d,calibration,absolute=None,gate=None):
    b=d['bias']; s=d['static']; current=d['current'][:,None]
    q,spread=calibration
    recent=d['history'][:,-10:,1]
    support=np.isfinite(recent)
    agree=((np.sign(recent)==np.sign(b[:,None]))&support).sum(1)/support.sum(1)
    weighted=s+(expit(np.clip(4*(abs(b)-q)/spread,-30,30))*agree*b)[:,None]
    out={'persistence':np.broadcast_to(current,s.shape),
        'static_map':s,'same_anchor':current+s-d['origin'][:,None],
        'unconditional':s+b[:,None],'online_bias':weighted}
    if absolute is not None:
        out['correction_based_aspf']=np.where(gate[:,None],absolute,weighted)
    return out

@dataclass
class ASPF:
    map: RadioMap
    direct: object
    residual: object
    reference_pci: frozenset
    q: list
    calibration: tuple
    bounds: tuple
    direction: int

    def prepare(self,frame,labels=False):
        projected=forecast(frame,self.q,self.bounds,self.direction)
        return build_features(frame,self.map,projected,self.bounds,labels)

    def predict_features(self,d):
        a=self.direct.predict(d)
        b=self.residual.predict(d)
        gate=select(d['pci'],np.isfinite(d['static']),self.reference_pci)
        out=baseline_predictions(d,self.calibration,a,gate)
        out.update(direct=a,offset_centered=b,aspf=np.where(gate[:,None],a,b))
        return out

def fit_reference(frames,bounds,direction=-1,noise=None):
    keys=list(frames)
    if len(keys)<2:
        raise ValueError('At least two reference runs are needed for cross-fitted maps')
    q=select_imm_noise(list(frames.values()),bounds,direction) if noise is None else noise
    training=[]
    known=set()
    for run,frame in frames.items():
        m=RadioMap.fit([v for k,v in frames.items() if k!=run],bounds)
        forecasted=forecast(frame,q,bounds,direction)
        issues=issue_indices(frame,bounds)
        signal=frame.rsrp.to_numpy()
        residual=signal-m.query(frame.position)
        recent=residual[issues[:,None]+np.arange(-9,1)]
        eligible=np.isfinite(recent).sum(1)>=3
        supported=np.isfinite(m.query(forecasted[issues]))
        known.update(pci_reference(frame.pci.to_numpy()[issues][eligible],supported[eligible]))
        data=build_features(frame,m,forecasted,bounds)
        data['run']=np.full(len(data['issue']),run)
        training.append(data)
    split=[reference_roles(d['issue']) for d in training]
    fit,val=[combine([take(d,s[i]) for d,s in zip(training,split)]) for i in range(2)]
    if not len(fit['y']) or not len(val['y']):
        raise ValueError('Reference runs are too short for the guarded time split')
    known=frozenset(known)
    direct=fit_branch(fit,val,'direct')
    residual=fit_branch(fit,val,'centered')
    return ASPF(RadioMap.fit(list(frames.values()),bounds),direct,residual,known,q,
                correction_coefficients(training),tuple(bounds),direction)

def errors(model,run,frame):
    d=model.prepare(frame,labels=True)
    y=d['y']
    for method,pred in model.predict_features(d).items():
        good=np.isfinite(pred).all(axis=1)
        yield pd.DataFrame({'run':run,'seed':2026,'method':method,
            'issue':np.repeat(d['issue'][good],3),'horizon':np.tile(HORIZONS,good.sum()),
            'signed_error':(pred[good]-y[good]).ravel()})
