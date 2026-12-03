"""Two historical HGB training variants and the PCI selector."""
from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from .features import f3
from .offset import center_radio,map_reference,residual_target,reconstruct

SIX=((4,7,.05,90,1),(8,15,.05,120,3),(16,7,.08,80,1),
     (30,15,.04,160,10),(50,7,.055,90,10),(100,7,.055,90,10))
EXTENDED=SIX+((2,7,.055,100,1),(5,15,.045,150,3),(10,31,.04,160,6),
              (15,15,.025,240,5),(30,31,.035,180,15),(65,15,.035,180,25))

def scale(x,axis):
    # Entirely unsupported columns normalize to missing, then become zero.
    with np.errstate(invalid='ignore',divide='ignore'):
        m=np.nanmean(x,axis=axis)
        s=np.maximum(np.nanstd(x,axis=axis),.1)
    return np.nan_to_num(m),np.nan_to_num(s,nan=1.)

def zero(x):
    return np.nan_to_num(x,nan=0.)

def valid_pci(x):
    a=np.asarray(x,dtype=float)
    return np.isfinite(a)&(a>=0)&(a<=503)

def pci_reference(pci,endpoint_supported):
    p=np.asarray(pci)
    ok=valid_pci(p)&np.asarray(endpoint_supported).any(axis=1)
    return frozenset(np.rint(p[ok]).astype(int))

def select(pci,endpoint_supported,reference):
    p=np.asarray(pci)
    return valid_pci(p)&np.isin(np.rint(p),list(reference))&np.asarray(endpoint_supported).all(axis=1)

def equal_run_mae(y,p,runs):
    runs=np.asarray(runs)
    return float(np.mean([np.abs(y[runs==r]-p[runs==r]).mean() for r in np.unique(runs)]))

def tree_heads(vector,target,config,seed=2026):
    n,leaves,lr,iterations,l2=config
    return [HistGradientBoostingRegressor(min_samples_leaf=n,max_leaf_nodes=leaves,learning_rate=lr,
            max_iter=iterations,l2_regularization=l2,random_state=seed,
            loss='squared_error').fit(vector,target[:,j]) for j in range(3)]

@dataclass
class Branch:
    mode: str
    scales: tuple
    target_center: float
    target_scale: float
    config: tuple=()
    heads: tuple=()

    @classmethod
    def prepare(cls,fit,mode):
        if mode=='direct':
            xm,xs=scale(fit['history'],(0,1))
            em,es=scale(fit['endpoints'],(0,1))
            return cls(mode,(xm,xs,em,es),float(xm[0]),float(xs[0]))
        x,a,ref=representation(fit,mode)
        xm,xs=scale(x,(0,1))
        am,ass=scale(a,0)
        ym,ys=(xm[0],xs[0]) if mode=='extended' else scale(residual_target(fit['y'],ref),(0,1))
        return cls(mode,(xm,xs,am,ass),float(ym),float(ys))

    def apply(self,d):
        xm,xs,am,ass=self.scales
        if self.mode=='direct':
            h=zero((d['history']-xm)/xs)
            e=zero((d['endpoints']-am)/ass)
            return np.column_stack([h.reshape(len(h),180),e.reshape(len(h),6),d['stats']]),0.
        h,a,reference=representation(d,self.mode)
        h=zero((h-xm)/xs)
        a=zero((a-am)/ass)
        return np.column_stack([h.reshape(len(h),180),a]),reference

    def predict(self,d):
        x,reference=self.apply(d)
        z=np.column_stack([m.predict(x) for m in self.heads])*self.target_scale+self.target_center
        return reconstruct(reference,z)

def representation(d,mode):
    if mode not in {'centered','uncentered','current','current_uncentered','ordinary','ordinary_raw_anchor','no_stats','ordinary_median_anchor','map_median_anchor','extended'}:
        raise ValueError(f'Unknown representation {mode}')
    h=d['history']
    b=d['current']-d['origin'] if mode.startswith('current') else d['bias']
    if mode.startswith('ordinary'):
        tail=h[:,-10:,:]
        ordinary=np.nanmedian(np.where(np.isfinite(tail[:,:,1]),tail[:,:,0],np.nan),axis=1)
        h=center_radio(h,b)
        h[:,:,0]+=(b-ordinary)[:,None]
    elif mode not in ('uncentered','current_uncentered','extended'):
        h=center_radio(h,b)
    x,a=f3(d,h)
    if mode=='no_stats':
        a=a[:,:6]
    reference=(np.zeros_like(d['static']) if mode=='extended' else map_reference(d['static'],b))
    if mode in ('ordinary_median_anchor','ordinary_raw_anchor','map_median_anchor'):
        ref=ordinary if mode.startswith('ordinary') else np.nanmedian(d['history'][:,-10:,0],axis=1)
        reference=np.broadcast_to(ref[:,None],d['static'].shape)
    return x,a,reference

def fit_branch(fit,validation,mode,configs=SIX,balance=None):
    branch=Branch.prepare(fit,mode)
    x,a=branch.apply(fit)
    normalized=(fit['y']-a-branch.target_center)/branch.target_scale
    best=None
    for params in configs:
        branch.config=tuple(params)
        branch.heads=tuple(tree_heads(x,normalized,params))
        pred=branch.predict(validation)
        # The historical direct search pooled issue times. The residual search
        # used a run-balanced validation objective.
        run_balanced=mode!='direct' if balance is None else balance
        score=(equal_run_mae(validation['y'],pred,validation['run']) if run_balanced
               else np.mean(abs(validation['y']-pred)))
        if best is None or score<best[0]:
            best=(score,branch.config,branch.heads)
    _,branch.config,branch.heads=best
    return branch

