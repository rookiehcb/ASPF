"""Reference-only radio maps and published F3 and native S2 representations."""
import numpy as np
import pandas as pd
from .preprocessing import issue_indices,HORIZONS
from .offset import median_offset

class RadioMap:
    def __init__(self, centers, levels, bin_width=100, max_gap=300):
        self.centers=np.asarray(centers,dtype=float)
        self.levels=np.asarray(levels,dtype=float)
        self.bin_width=bin_width
        self.max_gap=max_gap
        if not len(self.centers):
            raise ValueError('No supported reference bins')

    @classmethod
    def fit(cls, runs, bounds, bin_width=100, max_gap=300):
        bins=[]
        for a in runs:
            good=a.position.between(*bounds)&a.rsrp.notna()&(a.speed>1)
            g=a.rsrp[good].groupby(np.floor(a.position[good]/bin_width)*bin_width).agg(['size','median'])
            bins.append(g.loc[g['size']>=2,'median'])
        m=pd.concat(bins,axis=1).median(axis=1).sort_index()
        return cls(m.index+bin_width/2,m,bin_width,max_gap)

    def query(self, positions):
        a=np.asarray(positions,dtype=float)
        p=a.ravel()
        x,y=self.centers,self.levels
        out=np.interp(p,x,y,left=np.nan,right=np.nan)
        left=(p>=x[0]-self.bin_width/2)&(p<x[0])
        right=(p>x[-1])&(p<x[-1]+self.bin_width/2)
        out[left]=y[0]
        out[right]=y[-1]
        j=np.searchsorted(x,p,side='right')
        k=np.flatnonzero((j>0)&(j<len(x))&np.isfinite(p))
        k=k[p[k]!=x[j[k]-1]]
        out[k[(x[j[k]]-x[j[k]-1])>self.max_gap]]=np.nan
        return out.reshape(a.shape)

def build_features(frame,radio_map,projected,bounds,labels=True):
    """The projected endpoints are issued at t. Only the optional target indexes t+h."""
    pos=frame.position.to_numpy()
    y=frame.rsrp.to_numpy()
    pci=frame.pci.to_numpy()
    speed=frame.speed.to_numpy()
    issues=issue_indices(frame,bounds,require_targets=labels)
    at=issues[:,None]+np.arange(-29,1)
    match=np.ones(len(frame))
    origin=radio_map.query(pos)
    raw=np.column_stack([y,y-origin,pos,speed,pci,match])
    history=raw[at]
    trajectory=np.column_stack([pos[issues],projected[issues]])
    xy=np.array([np.interp(np.arange(31),[0,10,20,30],row) for row in trajectory]).reshape(-1,31)
    levels=radio_map.query(xy)
    ends=levels[:,HORIZONS]
    offset=median_offset(history)
    keep=np.isfinite(ends).all(axis=1)&np.isfinite(offset)
    stats=[]
    for h in HORIZONS:
        a=levels[:,:h+1:2]
        values=np.column_stack([a.min(1),a.max(1),abs(np.diff(a)).sum(1),abs(np.diff(a,n=2)).mean(1)])
        values[~np.isfinite(levels[:,:h+1]).all(1)]=np.nan
        stats.append(values)
    e=np.stack([ends,projected[issues]],axis=-1)
    pack=dict(issue=issues,history=history,endpoints=e,static=ends,stats=np.column_stack(stats),
              position=xy[:,1:],map=levels[:,1:],mask=np.isfinite(levels[:,1:]),origin=origin[issues],
              bias=offset,current=y[issues],pci=pci[issues])
    if labels:
        pack['y']=y[issues[:,None]+HORIZONS]
    return {k:v[keep] for k,v in pack.items()}

def f3(data,history=None):
    h=data['history'] if history is None else history
    return h,np.column_stack([data['endpoints'].reshape(len(h),6),data['stats']])

def s2(data,center=False,remove_future_map=False):
    h=data['history']
    historical_map=h[:,:,0]-h[:,:,1]
    signal=h[:,:,0]-data['bias'][:,None] if center else h[:,:,0]
    x=np.stack([signal,h[:,:,2],historical_map,np.isfinite(historical_map)],axis=2)
    a=np.stack([data['position'],data['map'],data['mask']],axis=2)
    if remove_future_map:
        a[:,:,1:]=0
    return x,a
