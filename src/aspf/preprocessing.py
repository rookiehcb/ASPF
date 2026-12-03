"""Convert user-provided observations to causal one-second features."""
import numpy as np
import pandas as pd

HORIZONS=np.array([10,20,30])

def route_position(offset, length, start, end):
    offset,length,start,end=np.broadcast_arrays(offset,length,start,end)
    valid=np.isfinite(offset)&np.isfinite(length)&(length>0)&(offset>=0)&(offset<=length)
    out=np.full(offset.shape,np.nan)
    out[valid]=start[valid]+(end[valid]-start[valid])*offset[valid]/length[valid]
    return out

def read_observations(path):
    frame=pd.read_csv(path,dtype={'run':str})
    return {r:grid(g) for r,g in frame.groupby('run',sort=False)}

def grid(frame):
    a=frame[['time','rsrp','position','speed','pci']].copy()
    a['time']=pd.to_datetime(a.time,errors='coerce').dt.floor('s')
    cols=['rsrp','position','speed','pci']
    a[cols]=a[cols].apply(pd.to_numeric,errors='coerce')
    a['rsrp']=a.rsrp.where(a.rsrp.between(-145,-40))
    out=a.dropna(subset=['time']).groupby('time')[cols].median().asfreq('s')
    out[['position','speed']]=out[['position','speed']].ffill(limit=2)
    return out

def issue_indices(frame,bounds,require_targets=True):
    p=frame.position.to_numpy()
    speed=frame.speed.to_numpy()
    y=frame.rsrp.to_numpy()
    t=np.arange(29,len(y)-(30 if require_targets else 0))
    good=np.isfinite(p[t])&np.isfinite(p[t-5])&np.isfinite(speed[t])&(speed[t]>1)
    n=np.r_[0,np.cumsum(~np.isfinite(y))]
    good &= n[t+1]==n[t-29]
    if require_targets:
        good &= np.isfinite(y[t[:,None]+HORIZONS]).all(1)
    return t[good]

def reference_roles(issue):
    if len(issue)<2 or np.any(np.diff(issue)<=0):
        raise ValueError('Reference issue indices must be increasing')
    boundary=issue[int(len(issue)*.8)]
    return issue+30<boundary-29,issue>=boundary

def validate_complete_arrivals(issued, arrival):
    """Validate complete-target arrival indices on the one-second grid."""
    issued = np.asarray(issued, dtype=float)
    arrival = np.asarray(arrival, dtype=float)
    if issued.ndim != 1 or arrival.shape != issued.shape:
        raise ValueError('Arrival indices must match the one-dimensional issue array')
    if not (np.isfinite(issued).all() and np.isfinite(arrival).all()):
        raise ValueError('Issue and arrival indices must be finite')
    if not (np.equal(issued, np.floor(issued)).all() and np.equal(arrival, np.floor(arrival)).all()):
        raise ValueError('Issue and arrival indices must be integer seconds')
    if np.any(np.diff(issued) <= 0):
        raise ValueError('Issue indices must be strictly increasing')
    if np.any(arrival < issued + int(HORIZONS.max())):
        raise ValueError('Complete forecast feedback cannot arrive before the H30 target')
    return arrival.astype(np.int64)
