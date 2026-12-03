"""Level-offset removal and reconstruction in physical units."""
import numpy as np

def median_offset(history):
    recent=np.asarray(history,dtype=float)[:,-10:,1]
    valid=np.isfinite(recent).sum(axis=1)>=3
    result=np.full(len(recent),np.nan)
    if valid.any():
        result[valid]=np.nanmedian(np.where(np.isfinite(recent[valid]),recent[valid],np.nan),axis=1)
    return result

def center_radio(history, offset):
    centered=np.asarray(history,dtype=float).copy()
    centered[:,:,:2]-=np.asarray(offset)[:,None,None]
    return centered

def map_reference(endpoints, offset):
    return np.asarray(endpoints)+np.asarray(offset)[:,None]

def residual_target(future_observed, reference):
    return np.asarray(future_observed)-reference

def reconstruct(reference,residual):
    return reference+residual
