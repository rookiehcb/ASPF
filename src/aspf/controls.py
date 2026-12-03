"""User-data-only controls for map permutation and causal scenario scoring."""
import numpy as np
import pandas as pd

def permute_supported_radio_map(m,seed=2026):
    """Shuffle the supported map values while retaining every support center."""
    from .features import RadioMap
    return RadioMap(m.centers,np.random.default_rng(seed).permutation(m.levels),m.bin_width,m.max_gap)

def recent_residual_summary(residual):
    r=pd.Series(residual,dtype=float)
    r=r.where(np.isfinite(r))
    med=r.rolling(10,min_periods=3).median()
    consistency=r.rolling(10,min_periods=3).apply(
        lambda x:np.mean(np.sign(x[np.isfinite(x)])==np.sign(np.nanmedian(x))),raw=True)
    return med,consistency

def state_thresholds(reference_residuals):
    summaries=[recent_residual_summary(r)[0] for r in reference_residuals]
    amplitude=pd.concat([v.abs() for v in summaries],ignore_index=True)
    increments=pd.concat([v.diff(10).abs() for v in summaries],ignore_index=True)
    return float(amplitude.quantile(.95)),float(increments.quantile(.99))

def classify(residual,pci,magnitude_threshold,change_threshold):
    """Classify by V2.8's causal thresholds; the selector does not use these labels."""
    from .models import valid_pci
    b,persist=recent_residual_summary(residual)
    support=b.notna()
    p=pd.Series(np.rint(pci)).where(valid_pci(pci))
    changes=np.zeros(len(p),bool)
    stable=None;candidate=None;count=0
    for i,value in enumerate(p):
        if not np.isfinite(value):
            candidate=None;count=0;continue
        if stable is None:
            stable=value
        if value==stable:
            candidate=None;count=0;continue
        if value==candidate:
            count+=1
        else:
            candidate=value;count=1
        if count==3:
            changes[i]=True;stable=value;candidate=None;count=0
    delta=b.diff(10).abs().gt(change_threshold)
    trans=(pd.Series(changes)| (delta & delta.shift(1,fill_value=False))).rolling(21,min_periods=1).max().astype(bool)
    mismatch=(b.abs().gt(magnitude_threshold)&persist.ge(.8)).rolling(10,min_periods=10).min().eq(1)
    stable=support&b.abs().le(magnitude_threshold)
    return np.select([trans,mismatch,stable],['T','D','S'],default='U')


def permute_future_map(d, reference_map, seed=411):
    """Archive-style future feature control with historical map support frozen."""
    x=reference_map.centers
    bins=np.arange(x.min(),x.max()+reference_map.bin_width,reference_map.bin_width)
    y=reference_map.query(bins)
    valid=np.isfinite(y)
    shuffled=np.random.default_rng(seed).permutation(y[valid])
    profile=np.where(d['mask'],np.interp(d['position'],bins[valid],shuffled),np.nan)
    endpoints=d['endpoints'].copy()
    endpoints[:,:,0]=profile[:,[9,19,29]]
    return {**d,'map':profile,'endpoints':endpoints}
