"""Reference-motion filters on arrays, with externally configured route bounds."""
import numpy as np

def linear_kf(pos,vel,kind,q,Rpos=9.,Rvel=6.25):
 n=len(pos);F=None
 d=2 if kind=='CV' else 3
 if d==2:
  F=np.array([[1,1],[0,1]],float);Q=q*np.array([[.25,.5],[.5,1.]])
 else:
  F=np.array([[1,1,.5],[0,1,1],[0,0,1]],float)
  Q=q*np.array([[.05,.125,1/6],[.125,1/3,.5],[1/6,.5,1]],float)
 x=np.zeros(d);x[0]=pos[np.flatnonzero(np.isfinite(pos))[0]];x[1]=-10.
 first=int(np.flatnonzero(np.isfinite(pos))[0]);x[1]=(-max(float(vel[first]),0.) if np.isfinite(vel[first]) else -10.)
 lastpos=first
 P=np.diag([200.,100.]+([16.] if d==3 else []));xs=np.full((n,d),np.nan);cov=np.full((n,d,d),np.nan)
 I=np.eye(d)
 for t in range(first,n):
  if t>first: x=F@x;P=F@P@F.T+Q
  # Restart state estimation when spatial observations resume after a sustained gap.
  # Without this, innovation gating can ignore the first valid position following a long outage.
  if t>first and np.isfinite(pos[t]) and (t-lastpos>4) and abs(pos[t]-x[0])>100:
   x=np.zeros(d);x[0]=pos[t];x[1]=(-max(float(vel[t]),0.) if np.isfinite(vel[t]) else 0.)
   P=np.diag([200.,100.]+([16.] if d==3 else []))
  if np.isfinite(pos[t]):lastpos=t
  # use simultaneous position and measured speed when available; speed sign from known coordinate direction
  z=[];hh=[];rr=[]
  if np.isfinite(pos[t]):z.append(pos[t]);hh.append([1.]+[0.]*(d-1));rr.append(Rpos)
  if np.isfinite(vel[t]):
   # all target runs are aligned high-to-low; velocity is non-negative magnitude
   z.append(-max(vel[t],0));hh.append([0.,1.]+[0.]*(d-2));rr.append(Rvel)
  if z:
   H=np.asarray(hh,float);z=np.asarray(z,float);R=np.diag(rr);innov=z-H@x;S=H@P@H.T+R
   # 2D innovation gating handles a small number of discontinuous location records
   if len(z)>1 and abs(innov[0])>100: H=H[1:];z=z[1:];R=R[1:,1:];innov=z-H@x;S=H@P@H.T+R
   K=np.linalg.solve(S,H@P).T;x=x+K@innov;J=I-K@H;P=J@P@J.T+K@R@K.T
  xs[t]=x;cov[t]=P
 return xs,cov

def imm_kf(pos,vel,qacc=.4,Rpos=9.,Rvel=6.25):
 """IMM with common [position, velocity, acceleration] state; CV/CA/stop model.
 Includes standard mixing probabilities and per-mode Kalman update; uses only observations <=t.
 """
 n=len(pos);d=3
 F=np.array([[[1,1,0],[0,1,0],[0,0,.2]],[[1,1,.5],[0,1,1],[0,0,1]],[[1,.75,0],[0,.82,0],[0,0,.1]]],float)
 Q=np.array([np.diag([1,.5,.04]),qacc*np.array([[.05,.125,1/6],[.125,1/3,.5],[1/6,.5,1]]),np.diag([1.,1.,.1])],float)
 p0=pos[np.flatnonzero(np.isfinite(pos))[0]]
 first=int(np.flatnonzero(np.isfinite(pos))[0]);v0=-max(float(vel[first]),0.) if np.isfinite(vel[first]) else -10.
 x=np.tile([p0,v0,0.],(3,1));lastpos=first;P=np.tile(np.diag([200.,100.,16.]),(3,1,1));mu=np.array([.4,.5,.1])
 T=np.array([[.94,.04,.02],[.04,.94,.02],[.03,.05,.92]])
 xs=np.full((n,3),np.nan);cov=np.full((n,3,3),np.nan);w=np.full((n,3),np.nan)
 for t in range(first,n):
  if t>first:
   cm=mu@T;mix=(mu[:,None]*T)/(cm[None,:]+1e-15)
   xold=x.copy();Pold=P.copy()
   for j in range(3):
    x[j]=np.sum(mix[:,j,None]*xold,axis=0)
    P[j]=sum(mix[k,j]*(Pold[k]+np.outer(xold[k]-x[j],xold[k]-x[j])) for k in range(3))
    x[j]=F[j]@x[j];P[j]=F[j]@P[j]@F[j].T+Q[j]
   mu=cm
  if t>first and np.isfinite(pos[t]) and (t-lastpos>4) and abs(pos[t]-(mu@x)[0])>100:
   x=np.tile([pos[t],-max(float(vel[t]),0.) if np.isfinite(vel[t]) else 0.,0.],(3,1))
   P=np.tile(np.diag([200.,100.,16.]),(3,1,1));mu=np.array([.4,.5,.1])
  if np.isfinite(pos[t]):lastpos=t
  z=[];hh=[];rr=[]
  if np.isfinite(pos[t]):z.append(pos[t]);hh.append([1.,0.,0.]);rr.append(Rpos)
  if np.isfinite(vel[t]):z.append(-max(vel[t],0));hh.append([0.,1.,0.]);rr.append(Rvel)
  like=np.ones(3)
  if z:
   H=np.asarray(hh);z=np.asarray(z);R=np.diag(rr)
   for j in range(3):
    zz=z;h=H;rrr=R;inn=zz-h@x[j];ss=h@P[j]@h.T+rrr
    if len(zz)>1 and abs(inn[0])>100:
     zz=z[1:];h=H[1:];rrr=R[1:,1:];inn=zz-h@x[j];ss=h@P[j]@h.T+rrr
    try:
     like[j]=max(np.exp(-.5*(inn @ np.linalg.solve(ss,inn))-.5*np.linalg.slogdet(ss)[1]-.5*len(inn)*np.log(2*np.pi)),1e-300)
     K=np.linalg.solve(ss,h@P[j]).T;x[j]+=K@inn;J=np.eye(3)-K@h;P[j]=J@P[j]@J.T+K@rrr@K.T
    except np.linalg.LinAlgError:like[j]=1e-300
   mu=np.maximum(mu*like,1e-300);mu=mu/mu.sum()
  xm=mu@x;pm=sum(mu[j]*(P[j]+np.outer(x[j]-xm,x[j]-xm)) for j in range(3))
  xs[t]=xm;cov[t]=pm;w[t]=mu
 return xs,cov,w

def horizon_pred(xs,co,h,kind,bounds):
 if kind=='CV':F=np.array([[1,h],[0,1]],float)
 elif kind=='CA':F=np.array([[1,h,.5*h*h],[0,1,h],[0,0,1]],float)
 else:F=np.array([[1,h,.5*h*h],[0,1,h],[0,0,1]],float)
 pred=(xs@F.T)[:,0]
 sig=np.sqrt(np.maximum(np.einsum('i,nij,j->n',F[0],co,F[0]),.01))
 return np.clip(pred,*bounds),sig

def forecast(frame,q_by_horizon,bounds,direction=-1,method='IMM'):
    """Return each position estimate at issue time. Direction is fixed externally."""
    pos=frame.position.to_numpy(float)
    vel=frame.speed.to_numpy(float)
    if not np.isfinite(pos).any() or direction not in (-1,1):
        raise ValueError('Motion estimation requires position support and a fixed route direction')
    if method=='CV-displacement':
        dx=pos-np.roll(pos,5)
        pred=np.column_stack([np.clip(pos+h/5*dx,*bounds) for h in (10,20,30)])
        pred[:5]=np.nan
        return pred
    sign=-direction
    pos=sign*pos
    cb=tuple(sorted(sign*np.asarray(bounds)))
    memo={}
    cols=[]
    for h,q in zip((10,20,30),q_by_horizon):
        if q not in memo:
            memo[q]=imm_kf(pos,vel,q) if method=='IMM' else linear_kf(pos,vel,method,q)
        pred,sigma=horizon_pred(*memo[q][:2],h,'CV' if method=='CV' else 'CA',cb)
        cols.append(sign*pred)
    return np.column_stack(cols)

def select_imm_noise(reference,bounds,direction):
    """Select process noise by horizon from run-balanced reference position MAE."""
    from .preprocessing import issue_indices,HORIZONS
    q_values=(.05,.4,2.)
    scores=[]
    for q in q_values:
        errors=[]
        for frame in reference:
            pos=frame.position.to_numpy()
            t=issue_indices(frame,bounds)
            f=forecast(frame,[q]*3,bounds,direction)
            truth=pos[t[:,None]+HORIZONS]
            errors.append(np.nanmean(abs(truth-f[t]),axis=0))
        scores.append(np.nanmean(errors,axis=0))
    return [q_values[i] for i in np.nanargmin(scores,axis=0)]

