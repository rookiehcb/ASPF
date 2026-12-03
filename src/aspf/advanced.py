"""Fit-side adapters used by the F3 and native S2 studies."""
import os,tempfile
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn

DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
COMMON=[(16, 0.001, 0, 0, 64), (32, 0.0006, 0, 0, 64), (32, 0.0006, 0.15, 0.0001, 64), (16, 0.001, 0.2, 0.0001, 32), (32, 0.001, 0.1, 0.0001, 32), (32, 0.0003, 0.2, 0.001, 64), (64, 0.0006, 0.1, 0.0001, 64), (64, 0.001, 0.2, 0.001, 64), (128, 0.0006, 0.2, 0.001, 64), (32, 0.003, 0.1, 0.0001, 64)]

def grid(kind):
    rows=[dict(width=w,lr=lr,drop=d,wd=wd,batch=b) for w,lr,d,wd,b in COMMON]
    if kind in ('OLinear','TimeXer','DAG'):
        rows[2].update(drop=.12)
    if kind=='CrossLinear':
        rows[2].update(drop=0)
        # Its official core has no dropout option; regularize by weight decay.
        for row in rows: row['drop']=0
        return rows[:6]+[dict(rows[1],patch=3),dict(rows[2],patch=10)]
    if kind=='DAG':
        return rows[:6]+[dict(rows[1],patch=3),dict(rows[2],patch=10)]
    if kind=='MLP':
        rows[:3]=[dict(width=w,lr=lr,drop=d,wd=wd,batch=64) for w,lr,d,wd
                  in [(32,.001,0,0),(64,.001,0,0),(128,.0006,.1,.0001)]]
        more=[dict(rows[1],hidden=[64]),dict(rows[2],hidden=[128,64,32]),
              dict(rows[4],width=64,hidden=[64,32]),dict(rows[5],width=128,hidden=[128,64])]
    elif kind=='OLinear':
        more=[dict(rows[1],embed=8),dict(rows[2],embed=16),dict(rows[1],layers=2),
              dict(rows[5],embed=8,layers=2)]
    elif kind=='XLinear':
        more=[dict(rows[1],norm=True),dict(rows[2],tff=128),
              dict(rows[2],cff=48),dict(rows[5],norm=True,tff=128,cff=48)]
    else:
        more=[dict(rows[1],patch=3),dict(rows[2],patch=10),dict(rows[1],layers=2),
              dict(rows[5],patch=3,layers=2,heads=8)]
    return rows+more

class Adapter(nn.Module):
    def __init__(self,kind,c,d,cfg,mode,basis):
        super().__init__()
        self.kind,self.mode=kind,mode
        w,p=cfg['width'],cfg['drop']
        latent=None
        if kind=='MLP':
            hidden=cfg.get('hidden',[w] if w<=32 else [w,w//2])
            n=c*30+d if mode=='L' else c*30
            layers=[]
            for i,o in enumerate(hidden):
                layers += [nn.Linear(n,o),nn.ReLU()]
                if i==0: layers.append(nn.Dropout(p))
                n=o
            self.encoder=nn.Sequential(*layers)
            self.model=nn.Linear(n,3)
            latent=n
        elif kind=='OLinear':
            from OLinearCore import Model
            embed=cfg.get('embed',4)
            with tempfile.TemporaryDirectory() as temp:
                fi,fo=os.path.join(temp,'in.npy'),os.path.join(temp,'out.npy')
                np.save(fi,basis[0]); np.save(fo,basis[1])
                self.model=Model(SimpleNamespace(seq_len=30,pred_len=3,enc_in=c,d_model=w,d_ff=2*w,
                    Q_chan_indep=False,q_mat_file=fi,q_out_mat_file=fo,root_path=temp,
                    temp_patch_len=5,temp_stride=5,embed_size=embed,dropout=p,
                    e_layers=cfg.get('layers',1),activation='gelu',CKA_flag=False))
            self.model.Q_mat=self.model.Q_mat.to(DEVICE)
            self.model.Q_out_mat=self.model.Q_out_mat.to(DEVICE)
            latent=3*embed
            if mode=='F': self.model.fc.register_forward_pre_hook(self.capture)
        elif kind=='XLinear':
            from XLinear import Model
            self.model=Model(SimpleNamespace(seq_len=30,pred_len=3,enc_in=c,d_model=w,
                t_ff=cfg.get('tff',2*w),c_ff=cfg.get('cff',max(8,c*2)),usenorm=cfg.get('norm',False),
                embed_dropout=p,head_dropout=p,t_dropout=p,c_dropout=p,features='MS'))
            latent=2*w
            if mode=='F': self.model.head.register_forward_pre_hook(self.capture)
        elif kind=='TimeXer':
            from TimeXerCore.model import Model
            patch=cfg.get('patch',5)
            self.model=Model(SimpleNamespace(task_name='long_term_forecast',features='MS',
                seq_len=30,pred_len=3,use_norm=1,patch_len=patch,enc_in=c,d_model=w,embed='timeF',freq='s',
                dropout=p,factor=1,n_heads=cfg.get('heads',4),d_ff=2*w,
                activation='gelu',e_layers=cfg.get('layers',1)))
            latent=w*(30//patch+1)
            if mode=='F': self.model.head.register_forward_pre_hook(self.capture)
        elif kind=='CrossLinear':
            from CrossLinear import Model
            self.model=Model(SimpleNamespace(seq_len=30,pred_len=3,dec_in=c,task_name='long_term_forecast',
                features='MS',patch_len=cfg.get('patch',5),d_model=w,d_ff=2*w,alpha=.5,beta=.5))
        else:
            from ts_benchmark.baselines.dag.models.dag_model import DAGModel
            patch=cfg.get('patch',5)
            self.model=DAGModel(SimpleNamespace(seq_len=30,pred_len=30,series_dim=1,enc_in=c,
                patch_len=patch,stride=patch,d_model=w,d_ff=w*2,n_heads=4,e_layers=1,
                dropout=p,factor=1,activation='gelu',criterion=nn.MSELoss(),use_c=True,use_t=True,
                use_c_exog=True,use_t_exog=True,infer_use_future=True,alpha=.2,beta=.1))
        if mode=='F':
            self.spatial=nn.Sequential(nn.Linear(d,32),nn.GELU())
            self.fusion=nn.Sequential(nn.Linear(latent+32,32),nn.GELU(),nn.Linear(32,3))
        if mode=='N':
            self.aux=nn.Sequential(nn.Linear(3+d,32),nn.GELU(),nn.Linear(32,3))
            nn.init.zeros_(self.aux[-1].weight); nn.init.zeros_(self.aux[-1].bias)
        if mode=='L' and kind!='MLP':
            self.aux=nn.Linear(3+d,3)
            if kind!='TimeXer':
                nn.init.zeros_(self.aux.weight); nn.init.zeros_(self.aux.bias)

    def capture(self,_module,args):
        self.latent=args[0][:,0].flatten(1)

    def forward(self,x,a):
        kind,mode=self.kind,self.mode
        if kind=='DAG':
            pred,self.reg=self.model(x,a)
            return torch.stack((pred[:,9,0],pred[:,19,0],pred[:,29,0]),dim=1)
        if kind=='MLP':
            latent=self.encoder(torch.cat([x.flatten(1),a],1) if mode=='L' else x.flatten(1))
            base=self.model(latent)
            if mode=='L': return base
        elif kind=='OLinear':
            base=self.model(x)[:,:,0]
        else:
            xx=torch.cat([x[:,:,1:],x[:,:,:1]],dim=2)
            if kind=='XLinear': base=self.model(xx).squeeze(-1)
            elif kind=='TimeXer': base=self.model(xx,None,None,None)[:,:,-1]
            else: base=self.model.forecast(xx).squeeze(-1)
        if mode=='F':
            # Fuse encoded history before the final three-target projection. The
            # native head provides a level-preserving skip for sequenced backbones.
            if kind=='MLP': return self.fusion(torch.cat([latent,self.spatial(a)],dim=1))
            latent=self.latent
            self.latent=None
            return base+self.fusion(torch.cat([latent,self.spatial(a)],dim=1))
        return base+self.aux(torch.cat([base,a],dim=1))

def tensor(a):
    return torch.as_tensor(a,device=DEVICE,dtype=torch.float32)

def capture_steps(step,opt,model,sizes,features):
    """Capture identical mini-batch updates, rather than changing the training budget."""
    snapshots={key:value.detach().clone() for key,value in model.state_dict().items()}
    rng=torch.cuda.get_rng_state(DEVICE)
    streams=torch.cuda.Stream()
    streams.wait_stream(torch.cuda.current_stream())
    slots={size:tuple(x[:size].clone() for x in features) for size in sizes}
    with torch.cuda.stream(streams):
        for values in slots.values():
            for _ in range(2): step(*values)
    torch.cuda.current_stream().wait_stream(streams)
    torch.cuda.synchronize()
    graphs={}
    for size,values in slots.items():
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step(*values)
        graphs[size]=graph
    torch.cuda.synchronize()
    # Prime graph-safe buffers using dummy batches, then restore all learnable
    # weights, AdamW moments and the RNG before the first real training batch.
    model.load_state_dict(snapshots)
    for state in opt.state.values():
        for value in state.values():
            if isinstance(value,torch.Tensor): value.zero_()
    torch.cuda.set_rng_state(rng,DEVICE)
    def replay(ix):
        for buffer,values in zip(slots[len(ix)],features): buffer.copy_(values[ix])
        graphs[len(ix)].replay()
    return replay

def train(kind,cfg,mode,seed,groups,labels,mean,scale,run_id,basis,anchor=None):
    torch.manual_seed(seed)
    xf,af,yf=map(tensor,groups['fit'])
    xv,av,_=map(tensor,groups['validation'])
    yv=tensor(labels if anchor is None else labels-anchor)
    weights=tensor(np.array([1/(len(np.unique(run_id))*sum(run_id==r)) for r in run_id]))
    model=Adapter(kind,xf.shape[-1],af.shape[1],cfg,mode,basis).to(DEVICE)
    accelerated=DEVICE.type=='cuda' and os.getenv('ASPF_CUDA_GRAPH','0')=='1'
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'],
                          fused=DEVICE.type=='cuda',capturable=accelerated)
    def step(x,a,y):
        opt.zero_grad(set_to_none=True)
        value=(model(x,a)-y).square().mean()
        if kind=='DAG': value=value+model.reg
        value.backward()
        opt.step()
    if accelerated:
        model.train()
        batch=cfg['batch']
        update=capture_steps(step,opt,model,{n for n in (batch,len(xf)%batch) if n},(xf,af,yf))
    else:
        def update(ix): step(xf[ix],af[ix],yf[ix])
    best,best_epoch,stale=float('inf'),0,0
    for epoch in range(1,201):
        model.train()
        for ix in torch.randperm(len(xf),device=DEVICE).split(cfg['batch']):
            update(ix)
        model.eval()
        with torch.no_grad():
            err=(model(xv,av)*float(scale)+float(mean)-yv).abs().mean(1)
            val=(err*weights).sum().item()
        if val<best-1e-6:
            best,best_epoch,stale=val,epoch,0
            state={k:v.detach().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
        if stale>=20: break
    if not np.isfinite(best): raise ValueError('No finite validation score')
    model.load_state_dict(state)
    return model,best,best_epoch,epoch

def bases(x,y):
    cov=[]
    for j in range(x.shape[2]):
        v=x[:,:,j]
        if np.min(v.std(axis=0))>1e-4:
            cov.append(np.corrcoef(v,rowvar=False))
    corr=np.mean(cov,axis=0) if cov else np.eye(x.shape[1])
    qc=np.linalg.eigh(corr)[1].T[::-1].copy()
    qo=np.linalg.eigh(np.corrcoef(y,rowvar=False))[1].T[::-1].copy()
    np.testing.assert_allclose(qc@qc.T,np.eye(30),atol=1e-8)
    np.testing.assert_allclose(qo@qo.T,np.eye(3),atol=1e-8)
    return qc,qo

class DAG(nn.Module):
    def __init__(self,cfg,residual):
        super().__init__()
        from ts_benchmark.baselines.dag.models.dag_model import DAGModel
        p=cfg.get('patch',5); w=cfg['width']
        self.residual=residual
        self.native=DAGModel(SimpleNamespace(seq_len=30,pred_len=30,series_dim=1,enc_in=4,
            patch_len=p,stride=cfg.get('stride',p),d_model=w,d_ff=w*2,n_heads=cfg.get('heads',4),
            e_layers=cfg.get('layers',1),dropout=cfg['drop'],factor=1,activation='gelu',
            criterion=nn.MSELoss(),use_c=True,use_t=True,use_c_exog=True,use_t_exog=True,
            infer_use_future=True,alpha=.2,beta=cfg.get('beta',.1)))

    def forward(self,h,a):
        prediction,aux=self.native(h,a)
        y=torch.stack((prediction[:,9,0],prediction[:,19,0],prediction[:,29,0]),dim=1)
        if self.residual:
            y=y-self.native.alpha*h[:,:,0].mean(1,keepdim=True).detach()
        return y,aux
def fit_f3_neural(raw, kind, fixed=None):
    """F3 comparison. The selected search mode/config stays fixed over seeds."""
    from .features import f3
    from .models import scale,zero,representation
    def features(d):
        if fixed is None:
            h,a=f3(d)
            return h,a,0.
        return representation(d,fixed['input'])
    x,a,anchor=features(raw['fit'])
    hm,hs=scale(x,(0,1))
    am,ass=scale(a,0)
    ym,ys=(hm[0],hs[0]) if fixed is None else scale(raw['fit']['y']-anchor,(0,1))
    groups={}
    anchors={}
    for role,d in raw.items():
        h,b,anc=features(d)
        groups[role]=(zero((h-hm)/hs),zero((b-am)/ass),(d['y']-anc-ym)/ys)
        anchors[role]=anc
    basis=bases(groups['fit'][0],groups['fit'][2]) if kind=='OLinear' else None
    args=(groups,raw['validation']['y'],ym,ys,raw['validation']['run'],basis)
    def fit(cfg,mode,seed):
        return train(kind,cfg,mode,seed,*args,
                     anchor=anchors['validation'] if fixed is not None else None)
    if fixed is None:
        candidates=[(fit(cfg,'L',2026)[1],cfg,'L') for cfg in grid(kind)]
        if kind!='CrossLinear':
            for _,cfg,_ in sorted(candidates,key=lambda row:row[0])[:2]:
                candidates.extend((fit(cfg,name,2026)[1],cfg,name) for name in ('N','F'))
        _,config,mode=min(candidates,key=lambda row:row[0])
    else:
        config,mode=fixed['config'],fixed['adapter']
    predicted={}
    x,a,_=groups['test']
    for seed in (2026,2027,2028):
        model,*_=fit(config,mode,seed)
        model.eval()
        with torch.no_grad():
            predicted[seed]=model(tensor(x),tensor(a)).cpu().numpy()*ys+ym+anchors['test']
    return predicted

def native_s2(raw,variant,pool,seeds=(2026,2027,2028)):
    """Native S2 controls: H/D plus 0 absolute, 1 raw residual, 2 centered residual."""
    from .features import s2
    from .models import scale,zero,tree_heads,equal_run_mae
    residual=variant[1]!='0'
    no_map=variant.endswith('_noMap')
    centered=variant[1]=='2'
    def physical(d):
        h,a=s2(d,centered,no_map)
        anchor=d['static']+d['bias'][:,None] if residual else np.zeros_like(d['static'])
        return h,a,anchor
    fit=raw['fit']; val=raw['validation']
    h,a,b=physical(fit)
    hm,hs=scale(h,(0,1))
    ym,ys=scale(fit['y']-b,(0,1)) if residual else (hm[0],hs[0])
    def norm(d):
        h,a,b=physical(d)
        h=zero((h-hm)/hs); a=zero((a-hm[1:])/hs[1:])
        if no_map:a[:,:,1:]=0
        return h,a,b
    h,a,b=norm(fit)
    v,u,c=norm(val)
    t,e,anchor=norm(raw['test'])
    target=(fit['y']-b-ym)/ys
    if variant[0]=='H':
        def flat(x,f):
            return np.concatenate((x.reshape(len(x),120),f.reshape(len(f),90)),axis=1)
        def fit_one(config,seed):
            heads=tree_heads(flat(h,a),target,config,seed)
            def pred(x,f):
                q=flat(x,f)
                return np.column_stack([tree.predict(q) for tree in heads])*ys+ym
            return equal_run_mae(val['y'],pred(v,u)+c,val['run']),pred
        seeds=(2026,)
    else:
        def fit_one(cfg,seed):
            torch.manual_seed(seed)
            model=DAG(cfg,residual).to(DEVICE)
            opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'],fused=DEVICE.type=='cuda')
            hp,ap,z=map(tensor,(h,a,target))
            vp,up,truth=map(tensor,(v,u,val['y']-c))
            run=val['run']
            weights=tensor([1/(len(np.unique(run))*sum(run==i)) for i in run])
            best=float('inf'); state=None; stale=0
            for epoch in range(200):
                model.train()
                for ix in torch.randperm(len(hp),device=DEVICE).split(cfg['batch']):
                    opt.zero_grad(set_to_none=True)
                    pred,aux=model(hp[ix],ap[ix])
                    ((pred-z[ix]).square().mean()+aux).backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    score=((model(vp,up)[0]*ys+ym-truth).abs().mean(1)*weights).sum().item()
                if score<best-1e-6:
                    best=score;stale=0
                    state={k:y.detach().clone() for k,y in model.state_dict().items()}
                else:
                    stale+=1
                if stale>=20:break
            if state is None:
                raise ValueError('No finite validation checkpoint')
            model.load_state_dict(state)
            def predict(x,f):
                model.eval()
                with torch.no_grad():
                    return model(tensor(x),tensor(f))[0].cpu().numpy()*ys+ym
            return best,predict
    winner=min(pool,key=lambda config:fit_one(config,2026)[0])
    return {seed:fit_one(winner,seed)[1](t,e)+anchor for seed in seeds}

