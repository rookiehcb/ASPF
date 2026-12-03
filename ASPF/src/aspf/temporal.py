"""Paper TiDE and Proceed task adapters. Proceed requires an external source checkout."""
import copy,heapq,time
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn

CFG={'batch': 128, 'early_stop_patience': 6, 'selection_seed': 2026, 'final_seeds': [7, 23, 2026], 'tide': [[16, 1, 0, 0.001, 25], [32, 1, 0, 0.001, 30], [32, 2, 0.05, 0.001, 30], [64, 1, 0.1, 0.0005, 35], [64, 2, 0.1, 0.0005, 35], [32, 1, 0.15, 0.002, 30]]}

class ResidualBlock(nn.Module):
    def __init__(self, n_in, width, n_out):
        super().__init__()
        self.mlp=nn.Sequential(nn.Linear(n_in,width),nn.ReLU(),nn.Linear(width,n_out))
        self.skip=nn.Linear(n_in,n_out)
        self.norm=nn.LayerNorm(n_out)

    def forward(self,x):
        return self.norm(self.mlp(x)+self.skip(x))

class TiDE(nn.Module):
    """PyTorch port of the residual encoder, decoder, temporal decoder and linear skip."""
    def __init__(self,channels,future,width):
        super().__init__()
        self.proj=ResidualBlock(future,width,4) if future else None
        self.encode=ResidualBlock(30*channels+12*bool(future),width,width)
        self.decode=ResidualBlock(width,width,24)
        self.temporal=ResidualBlock(8+4*bool(future),width,8)
        self.output=nn.Linear(8,1)
        self.skip=nn.Linear(30,3)

    def forward(self,x,f,_,__):
        f=self.proj(f) if self.proj else f
        encoded=self.encode(torch.cat((x.flatten(1),f.flatten(1)),dim=1))
        decoded=self.decode(encoded).reshape(-1,3,8)
        return self.output(self.temporal(torch.cat((decoded,f),dim=-1))).squeeze(-1)+self.skip(x[:,:,0])

def normalize(train,blocks,variant,device):
    spatial=variant!="Temporal"
    cols=[0,1,2,3,4,5] if spatial else [0,5]
    if variant=="Residual":
        cols[0],cols[1]=cols[1],cols[0]
    x=train["x"][:,:,cols]
    f=train["future"] if spatial else train["future"][:,:,:0]
    reference=x[:,:,0]
    ym,ys=np.nanmean(reference),max(np.nanstd(reference),.1)
    xm=np.nanmean(x,axis=(0,1))
    xs=np.maximum(np.nanstd(x,axis=(0,1)),.1)
    fm=f.mean(axis=(0,1))
    fs=np.maximum(f.std(axis=(0,1)),.1)
    def convert(b):
        xx=b["x"][:,:,cols]
        ff=b["future"] if spatial else b["future"][:,:,:0]
        baseline=b["future"][:,:,0] if variant=="Residual" else np.zeros_like(b["y"])
        y=(b["y"]-baseline-ym)/ys
        return tuple(torch.as_tensor(a,dtype=torch.float32,device=device) for a in
                     [np.nan_to_num((xx-xm)/xs), (ff-fm)/fs,y]),baseline
    return [convert(b) for b in blocks],ym,ys

def fit_net(family,args,train,val,test,seed):
    width,depth,drop,lr,epochs=args
    torch.manual_seed(seed)
    x,f,y=train
    if family=="tide":
        core=TiDE(x.shape[-1],f.shape[-1],width)
        core.encode=nn.Sequential(core.encode,*(ResidualBlock(width,width,width) for _ in range(depth-1)),
                                  nn.Dropout(drop))
        model=core
        def forward(a,b):
            return model(a,b,None,0)
    else:
        model=GRU(x.shape[-1],width,drop)
        def forward(a,b):
            return model(a,b)
    model.to(x.device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr)
    best=float("inf")
    start=time.perf_counter()
    for epoch in range(epochs):
        model.train()
        for ix in torch.randperm(len(x),device=x.device).split(CFG["batch"]):
            opt.zero_grad()
            loss=nn.functional.mse_loss(forward(x[ix],f[ix]),y[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        model.eval()
        with torch.no_grad():
            score=(forward(*val[:2])-val[2]).abs().mean().item()
        if score<best:
            best=score
            best_epoch=epoch
            state=copy.deepcopy(model.state_dict())
        if epoch-best_epoch>=CFG["early_stop_patience"]:
            break
    fit_s=time.perf_counter()-start
    prediction=None
    inference=None
    if test is not None:
        model.load_state_dict(state)
        start=time.perf_counter()
        with torch.no_grad():
            prediction=torch.cat([forward(a,b) for a,b in zip(test[0].split(128),test[1].split(128))]).cpu().numpy()
        inference=1e6*(time.perf_counter()-start)/len(prediction)
    return best,prediction,dict(epoch=best_epoch+1,fit_s=fit_s,predict_us=inference,
                                parameters=sum(p.numel() for p in model.parameters()),device=str(x.device))

class DenseBackbone(nn.Module):
    def __init__(self,channels,n_future):
        super().__init__()
        self.encoder=nn.Linear(30*channels+3*n_future,32)
        self.readout=nn.Linear(32,3)

    def forward(self,history,future):
        x=torch.cat((history.flatten(1),future.flatten(1)),dim=1)
        return self.readout(torch.nn.functional.gelu(self.encoder(x)))

def make_model(channels,n_future,enabled):
    base=DenseBackbone(channels,n_future)
    if not enabled:
        return base
    args=SimpleNamespace(freeze=False,act="identity",individual_generator=False,
        bottleneck_dim=16,concept_dim=16,seq_len=30,pred_len=3,enc_in=channels,ema=0.,
        wo_clip=False,tune_mode="down_up",merge_weights=True,do_predict=False)
    from adapter.proceed import Proceed
    return Proceed(base,args)

def recent_tensor(x,y):
    blank=x.new_zeros((len(y),3,x.shape[-1]))
    blank[:,:,0]=y
    return torch.cat((x,blank),dim=1)

def train_model(train,val,seed,enabled,epochs):
    torch.manual_seed(seed)
    x,f,y=train
    model=make_model(x.shape[-1],f.shape[-1],enabled)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    best=float("inf")
    fit_start=time.perf_counter()
    for epoch in range(epochs):
        model.train()
        for ids in torch.randperm(len(x)).split(128):
            if enabled:
                choice=torch.randint(len(x),(1,))
                model.recent_batch=recent_tensor(x[choice],y[choice])
            opt.zero_grad()
            loss=nn.functional.mse_loss(model(x[ids],f[ids]),y[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        model.eval()
        with torch.no_grad():
            if enabled:
                model.recent_batch=recent_tensor(x[-1:],y[-1:])
            error=(model(val[0],val[1])-val[2]).abs().mean().item()
        if error<best:
            best=error
            checkpoint=copy.deepcopy(model.state_dict())
            selected=epoch+1
    model.load_state_dict(checkpoint)
    return model,selected,time.perf_counter()-fit_start

def predict_run(model,scaled,labels,arrival,issued,enabled,initial_recent):
    x,f,y=scaled
    model.eval()
    pending=[]
    pred=np.empty((len(issued),3))
    infer_s,update_s,n_updates=0.,0.,0
    opt=torch.optim.SGD(model.parameters(),lr=.0005)
    if enabled:
        model.freeze_adapter(True)
        model.recent_batch=initial_recent.clone()
    for i,now in enumerate(issued):
        matured=[]
        while pending and pending[0][0]<=now:
            due,j=heapq.heappop(pending)
            assert issued[j]<due<=now
            matured.append(j)
        if matured:
            start=time.perf_counter()
            opt.zero_grad()
            loss=nn.functional.mse_loss(model(x[matured],f[matured]),y[matured])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            if enabled:
                model.recent_batch=recent_tensor(x[matured[-1]:matured[-1]+1],y[matured[-1]:matured[-1]+1])
            update_s+=time.perf_counter()-start
            n_updates+=1
        start=time.perf_counter()
        with torch.no_grad():
            pred[i]=model(x[i:i+1],f[i:i+1]).numpy()[0]
        infer_s+=time.perf_counter()-start
        heapq.heappush(pending,(arrival[i],i))
    return pred,infer_s,update_s,n_updates

def block(features):
    return dict(x=features['history'],future=features['endpoints'],y=features['y'])

def compare(raw,method):
    """Fit a single outer fold and return {seed: reconstructed endpoint predictions}."""
    fit,val,test=map(block,(raw['fit'],raw['validation'],raw['test']))
    device='cuda' if method=='tide' and torch.cuda.is_available() else 'cpu'
    (train,valid,held),mean,spread=normalize(fit,[fit,val,test],'Residual',device)
    out={}
    if method=='tide':
        pool=CFG['tide']
        chosen=min(pool,key=lambda c:fit_net('tide',c,train[0],valid[0],None,CFG['selection_seed'])[0])
        for seed in CFG['final_seeds']:
            _,pred,_=fit_net('tide',chosen,train[0],valid[0],held[0],seed)
            out[seed]=pred*spread+mean+held[1]
        return out
    if method!='proceed':
        raise ValueError(method)
    issued=np.asarray(raw['test']['issue'])
    if np.any(np.diff(issued)<=0):
        raise ValueError('Provide one held-out run with increasing issue times')
    arrival=np.asarray(raw['test'].get('arrival',issued+30))
    if not (arrival>issued).all():
        raise ValueError('Every complete-target feedback must arrive after issue')
    recent=recent_tensor(train[0][0][-1:],train[0][2][-1:])
    for seed in CFG['final_seeds']:
        model,_,_=train_model(train[0],valid[0],seed,True,30)
        pred,*_=predict_run(model,held[0],test['y'],arrival,issued,True,recent)
        out[seed]=pred*spread+mean+held[1]
    return out
