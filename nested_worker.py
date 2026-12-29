import argparse, os, sys, time, json, random
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import (efficientnet_b3, EfficientNet_B3_Weights, efficientnet_v2_s, EfficientNet_V2_S_Weights, convnext_tiny, ConvNeXt_Tiny_Weights)

p=argparse.ArgumentParser()
for k in ['root','features','arm','job','backbone']:p.add_argument('--'+k,required=True)
for k in ['seed','fold','epochs','batch']:p.add_argument('--'+k,type=int,required=True)
p.add_argument('--deadline',type=float,required=True)
p.add_argument('--phase',choices=['select','refit'],required=True)
a=p.parse_args()
root=Path(a.root);feat=Path(a.features);out=Path(a.job);out.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
device=torch.device('cuda')
assert torch.cuda.is_available() and torch.cuda.device_count()==1
df=pd.read_csv(root/'TRAINING_MANIFEST.csv')
with np.load(root/f'inner_fold{a.fold}.npz',allow_pickle=False) as sp:
    if a.phase=='select': train=sp['inner_train'];val=sp['inner_val']
    else: train=sp['outer_train'];val=sp['outer_val']
assert (df.iloc[train].fold!=a.fold).all()
assert (df.iloc[val].fold==a.fold).all() if a.phase=='refit' else (df.iloc[val].fold!=a.fold).all()
assert len(train) and len(val)
assert not set(df.iloc[train].effective_group)&set(df.iloc[val].effective_group)
if a.arm in ('cnn_only','cnn_capacity'):
    features=np.zeros((len(df),1024),np.float32)
else:
    raw=np.load(feat/'GREEN_DUAL_PH_1024.npy',mmap_mode='r',allow_pickle=False)
    features=np.asarray(raw,np.float32).copy()
    assert features.shape==(len(df),1024)
    mu=features[train].mean(axis=0,dtype=np.float64);sd=features[train].std(axis=0,dtype=np.float64);sd[sd<1e-6]=1
    features=((features-mu)/sd).astype(np.float32)
    np.savez_compressed(out/'fold_scaler.npz',mean=mu,std=sd)
    if a.arm=='ph_shuffled_both':
        # Derangement within each partition, independent of labels; no train/val exchange.
        rng=np.random.default_rng(a.seed*1000+a.fold)
        src=np.arange(len(df))
        for ids in (train,val):
            assert len(ids)>1
            order=rng.permutation(ids)
            src[order]=np.roll(order,1)
        assert np.all(src[np.r_[train,val]]!=np.r_[train,val])
        assert set(src[train])==set(train) and set(src[val])==set(val)
        features=features[src].copy()
        np.save(out/'shuffle_source_indices.npy',src)
assert np.isfinite(features).all()
tf=transforms.Compose([transforms.Resize((224,224),antialias=True),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
class Images(Dataset):
    def __init__(self,idx):self.idx=idx
    def __len__(self):return len(self.idx)
    def __getitem__(self,i):
        j=int(self.idx[i]);r=df.iloc[j]
        with Image.open(r.current_path) as im:x=tf(im.convert('RGB'))
        return x,torch.from_numpy(features[j]),int(r.label),j
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        if a.backbone=='effb3':
            self.cnn=efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1)
            n=self.cnn.classifier[1].in_features
            self.cnn.classifier=nn.Identity()
        elif a.backbone=='effv2s':
            self.cnn=efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1)
            n=self.cnn.classifier[1].in_features
            self.cnn.classifier=nn.Identity()
        elif a.backbone=='convnext_t':
            self.cnn=convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
            n=self.cnn.classifier[2].in_features
            self.cnn.classifier[2]=nn.Identity()
        else: raise ValueError(a.backbone)
        self.image=nn.Sequential(nn.Linear(n,256),nn.ReLU(),nn.Dropout(.2))
        if a.arm!='cnn_only':
            self.aux=nn.Sequential(nn.Linear(1024,256),nn.ReLU(),nn.Dropout(.2))
        self.head=nn.Linear(256 if a.arm=='cnn_only' else 512,4)
    def forward(self,x,f):
        h=self.image(self.cnn(x))
        if a.arm=='cnn_capacity': f=h.repeat(1,4)
        if a.arm!='cnn_only':h=torch.cat((h,self.aux(f)),1)
        return self.head(h)
def seed_all(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
seed_all(a.seed)
model=Net().to(device)
optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
GRAD_CLIP=5.0
criterion=nn.CrossEntropyLoss()
checkpoint=out/'checkpoint.pt'
def atomic_torch(obj,path):
    tmp=path.with_suffix('.tmp.pt');torch.save(obj,tmp);os.replace(tmp,path)
def atomic_json(obj,path):
    tmp=path.with_suffix('.tmp.json');tmp.write_text(json.dumps(obj,indent=2));os.replace(tmp,path)
start_epoch=0;history=[]
if checkpoint.is_file():
    s=torch.load(checkpoint,map_location=device,weights_only=True)
    model.load_state_dict(s['model']);optimizer.load_state_dict(s['optimizer']);start_epoch=s['epoch'];history=s['history']
for ep in range(start_epoch,a.epochs):
    if time.time()>a.deadline-120: print('Budget reached at epoch boundary',flush=True);sys.exit(0)
    seed_all(a.seed*1000+ep)
    g=torch.Generator().manual_seed(a.seed*1000+ep)
    loader=DataLoader(Images(train),batch_size=a.batch,shuffle=True,generator=g,num_workers=2,pin_memory=True)
    model.train();total=correct=seen=0;started=time.time()
    for x,f,y,j in loader:
        if time.time()>a.deadline-90: print('Budget reached mid epoch; previous completed checkpoint retained',flush=True);sys.exit(0)
        x=x.to(device,non_blocking=True);f=f.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits=model(x.float(),f.float())
        loss=criterion(logits,y)
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f'NONFINITE TRAIN LOSS phase={a.phase} epoch={ep+1} indices={j.tolist()}')
        loss.backward()
        try:
            torch.nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP,error_if_nonfinite=True)
        except RuntimeError as err:
            raise FloatingPointError(f'GRADIENT CHECK FAILED phase={a.phase} epoch={ep+1} indices={j.tolist()}: {err}') from err
        optimizer.step()
        total+=float(loss.detach())*len(y);correct+=int((logits.argmax(1)==y).sum());seen+=len(y)
    if seen!=len(train): raise RuntimeError(f"TRAIN COUNT MISMATCH expected={len(train)} actual={seen}")
    row={'epoch':ep+1,'train_loss':total/seen,'train_accuracy':correct/seen,'seconds':time.time()-started}
    if a.phase=='select':
        model.eval();nll=0.;n=0;good=0
        with torch.inference_mode():
            for x,f,y,j in DataLoader(Images(val),batch_size=a.batch,shuffle=False,num_workers=2,pin_memory=True):
                if time.time()>a.deadline-90: sys.exit(0)
                y=y.to(device)
                logits=model(x.to(device).float(),f.to(device).float())
                batch_nll=nn.functional.cross_entropy(logits,y,reduction='sum')
                if not torch.isfinite(batch_nll).item():
                    raise FloatingPointError(f'NONFINITE INNER NLL epoch={ep+1} indices={j.tolist()}')
                nll+=float(batch_nll)
                n+=len(y);good+=int((logits.argmax(1)==y).sum())
        if n!=len(val): raise RuntimeError(f'INNER COUNT MISMATCH expected={len(val)} actual={n}')
        if not np.isfinite(nll): raise FloatingPointError(f'NONFINITE TOTAL INNER NLL epoch={ep+1}')
        row.update(inner_nll=nll/n,inner_accuracy=good/n)
    with torch.no_grad():
        for name,value in model.state_dict().items():
            if value.is_floating_point() and not torch.isfinite(value).all().item():
                raise FloatingPointError(f'NONFINITE MODEL STATE epoch={ep+1} tensor={name}')
    history.append(row)
    atomic_torch({'epoch':ep+1,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'history':history},checkpoint)
    pd.DataFrame(history).to_csv(out/'history.csv',index=False)
    print(a.arm,a.seed,a.fold,history[-1],flush=True)
if a.phase=='select':
    best=min(history,key=lambda x:(x['inner_nll'],x['epoch']))
    atomic_json({'phase':'select','backbone':a.backbone,'arm':a.arm,'seed':a.seed,'fold':a.fold,'epochs':a.epochs,'selected_epoch':best['epoch'],'inner_nll':best['inner_nll'],'n_train':len(train),'n_eval':len(val)},out/'DONE.json')
    checkpoint.unlink(missing_ok=True)
    print('INNER SELECTION DONE',best,flush=True)
    sys.exit(0)
# Refit from ImageNet initialization on full outer training groups, selected epoch budget.
model.eval();pred=[];indices=[];labels=[]
with torch.inference_mode():
    for x,f,y,j in DataLoader(Images(val),batch_size=a.batch,shuffle=False,num_workers=2,pin_memory=True):
        if time.time()>a.deadline-30: sys.exit(0)
        logits=model(x.to(device).float(),f.to(device).float())
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError(f'NONFINITE OUTER LOGITS indices={j.tolist()}')
        q=logits.softmax(1)
        pred.append(q.cpu().numpy());indices.extend(j.tolist());labels.extend(y.tolist())
probs=np.concatenate(pred);indices=np.asarray(indices);labels=np.asarray(labels)
assert np.array_equal(indices,val) and np.isfinite(probs).all()
tmp=out/'predictions.tmp.npz';np.savez_compressed(tmp,probabilities=probs,labels=labels,manifest_indices=indices,image_ids=df.iloc[indices].image_id.astype(str).to_numpy(dtype=str),effective_groups=df.iloc[indices].effective_group.astype(str).to_numpy(dtype=str));os.replace(tmp,out/'predictions.npz')
if os.environ.get('EDC_KEEP_FINAL_WEIGHTS')=='1': atomic_torch(model.state_dict(),out/'model_final.pt')
atomic_json({'backbone':a.backbone,'arm':a.arm,'seed':a.seed,'fold':a.fold,'epochs':a.epochs,'n_train':len(train),'n_eval':len(val),'accuracy':float((probs.argmax(1)==labels).mean()),'parameters':sum(x.numel() for x in model.parameters())},out/'DONE.json')
checkpoint.unlink(missing_ok=True)
print('DONE',a.arm,a.seed,a.fold,flush=True)
