"""Clean ablation: does linear cross-modal alignability depend on the encoder?
Uses CACHED embeddings (no re-encoding); only new encoding is ResNet on MNIST."""
import sys; sys.path.insert(0,'/home/nakul/projects/associative-learning/src')
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from associative_learning import datasets
from associative_learning import encoders as enc

E=Path('/home/nakul/projects/associative-learning/data/embeddings')
L=lambda n: np.load(E/f'{n}.npz', allow_pickle=False)
itr,ite,atr,ate=L('image_train'),L('image_test'),L('audio_train'),L('audio_test')

def prep(tr,te):
    mu=tr.mean(0,keepdims=True); a,b=tr-mu,te-mu
    return a/np.linalg.norm(a,axis=1,keepdims=True), b/np.linalg.norm(b,axis=1,keepdims=True)
def cen(X,y):
    C=np.stack([X[y==d].mean(0) for d in range(10)]); return C/np.linalg.norm(C,axis=1,keepdims=True)
def pairs(X,yx,Y,yy,n,seed=0):
    r=np.random.default_rng(seed); ox,oy=[],[]
    for _ in range(n):
        d=r.integers(10)
        ox.append(X[r.choice(np.where(yx==d)[0])]); oy.append(Y[r.choice(np.where(yy==d)[0])])
    return np.array(ox),np.array(oy)
def ridge(X,Y,lam=1.0): return np.linalg.solve(X.T@X+lam*np.eye(X.shape[1]),X.T@Y)
def cacc(Xq,C,yq): return float(((Xq@C.T).argmax(1)==yq).mean())

# cached ViT image side
Xi,Xt=prep(itr['embeddings'].astype(np.float64), ite['embeddings'].astype(np.float64))
yi,yti=itr['label'],ite['label']
# cached AST audio side (properly centring with TRAIN stats)
Ya,Yt=prep(atr['embeddings'].astype(np.float64), ate['embeddings'].astype(np.float64))
ya,yta=atr['label'],ate['label']
Ca=cen(Ya,ya)
print('sanity  audio train->test      :', round(cacc(Yt,Ca,yta),3))
print('sanity  image train->test      :', round(cacc(Xt,cen(Xi,yi),yti),3))

print('\n--- image encoders (same audio reference) ---')
for name, Xtr,Xte,ytr_,yte_, dim in [('ViT (pretrained, cached)',Xi,Xt,yi,yti,768)]:
    p=pairs(Xtr,ytr_,Ya,ya,20000); W=ridge(p[0],p[1],1.0)
    print(f'  {name:28} dim={dim}  img->aud TEST acc = {cacc(Xte@W,Ca,yte_):.3f}')

# ResNet-18, encoded fresh on train/test
dev=enc.resolve_device()
def encode_resnet(split,n):
    from torchvision.models import ResNet18_Weights, resnet18
    m=resnet18(weights=ResNet18_Weights.DEFAULT); m.fc=nn.Identity(); m=m.eval().to(dev)
    mean=torch.tensor([.485,.456,.406],device=dev).view(1,3,1,1); std=torch.tensor([.229,.224,.225],device=dev).view(1,3,1,1)
    S=datasets.load_mnist(split)[:n]; out=[]
    with torch.no_grad():
        for i in range(0,len(S),128):
            x=torch.tensor(np.stack([enc._as_rgb_array(s.payload) for s in S[i:i+128]]).astype(np.float32)/255).permute(0,3,1,2).to(dev)
            x=nn.functional.interpolate(x,size=224,mode='bilinear',align_corners=False)
            out.append(m((x-mean)/std).float().cpu().numpy())
    return np.concatenate(out), np.array([s.label for s in S])
Rtr,Rytr=encode_resnet('train',20000); Rte,Ryte=encode_resnet('test',10000)
RXr,RXe=prep(Rtr.astype(np.float64),Rte.astype(np.float64))
p=pairs(RXr,Rytr,Ya,ya,20000); W=ridge(p[0],p[1],1.0)
print(f'  {"ResNet-18 (fresh, train-fitted)":28} dim=512  img->aud TEST acc = {cacc(RXe@W,Ca,Ryte):.3f}')
print(f'  {"ResNet within-modality ceiling":28}        img->img  TEST acc = {cacc(RXe,cen(RXr,Rytr),Ryte):.3f}')
