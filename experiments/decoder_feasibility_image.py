"""Does a trained decoder recover MNIST pixels from pooled ViT embeddings?
Cheap: ViT is fast and MNIST is tiny. Establishes route 1 is symmetric."""
import sys; sys.path.insert(0,'/home/nakul/projects/associative-learning/src')
import io

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from associative_learning import datasets

dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
E='/home/nakul/projects/associative-learning/data/embeddings/'
itr=np.load(E+'image_train.npz',allow_pickle=False); ite=np.load(E+'image_test.npz',allow_pickle=False)
# rebuild pixels in the same order as the embedding rows (key = mnist:split:idx)
def pixels(split):
    S=datasets.load_mnist(split)
    return np.stack([np.asarray(Image.open(io.BytesIO(s.payload)).convert('L'),dtype=np.float32)/255
                     for s in S]).reshape(len(S),-1)
print('loading pixels...',flush=True)
Ptr=pixels('train'); Pte=pixels('test')
r=np.random.default_rng(0); tr=r.choice(len(Ptr),10000,replace=False); te=r.choice(len(Pte),3000,replace=False)
Ztr=torch.tensor(itr['embeddings'][tr],dtype=torch.float32,device=dev); Zte=torch.tensor(ite['embeddings'][te],dtype=torch.float32,device=dev)
Ytr=torch.tensor(Ptr[tr],device=dev); Yte=torch.tensor(Pte[te],device=dev)
ytr=itr['label'][tr]; yte=ite['label'][te]
print('shapes:',tuple(Ztr.shape),tuple(Ytr.shape),flush=True)
net=nn.Sequential(nn.Linear(768,512),nn.GELU(),nn.Linear(512,784),nn.Sigmoid()).to(dev)
opt=torch.optim.Adam(net.parameters(),lr=1e-3)
for step in range(3000):
    i=torch.randint(0,len(Ztr),(256,),device=dev)
    loss=nn.functional.mse_loss(net(Ztr[i]),Ytr[i]); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    P=net(Zte); mse=(P-Yte).pow(2).mean().item()
    base=(Ytr.mean(0,keepdim=True).expand_as(Yte)-Yte).pow(2).mean().item()
    Pc=P-P.mean(1,keepdim=True); Yc=Yte-Yte.mean(1,keepdim=True)
    corr=((Pc*Yc).sum(1)/(Pc.norm(dim=1)*Yc.norm(dim=1)+1e-8)).mean().item()
    def probe(X,y):
        X=X.detach(); X=X/X.norm(dim=1,keepdim=True)
        c=torch.stack([X[y==d].mean(0) for d in range(10)]); c/=c.norm(dim=1,keepdim=True)
        yy=torch.as_tensor(y,device=X.device)
        return float((X@c.T).argmax(1).eq(yy).float().mean())
print(f'pixel MSE: decoder {mse:.5f} | predict-mean {base:.5f} | variance explained {1-mse/base:.3f}')
print(f'per-sample pixel correlation: {corr:.3f}')
print(f'digit decodable from RECONSTRUCTED pixels: {probe(P,yte):.3f}')
print(f'digit decodable from TRUE pixels         : {probe(Yte,yte):.3f}')
