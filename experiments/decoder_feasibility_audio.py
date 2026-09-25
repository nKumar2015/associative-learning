"""Can a decoder trained on POOLED 768-d audio embeddings reconstruct mel?

Tests the crux of route 1: if the pooled embedding retains enough information,
tier-2/3 reconstruction is feasible via a trained head. If not, no decoder helps.
"""
import sys; import io; import wave; sys.path.insert(0,'/home/nakul/projects/associative-learning/src')
import numpy as np
import torch
import torch.nn as nn
import torchaudio

from associative_learning import datasets

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
E='/home/nakul/projects/associative-learning/data/embeddings/'
atr=np.load(E+'audio_train.npz',allow_pickle=False)
ate=np.load(E+'audio_test.npz',allow_pickle=False)

all_a = datasets.load_audiomnist()          # key counter == index here
def embed_to_audio(z):
    idx=[int(k.rsplit(':',1)[1]) for k in z['key']]
    return [all_a[i] for i in idx], idx

mel_tf = torchaudio.transforms.MelSpectrogram(sample_rate=16000,n_fft=400,hop_length=160,
    n_mels=128,f_min=0.,f_max=8000.,power=2.,norm='slaney',mel_scale='slaney')
HOP=160; T=64   # canonical frame count (64*160/16000 = 0.64s, ~ mean clip length)

def to_mel(samples):
    out=[]
    for s in samples:
        with wave.open(io.BytesIO(s.payload)) as w:
            sr=w.getframerate(); pcm=np.frombuffer(w.readframes(w.getnframes()),dtype=np.int16).astype(np.float32)/32768
        import soxr
        if sr!=16000: pcm=soxr.resample(pcm,sr,16000).astype(np.float32)
        M=mel_tf(torch.from_numpy(pcm))
        M=torch.log(M.clamp(min=1e-6))
        if M.shape[1]<T: M=torch.nn.functional.pad(M,(0,T-M.shape[1]))
        else: M=M[:,:T]
        out.append(M)
    return torch.stack(out)

N=int(sys.argv[1]) if len(sys.argv)>1 else 4000
print(f'preparing {N} train / 1500 test clips (mel targets)...', flush=True)
atr_s,ai = embed_to_audio(atr); ate_s,_ = embed_to_audio(ate)
# subsample: dedupe by (digit,speaker) so we don't hold many near-identical clips
r=np.random.default_rng(0)
tr_sel=r.choice(len(atr_s), min(N,len(atr_s)), replace=False)
te_sel=r.choice(len(ate_s), 1500, replace=False)
Ztr=torch.tensor(atr['embeddings'][tr_sel],dtype=torch.float32)
Zte=torch.tensor(ate['embeddings'][te_sel],dtype=torch.float32)
Mtr=to_mel([atr_s[i] for i in tr_sel]).flatten(1)
Mte=to_mel([ate_s[i] for i in te_sel]).flatten(1)
ytr=atr['label'][tr_sel]; yte=ate['label'][te_sel]
print('shapes:', tuple(Ztr.shape), tuple(Mtr.shape), flush=True)

net=nn.Sequential(nn.Linear(768,1024),nn.GELU(),nn.Linear(1024,1024),nn.GELU(),nn.Linear(1024,128*T)).to(dev)
opt=torch.optim.Adam(net.parameters(),lr=1e-3)
Ztr,Zte,Mtr,Mte=Ztr.to(dev),Zte.to(dev),Mtr.to(dev),Mte.to(dev)
print('training decoder...', flush=True)
for step in range(4000):
    i=torch.randint(0,len(Ztr),(128,),device=dev)
    loss=nn.functional.mse_loss(net(Ztr[i]),Mtr[i])
    opt.zero_grad(); loss.backward(); opt.step()
    if step%1000==999: print(f'  step {step+1} loss {loss.item():.4f}', flush=True)

with torch.no_grad():
    P=net(Zte)
    # baselines
    mse=(P-Mte).pow(2).mean().item()
    mean_pred=Mtr.mean(0,keepdim=True).expand_as(Mte)
    mse_mean=(mean_pred-Mte).pow(2).mean().item()
    # correlation per sample (spectrogram structure preserved?)
    Pc=P-P.mean(1,keepdim=True); Mc=Mte-Mte.mean(1,keepdim=True)
    corr=((Pc*Mc).sum(1)/(Pc.norm(dim=1)*Mc.norm(dim=1)+1e-8)).mean().item()
print(f'\nmel MSE: decoder {mse:.4f} | predict-mean baseline {mse_mean:.4f} '
      f'| variance explained {1-mse/mse_mean:.3f}')
print(f'per-sample spectrogram correlation: {corr:.3f}')
# does the reconstruction still carry the digit?
def probe(X,y,lab):
    X=X.detach()
    X=X/X.norm(dim=1,keepdim=True)
    c=torch.stack([X[lab==d].mean(0) for d in range(10)]); c/=c.norm(dim=1,keepdim=True)
    yy=torch.as_tensor(y, device=X.device)
    return float((X@c.T).argmax(1).eq(yy).float().mean())
print(f'digit decodable from reconstructed mel: {probe(P,yte,yte):.3f} (chance .1)')
print(f'digit decodable from TRUE mel       : {probe(Mte,yte,yte):.3f}')
