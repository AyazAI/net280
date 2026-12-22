"""Nudge a trained network, one character at a time, until every character is one X accepts.

usage: squeeze.py SEED PASSES [SAMPLE]   with SAMPLE, resume from the last saved characters"""
import sys,torch,numpy as np,itertools
from alphabet import CHAR
torch.set_num_threads(1)
seed,passes=int(sys.argv[1]),int(sys.argv[2]);torch.manual_seed(seed);rng=np.random.default_rng(seed)
S,H,NB=47,30,129*11
z=np.load(f'data/fit{seed}.npz');g=float(z['g']);bits=torch.tensor(z['bits']).float()*2-1
d=np.load('data/mnist.npz');i=np.arange(784);cell=i//84*7+i%28//3;C=cell.max()+1
P=np.zeros((784,C),np.float32);P[i,cell]=1
A=torch.tensor(d['x_train'].reshape(-1,784)/255.@P/10).float();Y=torch.tensor(d['y_train']).long()
X,YX,V,YV=A[:55000],Y[:55000],A[55000:],Y[55000:]
idx=torch.arange(C)[:,None]+S*torch.arange(H)[None];oob=idx>=NB;idc=idx.clamp(max=NB-1)
if len(sys.argv)>3: # resume from saved characters, using all the training data
    t=open(f'data/w{seed}.txt').read();bits=torch.tensor([(ord(c)>>b&1)*2-1. for c in t for b in range(11)])
sign=torch.tensor([1.,-1.,1.]*10)
W=lambda b:torch.where(oob,-1.,b[idc])
def acc(b):return (((V@W(b))**2*sign).reshape(-1,10,3).sum(2).argmax(1)==YV).float().mean().item()
print(seed,'start %.4f'%acc(bits),flush=True)
allr=torch.tensor(np.array([[(r>>b&1)*2-1 for b in range(11)] for r in sorted(CHAR)])).float()
fl=[()]+[c for k in(1,2,3) for c in itertools.combinations(range(11),k)]
FM=torch.ones(len(fl),11)
for a,c in enumerate(fl):FM[a,list(c)]=-1
key=lambda m:((m>0).long()*(2**torch.arange(11))).sum(1)
good=torch.zeros(2048,dtype=torch.bool);good[sorted(CHAR)]=True
best=(0,None);temp=g*float(sys.argv[4]) if len(sys.argv)>4 else g
for ps in range(passes):
    sel=torch.tensor(rng.choice(55000,int(sys.argv[3]) if len(sys.argv)>3 else 20000,replace=False));x,y=X[sel],YX[sel]
    h=x@W(bits);changed=0
    for p in rng.permutation(129):
        cur=bits[p*11:p*11+11];c=cur*FM;c=c[good[key(c)]]
        if not good[key(cur[None])][0]:
            dist=(allr!=cur).sum(1);c=allr[dist<=dist.sort()[0][150]]
        s=((h**2)*sign).reshape(-1,10,3).sum(2)*temp
        ns=s[:,:,None].repeat(1,1,1);delta={}
        for u in range(max(0,(p*11-C)//S),min(H,p*11//S+2)):
            m=[(b,p*11+b-u*S) for b in range(11) if 0<=p*11+b-u*S<C]
            if not m:continue
            bb=[q[0] for q in m];cc=[q[1] for q in m]
            delta[u]=(x[:,cc]@(c[:,bb]-cur[bb]).T)
        ks=sorted({u//3 for u in delta});rest=[k for k in range(10) if k not in ks]
        L=torch.logsumexp(s[:,rest],1)[:,None].expand(-1,len(c));tgt=s.gather(1,y[:,None]).expand(-1,len(c)).clone()
        for k in ks:
            n=s[:,k:k+1].expand(-1,len(c)).clone()
            for u in delta:
                if u//3==k:n+=temp*sign[u]*((h[:,u:u+1]+delta[u])**2-h[:,u:u+1]**2)
            L=torch.logaddexp(L,n);tgt=torch.where((y==k)[:,None],n,tgt)
        j=(L-tgt).mean(0).argmin().item()
        if (c[j]!=cur).any():
            changed+=1
            for u in delta:h[:,u]+=delta[u][:,j]
            bits[p*11:p*11+11]=c[j]
    a=acc(bits);loss=(L-tgt).mean(0).min().item()
    print(seed,ps,'val %.4f'%a,'loss %.4f'%loss,'changed',changed,flush=True)
    if a>best[0]:
        best=(a,''.join(CHAR[int(k)] for k in key(bits.reshape(129,11))))
        open(f'data/w{seed}.txt','w').write(best[1])
    if not changed:break
print('best on the held-out 5,000: %.4f'%best[0])
if best[1]:
    open(f'data/post{seed}.txt','w').write('f=$=>{for(s=b=j=0;j<30;++j%3||(s>b&&(b=s,r=j/3-1),s=0))$.map((v,i)=>h+="'+best[1]+'".charCodeAt((i=j*47+(i/84|0)*7+i%28/3)/11)>>i%11&1?v:-v,h=0),s=h*h-s;return r}')
