"""Train the post's network: 30 squared units, 3 per digit, every weight +1 or -1."""
import sys,torch,numpy as np,torch.nn.functional as F
torch.set_num_threads(1)
seed,ep,S=int(sys.argv[1]),float(sys.argv[2]),47;torch.manual_seed(seed)
H=30;NB=129*11
d=np.load('data/mnist.npz');i=np.arange(784);cell=i//84*7+i%28//3
P=np.zeros((784,cell.max()+1),np.float32);P[i,cell]=1
A=torch.tensor(d['x_train'].reshape(-1,784)/255.@P).float();Y=torch.tensor(d['y_train']).long()
X,YX,V,YV=A[:55000],Y[:55000],A[55000:],Y[55000:]
idx=torch.arange(P.shape[1])[:,None]+S*torch.arange(H)[None]
oob=idx>=NB;idx=idx.clamp(max=NB-1)
sign=torch.tensor([1.,-1.,1.])
th=torch.nn.Parameter(torch.rand(NB)*.4-.2);g=torch.nn.Parameter(torch.tensor(0.))
sgn=lambda w:w.clamp(-1,1)+(torch.where(w>0,1.,-1.)-w.clamp(-1,1)).detach()
f=lambda x:((x@torch.where(oob,-1.,sgn(th)[idx])/10)**2).reshape(len(x),10,3)@sign
opt=torch.optim.Adam([th,g],lr=.01);B=250;T=int(ep*len(X)//B)
sch=torch.optim.lr_scheduler.OneCycleLR(opt,.02,total_steps=T,pct_start=.2)
for t in range(T):
    b=torch.randint(len(X),(B,));l=F.cross_entropy(f(X[b])*g.exp(),YX[b])
    opt.zero_grad();l.backward();opt.step();sch.step()
v=(f(V).argmax(1)==YV).float().mean().item();print(seed,'val %.4f'%v,flush=True)
np.savez(f'data/fit{seed}.npz',bits=(th>0).numpy(),g=g.exp().item(),v=v)
