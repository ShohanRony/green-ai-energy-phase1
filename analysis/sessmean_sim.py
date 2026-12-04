import numpy as np, scipy.stats as st
rng=np.random.default_rng(20261011)
# realised MAC ratios (registered design constants)
mac=np.array([[1-0.516,1-0.748,1-0.910],[1-0.467,1-0.691,1-0.868],[1-0.484,1-0.712,1-0.881]])
logm=np.log(mac); S=6; R=4000
def cells_floor(f):  # energy ratio r = f + (1-f)*m  -> d = log r - log m
    return np.log(f+(1-f)*mac)-logm
def null_cells():     # heterogeneous cell means whose equal-weight mean is exactly 0
    c=rng.normal(0,0.05,(3,3)); return c-c.mean()
def gen(mu,sd_sess,sd_base,sd_state,hetero=False,tails=False):
    u=(st.t.rvs(3,size=S,random_state=rng)/np.sqrt(3) if tails else rng.normal(0,1,S))*sd_sess
    d=np.empty((S,3,3))
    for s in range(S):
        for k in range(3):
            vb=rng.normal(0,sd_base)              # shared baseline noise (session x model)
            for j in range(3):
                sj=sd_state*(2.0 if (hetero and j==2) else 1.0)   # pruned70 noisier
                d[s,k,j]=mu[k,j]+u[s]-vb+rng.normal(0,sj)
    return d
def session_mean_t(d,miss=None):
    if miss is None: x=d.reshape(S,-1).mean(1)
    else:
        mask=np.ones((S,3,3),bool); mask[miss]=False
        x=np.array([d[s][mask[s]].mean() for s in range(S)])
    m=x.mean(); se=x.std(ddof=1)/np.sqrt(S); return m,se,S-1
def naive_t(d):  # pseudo-replication: all 54 values as independent
    x=d.ravel(); return x.mean(), x.std(ddof=1)/np.sqrt(x.size), x.size-1
def run(label,mu,**kw):
    miss=kw.pop('miss',None); true=mu.mean()
    out={}
    for name,f in [('session-mean t',lambda d:session_mean_t(d,miss)),('naive 54-obs t',naive_t)]:
        est=[];cov=[];rej=[];se=[]
        for _ in range(R):
            d=gen(mu,**kw); m,s,df=f(d); q=st.t.ppf(.975,df)
            est.append(m);se.append(s);cov.append(m-q*s<=true<=m+q*s)
            rej.append(st.t.sf(m/s,df)<0.05)       # one-sided H2: mean d > 0
        out[name]=(np.mean(est)-true,np.std(est),np.mean(se),np.mean(cov),np.mean(rej))
    print(f"\n{label}  (true mean d = {true:.4f})")
    for n,(b,sd,se,c,r) in out.items():
        print(f"  {n:16s} bias={b:+.4f}  SD={sd:.4f}  meanSE={se:.4f}  SE/SD={se/sd:.2f}  coverage95={c:.3f}  P(reject H0: d<=0)={r:.3f}")
base=dict(sd_sess=0.04,sd_base=0.02,sd_state=0.02)
mu0=null_cells()
run('A. null, heterogeneous cells',mu0,**base)
run('B. null, pruned70 noise doubled',mu0,hetero=True,**base)
run('C. null, heavy-tailed session effects (t3)',mu0,tails=True,**base)
run('D. null, large baseline noise (0.05)',mu0,sd_sess=0.04,sd_base=0.05,sd_state=0.02)
small=null_cells()+0.03
run('E. small effect, mean d = 0.03',small,**base)
run('F. realistic energy floor 20% (r = 0.2 + 0.8*MAC)',cells_floor(0.20),**base)
run('G. as F, one cell (resnet18 pruned70) missing in session 1, session mean over 8 cells',cells_floor(0.20),miss=(0,0,2),**base)
print("\nFloor 20%: per-cell d =",np.round(cells_floor(0.20),3).tolist(),"\n  exp(mean d) =",round(float(np.exp(cells_floor(0.20).mean())),3))
