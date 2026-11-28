"""Original joint search; same objective, continuation and L-BFGS-B options.

Phase endpoints use the already validated paired-spectrum identity for the
UNSMOOTHED Fisher matrix. Every retained start result is independently checked
with the real score matrix SVD. No spectral ridge, clipping or MUB witness.
"""
import time
import numpy as np
from scipy.linalg import svdvals
from scipy.optimize import minimize
from joint_kernel import pack,frame,objective,least_direction

def check(ok,message):
    if not ok:raise ValueError(message)

def floor(f,q):
    a=f.H@q
    if np.min(np.abs(a))<1e-12:return f.direct(q)
    phase=a/np.abs(a)
    t=(f.B*(phase*phase)[None,:])@f.B.T/f.L
    s=svdvals(t,check_finite=False)
    check(np.isfinite(s).all() and abs(s[0]-1)<1e-8,'Invalid paired Fisher spectrum')
    value=float((1-s[1])/2)
    if value<1e-9:return f.direct(q)
    return value

def solve(f,q,c):
    begin=time.perf_counter()
    initial=floor(f,q)
    check(np.isfinite(initial) and 0<=initial<=.5+2e-8,'Invalid initial Fisher minimum')
    x=pack(np.array([q,least_direction(f,q)]));best=initial;bestq=q.copy();rows=[]
    for tau in c['taus']:
        opt=minimize(getattr(f, 'joint_objective', objective),x,args=(f,tau),jac=True,method='L-BFGS-B',options=c['optimizer'])
        x=opt.x;q=frame(x)[0];value=floor(f,q)
        check(np.isfinite(x).all() and np.isfinite(opt.fun) and np.isfinite(value) and
              0<=value<=.5+2e-8 and abs(np.linalg.norm(q)-1)<1e-10,'Invalid optimization endpoint')
        if value<best:best,bestq=value,q.copy()
        rows.append([value,float(opt.fun),opt.nfev,opt.nit,opt.status,float(np.max(np.abs(opt.jac)))])
    verified=f.direct(bestq);error=abs(verified-best)
    check(error<1e-8,'Paired-spectrum / direct-score disagreement')
    check(verified<=initial+2e-8,'Optimization lost initial candidate')
    return dict(initial=initial,best=verified,seconds=time.perf_counter()-begin,cross_error=error),bestq,np.array(rows)
