"""Validated joint Fisher objective and constrained frame coordinates."""
import numpy as np
from scipy.linalg import null_space,eigh

def pack(z):
    return np.r_[z.real.ravel(),z.imag.ravel()]

def frame(x):
    d=x.size//4
    z,w=(x[:2*d]+1j*x[2*d:]).reshape(2,d)
    n=np.linalg.norm(z);q=z/n
    beta=np.vdot(q,w);v=w-q*beta;m=np.linalg.norm(v)
    if min(m,n)<1e-12:raise ValueError('degenerate parameterization')
    return q,v/m,w,beta,n,m

def objective(x,f,tau):
    q,v,w,beta,n,m=frame(x)
    ab=f.H@np.column_stack((q,v));a,b=ab.T
    u=(a.conj()*b).real
    D=np.abs(a)**2+tau/f.d
    h=u/D
    gradients=(2/f.L)*(f.B@np.column_stack((h*b-h*h*a,h*a)))
    gq,gv=gradients.T
    h=(gv-v*np.vdot(v,gv).real)/m
    gw=h-q*np.vdot(q,h)
    gq=gq-h*beta.conjugate()-w*np.vdot(h,q)
    gz=(gq-q*np.vdot(q,gq).real)/n
    return float(np.dot(u,u/D)/f.L),pack(np.array([gz,gw]))

def least_direction(f,q):
    w=null_space(q.conj()[None,:]);a=f.H@q
    c=(a.conj()/abs(a))[:,None]*(f.H@w)
    design=np.c_[c.real,-c.imag]
    _,vv=eigh(design.T@design,subset_by_index=(0,0))
    u=vv[:,0];return w@(u[:f.d-1]+1j*u[f.d-1:])

