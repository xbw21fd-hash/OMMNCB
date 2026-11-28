"""Direct Fisher-floor evaluation through the real score matrix."""
import numpy as np
from scipy.linalg import null_space, svdvals


class Fisher:
    def __init__(self,bases):
        self.bases=np.asarray(bases);self.L,self.d,_=self.bases.shape
        self.B=np.ascontiguousarray(np.concatenate(list(self.bases),axis=1))
        self.H=np.ascontiguousarray(self.B.conj().T)

    def direct(self,psi,structural_zeros=None):
        w=null_space(psi.conj()[None,:]);a=self.H@psi;b=self.H@w
        active=np.ones(len(a),bool)
        if structural_zeros is not None:
            structural_zeros=np.asarray(structural_zeros,int)
            if np.max(abs(a[structural_zeros]),initial=0)>2e-10:raise FloatingPointError('Claimed structural zero is not zero')
            active[structural_zeros]=False
        if np.any(abs(a[active])==0):raise FloatingPointError('Unclassified exact zero')
        c=(a[active].conj()/abs(a[active]))[:,None]*b[active]
        design=np.concatenate((c.real,-c.imag),axis=1)/np.sqrt(self.L)
        ev=svdvals(design,check_finite=False)**2
        if len(ev)<2*self.d-2:ev=np.r_[ev,np.zeros(2*self.d-2-len(ev))]
        return float(ev.min())
