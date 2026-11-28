"""Real BLAS formulation of the existing complex joint objective."""
import numpy as np
from scipy.linalg.blas import dgemm
from joint_kernel import frame, pack
from numerics import Fisher


class LargeFisher(Fisher):
    def __init__(self, bases):
        super().__init__(bases)
        self.projections = np.asfortranarray(np.column_stack((self.H.real, -self.H.imag)))


def objective(x, fisher, tau):
    q, v, w, beta, n, m = frame(x)
    qv = np.asfortranarray(np.column_stack((np.r_[q.real, q.imag], np.r_[q.imag, -q.real],
                                          np.r_[v.real, v.imag], np.r_[v.imag, -v.real])))
    ar, ai, br, bi = dgemm(1., fisher.projections, qv).T
    u = ar * br + ai * bi
    denominator = ar * ar + ai * ai + tau / fisher.d
    h = u / denominator
    coefficients = np.empty((len(u), 4), dtype=float, order='F')
    coefficients[:, 0] = h * (br - h * ar)
    coefficients[:, 1] = h * (bi - h * ai)
    coefficients[:, 2] = h * ar
    coefficients[:, 3] = h * ai
    grads = dgemm(2. / fisher.L, fisher.projections, coefficients, trans_a=True)
    d = fisher.d
    gq = grads[:d, 0] - grads[d:, 1] + 1j * (grads[:d, 1] + grads[d:, 0])
    gv = grads[:d, 2] - grads[d:, 3] + 1j * (grads[:d, 3] + grads[d:, 2])
    h = (gv - v * np.vdot(v, gv).real) / m
    gw = h - q * np.vdot(q, h)
    gq = gq - h * beta.conjugate() - w * np.vdot(h, q)
    gz = (gq - q * np.vdot(q, gq).real) / n
    return float(np.dot(u, u / denominator) / fisher.L), pack(np.array([gz, gw]))


LargeFisher.joint_objective = staticmethod(objective)
