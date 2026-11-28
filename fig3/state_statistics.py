"""State averages of the Fisher metrics for equally weighted bases."""

import numpy as np
from scipy.linalg import null_space, svdvals


def _direct_state_statistics(bases, state):
    """Evaluate both metrics from the real ordinary-score matrix."""
    tangent_basis = null_space(state.conj()[None, :])
    analysis = bases.conj().swapaxes(-1, -2)
    amplitudes = analysis @ state
    active = np.abs(amplitudes) > 0
    tangent_amplitudes = (analysis @ tangent_basis)[active]
    phases = amplitudes[active] / np.abs(amplitudes[active])
    rows = phases.conj()[:, None] * tangent_amplitudes
    scores = np.concatenate((rows.real, -rows.imag), axis=1) / np.sqrt(len(bases))
    singular_values = svdvals(scores, check_finite=False)
    tangent_dimension = 2 * (len(state) - 1)
    if (len(singular_values) != tangent_dimension
            or singular_values[-1] <= 32 * np.finfo(float).eps * singular_values[0]):
        raise FloatingPointError("The sampled Fisher matrix is singular or unresolved")

    eigenvalues = singular_values**2
    mse = np.sum(1 / eigenvalues) / (2 * tangent_dimension)
    anisotropy = np.mean((eigenvalues - 0.5)**2)
    return mse, anisotropy


def _batch_statistics(bases, states, triangle):
    dimension = states.shape[0]
    rows, columns = triangle
    packed = np.zeros((len(rows), states.shape[1]), dtype=np.complex128)
    zero_probability = np.zeros(states.shape[1], dtype=bool)
    for basis in bases:
        amplitudes = basis.conj().T @ states
        magnitudes = np.abs(amplitudes)
        active = magnitudes > 0
        zero_probability |= ~np.all(active, axis=0)
        phases = amplitudes / np.where(active, magnitudes, 1.0)
        packed += (basis[rows] * basis[columns]) @ (phases**2)

    metrics = np.empty((states.shape[1], 2))
    symmetric = np.empty((dimension, dimension), dtype=np.complex128, order="F")
    for index, entries in enumerate(packed.T):
        if not zero_probability[index]:
            symmetric[rows, columns] = symmetric[columns, rows] = entries / len(bases)
            spectrum = svdvals(symmetric, overwrite_a=True, check_finite=False)
            # The first singular value belongs to the state, outside its tangent space.
            if abs(spectrum[0] - 1) <= 5e-10 and 1 - spectrum[1] >= 1e-7:
                tangent = spectrum[1:]
                metrics[index, 0] = np.mean(1 / ((1 - tangent) * (1 + tangent)))
                metrics[index, 1] = np.mean(tangent**2) / 4
                continue
        metrics[index] = _direct_state_statistics(bases, states[:, index])
    return metrics


def summarize_states(bases, sampled_states):
    """Return mean normalized asymptotic MSE and mean Fisher anisotropy.

    Each basis in the array of shape (L, d, d) has its vectors as columns.
    The array of sampled states has shape (d, N), with one unit state per
    column. The metrics share a single singular value decomposition per state
    on the regular-state path. An unresolved Fisher rank raises an error.
    """
    bases = np.asarray(bases, dtype=np.complex128)
    sampled_states = np.asarray(sampled_states, dtype=np.complex128)
    if (bases.ndim != 3 or bases.shape[0] == 0
            or bases.shape[1] < 2 or bases.shape[1] != bases.shape[2]):
        raise ValueError("Expected bases with shape (L, d, d) for L >= 1 and d >= 2")
    dimension = bases.shape[1]
    if (sampled_states.ndim != 2 or sampled_states.shape[0] != dimension
            or sampled_states.shape[1] == 0):
        raise ValueError("Expected sampled states with shape (d, N) for N >= 1")
    if not np.isfinite(bases).all() or not np.isfinite(sampled_states).all():
        raise ValueError("Bases and sampled states must be finite")

    triangle = np.triu_indices(dimension)
    batch_size = 128
    totals = np.zeros(2)
    for start in range(0, sampled_states.shape[1], batch_size):
        states = sampled_states[:, start:start + batch_size]
        totals += _batch_statistics(bases, states, triangle).sum(axis=0)
    mse, anisotropy = totals / sampled_states.shape[1]
    return float(mse), float(anisotropy)
