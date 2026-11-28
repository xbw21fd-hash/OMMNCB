import numpy as np

def farthest_start_indices(pool, count, first):
    """Indices for exact greedy farthest-point sampling in the pure-state metric."""
    states = np.ascontiguousarray(pool.T)
    scores = np.zeros(len(states))
    overlaps = np.empty(len(states), dtype=complex)
    fidelity = np.empty(len(states))
    indices = []
    index = first
    for _ in range(count):
        indices.append(index)
        np.matmul(states, states[index].conj(), out=overlaps)
        np.absolute(overlaps, out=fidelity)
        np.square(fidelity, out=fidelity)
        np.maximum(scores, fidelity, out=scores)
        scores[index] = np.inf
        index = int(np.argmin(scores))
    return np.array(indices, dtype=int)
