"""Construction and checks for complete stabilizer mutually unbiased bases."""

from math import isqrt
from operator import index

import numpy as np
from scipy.linalg import eigh


def prime_power(d):
    """Return the prime and exponent of d, raising for other dimensions."""
    d = index(d)
    if d < 2:
        raise ValueError("Dimension must be a prime power of at least 2")
    divisor = next((candidate for candidate in range(2, isqrt(d) + 1)
                    if d % candidate == 0), d)
    residual, exponent = d, 0
    while residual % divisor == 0:
        residual //= divisor
        exponent += 1
    if residual != 1:
        raise ValueError("Dimension must be a prime power")
    return divisor, exponent


def _digits(value, length, prime):
    return [(value // prime**i) % prime for i in range(length)]


def _remainder(polynomial, divisor, prime):
    coefficients = polynomial.copy()
    for degree in range(len(coefficients) - 1, len(divisor) - 2, -1):
        leading = coefficients[degree]
        offset = degree - len(divisor) + 1
        for i, coefficient in enumerate(divisor):
            coefficients[offset + i] = (coefficients[offset + i] - leading * coefficient) % prime
    return coefficients[:len(divisor) - 1]


def _irreducible_polynomial(prime, exponent):
    if exponent == 1:
        return [0, 1]
    possible_factors = [_digits(code, degree, prime) + [1]
                        for degree in range(1, exponent // 2 + 1)
                        for code in range(prime**degree)]
    for code in range(1, prime**exponent):
        polynomial = _digits(code, exponent, prime) + [1]
        if polynomial[0] and all(any(_remainder(polynomial, factor, prime))
                                 for factor in possible_factors):
            return polynomial
    raise ValueError("No irreducible polynomial found")


def _field_tables(d, prime, exponent, modulus):
    if exponent == 1:
        elements = np.arange(d)
        return (np.add.outer(elements, elements) % prime,
                np.multiply.outer(elements, elements) % prime, elements)

    digits = [_digits(value, exponent, prime) for value in range(d)]
    addition = np.empty((d, d), dtype=int)
    multiplication = np.empty_like(addition)
    for x, left in enumerate(digits):
        for y, right in enumerate(digits):
            addition[x, y] = sum(((a + b) % prime) * prime**i
                                 for i, (a, b) in enumerate(zip(left, right)))
            product = np.convolve(left, right).tolist()
            coefficients = _remainder(product, modulus, prime)
            multiplication[x, y] = sum(coefficient * prime**i
                                       for i, coefficient in enumerate(coefficients))

    trace = np.zeros(d, dtype=int)
    power = np.arange(d)
    for _ in range(exponent):
        trace = addition[trace, power]
        frobenius = np.ones(d, dtype=int)
        for _ in range(prime):
            frobenius = multiplication[frobenius, power]
        power = frobenius
    if np.any(trace >= prime) or any(len(set(row)) != d for row in multiplication[1:]):
        raise ValueError("Finite-field validation failed")
    return addition, multiplication, trace


def make_mub(d):
    """Return the fixed complete family of d + 1 MUBs and field metadata."""
    prime, exponent = prime_power(d)
    modulus = _irreducible_polynomial(prime, exponent)
    addition, multiplication, trace = _field_tables(d, prime, exponent, modulus)
    coordinates = np.arange(d)
    bases = [np.eye(d, dtype=complex)]
    gaps = []
    for slope in range(d):
        rng = np.random.default_rng([739391, d, slope])
        # Each slope uses joint eigenvectors of a commuting family of shift-phase operators.
        for _ in range(5):
            hermitian = np.zeros((d, d), dtype=complex)
            for k in range(exponent):
                shift = prime**k
                frequency = multiplication[slope, shift]
                operator = np.zeros_like(hermitian)
                operator[addition[shift, coordinates], coordinates] = np.exp(
                    2j * np.pi * trace[multiplication[frequency]] / prime
                )
                coefficient = rng.normal() + 1j * rng.normal()
                hermitian += coefficient * operator + coefficient.conjugate() * operator.conj().T
            eigenvalues, vectors = eigh(hermitian, check_finite=False)
            gap = float(np.diff(eigenvalues).min())
            if gap > 1e-8:
                break
        else:
            raise FloatingPointError("MUB joint eigenspaces could not be resolved")

        pivots = vectors[np.argmax(abs(vectors), axis=0), coordinates]
        vectors *= np.conj(pivots / abs(pivots))[None, :]
        bases.append(vectors)
        gaps.append(gap)
    return np.asarray(bases), {
        "p": prime, "power": exponent, "irreducible_polynomial": modulus,
        "min_joint_gap": min(gaps),
    }


def validate_mub(bases):
    """Check the orthonormality of each basis and all pairwise overlaps."""
    bases = np.asarray(bases)
    if (bases.ndim != 3 or bases.shape[0] == 0
            or bases.shape[1] < 2 or bases.shape[1] != bases.shape[2]):
        raise ValueError("Expected an array of square basis matrices")
    if not np.isfinite(bases).all():
        raise ValueError("Basis matrices must be finite")

    count, dimension, _ = bases.shape
    identity = np.eye(dimension)
    orthogonality = max(float(np.max(abs(basis.conj().T @ basis - identity)))
                        for basis in bases)
    unbiasedness = 0.0
    for i, basis in enumerate(bases[:-1]):
        for j in range(i + 1, count, 8):
            others = np.concatenate(list(bases[j:j + 8]), axis=1)
            error = float(np.max(abs(abs(basis.conj().T @ others)**2 - 1 / dimension)))
            unbiasedness = max(unbiasedness, error)
    if orthogonality > 2e-9 or unbiasedness > 2e-8:
        raise FloatingPointError(f"MUB validation failed ({orthogonality=}, {unbiasedness=})")
    return {
        "orthogonality_error": orthogonality,
        "unbiasedness_error": unbiasedness,
        "pairs": count * (count - 1) // 2,
    }


def anisotropy_exact(d):
    """Return the exact Haar-state mean anisotropy of a complete MUB."""
    return (1 - d * d / (d + 1) * np.log1p(1 / (d - 1))) / 4
