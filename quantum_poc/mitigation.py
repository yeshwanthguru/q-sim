"""Error-mitigation helpers: readout-error inversion and zero-noise extrapolation (Richardson)."""
import numpy as np


def prob_vector(counts, n):
    """Counts dict (bitstring -> count) to a probability vector indexed by int(bitstring, 2)."""
    v = np.zeros(2 ** n)
    for k, c in counts.items():
        v[int(k, 2)] = c
    return v / v.sum()


def readout_mitigate(v, n, p):
    """Apply the inverse of the symmetric confusion matrix [[1-p, p], [p, 1-p]] on every qubit.
    Returns a quasi-probability vector (entries may be slightly negative; it sums to 1)."""
    inv = np.linalg.inv(np.array([[1 - p, p], [p, 1 - p]]))
    for q in range(n):
        t = v.reshape(2 ** (n - q - 1), 2, 2 ** q)
        v = np.stack([inv[0, 0] * t[:, 0] + inv[0, 1] * t[:, 1],
                      inv[1, 0] * t[:, 0] + inv[1, 1] * t[:, 1]], axis=1).reshape(-1)
    return v


def richardson_zero(values):
    """Extrapolate to zero noise from values measured at noise scales 1, 2, ..., len(values)."""
    xs = np.arange(1, len(values) + 1, dtype=float)
    coeffs = np.polyfit(xs, np.asarray(values, float), len(values) - 1)
    return float(np.polyval(coeffs, 0.0))
