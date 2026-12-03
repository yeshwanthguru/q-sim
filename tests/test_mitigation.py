import numpy as np
from quantum_poc.mitigation import prob_vector, readout_mitigate, richardson_zero


def _apply_readout(v, n, p):
    m = np.array([[1 - p, p], [p, 1 - p]])
    for q in range(n):
        t = v.reshape(2 ** (n - q - 1), 2, 2 ** q)
        v = np.stack([m[0, 0] * t[:, 0] + m[0, 1] * t[:, 1],
                      m[1, 0] * t[:, 0] + m[1, 1] * t[:, 1]], axis=1).reshape(-1)
    return v


def test_prob_vector_normalised_and_indexed():
    v = prob_vector({"101": 3, "000": 1}, 3)
    assert abs(v.sum() - 1) < 1e-12 and v[0b101] == 0.75 and v[0] == 0.25


def test_readout_mitigation_inverts_confusion():
    rng = np.random.default_rng(0)
    n, p = 4, 0.05
    true = rng.random(2 ** n)
    true /= true.sum()
    assert np.allclose(readout_mitigate(_apply_readout(true, n, p), n, p), true)


def test_richardson_recovers_polynomial_intercept():
    f = lambda x: 1.5 - 0.4 * x + 0.05 * x ** 2
    assert abs(richardson_zero([f(1), f(2), f(3)]) - 1.5) < 1e-9
    assert abs(richardson_zero([f(1), f(2)]) - (2 * f(1) - f(2))) < 1e-9
