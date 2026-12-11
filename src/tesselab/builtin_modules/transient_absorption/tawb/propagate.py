"""Populations of a first-order kinetic scheme dP/dt = K·P + p0·g(t), excited by a Gaussian pump g of std sigma.

Self-contained (numpy + scipy only): the same source is embedded in exported KiMoPack notebooks, so the
in-app fit, the KiMoPack bridge and the notebook all use identical mathematics.

Two exact routes:
  * Well-conditioned eigenvectors (distinct rates, including cyclic and reversible schemes with complex
    eigenvalues): P(t) = V · diag(conv_exp(t, −λ_m)) · V⁻¹ · p0, in complex arithmetic. conv_exp is the
    Gaussian-convolved exponential written with the scaled complementary error function, stable for any rate.
  * Ill-conditioned or defective rate matrices (repeated or nearly repeated rates): the matrix exponential is
    integrated against the Gaussian by composite Simpson quadrature around time zero, and propagated exactly
    with expm(K·Δt) afterwards (once the pump is over, the populations evolve freely).
No perturbation of the physical rates is made.
"""

# The code below is kept as text and executed here, so the very same text can be embedded in exported KiMoPack
# models and notebooks without needing the .py source file (packaged programs often contain only bytecode).
SOURCE = r'''
import numpy as np
from scipy.linalg import expm
from scipy.special import erfcx


def conv_exp_complex(tau, k, sigma):
    """exp(−k·tau)·step(tau) convolved with a unit-area Gaussian (std sigma); complex k with Re k ≥ 0."""
    tau = np.asarray(tau, float)
    k = complex(max(np.real(k), 0.0), np.imag(k))
    if sigma <= 1e-12:
        out = np.zeros(tau.shape, complex)
        pos = tau >= 0
        out[pos] = np.exp(-k * tau[pos])
        return out
    z = (k * sigma * sigma - tau) / (np.sqrt(2.0) * sigma)
    g = np.exp(-tau * tau / (2.0 * sigma * sigma))
    out = np.empty(tau.shape, complex)
    pos = np.real(z) >= 0
    out[pos] = 0.5 * g[pos] * erfcx(z[pos])
    neg = ~pos
    a = 0.5 * k * k * sigma * sigma - k * tau[neg]            # Re(a) ≤ 0 here, so no overflow
    out[neg] = np.exp(a) - 0.5 * g[neg] * erfcx(-z[neg])
    return out


def _expm_batch(K, dts):
    dts = np.asarray(dts, float)
    try:
        return expm(K[None, :, :] * dts[:, None, None])
    except Exception:  # noqa: BLE001  (older SciPy without batched expm)
        return np.array([expm(K * d) for d in dts])


def _numerical(K, p0, tau, sigma):
    n = p0.size
    out = np.zeros((n, tau.size))
    rho = max(float(np.max(np.abs(np.diag(K)))), 1e-12)
    if sigma <= 1e-12:
        pos = tau >= 0
        if pos.any():
            u, inv = np.unique(tau[pos], return_inverse=True)
            out[:, pos] = (_expm_batch(K, u) @ p0)[inv].T
        return out
    lo, hi = -8.0 * sigma, 8.0 * sigma
    h = min(sigma / 20.0, 0.05 / rho)
    N = int(np.ceil((hi - lo + 8.0 * sigma) / h))
    N += N % 2                                                  # Simpson needs an even number of intervals
    N = min(N, 200000)
    U = 16.0 * sigma                                            # u range needed for tau ≤ 8σ
    h = U / N
    E = expm(K * h)
    Pu = np.empty((N + 1, n))
    Pu[0] = p0
    for j in range(N):
        Pu[j + 1] = E @ Pu[j]
    w = np.ones(N + 1)
    w[1:-1:2], w[2:-1:2] = 4.0, 2.0
    w *= h / 3.0
    u = np.arange(N + 1) * h

    def at(taus):
        G = np.exp(-0.5 * ((taus[:, None] - u[None, :]) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
        return (G * w[None, :]) @ Pu                            # (len(taus), n)
    mid = (tau > lo) & (tau <= hi)
    if mid.any():
        out[:, mid] = at(tau[mid]).T
    late = tau > hi
    if late.any():
        p_hi = at(np.array([hi]))[0]
        uu, inv = np.unique(tau[late] - hi, return_inverse=True)
        out[:, late] = (_expm_batch(K, uu) @ p_hi)[inv].T
    return out


def populations(K, p0, tau, sigma, cond_max=1e7):
    """Populations (n_states, *tau.shape) for rate matrix K (columns: from-state), initial excitation p0,
    times tau = t − t0, Gaussian IRF std sigma."""
    K = np.asarray(K, float)
    p0 = np.asarray(p0, float)
    tau = np.asarray(tau, float)
    flat = tau.ravel()
    lam, V = np.linalg.eig(K)
    try:
        cond = np.linalg.cond(V)
    except np.linalg.LinAlgError:
        cond = np.inf
    if np.isfinite(cond) and cond < cond_max:
        coef = np.linalg.solve(V, p0.astype(complex))
        acc = np.zeros((p0.size, flat.size), complex)
        for m in range(p0.size):
            acc += np.outer(V[:, m] * coef[m], conv_exp_complex(flat, -lam[m], sigma))
        P = acc.real
    else:
        P = _numerical(K, p0, flat, sigma)
    return P.reshape((p0.size,) + tau.shape)
'''

exec(compile(SOURCE, __name__, "exec"), globals())
