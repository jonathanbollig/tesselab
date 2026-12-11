"""Kinetic modelling: exponentials convolved with a Gaussian IRF, sequential/parallel schemes,
variable-projection global fitting, SVD, and lifetime density analysis (LDA)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.special import erfcx, erfc

from . import cancel

FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


# ------------------------------------------------------------------ model functions
def conv_exp(tau: np.ndarray, k: float, sigma: float) -> np.ndarray:
    """exp(-k t)·step(t) convolved with a unit-area Gaussian of std sigma, evaluated at tau = t - t0.
    Numerically stable for any k ≥ 0 via the scaled complementary error function."""
    tau = np.asarray(tau, float)
    if sigma <= 1e-9:
        return np.where(tau >= 0, np.exp(-k * np.clip(tau, 0, None)), 0.0)
    z = (k * sigma * sigma - tau) / (np.sqrt(2.0) * sigma)
    out = np.empty_like(tau)
    pos = z >= 0
    out[pos] = 0.5 * np.exp(-tau[pos] ** 2 / (2 * sigma * sigma)) * erfcx(z[pos])
    neg = ~pos
    out[neg] = 0.5 * np.exp(0.5 * k * k * sigma * sigma - k * tau[neg]) * erfc(z[neg])
    return out


def kinetic_basis(t, rates, t0, sigma, sequential):
    """Columns: time profiles of each component. Sequential A→B→C… uses the Bateman solution."""
    r = np.array(rates, float)
    E = np.column_stack([conv_exp(t - t0, k, sigma) for k in r])
    if not sequential:
        return E
    if not rates_distinct(r) or bateman_amplification(r) > BATEMAN_LIMIT:
        # repeated or nearly repeated rates: the Bateman sum divides by tiny differences and its large terms cancel
        # catastrophically; use the general propagator (exact matrix exponential) instead
        from .propagate import populations
        n = len(r)
        K = np.zeros((n, n))
        for i in range(n):
            K[i, i] = -r[i]
            if i + 1 < n:
                K[i + 1, i] = r[i]
        p0 = np.zeros(n)
        p0[0] = 1.0
        return populations(K, p0, np.asarray(t, float) - t0, sigma).T
    C = np.zeros_like(E)
    for i in range(len(r)):
        pre = np.prod(r[:i]) if i else 1.0
        for j in range(i + 1):
            den = np.prod([r[q] - r[j] for q in range(i + 1) if q != j])
            C[:, i] += pre / den * E[:, j]
    return C


def artifact_basis(t, t0, sigma):
    """Coherent-artifact columns: the IRF Gaussian and its first two derivatives."""
    x = (t - t0) / max(sigma, 1e-6)
    g = np.exp(-0.5 * x * x)
    cols = [g, -x * g, (x * x - 1) * g]
    return np.column_stack([c / (np.abs(c).max() or 1) for c in cols])


def rates_distinct(rates, rel=1e-6):
    r = np.asarray(rates, float)
    for i in range(r.size):
        for j in range(i):
            if abs(r[i] - r[j]) <= rel * max(abs(r[i]), abs(r[j]), 1e-300):
                return False
    return True


BATEMAN_LIMIT = 1e6     # largest Bateman coefficient allowed: rounding error ≈ 1e-16 × this, i.e. ≤ 1e-10


def _bateman(r):
    n = len(r)
    M = np.zeros((n, n))
    for i in range(n):
        pre = np.prod(r[:i]) if i else 1.0
        for j in range(i + 1):
            den = np.prod([r[q] - r[j] for q in range(i + 1) if q != j])
            M[j, i] = pre / den
    return M


def bateman_amplification(rates):
    """Size of the largest Bateman coefficient (relative to the profiles it combines). Rounding errors in the
    sequential formula grow in proportion: with lifetimes within 0.1 % of each other it reaches ~1e9."""
    r = np.asarray(rates, float)
    if not rates_distinct(r):
        return np.inf
    with np.errstate(all="ignore"):
        M = _bateman(r)
    v = float(np.nanmax(np.abs(M))) if M.size else 0.0
    return v if np.isfinite(v) else np.inf


def seq_to_par_matrix(rates):
    """Matrix M with C_seq = C_par @ M (so DAS = M @ EADS). Undefined when two rates are identical: a
    sequential chain then contains t·exp(−kt) terms that no combination of plain exponentials can represent."""
    r = np.array(rates, float)
    if not rates_distinct(r):
        raise ValueError("Decay-associated spectra (DAS) are undefined when two lifetimes are identical; "
                         "use the sequential (EADS) or a target model.")
    if bateman_amplification(r) > BATEMAN_LIMIT:
        raise ValueError("Two lifetimes are so close that decay-associated spectra (DAS) can’t be computed reliably "
                         "(they would be huge, nearly cancelling spectra); use the sequential (EADS) or a target model.")
    return _bateman(r)


# ------------------------------------------------------------------ SVD
@dataclass
class SVDResult:
    U: np.ndarray
    s: np.ndarray
    Vt: np.ndarray
    noise: float
    floor: float           # Marchenko–Pastur edge for pure noise of this size
    labels: list = field(default_factory=list)   # per component: 'signal' | 'early-time' | 'noise'
    acU: np.ndarray = None
    acV: np.ndarray = None
    early: np.ndarray = None


def _lag1(v):
    v = v - v.mean()
    d = np.dot(v, v)
    return float(np.dot(v[1:], v[:-1]) / d) if d > 0 else 0.0


def svd_analysis(t, D, noise, early_window=1.0, kmax=12) -> SVDResult:
    U, s, Vt = np.linalg.svd(D, full_matrices=False)
    k = min(kmax, s.size)
    U, s, Vt = U[:, :k], s[:k], Vt[:k]
    for c in range(k):  # sign convention
        j = np.argmax(np.abs(Vt[c]))
        if Vt[c, j] < 0:
            U[:, c] *= -1
            Vt[c] *= -1
    floor = noise * (np.sqrt(D.shape[0]) + np.sqrt(D.shape[1]))
    # Real noise is correlated across wavelengths (white-light fluctuations), which lifts the floor.
    # The block before time zero contains only noise, so its largest singular value (scaled to the
    # full number of delays) is an empirical floor that includes those correlations.
    pre = D[t < -0.3]
    if pre.shape[0] >= 5:
        sp = np.linalg.svd(pre, compute_uv=False)
        floor = max(floor, float(sp[0] * np.sqrt(D.shape[0] / pre.shape[0])))
    acU = np.array([_lag1(U[:, c]) for c in range(k)])
    acV = np.array([_lag1(Vt[c]) for c in range(k)])
    near = np.abs(t) <= early_window
    early = np.array([float((U[near, c] ** 2).sum() / max((U[:, c] ** 2).sum(), 1e-30)) for c in range(k)])
    labels = []
    for c in range(k):
        if s[c] < 1.15 * floor or acV[c] < 0.3:
            labels.append("noise")
        elif early[c] > 0.6 and c > 0:
            labels.append("early-time")
        else:
            labels.append("signal")
    return SVDResult(U, s, Vt, noise, floor, labels, acU, acV, early)


# ------------------------------------------------------------------ fitting
@dataclass
class FitSettings:
    taus: list
    sequential: bool = True
    offset: bool = False
    fwhm: float = 0.2
    fit_irf: bool = True
    t0: float = 0.0
    fit_t0: bool = True
    t_start: float = -np.inf
    t_end: float = np.inf
    artifact: bool = False
    fixed: list = None
    k_svd: int = 10
    robust_errors: bool = True         # spectrum-clustered (sandwich) uncertainties; see global_fit
    tau_min: float | None = None       # optional floor for lifetimes (ps), e.g. a fraction of the time resolution
    fwhm_max: float | None = None      # optional ceiling for the IRF FWHM (ps), e.g. from the steepest rise in the data
    fwhm_min: float | None = None      # optional floor (ps): a response narrower than the delay sampling is unmeasurable


@dataclass
class FitResult:
    settings: FitSettings
    tau: np.ndarray
    tau_err: np.ndarray
    fwhm: float
    fwhm_err: float
    t0: float
    t0_err: float
    rates: np.ndarray
    EADS: np.ndarray           # (ncomp, nw)
    DAS: np.ndarray            # (ncomp, nw)
    C_seq: np.ndarray          # (nt, ncomp)
    C_par: np.ndarray
    CA: np.ndarray | None      # artifact spectra (3, nw)
    F: np.ndarray
    Res: np.ndarray
    rss: float
    rms: float
    n_points: int
    n_params: int
    bic: float
    beyond_window: list
    at_bounds: list
    rows: np.ndarray
    nfev: int = 0
    converged: bool = True
    message: str = ""
    notes: list = field(default_factory=list)
    err_method: str = ""

    @property
    def success(self):
        return self.converged


def _bounds(t):
    span = max(t[-1] - max(t[0], 0), 1e-3)
    dtmin = np.min(np.diff(t)) if t.size > 1 else 0.01
    return np.log10(max(dtmin / 10, 1e-3)), np.log10(span * 1e3)


def sampling_floor(t, t0=0.0):
    """Narrowest time response these delays can measure: half the typical delay spacing within ±3 ps of time zero.
    A narrower response has no effect between the sampled delays, so its width (and time zero, and IRF-shaped
    artifact terms) have no gradient there and an optimiser started below it stops at once and reports convergence.
    None if too few delays lie around time zero (e.g. tail measurements)."""
    t = np.asarray(t, float)
    near = np.sort(t[(t > t0 - 3.0) & (t < t0 + 3.0)])
    if near.size < 3:
        return None
    dt = float(np.median(np.diff(near)))
    return 0.5 * dt if dt > 0 else None


def masked_lstsq(C, Y, V):
    """Per-wavelength least squares using only measured cells: C (nt, nc), Y and V (nt, nw). Returns A (nc, nw)."""
    W = V.astype(float)
    G = np.einsum("tc,tj,td->jcd", C, W, C)
    b = np.einsum("tc,tj->jc", C, W * np.where(V, Y, 0.0))
    tr = np.trace(G, axis1=1, axis2=2)[:, None, None] / max(C.shape[1], 1)
    G = G + 1e-12 * tr * np.eye(C.shape[1])[None] + 1e-300 * np.eye(C.shape[1])[None]
    return np.linalg.solve(G, b[..., None])[..., 0].T


def global_fit(t, w, D, st: FitSettings, svd: SVDResult | None = None, mask=None) -> FitResult:
    taus_in = np.asarray(st.taus, float)
    if (taus_in.ndim != 1 or not np.isfinite(taus_in).all() or np.any(taus_in <= 0)
            or (taus_in.size == 0 and not st.offset)):
        raise ValueError("Use positive finite lifetimes, or select a persistent component for a model without decays.")
    rows = np.where((t >= st.t_start) & (t <= st.t_end))[0]
    n = len(st.taus)
    if rows.size < n + 5:
        raise ValueError("Too few delays inside the fit range.")
    if not st.sequential and n > 1 and not rates_distinct(st.taus):
        raise ValueError("Two lifetimes are identical: in a parallel (DAS) model their spectra can’t be separated. "
                         "Remove one, or use a sequential or target model.")
    tr = t[rows]
    Dr = D[rows]
    Vr = None if mask is None else np.asarray(mask, bool)[rows]
    if Vr is not None and (Vr.shape != Dr.shape or not Vr.any()):
        raise ValueError("No measured observations or an inconsistent validity mask inside the fit range.")
    if not np.isfinite(Dr if Vr is None else Dr[Vr]).all():
        raise ValueError("Measured observations must be finite; mark missing cells with a validity mask.")
    masked = Vr is not None and not Vr.all()
    # reduced data: top SVD components of the fitted rows. With missing cells, columns that share the same pattern
    # of missing cells are grouped and each group is reduced on its own measured rows: still exact, still fast.
    groups = None
    if masked:
        pats, inv = np.unique(Vr.T, axis=0, return_inverse=True)
        inv = np.asarray(inv).ravel()
        if pats.shape[0] <= 40:
            groups = []
            for gi in range(pats.shape[0]):
                rg = pats[gi].astype(bool)
                cols = np.where(inv == gi)[0]
                if rg.sum() == 0:
                    continue
                Ug, sg, _ = np.linalg.svd(Dr[np.ix_(rg, cols)], full_matrices=False)
                kg = int(min(st.k_svd, sg.size))
                groups.append((rg, Ug[:, :kg] * sg[:kg]))
    U, s, Vt = np.linalg.svd(np.where(Vr, Dr, 0.0) if masked else Dr, full_matrices=False)
    k = int(min(st.k_svd, s.size))
    R = U[:, :k] * s[:k]
    fixed = st.fixed if st.fixed is not None and len(st.fixed) else [False] * n
    lo_tau, hi_tau = _bounds(t)
    if st.tau_min:
        lo_tau = max(lo_tau, float(np.log10(st.tau_min)))
    names, x0, lo, hi = [], [], [], []
    for i, tau in enumerate(st.taus):
        if not fixed[i]:
            names.append(("tau", i))
            x0.append(np.clip(np.log10(tau), lo_tau + 1e-6, hi_tau - 1e-6))
            lo.append(lo_tau)
            hi.append(hi_tau)
    if st.fit_irf:
        names.append(("fwhm", 0))
        f_hi = float(np.log10(st.fwhm_max)) if st.fwhm_max else 1.0
        # never start or search below what the delay sampling can measure (see sampling_floor)
        fmin = st.fwhm_min if st.fwhm_min else sampling_floor(t, st.t0)
        f_lo = float(np.log10(fmin)) if fmin else -2.5
        f_lo = min(f_lo, f_hi - 0.05)
        start = max(st.fwhm, 2 * fmin) if fmin else st.fwhm
        x0.append(float(np.clip(np.log10(max(start, 1e-3)), f_lo + 1e-6, f_hi - 1e-6)))
        lo.append(f_lo)
        hi.append(f_hi)
    if st.fit_t0:
        names.append(("t0", 0))
        x0.append(st.t0)
        lo.append(st.t0 - 3.0)
        hi.append(st.t0 + 3.0)

    def unpack(x):
        taus = np.array(st.taus, float)
        fwhm, t0 = st.fwhm, st.t0
        for (kind, i), v in zip(names, x):
            if kind == "tau":
                taus[i] = 10 ** v
            elif kind == "fwhm":
                fwhm = 10 ** v
            else:
                t0 = v
        return taus, fwhm, t0

    def design(x, tt):
        taus, fwhm, t0 = unpack(x)
        rates = list(1.0 / taus) + ([0.0] if st.offset else [])
        sig = fwhm * FWHM_TO_SIGMA
        C = kinetic_basis(tt, rates, t0, sig, st.sequential)
        if st.artifact:
            C = np.column_stack([C, artifact_basis(tt, t0, sig)])
        return C

    def resid(x):
        cancel.check()
        C = design(x, tr)
        if masked:                      # missing cells contribute nothing
            if groups is not None:
                out = []
                for rg, Rg in groups:
                    Cg = C[rg]
                    Ag, *_ = np.linalg.lstsq(Cg, Rg, rcond=None)
                    out.append((Rg - Cg @ Ag).ravel())
                return np.concatenate(out)
            A = masked_lstsq(C, Dr, Vr)
            return (np.where(Vr, Dr - C @ A, 0.0)).ravel()
        A, *_ = np.linalg.lstsq(C, R, rcond=None)
        return (R - C @ A).ravel()

    x0 = np.array(x0, float)
    nfev = 0
    if len(x0):
        sol = least_squares(resid, x0, bounds=(np.array(lo), np.array(hi)), x_scale="jac", max_nfev=400,
                            xtol=1e-10, ftol=1e-10)
        if sol.status <= 0 and not (np.array_equal(sol.x, x0) and sol.nfev <= 1):
            # budget exhausted while still improving: continue once from where it stopped
            sol2 = least_squares(resid, sol.x, bounds=(np.array(lo), np.array(hi)), x_scale="jac", max_nfev=1600,
                                 xtol=1e-10, ftol=1e-10)
            sol2.nfev += sol.nfev
            sol = sol2
        x, nfev = sol.x, sol.nfev
        converged, message = bool(sol.success and sol.status > 0), str(sol.message)
        J = sol.jac
    else:
        x, J = x0, None
        converged, message = True, "nothing to fit (all parameters fixed)"
    taus, fwhm, t0 = unpack(x)
    rates = np.array(list(1.0 / taus) + ([0.0] if st.offset else []))
    sig = fwhm * FWHM_TO_SIGMA
    ncomp = rates.size
    # full-data amplitudes
    Cr = design(x, tr)
    A = masked_lstsq(Cr, Dr, Vr) if masked else np.linalg.lstsq(Cr, Dr, rcond=None)[0]
    Call = design(x, t)
    F = Call @ A
    Res = D - F
    if mask is not None:
        Res = np.where(np.asarray(mask, bool), Res, 0.0)      # no residual where nothing was measured
    resr = Res[rows]
    rss = float((resr ** 2).sum())
    N = int(Vr.sum()) if masked else resr.size
    p = len(x) + Cr.shape[1] * D.shape[1]
    bic = N * np.log(max(rss / N, np.finfo(float).tiny)) + p * np.log(N)
    # parameter uncertainties (approximate, from the Jacobian of the reduced problem)
    err = {}
    if J is not None and J.size:
        dof = max(N - p, 1)
        s2 = rss / dof
        try:
            # no pseudo-inverse: it would report ZERO uncertainty along directions the data don't determine
            H = J.T @ J
            ev, V = np.linalg.eigh(H)
            ev = np.maximum(ev, 1e-12 * max(ev.max(), 1e-300))
            cov = (V / ev) @ V.T * s2
            for (kind, i), v, c in zip(names, x, np.diag(cov)):
                err[(kind, i)] = np.sqrt(max(c, 0))
        except np.linalg.LinAlgError:
            pass
    # Robust (cluster-sandwich) uncertainties. The formula above assumes independent noise in every cell; real
    # white-light noise is largely shared across each recorded spectrum, which makes it far too small (a coverage
    # study found 2–5× too small). Treating each spectrum as one noise cluster gives uncertainties that stay valid
    # whatever the noise looks like within a spectrum. The larger of the two estimates is reported.
    err_method = "independent-noise formula"
    if st.robust_errors and J is not None and J.size and len(x) and rows.size > 3:
        try:
            def full_resid(xx):
                Cx = design(xx, tr)
                Ab = masked_lstsq(Cx, Dr, Vr) if masked else np.linalg.lstsq(Cx, Dr, rcond=None)[0]
                Rm = Dr - Cx @ Ab
                return np.where(Vr, Rm, 0.0) if masked else Rm
            r0 = full_resid(x)
            Jf = []
            for kk in range(len(x)):
                dx = 1e-5 * (1.0 + abs(x[kk]))
                xs = x.copy()
                xs[kk] += dx if x[kk] + dx <= hi[kk] else -dx
                Jf.append((full_resid(xs) - r0) / (xs[kk] - x[kk]))
            Jf = np.stack(Jf, axis=-1)                                   # (rows, wavelengths, params)
            Hf = np.einsum("rwp,rwq->pq", Jf, Jf)
            evf, Vf = np.linalg.eigh(Hf)
            evf = np.maximum(evf, 1e-12 * max(evf.max(), 1e-300))
            Hinv = (Vf / evf) @ Vf.T
            gsc = np.einsum("rwp,rw->rp", Jf, r0)                       # each spectrum's contribution
            ncl = gsc.shape[0]
            meat = gsc.T @ gsc * ncl / max(ncl - 1, 1)
            # Slow drifts make neighbouring spectra share noise too. Measure that from the residuals (lag-1
            # correlation of the spectrum-averaged residual, delays in order) and, if present, widen the estimate
            # with a Newey–West (Bartlett) correction whose bandwidth follows Andrews' AR(1) rule.
            Vw = Vr if masked else np.ones(r0.shape, bool)
            rm = (r0 * Vw).sum(1) / np.maximum(Vw.sum(1), 1)
            rm = rm - rm.mean()
            den = float(rm @ rm)
            rho = float(rm[1:] @ rm[:-1] / den) if den > 0 else 0.0
            drift_L = 0
            if rho > 0.1 and ncl >= 12:
                rho = min(rho, 0.97)
                alpha = 4 * rho ** 2 / ((1 - rho) ** 2 * (1 + rho) ** 2)
                drift_L = int(min(np.ceil(1.1447 * (alpha * ncl) ** (1 / 3)), ncl // 3))
                for lag in range(1, drift_L + 1):
                    G = gsc[lag:].T @ gsc[:-lag]
                    meat = meat + (1 - lag / (drift_L + 1)) * (G + G.T)
            cov_cl = Hinv @ meat @ Hinv
            # Drift model: residual spectral patterns (e.g. a common offset or tilt) whose amplitude persists from one
            # delay to the next. For each persistent pattern v with amplitude series a_r (AR(1), correlation ρ),
            # the score covariance is Σ_rs ρ^|r−s| var(a) h_r h_sᵀ with h_r = J_rᵀ v. The rest stays spectrum-clustered.
            cov_dr = None
            try:
                rw = r0 * Vw
                Ur, Sr, Vtr = np.linalg.svd(rw, full_matrices=False)
                white = rw.copy()
                meat_dr = np.zeros((len(x), len(x)))
                idx = np.arange(ncl)
                found = []
                for kk in range(min(3, Sr.size)):
                    av = Ur[:, kk] * Sr[kk]
                    a0 = av - av.mean()
                    dd = float(a0 @ a0)
                    rk = float(a0[1:] @ a0[:-1] / dd) if dd > 0 else 0.0
                    if rk < 0.2:
                        continue
                    rk = min(rk + (1 + 3 * rk) / ncl, 0.97)      # Kendall's small-sample bias correction
                    hk = np.einsum("rwp,w->rp", Jf, Vtr[kk])
                    Rk = rk ** np.abs(idx[:, None] - idx[None, :])
                    meat_dr += (dd / ncl) * (hk.T @ Rk @ hk)
                    white = white - np.outer(av, Vtr[kk])
                    found.append(rk)
                if found:
                    gw = np.einsum("rwp,rw->rp", Jf, white)
                    meat_dr += gw.T @ gw * ncl / max(ncl - 1, 1)
                    cov_dr = Hinv @ meat_dr @ Hinv
                    drift_L = max(drift_L, 1)
                    rho = max(rho, max(found))
            except np.linalg.LinAlgError:
                cov_dr = None
            if cov_dr is not None:
                cov_cl = np.where(np.diag(cov_dr)[:, None] > np.diag(cov_cl)[:, None], cov_dr, cov_cl)
            for (kind, i), c in zip(names, np.diag(cov_cl)):
                e_cl = float(np.sqrt(max(c, 0)))
                if not np.isfinite(err.get((kind, i), np.nan)) or e_cl > err[(kind, i)]:
                    err[(kind, i)] = e_cl
                    err_method = ("robust to noise shared across each spectrum"
                                  + (f" and drifting between neighbouring delays (lag-1 correlation {rho:.2f})" if drift_L else ""))
        except (np.linalg.LinAlgError, ValueError):
            pass
    tau_err = np.array([taus[i] * np.log(10) * err.get(("tau", i), np.nan) for i in range(n)])
    fwhm_err = fwhm * np.log(10) * err.get(("fwhm", 0), np.nan)
    t0_err = err.get(("t0", 0), np.nan)
    kin = A[:ncomp]
    notes = []
    if st.sequential:
        EADS = kin
        C_seq = Call[:, :ncomp]
        C_par = kinetic_basis(t, rates, t0, sig, False)
        try:
            DAS = seq_to_par_matrix(rates) @ EADS
        except ValueError as e:
            DAS = np.full_like(EADS, np.nan)
            notes.append(str(e))
    else:
        DAS = kin
        C_par = Call[:, :ncomp]
        C_seq = kinetic_basis(t, rates, t0, sig, True)
        try:
            EADS = np.linalg.solve(seq_to_par_matrix(rates), DAS)
        except (ValueError, np.linalg.LinAlgError):
            EADS = np.full_like(DAS, np.nan)
            # the model's own spectra are the DAS (valid); only the optional EADS view is unavailable
            notes.append("The optional EADS transform is ill-conditioned and unavailable: two lifetimes are so close that "
                         "evolution-associated spectra can’t be computed reliably. The parallel fit and its primary DAS are "
                         "retained; whether such close lifetimes can really be told apart is a separate question (see the "
                         "uncertainties).")
    if not converged:
        notes.append(f"The optimiser did not converge ({message}); these parameters are not a completed fit.")
    CA = A[ncomp:] if st.artifact else None
    window = t[-1] - t0
    beyond = [i for i in range(n) if taus[i] > 3 * window]
    at_b = [i for i, (kind, j) in enumerate(names) if kind == "tau" and (x[i] <= lo_tau + 1e-3 or x[i] >= hi_tau - 1e-3)]
    at_b = [names[i][1] for i in at_b]
    return FitResult(st, taus, tau_err, fwhm, fwhm_err, t0, t0_err, rates, EADS, DAS, C_seq, C_par, CA, F, Res,
                     rss, float(np.sqrt(rss / N)), N, p, float(bic), beyond, at_b, rows, nfev, converged, message, notes,
                     err_method)


@dataclass
class TraceFit:
    w: float
    j: int
    tau: np.ndarray
    tau_err: np.ndarray
    amps: np.ndarray
    offset_amp: float | None
    fwhm: float
    t0: float
    curve: np.ndarray
    rms: float
    converged: bool = True
    message: str = ""


def trace_fit(t, y, j, w, st: FitSettings, valid=None) -> TraceFit:
    D = y[:, None]
    st2 = FitSettings(**{**st.__dict__, "sequential": False, "k_svd": 1})
    r = global_fit(t, np.array([w]), D, st2, mask=None if valid is None else np.asarray(valid, bool)[:, None])
    n = len(st.taus)
    amps = r.DAS[:n, 0]
    off = float(r.DAS[n, 0]) if st.offset else None
    # the optimiser's verdict travels with the result: a failed fit must never look like a completed one
    return TraceFit(w, j, r.tau, r.tau_err, amps, off, r.fwhm, r.t0, r.F[:, 0], r.rms, bool(r.converged), str(r.message))


# ------------------------------------------------------------------ lifetime density analysis
@dataclass
class LDAResult:
    taus: np.ndarray
    density: np.ndarray        # (ntau, nw) amplitude map on the spectral axis
    strength: np.ndarray       # norm over wavelengths per lifetime
    offset_strength: float
    peaks: list                # lifetimes at peaks of the strength curve
    alpha: float


def lifetime_density(t, D, t_from, n_tau=80, k=10):
    """Tikhonov-regularised fit of the decay with a dense grid of lifetimes (no IRF; uses t ≥ t_from).
    Regularisation strength is chosen by generalised cross-validation."""
    rows = t >= t_from
    tt = t[rows] - t_from
    Dr = D[rows]
    if tt.size < 8:
        raise ValueError("Too few delays after time zero for lifetime density analysis.")
    pos = tt[tt > 0]
    tau_min = max(pos.min() if pos.size else 0.05, 0.02)
    tau_max = max(tt[-1], tau_min * 10) * 3
    taus = np.logspace(np.log10(tau_min), np.log10(tau_max), n_tau)
    B = np.column_stack([np.exp(-tt[:, None] / taus[None, :]), np.ones(tt.size)])
    U, s, Vt = np.linalg.svd(Dr, full_matrices=False)
    kk = min(k, s.size)
    R = U[:, :kk] * s[:kk]
    Ub, sb, Vbt = np.linalg.svd(B, full_matrices=False)
    UtR = Ub.T @ R
    best = None
    for a in np.logspace(-6, 1, 50) * sb[0] ** 2:
        f = sb ** 2 / (sb ** 2 + a)
        fit = Ub @ (f[:, None] * UtR)
        rss = ((R - fit) ** 2).sum()
        g = tt.size * rss / (tt.size - f.sum()) ** 2
        if best is None or g < best[0]:
            best = (g, a)
    a = best[1] * 10.0   # a little smoother than GCV's optimum: fewer spurious ripples
    X = Vbt.T @ ((sb / (sb ** 2 + a))[:, None] * UtR)      # (ntau+1, kk)
    dens = X[:-1] @ Vt[:kk]                                  # back to wavelengths
    off = X[-1] @ Vt[:kk]
    # make the strength comparable per decade of lifetime
    strength = np.linalg.norm(dens, axis=1)
    off_s = float(np.linalg.norm(off))
    peaks = []
    thr = 0.2 * strength.max()
    for i in range(1, n_tau - 1):
        if strength[i] >= strength[i - 1] and strength[i] > strength[i + 1] and strength[i] > thr:
            peaks.append(float(taus[i]))
    if strength[0] > strength[1] and strength[0] > thr:
        peaks.insert(0, float(taus[0]))
    if strength[-1] > strength[-2] and strength[-1] > thr:
        peaks.append(float(taus[-1]))
    return LDAResult(taus, dens, strength, off_s, peaks, float(a))


# ------------------------------------------------------------------ series fit (several datasets together)
@dataclass
class SeriesItem:
    t: np.ndarray
    w: np.ndarray
    D: np.ndarray
    taus: list
    offset: bool
    artifact: bool
    t0: float = 0.0
    noise: float = 1.0
    k_svd: int = 8
    mask: np.ndarray | None = None
    fwhm_fixed: float | None = None    # hold this dataset's time resolution (when it isn't shared)
    t0_fixed: float | None = None      # hold this dataset's time zero (when it isn't shared)


@dataclass
class SeriesResult:
    fwhm: list                 # per dataset (identical when shared)
    fwhm_err: float            # uncertainty of the shared value (nan if not shared)
    t0: list
    taus: list                 # per dataset
    tau_err: list              # per dataset (relative-error arrays)
    shared_irf: bool
    shared_t0: bool
    shared_taus: bool
    cost: float
    converged: bool = True
    message: str = ""


def series_fit(items, shared_irf=True, shared_t0=False, shared_taus=False, fwhm0=0.5, fwhm_max=None, irf_fixed=None) -> SeriesResult:
    """Fit several datasets at once. Shared parameters (time resolution, optionally time zero and lifetimes) are
    common to all; the spectra are solved separately for each dataset. Each dataset's residual is divided by its
    own noise, so cleaner datasets carry more weight (maximum likelihood for Gaussian noise)."""
    if shared_taus:
        n0 = len(items[0].taus)
        if any(len(it.taus) != n0 or it.offset != items[0].offset for it in items):
            raise ValueError("Shared lifetimes need the same model (number of lifetimes and long-lived component) for every dataset.")
    reduced = []
    for it in items:
        if it.mask is not None and not np.asarray(it.mask).all():
            reduced.append(None)            # exact cell-by-cell fit for datasets with missing cells
            continue
        U, s, Vt = np.linalg.svd(it.D, full_matrices=False)
        k = int(min(it.k_svd, s.size))
        reduced.append(U[:, :k] * s[:k])
    lo_tau = min(_bounds(it.t)[0] for it in items)
    hi_tau = max(_bounds(it.t)[1] for it in items)
    names, x0, lo, hi = [], [], [], []
    f_hi = float(np.log10(fwhm_max)) if fwhm_max else 1.0

    def add(name, v, a, b):
        names.append(name)
        x0.append(float(np.clip(v, a + 1e-6, b - 1e-6)))
        lo.append(a)
        hi.append(b)
    # never start or search below what each dataset's delay sampling can measure (see sampling_floor)
    floors = [sampling_floor(it.t, it.t0) for it in items]
    if irf_fixed is not None:
        pass                                    # time resolution known (e.g. measured on a solvent scan)
    elif shared_irf:
        fl = max([f for f in floors if f] or [0.0])
        lo_ = min(float(np.log10(fl)) if fl else -2.5, f_hi - 0.05)
        add(("fwhm", -1), np.log10(max(fwhm0, 2 * fl)), lo_, f_hi)
    else:
        for i in range(len(items)):
            if items[i].fwhm_fixed is not None:
                continue
            fl = floors[i] or 0.0
            lo_ = min(float(np.log10(fl)) if fl else -2.5, f_hi - 0.05)
            add(("fwhm", i), np.log10(max(fwhm0, 2 * fl)), lo_, f_hi)
    if shared_t0:
        add(("t0", -1), float(np.mean([it.t0 for it in items])), min(it.t0 for it in items) - 3, max(it.t0 for it in items) + 3)
    else:
        for i, it in enumerate(items):
            if it.t0_fixed is None:
                add(("t0", i), it.t0, it.t0 - 3, it.t0 + 3)
    if shared_taus:
        for q, tau in enumerate(items[0].taus):
            add(("tau", -1, q), np.log10(tau), lo_tau, hi_tau)
    else:
        for i, it in enumerate(items):
            for q, tau in enumerate(it.taus):
                add(("tau", i, q), np.log10(tau), lo_tau, hi_tau)

    def unpack(x, i):
        fw = irf_fixed if irf_fixed is not None else items[i].fwhm_fixed
        t0 = items[i].t0_fixed
        taus = list(items[i].taus)
        for name, v in zip(names, x):
            if name[0] == "fwhm" and name[1] in (-1, i):
                fw = 10 ** v
            elif name[0] == "t0" and name[1] in (-1, i):
                t0 = v
            elif name[0] == "tau" and name[1] in (-1, i):
                taus[name[2]] = 10 ** v
        return fw, t0, taus

    def resid(x):
        cancel.check()
        out = []
        for i, it in enumerate(items):
            fw, t0, taus = unpack(x, i)
            rates = [1.0 / tt for tt in taus] + ([0.0] if it.offset else [])
            sig = fw * FWHM_TO_SIGMA
            C = kinetic_basis(it.t, rates, t0, sig, True)
            if it.artifact:
                C = np.column_stack([C, artifact_basis(it.t, t0, sig)])
            R = reduced[i]
            if R is None:
                V = np.asarray(it.mask, bool)
                A = masked_lstsq(C, it.D, V)
                r = (np.where(V, it.D - C @ A, 0.0) / max(it.noise, 1e-12)).ravel()
            else:
                A, *_ = np.linalg.lstsq(C, R, rcond=None)
                r = ((R - C @ A) / max(it.noise, 1e-12)).ravel()
            out.append(np.where(np.isfinite(r), r, 1e6))
        return np.concatenate(out)

    sol = least_squares(resid, np.array(x0), bounds=(np.array(lo), np.array(hi)), x_scale="jac", max_nfev=400,
                        xtol=1e-10, ftol=1e-10)
    if sol.status <= 0:
        sol = least_squares(resid, sol.x, bounds=(np.array(lo), np.array(hi)), x_scale="jac", max_nfev=1600,
                            xtol=1e-10, ftol=1e-10)
    if sol.status > 0:
        # one polishing restart from the solution: the result then depends far less on where the search started
        pol = least_squares(resid, sol.x, bounds=(np.array(lo), np.array(hi)), x_scale="jac", max_nfev=400,
                            xtol=1e-12, ftol=1e-12)
        if pol.status > 0 and pol.cost <= sol.cost:
            sol = pol
    x, J = sol.x, sol.jac
    H = J.T @ J
    ev, V = np.linalg.eigh(H)
    ev = np.maximum(ev, 1e-12 * max(ev.max(), 1e-300))
    dof = max(sol.fun.size - x.size, 1)
    cov = (V / ev) @ V.T * float(sol.fun @ sol.fun) / dof
    err = np.sqrt(np.clip(np.diag(cov), 0, None))
    fws, t0s, taus, terr = [], [], [], []
    for i in range(len(items)):
        fw, t0, tt = unpack(x, i)
        fws.append(float(fw))
        t0s.append(float(t0))
        taus.append(list(map(float, tt)))
        rel = np.full(len(tt), np.nan)
        for j, name in enumerate(names):
            if name[0] == "tau" and name[1] in (-1, i):
                rel[name[2]] = err[j] * np.log(10)
        terr.append(rel)
    fe = np.nan
    if shared_irf and irf_fixed is None:
        j = names.index(("fwhm", -1))
        fe = float(fws[0] * np.log(10) * err[j])
    ok = bool(sol.success and sol.status > 0 and np.isfinite(sol.cost))
    return SeriesResult(fws, fe, t0s, taus, terr, shared_irf, shared_t0, shared_taus, float(sol.cost), ok, str(sol.message))


# ------------------------------------------------------------------ time resolution from a solvent-only scan
@dataclass
class SolventIRF:
    fwhm: float
    fwhm_err: float
    t0: float
    chirp: tuple            # residual chirp (d1, d2) in ps per (100 units), per (100 units)²
    explained: float        # share of the signal near time zero described by the instrument response
    rms: float
    n_channels: int


def irf_from_solvent(t, w, D, fwhm0=0.3, fit_chirp=True):
    """A solvent-only scan contains only the instrument response (the coherent artifact). Fit it with the IRF
    Gaussian and its first two derivatives (free amplitude per wavelength), a common FWHM and time zero, and
    optionally a smooth residual chirp. The FWHM is then the setup's time resolution."""
    win = (t > -6 * max(fwhm0, 0.3)) & (t < 6 * max(fwhm0, 0.3))
    if win.sum() < 8:
        raise ValueError("Too few delays around time zero to measure the time resolution.")
    tt, Dw = t[win], D[win]
    strength = np.abs(Dw).max(0)
    pre = D[t < t[win].min()] if (t < t[win].min()).sum() >= 3 else Dw[:3]
    nz = float(np.median(pre.std(0))) if pre.shape[0] >= 3 else float(np.std(Dw) * 0.1)
    cols = np.where(strength > 5 * max(nz, 1e-12))[0]
    if cols.size < 3:
        raise ValueError("The solvent scan shows no clear signal at time zero; the time resolution can't be measured.")
    Dc, wc = Dw[:, cols], w[cols]
    x = (wc - wc.mean()) / 100.0

    def basis(p):
        fw, t0, d1, d2 = 10 ** p[0], p[1], p[2], p[3]
        s = fw * FWHM_TO_SIGMA
        z = (tt[:, None] - (t0 + d1 * x + d2 * x * x)[None, :]) / s
        g = np.exp(-0.5 * z * z)
        return np.stack([g, -z * g, (z * z - 1) * g], axis=-1)       # (nt, nw, 3)

    def resid(p):
        B = basis(p)
        G = np.einsum("tjc,tjd->jcd", B, B) + 1e-12 * np.eye(3)[None]
        b = np.einsum("tjc,tj->jc", B, Dc)
        A = np.linalg.solve(G, b[..., None])[..., 0]
        return (Dc - np.einsum("tjc,jc->tj", B, A)).ravel()
    p0 = np.array([np.log10(fwhm0), float(tt[np.argmax(np.abs(Dc).sum(1))]), 0.0, 0.0])
    lo = [np.log10(0.005), tt.min(), -5, -5]
    hi = [np.log10(20.0), tt.max(), 5, 5]
    if not fit_chirp:
        lo[2] = lo[3] = -1e-9
        hi[2] = hi[3] = 1e-9
    sol = least_squares(resid, p0, bounds=(lo, hi), x_scale="jac")
    J = sol.jac
    H = J.T @ J
    ev, V = np.linalg.eigh(H)
    ev = np.maximum(ev, 1e-12 * max(ev.max(), 1e-300))
    cov = (V / ev) @ V.T * float(sol.fun @ sol.fun) / max(sol.fun.size - 4, 1)
    fw = 10 ** sol.x[0]
    fe = float(fw * np.log(10) * np.sqrt(max(cov[0, 0], 0)))
    expl = 1 - float((sol.fun ** 2).sum() / max((Dc ** 2).sum(), 1e-30))
    return SolventIRF(float(fw), fe, float(sol.x[1]), (float(sol.x[2]), float(sol.x[3])), expl,
                      float(np.sqrt(np.mean(sol.fun ** 2))), int(cols.size))



# ------------------------------------------------------------------ multistart search
def multistart_fit(t, w, D, st: FitSettings, mask=None, progress=None):
    """Global fit from several QUALITATIVELY different starting configurations, not only scaled copies: the given
    values, ×0.5 and ×2, an even spread over the measured range, one lifetime far beyond the window (to find a
    long-tail solution if one exists), and the fastest lifetime much shorter. Fixed lifetimes are never changed.
    Returns the converged fit with the lowest misfit; every other DISTINCT converged solution is attached as
    `alternatives` (with its relative misfit and flags), so a lower misfit can never hide that the answer isn’t unique.
    Solutions with a lifetime at its limit are kept and flagged, never silently preferred or dropped."""
    taus0 = np.asarray(st.taus, float)
    fixed = np.array(list(st.fixed) if st.fixed else [False] * taus0.size, bool)
    free = np.where(~fixed)[0]
    tpos = t[t > st.t0]
    window = float(tpos.max() - st.t0) if tpos.size else float(np.ptp(t))
    dt = float(np.min(np.diff(np.unique(tpos)))) if tpos.size > 1 else 0.1
    starts = [("as given", taus0)]
    if free.size:
        for f in (0.5, 2.0):
            s = taus0.copy()
            s[free] *= f
            starts.append((f"×{f:g}", s))
        s = taus0.copy()
        s[free] = np.sort(np.geomspace(max(2 * dt, 0.05), max(window / 2, 4 * dt), free.size))
        starts.append(("spread over the range", s))
        s = taus0.copy()
        s[free[np.argmax(taus0[free])]] = 10 * window
        starts.append(("one very long lifetime", s))
        s = taus0.copy()
        s[free[np.argmin(taus0[free])]] = max(taus0[free].min() / 5, 2 * dt)
        starts.append(("fastest much shorter", s))
    fits = []
    for label, s in starts:
        if progress:
            progress(f"Global fit, start: {label}")
        try:
            r = global_fit(t, w, D, FitSettings(**{**st.__dict__, "taus": list(s)}), mask=mask)
        except ValueError:
            continue
        if r.converged and np.all(np.isfinite(r.tau)) and np.isfinite(r.rss):
            fits.append(r)
    if not fits:                                   # nothing converged: return the plain fit, with its failure flag
        return global_fit(t, w, D, st, mask=mask)
    fits.sort(key=lambda r: r.rss)
    best = fits[0]

    def key(r):
        return np.sort(np.asarray(r.tau, float)[~fixed])
    distinct = []
    for r in fits[1:]:
        k = key(r)
        if any(np.allclose(k, key(o), rtol=0.05) for o in [best] + distinct):
            continue
        distinct.append(r)
    best.alternatives = [{"tau": [float(x) for x in r.tau], "rss": float(r.rss),
                          "rss_rel": float(r.rss / best.rss - 1) if best.rss > 0 else 0.0,
                          "at_bounds": list(r.at_bounds or []), "beyond_window": list(r.beyond_window or [])}
                         for r in distinct]
    best.n_starts = len(starts)
    return best
