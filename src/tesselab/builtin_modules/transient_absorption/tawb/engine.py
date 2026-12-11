"""TA Workbench's own target-analysis engine.

Model: populations c_i(t) from a first-order rate scheme (any arrows, including back-reactions), excited by a
Gaussian pump (IRF), so each population is a sum of exponentials convolved with the IRF (exact, via the
eigen-decomposition of the rate matrix). The data are fitted as D(t, λ) = Σ c_i(t − t0(λ)) · S_i(λ) where the
species spectra S_i are solved exactly for every trial set of rates (variable projection).

Beyond KiMoPack's standard fit it supports:
  * spectral constraints (a species spectrum forced to zero, or two spectra forced equal, in a wavelength range),
  * point weights (down-weighting the time-zero region, noisy wavelengths, or a custom weight map),
  * refinement of the residual chirp inside the fit (t0 varies smoothly with wavelength),
  * separate coherent-artifact terms (IRF and its derivatives, each with a free spectrum).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .analysis import FWHM_TO_SIGMA, conv_exp
from .kimopack_bridge import Mechanism
from .propagate import populations as _propagate
from . import cancel


@dataclass
class TargetSettings:
    mechanism: Mechanism
    fwhm: float = 0.2
    fit_irf: bool = True
    t0: float = 0.0
    fit_t0: bool = True
    t_start: float = -np.inf
    t_end: float = np.inf
    artifact: bool = True
    chirp_refine: bool = False
    weight_mode: str = "none"          # "none", "uniform", "gaussian": down-weight the time-zero region
    weight_width: float = 0.3          # ps
    noise_weight: bool = False         # weight each wavelength by 1/noise²
    custom_weights: np.ndarray | None = None
    constraints: list = field(default_factory=list)   # {"type": "zero"|"equal", "a": i, "b": j, "lo": λ, "hi": λ}


@dataclass
class TargetResult:
    settings: TargetSettings
    names: list
    SAS: np.ndarray            # (n_states, nw)
    CA: np.ndarray | None      # (3, nw)
    conc: np.ndarray           # (nt, n_states) at the central wavelength's time zero
    F: np.ndarray              # fitted matrix (nt, nw)
    Res: np.ndarray
    rows: np.ndarray
    params: dict
    rates: list                # (label, k [1/ps], tau [ps], relative uncertainty or nan)
    lifetimes: list            # (state, lifetime ps, relative uncertainty)
    branching: list            # (from, to, fraction)
    fwhm: float
    t0: float
    chirp: tuple               # (d1, d2) residual chirp in ps per (100 units), per (100 units)²
    rms: float
    corr: float                # noise-correlation factor used to enlarge uncertainties
    notes: list
    preview: bool = False
    converged: bool = True


def _rate_matrix(m: Mechanism, ks):
    n = len(m.states)
    K = np.zeros((n, n))
    for q, t in enumerate(m.transitions):
        K[t["from"], t["from"]] -= ks[q]
        if t["to"] >= 0:
            K[t["to"], t["from"]] += ks[q]
    return K


def populations(m: Mechanism, ks, tt, sigma):
    """c_i at times tt (any shape, already shifted by t0). Returns array (n_states, *tt.shape).
    Exact for any first-order scheme (cycles, back-reactions, repeated rates); see propagate.py."""
    p0 = np.asarray(m.initial, float)
    p0 = p0 / max(p0.sum(), 1e-30)
    return _propagate(_rate_matrix(m, ks), p0, tt, sigma)


def _artifact(tt, sigma):
    x = tt / max(sigma, 1e-6)
    g = np.exp(-0.5 * x * x)
    return [g, -x * g / 0.6065, (x * x - 1) * g]


class Problem:
    def __init__(self, t, w, D, st: TargetSettings, noise=None, mask=None):
        self.st = st
        m = st.mechanism
        m.validate()
        self.m = m
        self.rows = np.where((t >= st.t_start) & (t <= st.t_end))[0]
        if self.rows.size < len(m.transitions) + 5:
            raise ValueError("Too few delays inside the fit range.")
        self.t, self.w, self.D = t, w, D
        self.tr, self.Dr = t[self.rows], D[self.rows]
        self.wc = float(np.mean(w))
        self.x = (w - self.wc) / 100.0
        nw = w.size
        # weights
        W = np.ones((t.size, nw))
        if st.custom_weights is not None and np.shape(st.custom_weights) == (t.size, nw):
            W = W * np.clip(np.asarray(st.custom_weights, float), 0, None)
        if st.noise_weight and noise is not None:
            nz = np.asarray(noise, float)
            nz = np.where(nz > 0, nz, np.median(nz[nz > 0]) if np.any(nz > 0) else 1.0)
            W = W * (np.median(nz) / nz)[None, :] ** 2
        if mask is not None:
            W = W * np.asarray(mask, float)       # missing cells get zero weight
        # an objective needs measured observations: refuse to fit nothing, and leave out wavelengths that have
        # too few measured delays to determine their spectra
        Wr = W[self.rows] > 0
        if not Wr.any():
            raise ValueError("No measured observations inside the fit range: there is nothing to fit.")
        self.setup_notes = []
        n_species = len(st.mechanism.states) + (3 if st.artifact else 0)
        sparse = Wr.sum(0) <= n_species
        if sparse.any():
            W[:, sparse] = 0.0
            self.setup_notes.append(f"{int(sparse.sum())} wavelength(s) have too few measured delays to determine their "
                                    "spectra and were left out of the fit.")
        if not (W[self.rows] > 0).any():
            raise ValueError("No wavelength has enough measured delays to determine its spectrum.")
        self.W_static = W
        # constraints → per-wavelength transformation from free amplitudes to species amplitudes
        n = len(m.states)
        self.n_states = n
        self.nc = n + (3 if st.artifact else 0)
        pats = {}
        self.col_pattern = np.zeros(nw, int)
        keys = []
        for j in range(nw):
            zero, ties = set(), []
            for c in st.constraints:
                lo, hi = sorted((c["lo"], c["hi"]))
                if lo <= w[j] <= hi:
                    if c["type"] == "zero":
                        zero.add(c["a"])
                    elif c["type"] == "equal" and c["a"] != c["b"]:
                        ties.append((c["a"], c["b"]))
            key = (tuple(sorted(zero)), tuple(sorted(ties)))
            if key not in pats:
                pats[key] = len(keys)
                keys.append(key)
            self.col_pattern[j] = pats[key]
        self.T = []
        for zero, ties in keys:
            parent = list(range(self.nc))

            def find(a):
                while parent[a] != a:
                    a = parent[a]
                return a
            for a, b in ties:
                parent[find(b)] = find(a)
            groups = {}
            for i in range(self.nc):
                groups.setdefault(find(i), []).append(i)
            # a zero constraint applies to everything tied to it: "A = 0" and "A = B" means B = 0 too
            groups = {g: mem for g, mem in groups.items() if not any(i in zero for i in mem)}
            T = np.zeros((self.nc, len(groups)))
            for g, members in enumerate(groups.values()):
                for i in members:
                    T[i, g] = 1.0
            self.T.append(T)
        # parameters
        self.names, x0 = [], []
        for q, tr in enumerate(m.transitions):
            if not tr.get("fixed", False):
                self.names.append(("k", q))
                x0.append(np.log(1.0 / tr["tau"]))
        if st.fit_irf:
            self.names.append(("fwhm", 0))
            x0.append(np.log(st.fwhm))
        if st.fit_t0:
            self.names.append(("t0", 0))
            x0.append(st.t0)
        self.chirp_slots = []
        if st.chirp_refine:
            for q in (1, 2):
                self.chirp_slots.append(len(self.names))
                self.names.append(("d", q))
                x0.append(0.0)
        # Bounds keep every parameter physically meaningful and numerically safe. Without them an undetermined
        # rate (e.g. an unconstrained branching ratio) can be pushed until exp() overflows.
        pos = np.diff(np.unique(t))
        dt_min = float(pos[pos > 0].min()) if np.any(pos > 0) else 0.01
        span = float(max(t.max() - min(t.min(), 0.0), 1e-3))
        self.lnk_lo = float(np.log(1.0 / (1000.0 * span)))       # slowest: 1000× the measured window
        self.lnk_hi = float(np.log(min(10.0 / dt_min, 1e3)))       # fastest: 10× the finest delay step (≤ 1/fs)
        lo, hi = [], []
        for kind, _ in self.names:
            if kind == "k":
                lo.append(self.lnk_lo)
                hi.append(self.lnk_hi)
            elif kind == "fwhm":
                lo.append(np.log(0.005))
                hi.append(np.log(5.0))
            elif kind == "t0":
                lo.append(st.t0 - max(2.0, 10 * st.fwhm))
                hi.append(st.t0 + max(2.0, 10 * st.fwhm))
            else:
                lo.append(-5.0)
                hi.append(5.0)
        self.lo, self.hi = np.array(lo, float), np.array(hi, float)
        x0 = np.array(x0, float)
        if x0.size:
            eps = 1e-9 * (self.hi - self.lo + 1)
            x0 = np.clip(x0, self.lo + eps, self.hi - eps)
        self.x0 = x0

    def unpack(self, x):
        ks = np.array([1.0 / tr["tau"] for tr in self.m.transitions], float)
        fwhm, t0, d = self.st.fwhm, self.st.t0, [0.0, 0.0]
        for (kind, i), v in zip(self.names, x):
            if kind == "k":
                ks[i] = np.exp(np.clip(v, -60.0, 30.0))
            elif kind == "fwhm":
                fwhm = float(np.exp(np.clip(v, -15.0, 5.0)))
            elif kind == "t0":
                t0 = float(v)
            else:
                d[i - 1] = float(v)
        return ks, fwhm, t0, d

    def basis(self, x, times):
        ks, fwhm, t0, d = self.unpack(x)
        sigma = fwhm * FWHM_TO_SIGMA
        t0w = t0 + d[0] * self.x + d[1] * self.x ** 2
        tt = times[:, None] - t0w[None, :]
        P = populations(self.m, ks, tt, sigma)              # (n, nt, nw)
        cols = list(P)
        if self.st.artifact:
            cols += _artifact(tt, sigma)
        return np.stack(cols, axis=-1)                        # (nt, nw, nc)

    def weights(self, x, times, idx):
        W = self.W_static[idx]
        if self.st.weight_mode in ("uniform", "gaussian"):
            _, _, t0, d = self.unpack(x)
            t0w = t0 + d[0] * self.x + d[1] * self.x ** 2
            dt = times[:, None] - t0w[None, :]
            wd = max(self.st.weight_width, 1e-3)
            if self.st.weight_mode == "uniform":
                W = W * (np.abs(dt) > wd)
            else:
                W = W * (1 - np.exp(-0.5 * (dt / wd) ** 2))
        return W

    def solve_amplitudes(self, C, Y, W):
        """Weighted least squares per wavelength, honouring the constraints. C (nt, nw, nc), Y, W (nt, nw)."""
        nw = Y.shape[1]
        A = np.zeros((self.nc, nw))
        sw = np.sqrt(W)
        for p, T in enumerate(self.T):
            cols = np.where(self.col_pattern == p)[0]
            if cols.size == 0 or T.shape[1] == 0:
                continue
            Ce = np.einsum("tjc,cg->jtg", C[:, cols, :], T) * sw[:, cols].T[:, :, None]
            Ye = (Y[:, cols] * sw[:, cols]).T
            G = np.einsum("jtg,jth->jgh", Ce, Ce)
            b = np.einsum("jtg,jt->jg", Ce, Ye)
            tr = np.trace(G, axis1=1, axis2=2)[:, None, None] / max(T.shape[1], 1)
            G = G + 1e-10 * tr * np.eye(T.shape[1])[None] + 1e-300
            xg = np.linalg.solve(G, b[..., None])[..., 0]
            A[:, cols] = T @ xg.T
        return A

    def residual(self, x):
        cancel.check()
        bad = np.full(self.Dr.size, 1e3 * (float(np.abs(self.Dr).max()) or 1.0))
        try:
            with np.errstate(all="ignore"):
                C = self.basis(x, self.tr)
                if not np.all(np.isfinite(C)):
                    return bad          # a large but finite residual makes the optimiser back off
                W = self.weights(x, self.tr, self.rows)
                A = self.solve_amplitudes(C, self.Dr, W)
                F = np.einsum("tjc,cj->tj", C, A)
                r = ((self.Dr - F) * np.sqrt(W)).ravel()
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return bad
        return r if np.all(np.isfinite(r)) else bad


def _lag1(M, axis):
    a = np.take(M, range(1, M.shape[axis]), axis=axis)
    b = np.take(M, range(0, M.shape[axis] - 1), axis=axis)
    return float(np.clip((a * b).sum() / max((M ** 2).sum(), 1e-30), 0, 0.95))


def fit_target(t, w, D, st: TargetSettings, noise=None, preview=False, progress=None, mask=None) -> TargetResult:
    pb = Problem(t, w, D, st, noise, mask)
    x = pb.x0.copy()
    J = None
    status = {"ok": True, "message": "preview (no fitting)" if preview else ""}
    if not preview and x.size:
        free_all = np.ones(x.size, bool)

        def run(mask, x):
            if not mask.any():
                return x, None
            idx = np.where(mask)[0]

            def f(z):
                xx = x.copy()
                xx[idx] = z
                return pb.residual(xx)
            z0 = np.clip(x[idx], pb.lo[idx] + 1e-12, pb.hi[idx] - 1e-12)
            sol = least_squares(f, z0, bounds=(pb.lo[idx], pb.hi[idx]), x_scale="jac", method="trf", max_nfev=300,
                                xtol=1e-9, ftol=1e-10)
            if sol.status <= 0:
                sol2 = least_squares(f, sol.x, bounds=(pb.lo[idx], pb.hi[idx]), x_scale="jac", method="trf",
                                     max_nfev=1200, xtol=1e-9, ftol=1e-10)
                sol = sol2
            status["ok"] = bool(sol.success and sol.status > 0)
            status["message"] = str(sol.message)
            x = x.copy()
            x[idx] = sol.x
            return x, sol.jac
        if st.chirp_refine:
            # the manual-recommended order: rates first (chirp fixed), then chirp, then everything together
            no_chirp = free_all.copy()
            no_chirp[pb.chirp_slots] = False
            if progress:
                progress("Fitting rates with the chirp fixed")
            x, _ = run(no_chirp, x)
            only_chirp = np.zeros(x.size, bool)
            only_chirp[pb.chirp_slots] = True
            for i, (kind, _) in enumerate(pb.names):
                if kind == "t0":
                    only_chirp[i] = True
            if progress:
                progress("Refining the chirp with the rates fixed")
            x, _ = run(only_chirp, x)
        if progress:
            progress("Polishing all parameters together")
        x, J = run(free_all, x)
    # full-data result
    C = pb.basis(x, t)
    Wall = pb.weights(x, t, np.arange(t.size))
    Wfit = np.zeros_like(Wall)
    Wfit[pb.rows] = Wall[pb.rows]
    A = pb.solve_amplitudes(C, D, Wfit)
    F = np.einsum("tjc,cj->tj", C, A)
    Res = D - F
    rr = Res[pb.rows] * np.sqrt(Wall[pb.rows])
    used = Wall[pb.rows] > 0
    rss = float((rr ** 2).sum())
    N = int(used.sum())
    rms = float(np.sqrt((Res[pb.rows][used] ** 2).mean())) if N else np.nan
    used_cols = (Wall[pb.rows] > 0).any(0)
    n_free = len(pb.x0) + int(sum(pb.T[pb.col_pattern[j]].shape[1] for j in np.where(used_cols)[0]))
    if not np.isfinite(rms) or N <= n_free:
        status["ok"] = False
        status["message"] = "too few measured observations, or no finite residual"
    corr = (1 + _lag1(rr, 1)) / (1 - _lag1(rr, 1)) * (1 + _lag1(rr, 0)) / (1 - _lag1(rr, 0))
    ks, fwhm, t0, d = pb.unpack(x)
    # uncertainties in ln k (relative), enlarged for correlated noise
    rel = {}
    cov = None
    if J is not None and J.size:
        p_lin = sum(T.shape[1] for T in pb.T)
        dof = max(N - x.size - p_lin, 1)
        # Never use a pseudo-inverse here: it silently gives ZERO uncertainty along directions the data
        # don't determine. Floor the eigenvalues instead, so undetermined directions get huge uncertainties.
        H = J.T @ J
        ev, V = np.linalg.eigh(H)
        ev = np.maximum(ev, 1e-12 * max(ev.max(), 1e-300))
        cov = (V / ev) @ V.T * rss / dof * corr
        for i, (kind, q) in enumerate(pb.names):
            if kind == "k":
                rel[q] = float(np.sqrt(max(cov[i, i], 0)))
    m = st.mechanism
    labels = [f"{m.states[tr['from']]} → {'ground' if tr['to'] < 0 else m.states[tr['to']]}" for tr in m.transitions]
    rates = [(labels[q], float(ks[q]), float(1 / ks[q]) if ks[q] > 0 else np.inf, rel.get(q, np.nan))
             for q in range(len(ks))]
    tot = np.zeros(len(m.states))
    for q, tr in enumerate(m.transitions):
        tot[tr["from"]] += ks[q]
    life = []
    k_index = {q: i for i, (kind, q) in enumerate(pb.names) if kind == "k"}
    notes = []
    for i, s in enumerate(m.states):
        outs = [q for q, tr in enumerate(m.transitions) if tr["from"] == i]
        err = np.nan
        if cov is not None and outs and all(q in k_index for q in outs) and tot[i] > 0:
            g = np.zeros(x.size)
            for q in outs:
                g[k_index[q]] = ks[q] / tot[i]
            err = float(np.sqrt(max(g @ cov @ g, 0)))
        life.append((s, float(1 / tot[i]) if tot[i] > 0 else np.inf, err))
        if len(outs) >= 2 and cov is not None and all(q in rel for q in outs):
            ch = max(rel[q] for q in outs)
            if ch > 0.3 and np.isfinite(err) and err < 0.3:
                to = " and ".join(labels[q].split(" → ")[1] for q in outs)
                notes.append(f"The data fix how fast {s} decays overall ({1 / tot[i]:.3g} ps, ±{100 * err:.0f} %) but not how the "
                             f"decay splits between {to}: a different split is compensated by rescaling the downstream spectra. "
                             "To settle it, tie the spectra to a feature they must share with the same size, for example: set "
                             "the spectra equal in a region where only the ground-state bleach contributes; or fix a known "
                             "quantum yield (hold the time constants of the channels in a fixed ratio).")
    for i, (kind, q) in enumerate(pb.names):
        if kind == "k" and (x[i] <= pb.lo[i] + 1e-3 or x[i] >= pb.hi[i] - 1e-3):
            rel[q] = np.inf      # at a limit: the data don't pin it down
    window = float(t.max() - t0)
    for q in range(len(ks)):
        if q in rel and ks[q] > 0 and 1 / ks[q] > 100 * window and len([tr for tr in m.transitions if tr["from"] == m.transitions[q]["from"]]) > 1:
            notes.append(f"The arrow {labels[q]} was driven to an extremely slow time constant: either the data don’t need it, "
                         "or its share can’t be determined (see the other notes).")
    for q, e in rel.items():
        if e > 0.5 and not any(labels[q].split(" → ")[0] + " decays overall" in n for n in notes):
            notes.append(f"The time constant of {labels[q]} is poorly determined (uncertainty above 50 %).")
    branching = []
    for q, tr in enumerate(m.transitions):
        i = tr["from"]
        if tot[i] > 0:
            branching.append((m.states[i], "ground" if tr["to"] < 0 else m.states[tr["to"]], float(ks[q] / tot[i])))
    notes[:0] = list(getattr(pb, "setup_notes", []))
    if not status["ok"]:
        notes.insert(0, f"The optimiser did not converge ({status['message']}); these parameters are not a completed fit.")
    jc = int(np.argmin(np.abs(pb.x)))
    conc = C[:, jc, :pb.n_states]
    params = {f"k{q}": float(ks[q]) for q in range(len(ks))}
    params.update(fwhm=fwhm, t0=t0, d1=d[0], d2=d[1])
    return TargetResult(st, list(m.states), A[:pb.n_states], A[pb.n_states:] if st.artifact else None, conc, F, Res,
                        pb.rows, params, rates, life, branching, fwhm, t0, (d[0], d[1]), rms, float(corr), notes, preview,
                        status["ok"])
