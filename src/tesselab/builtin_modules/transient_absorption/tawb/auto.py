"""Automatic analysis: suggest corrections, count real components, find starting lifetimes with
lifetime density analysis, fit candidate models, and choose one with the Bayesian information criterion
plus physical sanity checks. Produces a plain-language report."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import processing as P
from .analysis import FitSettings, global_fit, lifetime_density, svd_analysis
from .io import Dataset
from .calibration import chirp_status


def fmt(v, p=3):
    if v is None or not np.isfinite(v):
        return "–"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{float(f'{v:.{p}g}'):g}"


def fmt_time(ps):
    if ps >= 1000:
        return f"{fmt(ps / 1000)} ns"
    if ps < 1:
        return f"{fmt(ps * 1000)} fs"
    return f"{fmt(ps)} ps"


# ------------------------------------------------------------------ corrections
def propose_corrections(raw: Dataset, steps: list, ctx: dict, pump_nm=None):
    """Return (new_steps, notes). Only adds steps that are missing; never removes the user's own."""
    steps = [dict(s, params=dict(s["params"])) for s in steps]
    notes = []
    kinds = {s["type"] for s in steps if s.get("enabled", True)}
    if "background" not in kinds and raw.t[0] < -0.5:
        before = round(float(raw.t[0] * 0.3), 2)
        before = min(before, -0.3)
        steps.insert(P.insert_position(steps, "background"), P.make_step("background", before=before))
        notes.append(f"Added background subtraction using delays up to {fmt(before)} ps, where no pump-induced signal can exist yet.")
    # masks from the data before background subtraction
    try:
        pre = P.apply_pipeline(raw, steps, ctx, stop_before_type="background")
    except ValueError:
        pre = raw
    u = raw.spec_short
    skipped = []
    found = P.suggest_masks(pre, pump_nm, skipped)
    notes += skipped
    for lo, hi, why in found:
        if lo <= pre.w.min() and hi >= pre.w.max():
            continue
        masks = [s for s in steps if s["type"] == "mask"]
        hit = [s for s in masks if s["params"]["lo"] <= hi and lo <= s["params"]["hi"]]   # overlapping
        if hit:
            s = hit[0]
            a, b = s["params"]["lo"], s["params"]["hi"]
            if a <= lo + 1 and hi - 1 <= b:
                continue                       # already covered
            s["params"]["lo"], s["params"]["hi"] = round(min(a, lo), 1), round(max(b, hi), 1)
            if why not in (s["params"].get("reason") or ""):
                s["params"]["reason"] = ((s["params"].get("reason") or "") + "; " + why).strip("; ")
            notes.append(f"Widened the removed region to {fmt(s['params']['lo'])}–{fmt(s['params']['hi'])} {u}: {why}.")
            continue
        steps.insert(P.insert_position(steps, "mask"), P.make_step("mask", lo=round(lo, 1), hi=round(hi, 1), reason=why))
        notes.append(f"Removed {fmt(lo)}–{fmt(hi)} {u}: {why}.")
    ir = P.is_infrared(raw)
    if ir:
        lo, hi = (1e7 / raw.w.max(), 1e7 / raw.w.min()) if raw.spec_unit == "nm" else (raw.w.min(), raw.w.max())
        notes.append(f"Mid-infrared data ({lo:.0f}–{hi:.0f} cm⁻¹): automatic sample-onset chirp correction is not "
                     "applied here. Use a matching reference to distinguish probe timing from sample dynamics.")
        if raw.spec_unit == "nm" and not any(s["type"] == "spec_units" for s in steps):
            steps.insert(P.insert_position(steps, "spec_units"), P.make_step("spec_units", to="cm-1"))
            notes.append("The spectral axis is shown in wavenumbers (cm⁻¹), as usual for infrared spectra (undo to keep nm).")
    if "chirp" not in kinds and raw.meta.get("chirp_calibration"):
        notes.append("A chirp correction is already recorded in the imported data; no second correction was added.")
    elif "chirp" not in kinds and raw.spec_unit == "nm" and not ir:
        try:
            cur = P.apply_pipeline(raw, steps, ctx, stop_before_type="chirp")
            pts = P.find_onsets(cur, max(cur.t[0], -2.0), min(cur.t[-1], 5.0))
            f = P.chirp_fit(pts, 2)
            ww = np.linspace(cur.w.min(), cur.w.max(), 50)
            span = float(np.ptp(f(ww)))
            if span < 0.1:
                notes.append(f"Time zero is already aligned across the spectrum (within {span:.2g} ps), so no chirp correction was added.")
                return steps, notes
            steps.insert(P.insert_position(steps, "chirp"), P.make_step("chirp", points=pts, order=2,
                                                                     source="sample_estimated", reference=""))
            notes.append(f"Found the signal onset at {len(pts)} wavelengths; time zero drifts by {fmt(span)} ps across the spectrum. "
                         "Added chirp correction (order 2), which also places time zero at 0 ps. These onsets come from the sample "
                         "itself, so real wavelength-dependent dynamics can shift them; a chirp measured on a solvent-only "
                         "scan is preferable when available.")
        except ValueError as e:
            notes.append(f"Chirp correction was not added: {e}")
    return steps, notes


# ------------------------------------------------------------------ model selection
@dataclass
class Candidate:
    taus0: list
    offset: bool
    result: object = None
    error: str = ""
    delta_bic: float = np.nan
    bic_eff: float = np.nan
    verdict: str = ""


@dataclass
class AutoResult:
    best: object
    candidates: list
    svd: object
    lda: object
    noise: float
    report_html: str
    settings: FitSettings
    notes: list = field(default_factory=list)
    outcome: str = "ok"          # "ok", "no_signal" (nothing above the noise) or "not_defensible"


def _guesses(peaks, n, t_lo, t_hi):
    peaks = sorted(p for p in peaks if t_lo <= p <= t_hi)
    if n <= len(peaks):
        if n == len(peaks):
            return peaks
        idx = sorted(set(np.round(np.linspace(0, len(peaks) - 1, n)).astype(int)))
        if len(idx) == n:
            return [peaks[i] for i in idx]
        return list(np.geomspace(peaks[0], peaks[-1], n))
    pts = list(peaks) or [np.sqrt(t_lo * t_hi)]
    while len(pts) < n:
        ext = [t_lo] + sorted(pts) + [t_hi]
        gaps = [np.log(ext[i + 1] / ext[i]) for i in range(len(ext) - 1)]
        i = int(np.argmax(gaps))
        pts.append(float(np.sqrt(ext[i] * ext[i + 1])))
    return sorted(pts)


def _no_signal(ds, noise, why, sv=None):
    html = (f"<h3>No signal resolved above the noise</h3><p>{why} No kinetic model is fitted, because any lifetime "
            "would describe noise. If you expected a signal, check the file, units and corrections.</p>")
    return AutoResult(None, [], sv, None, float(noise), html, None, outcome="no_signal")


def analyse(ds: Dataset, fwhm_guess=0.2, sequential=True, progress=None, irf_fixed=None, t0_fixed=None) -> AutoResult:
    """Automatic analysis. irf_fixed / t0_fixed hold the time resolution / time zero at given values (used when a
    measurement series shares them)."""
    def step(msg):
        from . import cancel
        cancel.check()
        if progress:
            progress(msg)

    if ds.mask is not None and not ds.mask.all():
        # Screening (signal detection, SVD rank, lifetime density, starting values, time-resolution bound) needs a
        # complete matrix: missing cells are filled from the MEASURED cells only (interpolation along delay), so the
        # values stored there never matter. The fits themselves ignore missing cells entirely.
        ds = ds.copy()
        ds.D = P.fill_from_measured(ds.D, ds.t, ds.mask)
    t, w, D = ds.t, ds.w, ds.D
    step("Estimating noise")
    noise = P.noise_level(ds)
    early_win = max(0.5, 3 * fwhm_guess)
    step("Singular value decomposition")
    peak_abs = float(np.max(np.abs(D))) if D.size else 0.0
    if not np.isfinite(peak_abs) or peak_abs == 0.0:
        return _no_signal(ds, noise, "The data contain no signal at all (every value is zero).")
    sv = svd_analysis(t, D, noise, early_window=early_win)
    if sv.s[0] < 1.15 * sv.floor:      # size alone decides: rough-looking spectra can still be real signal
        return _no_signal(ds, noise, f"The strongest pattern in the data (singular value {sv.s[0]:.3g}) does not rise "
                                     f"clearly above what noise of this size produces ({sv.floor:.3g}).", sv)
    n_sig = sum(1 for l in sv.labels if l == "signal")
    n_early = sum(1 for l in sv.labels if l == "early-time")
    n_above = int((sv.s > 1.15 * sv.floor).sum())
    n_sig = max(1, n_sig)
    # model the time-zero artifact whenever the data cover time zero (any probe region has one: solvent and
    # window responses in the UV-visible, cross-phase modulation / perturbed free-induction decay in the infrared)
    # Whether to model a coherent artifact (IRF-shaped terms with free spectra) is decided by the data, like the
    # number of lifetimes: both are tried when the data cover time zero. With a broad time response these terms can
    # otherwise mimic few-ps kinetics, so they must earn their place through the model comparison.
    covers_t0 = bool((t < 0).sum() >= 3 and ((t > -1) & (t < 1)).sum() >= 3)
    arts = [False, True] if covers_t0 else [False]
    use_artifact = covers_t0

    step("Lifetime density analysis")
    t_lda = max(2 * fwhm_guess, 0.25)
    lda = None
    try:
        lda = lifetime_density(t, D, t_lda, k=max(4, min(10, n_above + 1)))
    except ValueError:
        pass
    window = t[-1]
    pos = t[t > 0]
    t_lo = max(pos.min() if pos.size else 0.05, fwhm_guess / 2)
    t_hi = window
    peaks_in = [p for p in (lda.peaks if lda else []) if fwhm_guess <= p < 0.8 * window]
    long_lived = True
    if lda is not None:
        tail = lda.strength[lda.taus > 0.8 * window]
        long_amp = max(lda.offset_strength, tail.max() if tail.size else 0)
        long_lived = long_amp > 0.1 * max(lda.strength.max(), lda.offset_strength)
    # also check directly: is there signal left at the last delays?
    last = np.abs(D[-max(3, t.size // 20):]).mean()
    peak = np.percentile(np.abs(D), 99)
    if last > 5 * noise / np.sqrt(max(1, D.shape[1])) and last > 0.03 * peak:
        long_lived = True

    n_max = int(min(5, max(n_sig + 1, len(peaks_in) + 1, 2)))
    # the steepest rise in the data limits the time resolution; without this ceiling a very broad "IRF" plus the
    # artifact terms can swallow real few-ps kinetics
    irf_max = P.irf_upper_bound(ds)
    if irf_max is not None:
        irf_max = float(np.clip(irf_max * 1.15, 0.03, 10.0))    # small margin for noise
        fwhm_guess = min(fwhm_guess, irf_max * 0.9)
    # Delay sampling around time zero: a response narrower than about half the local delay step can't be measured
    # (it has no effect between the sampled delays), and starting below it leaves the fit stranded there, with
    # time-zero terms too narrow to be seen by more than one delay (the optimiser then crawls without converging).
    near = np.sort(t[(t > -3.0) & (t < 3.0)])
    local_dt = float(np.median(np.diff(near))) if near.size >= 3 else None
    fwhm_floor = 0.5 * local_dt if local_dt else None
    if fwhm_floor is not None:
        if irf_max is not None:
            fwhm_floor = min(fwhm_floor, 0.9 * irf_max)
        fwhm_guess = max(fwhm_guess, 2 * fwhm_floor if irf_max is None else min(2 * fwhm_floor, 0.9 * irf_max))
    base = FitSettings(taus=[], sequential=sequential, offset=long_lived, fwhm=fwhm_guess, fit_irf=True, t0=0.0,
                       fit_t0=True, artifact=use_artifact, k_svd=min(12, max(4, n_above + 2)), fwhm_max=irf_max,
                       fwhm_min=fwhm_floor,
                       robust_errors=False)
    if irf_fixed is not None:
        base = FitSettings(**{**base.__dict__, "fwhm": float(irf_fixed), "fit_irf": False, "fwhm_max": None})
    if t0_fixed is not None:
        base = FitSettings(**{**base.__dict__, "t0": float(t0_fixed), "fit_t0": False})
    # Tail measurement: no delay before excitation and the first spectrum already carries most of the signal, so the
    # rise was never recorded. Time zero and the time resolution can't be determined from such data; fitting them lets
    # them wander (an experimental benchmark found "IRFs" of 0.01–2.3 ps and time zeros of −1.7 ps) and the broad
    # response then absorbs part of the fastest decay. Take time zero from the delay axis as recorded and keep the
    # response narrow enough to be complete before the first delay, so only the decays are fitted.
    peak_row = float(np.abs(D).max()) if D.size else 0.0
    tail_only = bool(t.min() > 0 and peak_row > 0 and float(np.abs(D[0]).max()) >= 0.5 * peak_row)
    if tail_only and irf_fixed is None and t0_fixed is None:
        fw_tail = 0.0      # unbroadened (tail) basis: the response is NOT estimated, and no invented width is reported
        base = FitSettings(**{**base.__dict__, "fwhm": fw_tail, "fit_irf": False, "fwhm_max": None, "t0": 0.0,
                              "fit_t0": False, "artifact": False})
        fwhm_guess = fw_tail
        irf_max = None
    lo_g, hi_g = max(t_lo * 2, fwhm_guess), max(window / 3, t_lo * 20)

    def fit_with(taus, offset, art):
        st = FitSettings(**{**base.__dict__, "taus": list(taus), "offset": offset, "artifact": bool(art)})
        if base.tau_min and base.fit_irf:
            # two stages: lifetimes with the time resolution held at the measured value, then everything together.
            # This stops the fastest lifetime and the time resolution from trading off into a false solution.
            st1 = FitSettings(**{**st.__dict__, "fit_irf": False})
            r1 = global_fit(t, w, D, st1, mask=ds.mask)
            st = FitSettings(**{**st.__dict__, "taus": list(r1.tau), "t0": r1.t0})
        r = global_fit(t, w, D, st, mask=ds.mask)
        # a lifetime far beyond the window is just the long-lived component again: drop it and refit
        if r.beyond_window and len(r.tau) > 1:
            keep = [x for i, x in enumerate(r.tau) if i not in r.beyond_window]
            if keep:
                st = FitSettings(**{**base.__dict__, "taus": keep, "offset": True, "artifact": bool(art)})
                r = global_fit(t, w, D, st, mask=ds.mask)
        return r

    # sanity checks
    def problems(r):
        if len(r.tau) == 0:
            # A persistent-only model means "no kinetics at all". If the spectrum changes significantly between ~1 and
            # ~40 ps, that is contradicted by the data, however well broad time-zero terms happen to absorb the change.
            from .quality import fast_change_check
            try:
                fc = fast_change_check(ds, r)
            except Exception:  # noqa: BLE001
                fc = None
            if fc is not None:
                return ["the spectrum changes clearly between ~1 ps and ~40 ps, which a model with no finite lifetime "
                        "can’t describe (only broad time-zero terms could mimic it)"]
        out = []
        tau = np.sort(r.tau)
        if not getattr(r, "converged", True):
            return ["the fit did not converge"]
        if len(r.beyond_window) == len(r.tau):
            return []   # 'no change inside the window': a legitimate (simplest) answer
        if r.fwhm > 0 and int(np.sum(np.asarray(r.tau) <= 2.0 * r.fwhm)) >= 2:
            # two lifetimes both comparable to the time response are blurred together by it: together they describe
            # the shape of the early rise/cooling, not two separately measurable processes
            out.append("two lifetimes are both comparable to the time resolution, so they can’t be told apart as separate processes")
        if np.any(tau < 0.6 * r.fwhm):
            out.append("a lifetime is shorter than the time resolution, so it is really absorbing the time-zero artifact")
        if r.at_bounds:
            out.append("a lifetime ran to the edge of the allowed range")
        if r.beyond_window and r.settings.offset:
            out.append("a lifetime is far longer than the measured window (already covered by the long-lived component)")
        if tau.size > 1 and np.min(tau[1:] / tau[:-1]) < 1.35:
            out.append("two lifetimes are too close to tell apart")
        rel = r.tau_err / r.tau
        if np.any(~np.isfinite(rel)) or np.any(rel > 0.5):
            out.append("a lifetime is poorly determined (uncertainty above 50 %)")
        # Is each component's spectrum statistically real? Its uncertainty comes from ALL delays it spans, so it is
        # much smaller than the noise of one data point; compare with that, not with the per-point noise.
        z = component_significance(r)
        n_comp = len(r.tau) + int(r.settings.offset)
        for k in range(n_comp):
            if (np.abs(z[k]) > 5).sum() < 3 or np.abs(r.DAS[k]).max() < 0.005 * peak:
                out.append("the long-lived component is not distinguishable from noise" if k == len(r.tau)
                           else "a component is not distinguishable from noise")
                break
        return out

    def component_significance(r):
        """|DAS| divided by its standard error, per component and wavelength (white-noise estimate)."""
        C = r.C_par[r.rows]
        G = C.T @ C
        try:
            se = noise * np.sqrt(np.clip(np.diag(np.linalg.inv(G + 1e-12 * np.trace(G) * np.eye(G.shape[0]))), 0, None))
        except np.linalg.LinAlgError:
            return np.zeros_like(r.DAS)
        return r.DAS / np.maximum(se[:, None], 1e-30)

    best_by_n = {}
    # A persistent-only signal is an explicit candidate; no artificial finite
    # lifetime is needed merely to represent A_infinity.
    if long_lived:
        for art in arts:
            try:
                constant = fit_with([], True, art)
                best_by_n[(0, True, art)] = Candidate([], True, constant)
            except Exception as e:
                from .cancel import Cancelled
                if isinstance(e, Cancelled):
                    raise
                best_by_n[(0, True, art)] = Candidate([], True, None, str(e))
    rng = np.random.default_rng(12345)          # fixed seed: same data always give the same answer
    for n in range(1, n_max + 1):
        step(f"Fitting models with {n} lifetime{'s' if n > 1 else ''}")
        starts = [_guesses(peaks_in, n, lo_g, hi_g), list(np.geomspace(lo_g, hi_g, n)) if n > 1 else [np.sqrt(lo_g * hi_g)]]
        # grow from the best simpler models: add one lifetime in the widest gap, or below / above the others
        prev = [c.result for (m, *_), c in best_by_n.items() if m == n - 1 and c.result is not None]
        for r in sorted(prev, key=lambda r: r.rss)[:3]:
            prev_taus = sorted(float(x) for x in r.tau if lo_g <= x <= 10 * hi_g)
            if len(prev_taus) != n - 1:
                continue
            ext = [lo_g] + prev_taus + [hi_g]
            gaps = [np.log(ext[i + 1] / ext[i]) for i in range(len(ext) - 1)]
            i = int(np.argmax(gaps))
            starts.append(sorted(prev_taus + [float(np.sqrt(ext[i] * ext[i + 1]))]))
            if prev_taus:
                starts.append(sorted(prev_taus + [max(lo_g, prev_taus[0] / 4)]))
                starts.append(sorted(prev_taus + [min(hi_g, prev_taus[-1] * 4)]))
        # a few spread-out random starts (log-uniform), reproducible
        for _ in range(2):
            starts.append(sorted(float(x) for x in np.exp(rng.uniform(np.log(lo_g), np.log(hi_g), n))))
        for art in arts:
          for off in (True, False):
            for s0 in starts:
                try:
                    r = fit_with(s0, off, art)
                except Exception as e:  # noqa: BLE001
                    best_by_n.setdefault((n, off, art), Candidate(s0, off, None, str(e)))
                    continue
                key = (len(r.tau), r.settings.offset, bool(r.settings.artifact))
                cur = best_by_n.get(key)
                # keep the best physically valid solution; an invalid one only if nothing valid was found
                new_ok = not problems(r)
                cur_ok = cur is not None and cur.result is not None and not problems(cur.result)
                if cur is None or cur.result is None or (new_ok and not cur_ok) or (new_ok == cur_ok and r.rss < cur.result.rss):
                    best_by_n[key] = Candidate(list(s0), r.settings.offset, r)
        if n == 1:
            # start the larger models from the time resolution the data actually show
            fw = [c.result.fwhm for (m, *_), c in best_by_n.items() if m == 1 and c.result is not None]
            if fw:
                f0 = float(irf_fixed) if irf_fixed is not None else float(np.clip(np.median(fw), 0.03, irf_max if irf_max else 5.0))
                # lifetimes far below the time resolution can't be resolved, and with a broad response they
                # become indistinguishable from the coherent-artifact terms (a trap for the optimiser)
                base = FitSettings(**{**base.__dict__, "fwhm": f0, "tau_min": 0.3 * f0})
                if irf_fixed is not None:
                    base = FitSettings(**{**base.__dict__, "fit_irf": False})
                lo_g = max(lo_g, 0.5 * f0)
    cands = [best_by_n[k] for k in sorted(best_by_n, key=lambda k: (k[0], k[2], not k[1]))]
    ok = [c for c in cands if c.result is not None]
    failed = [c for c in cands if c.result is None]
    if failed and len(failed) >= len(cands) / 2:
        # never let a broken search quietly hand back the one model that happened to work
        raise RuntimeError(f"{len(failed)} of {len(cands)} candidate models failed to fit (first error: {failed[0].error}). "
                           "The result would not be reliable, so the analysis stopped.")
    if not ok:
        raise RuntimeError("None of the candidate models could be fitted. Check the corrections and the fit range.")
    # Real TA noise is correlated (shared white-light fluctuations, scan drift), so the number of
    # independent points is smaller than the number of pixels. Estimate it from the residual
    # correlation of the most flexible model and use it in the information criterion.
    # Reference: the best-fitting converged candidate (lowest misfit), whose residual is closest to pure noise.
    # (Picking "the most flexible model" by its number of starting lifetimes made the choice depend on the order of
    # tied candidates; a degenerate tie-winner could double the correlation factor and flip the model choice.)
    conv = [c for c in ok if getattr(c.result, "converged", True)] or ok
    ref = min(conv, key=lambda c: c.result.rss).result
    Rr = ref.Res[ref.rows]
    # Preferred: no model at all. Delays recorded well before time zero contain only noise, so their correlation along
    # each spectrum and between neighbouring delays measures the noise structure directly, independent of any fit
    # (an over-fitted model absorbs part of correlated noise and would make it look smaller).
    pre_rows = t < ref.t0 - 3 * max(ref.fwhm, 0.1)
    Pn = None
    if pre_rows.sum() >= 8 and D.shape[1] >= 8:
        Pn = D[pre_rows] - D[pre_rows].mean(0)
        if ds.mask is not None:
            Pn = np.where(ds.mask[pre_rows], Pn, 0.0)
    def lag1(M, axis):
        a = np.take(M, range(1, M.shape[axis]), axis=axis); b = np.take(M, range(0, M.shape[axis] - 1), axis=axis)
        return float(np.clip((a * b).sum() / max((M ** 2).sum(), 1e-30), 0, 0.95))
    rho_w, rho_t = lag1(Rr, 1), lag1(Rr, 0)
    if Pn is not None:
        # Noise after time zero also carries pump fluctuations, which scale with the signal and are shared along each
        # spectrum and between neighbouring delays, so pre-time-zero noise can understate it; the best fit's residual
        # can understate it too (an over-flexible model absorbs part of it). Use the larger estimate on each axis.
        rho_w, rho_t = max(rho_w, lag1(Pn, 1)), max(rho_t, lag1(Pn, 0))
    cw, ct = (1 + rho_w) / (1 - rho_w), (1 + rho_t) / (1 - rho_t)
    corr = cw * ct
    nw = D.shape[1]
    for c in ok:
        r = c.result
        Neff = r.n_points / corr
        held = r.settings.fixed if r.settings.fixed is not None and len(r.settings.fixed) else [False] * len(r.tau)
        n_nonlinear = sum(not v for v in held) + int(r.settings.fit_irf) + int(r.settings.fit_t0)
        n_lin = (r.n_params - n_nonlinear) / nw
        p_eff = n_nonlinear + n_lin * nw / cw
        c.bic_eff = Neff * np.log(max(r.rss / r.n_points, np.finfo(float).tiny)) + p_eff * np.log(Neff)
    bmin = min(c.bic_eff for c in ok)
    for c in ok:
        c.delta_bic = c.bic_eff - bmin


    probs = {id(c): problems(c.result) for c in ok}
    valid = [c for c in ok if not probs[id(c)]]

    def cx(c):
        # artifact terms add three free spectra, so they count like three components
        return len(c.result.tau) + int(c.result.settings.offset) + 3 * int(bool(c.result.settings.artifact))

    def well(c):
        rel = c.result.tau_err * np.sqrt(corr) / c.result.tau
        return bool(rel.size == 0 or (np.all(np.isfinite(rel)) and rel.max() <= 0.3))

    # Choose the simplest valid model unless a more complex one is clearly better (ΔBIC > 10)
    # AND all of its lifetimes are well determined (±30 %). A better-fitting but uncertain model is kept as an alternative.
    best, alt = None, None
    # among equally complex models, a well-determined one comes before a poorly determined one
    for c in sorted(valid, key=lambda c: (cx(c), not well(c), c.bic_eff)):
        if any(cx(d) > cx(c) and c.bic_eff - d.bic_eff > 10 and well(d) for d in valid):
            continue
        best = c
        poor = [d for d in valid if d is not c and cx(d) >= cx(c) and c.bic_eff - d.bic_eff > 10 and not well(d)]
        if poor:
            alt = min(poor, key=lambda d: d.bic_eff)
        break
    outcome = "ok"
    if best is None:
        best = min(ok, key=lambda c: len(c.result.tau))
        best.verdict = "shown for inspection only: no candidate passed every check"
        outcome = "not_defensible"
    else:
        best.verdict = "chosen"
    for c in ok:
        if c is best:
            continue
        if probs[id(c)]:
            c.verdict = "rejected: " + "; ".join(probs[id(c)])
        elif c is alt:
            rel = c.result.tau_err * np.sqrt(corr) / c.result.tau
            c.verdict = (f"fits better, but some lifetimes are poorly determined (up to ±{100 * rel.max():.0f} %); "
                         "shown as an alternative")
        elif cx(c) >= cx(best) and c.bic_eff < best.bic_eff:
            c.verdict = "fits slightly better, but its lifetimes are less well determined"
        elif cx(c) > cx(best):
            extra = []
            if len(c.result.tau) > len(best.result.tau):
                extra.append("extra lifetime")
            if c.result.settings.artifact and not best.result.settings.artifact:
                extra.append("time-zero artifact terms")
            if c.result.settings.offset and not best.result.settings.offset:
                extra.append("long-lived component")
            what = " and ".join(extra) or "extra terms"
            c.verdict = f"not needed: the {what} don’t improve the fit enough to justify {'it' if len(extra) == 1 and what != 'time-zero artifact terms' else 'them'}"
        else:
            c.verdict = "too simple: a better, well-determined model exists"
    for c in cands:
        if c.result is None:
            c.verdict = f"failed: {c.error}"

    # residual structure
    r = best.result
    rs = np.linalg.svd(r.Res[r.rows], compute_uv=True, full_matrices=False)
    res_floor = noise * (np.sqrt(r.rows.size) + np.sqrt(D.shape[1]))
    res_ratio = rs[1][0] / res_floor
    near = np.abs(t[r.rows] - r.t0) <= early_win
    res_early = float((rs[0][near, 0] ** 2).sum())

    # Reported uncertainties: refit the chosen model from its own solution with robust (spectrum-clustered)
    # errors. The older correlated-noise inflation is kept as a floor.
    def robust(res_):
        s_ = FitSettings(**{**res_.settings.__dict__, "taus": list(res_.tau), "t0": float(res_.t0),
                            "fwhm": float(res_.fwhm), "robust_errors": True})
        try:
            rr = global_fit(t, w, D, s_, mask=ds.mask)
        except Exception:  # noqa: BLE001
            rr = res_
        if not getattr(rr, "converged", True) or len(rr.tau) != len(res_.tau):
            rr = res_
        rr.tau_err = np.fmax(rr.tau_err, res_.tau_err * np.sqrt(corr))
        rr.fwhm_err = float(np.fmax(rr.fwhm_err, res_.fwhm_err * np.sqrt(corr)))
        rr.t0_err = float(np.fmax(rr.t0_err, res_.t0_err * np.sqrt(corr)))
        return rr
    best.result = robust(best.result)
    r = best.result
    if alt is not None:
        alt.result = robust(alt.result)
    html = _report(ds, noise, sv, lda, cands, best, res_ratio, res_early, bool(best.result.settings.artifact), long_lived, window, corr, alt)
    if tail_only and irf_fixed is None and t0_fixed is None:
        html = (f"<p><b>Tail measurement:</b> the data start at {fmt_time(float(t.min()))}, after excitation (no earlier "
                "delays; the first spectrum already carries most of the signal), so the rise, time zero and time resolution "
                "were not recorded. Only the decays were fitted: time zero is taken from the delay axis as recorded (0 ps) "
                "and the time response is not estimated (unbroadened tail basis). Lifetimes much shorter than the first delay can’t be measured from "
                "such data, and the spectra of a sequential (EADS) model depend on time zero being right.</p>" + html)
    if outcome == "not_defensible":
        html = ("<h3>No defensible kinetic estimate</h3><p>None of the candidate models passed every check. The simplest "
                "one is shown below for inspection only; its numbers should not be reported as results.</p>" + html)
    out = AutoResult(best.result, cands, sv, lda, noise, html, best.result.settings, outcome=outcome)
    out.irf_max = irf_max
    out.alternative = alt.result if alt is not None else None
    return out


def _report(ds, noise, sv, lda, cands, best, res_ratio, res_early, use_artifact, long_lived, window, corr=1.0, alt=None):
    r = best.result
    u = "nm" if ds.spec_unit == "nm" else "cm⁻¹"
    out = []
    import html
    calibration = chirp_status(ds)
    out.append(f"<p><b>{html.escape(calibration['label'])}.</b> {html.escape(calibration['note'])}</p>")
    n = len(r.tau)
    lifetimes = ", ".join(fmt_time(x) for x in r.tau)
    head = ("<h3>Best model: persistent component only</h3>" if n == 0 else
            f"<h3>Best model: {n} apparent decay time{'s' if n > 1 else ''}"
            + (" plus a persistent component" if r.settings.offset else "") + "</h3>")
    out.append(head)
    bits = [f"τ<sub>{i + 1}</sub> = {fmt(x)} ± {fmt(e, 2)} ps" for i, (x, e) in enumerate(zip(r.tau, r.tau_err))]
    if r.settings.offset:
        bits.append(f"A<sub>∞</sub>: non-decaying over the {fmt_time(window)} window; no finite lifetime measured")
    out.append("<p>" + "; ".join(bits) + ".</p>")
    if ds.n_missing:
        out.append(f"<p>{ds.n_missing} cells are marked as missing (not measured, or outside the range a correction could "
                   "support); they are ignored by every fit.</p>")
    out.append(f"<p>IRF width {fmt(r.fwhm)} ps FWHM, time zero {fmt(r.t0, 2)} ps. RMS residual {fmt(r.rms)} mOD, "
               f"compared with an estimated noise level of {fmt(noise)} mOD per point.</p>")

    if alt is not None:
        ar = alt.result
        rel = ar.tau_err * np.sqrt(corr) / ar.tau
        lt = ", ".join(f"{fmt_time(x)} (±{100 * e:.0f} %)" for x, e in zip(ar.tau, rel)) + (" + long-lived" if ar.settings.offset else "")
        out.append(f"<p><b>Alternative:</b> a model with {lt} fits somewhat better, but not all of its lifetimes are well "
                   "determined, so the simpler model is shown. Extra slow components like this can be real, or can come from "
                   "slow changes during the measurement (sample degradation, laser drift); a repeat measurement or the scan "
                   "comparison can tell them apart.</p>")
    out.append("<h4>How many components are in the data</h4>")
    n_above = int((sv.s > 1.15 * sv.floor).sum())
    labs = sv.labels[:max(n_above, 1)]
    lab_txt = {"signal": "a smooth signal pattern (not a species assignment)", "early-time": "concentrated near time zero",
               "noise": "noise-like"}
    items = "".join(f"<li>Component {i + 1}: singular value {fmt(sv.s[i])} ({fmt(sv.s[i] / sv.floor, 2)}× the noise floor), {lab_txt[l]}.</li>"
                    for i, l in enumerate(labs))
    out.append(f"<p>Pure noise of this size would produce singular values up to about {fmt(sv.floor)}. "
               f"{n_above} component{'s' if n_above != 1 else ''} rise above that:</p><ul>{items}</ul>")
    if any(l == "early-time" for l in labs):
        out.append("<p>Patterns concentrated near time zero can include pulse-overlap effects, residual chirp or fast "
                   "sample dynamics. Artifact terms provide an empirical description; they do not prove a cause. "
                   "A matching solvent-only reference helps assess these alternatives.</p>")

    out.append("<h4>Where the starting lifetimes came from</h4>")
    if lda is not None:
        pk = [p for p in lda.peaks if 0.5 * r.fwhm <= p < 0.8 * window]   # only timescales these data can resolve
        out.append("<p>Lifetime density analysis (fitting with a dense grid of lifetimes and finding where the amplitude concentrates) found "
                   + (f"peaks near {', '.join(fmt_time(p) for p in pk)}" if pk else "no clear decay inside the window")
                   + (", and a large amplitude for lifetimes beyond the window" if long_lived else "") + ".</p>")
    out.append("<h4>Models compared</h4><table><tr><th>Lifetimes</th><th>RMS (mOD)</th><th>ΔBIC</th><th>Verdict</th></tr>")
    for c in cands:
        if c.result is None:
            out.append(f"<tr><td>{len(c.taus0)}</td><td>–</td><td>–</td><td>{c.verdict}</td></tr>")
            continue
        rr = c.result
        if len(rr.beyond_window) == len(rr.tau):
            tl = "none: constant signal after time zero"
        else:
            tl = ", ".join(fmt_time(x) for x in rr.tau) + (" + ∞" if rr.settings.offset else "") + \
                (" (with time-zero artifact terms)" if rr.settings.artifact else "")
        out.append(f"<tr><td>{tl}</td><td>{fmt(rr.rms)}</td><td>{fmt(c.delta_bic, 3)}</td><td>{c.verdict}</td></tr>")
    out.append("</table><p class='small'>ΔBIC compares fit quality while penalising every extra parameter (each lifetime adds a whole spectrum of amplitudes). "
               "Lower is better; a difference above about 10 is strong evidence. "
               f"Neighbouring residuals are correlated, so each block of about {fmt(corr, 2)} points was counted as one independent measurement.</p>")

    out.append("<h4>What’s left in the residuals</h4>")
    if res_ratio < 1.3:
        out.append("<p>The residuals are consistent with noise: no further process is resolved.</p>")
    elif res_early > 0.5:
        out.append(f"<p>Some structure remains ({fmt(res_ratio, 2)}× the noise floor), mostly around time zero. "
                   "Possible explanations include pulse-overlap effects, residual chirp and fast sample dynamics. "
                   "Inspect a matching reference before assigning or subtracting it.</p>")
    else:
        out.append(f"<p>Some structure remains ({fmt(res_ratio, 2)}× the noise floor) away from time zero. It may be a small spectral shift "
                   "(for example vibrational cooling or solvation), which exponentials describe only approximately, or slow drift during the scan.</p>")
    out.append("<h4>What the fit can’t tell you</h4><p>The fitted times and component count depend on the model, corrections and window. "
               "They do not by themselves identify molecular states or their connections. "
               "The sequential (EADS) and parallel (DAS) spectra are two descriptions of the same fit; which one is physically meaningful "
               "depends on the mechanism.</p>")
    return "\n".join(out)


# ------------------------------------------------------------------ measurement series
def analyse_series(datasets, share_t0=False, progress=None, max_rounds=3):
    """Analyse several datasets measured with the same setup, with ONE shared time resolution (and optionally time
    zero). Each dataset is first analysed alone; the series is then fitted together to find the shared value, each
    dataset's model is re-chosen with it, and this repeats until the shared value settles.
    Returns (list of AutoResult, SeriesResult, notes)."""
    from .analysis import SeriesItem, series_fit

    def say(m):
        if progress:
            progress(m)
    notes = []
    res = []
    for i, ds in enumerate(datasets):
        say(f"Analysing dataset {i + 1} of {len(datasets)} on its own")
        r0 = analyse(ds)
        if r0.best is None:
            raise ValueError(f"Dataset “{ds.name}” has no signal above the noise; leave it out of the series.")
        res.append(r0)
    bounds = [r.irf_max for r in res if getattr(r, "irf_max", None)]
    fmax = min(bounds) if bounds else None
    noises = [r.noise for r in res]
    snr = np.array([np.percentile(np.abs(ds.D), 99.5) / n for ds, n in zip(datasets, noises)])
    fw = float(np.average([r.best.fwhm for r in res], weights=snr))
    sr = None
    rounds = []          # (total information criterion, shared FWHM, per-dataset results, joint fit)

    def total_bic(results):
        tot = 0.0
        for r_ in results:
            c_ = next((c for c in r_.candidates if c.result is r_.best), None)
            if c_ is None or not np.isfinite(getattr(c_, "bic_eff", np.nan)):
                return np.inf
            tot += c_.bic_eff
        return tot
    for rnd in range(max_rounds):
        say(f"Fitting the series together (round {rnd + 1})")
        items = [SeriesItem(ds.t, ds.w, ds.D, list(r.best.tau), bool(r.best.settings.offset), bool(r.best.settings.artifact),
                            float(r.best.t0), float(r.noise), mask=ds.mask) for ds, r in zip(datasets, res)]
        sr = series_fit(items, shared_irf=True, shared_t0=share_t0, fwhm0=fw, fwhm_max=fmax)
        if not sr.converged:
            raise ValueError(f"The joint fit of the series did not converge ({sr.message}); no shared time resolution "
                             "can be given. Analyse the datasets one by one instead.")
        new_fw = sr.fwhm[0]
        t0s = sr.t0
        res = []
        for i, ds in enumerate(datasets):
            say(f"Re-choosing the model of dataset {i + 1} with the shared time resolution")
            r1 = analyse(ds, irf_fixed=new_fw, t0_fixed=t0s[i] if share_t0 else None)
            if r1.best is None:
                raise ValueError(f"With the shared time resolution, dataset “{ds.name}” shows no signal above the noise.")
            res.append(r1)
        rounds.append((total_bic(res), float(new_fw), list(res), sr))
        if abs(new_fw - fw) <= 0.03 * fw:
            fw = new_fw
            break
        fw = new_fw
    # The loop can settle on a worse joint description (a broader shared response that swallows fast components,
    # which then lets it grow broader). Every round evaluates all datasets at ONE fixed shared response, so their total
    # information criterion is directly comparable: keep the round that describes the whole series best.
    if rounds:
        best_round = min(range(len(rounds)), key=lambda k: rounds[k][0])
        _, fw, res, sr = rounds[best_round]
        if len(rounds) > 1:
            notes.append(f"Of {len(rounds)} rounds, the shared time resolution that describes the whole series best (lowest "
                         "total information criterion) was kept.")
    notes.append(f"Shared time resolution {1000 * fw:.0f} fs FWHM" + (f" (±{1000 * sr.fwhm_err:.0f} fs)" if np.isfinite(sr.fwhm_err) else "")
                 + f", found by fitting all {len(datasets)} datasets together, weighted by their noise.")
    if share_t0:
        notes.append(f"Shared time zero {sr.t0[0]:.3g} ps.")
    return res, sr, notes
