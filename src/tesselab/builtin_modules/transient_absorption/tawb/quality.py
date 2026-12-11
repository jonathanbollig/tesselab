"""Traffic-light checks, one-sentence summaries, robustness tests and the KiMoPack cross-check.

Every check returns a level ("green", "yellow", "red", or "grey" for not run) with a one-line reason, written
for a non-specialist. Thresholds are deliberately conservative: a check only turns green when the evidence is
clear.
"""
from __future__ import annotations

import numpy as np

from . import processing as P
from .cancel import Cancelled
from .analysis import FitSettings, FitResult, TraceFit, global_fit
from .calibration import chirp_status

GREEN, YELLOW, RED, GREY = "green", "yellow", "red", "grey"


def fmt_time(ps):
    if not np.isfinite(ps):
        return "∞"
    if ps >= 1000:
        return f"{ps / 1000:.3g} ns"
    if ps < 1:
        return f"{ps * 1000:.3g} fs"
    return f"{ps:.3g} ps"


def lifetime_text(fit, i):
    """A reporting label that distinguishes assumptions and unavailable uncertainties."""
    fixed = fit.settings.fixed
    text = fmt_time(fit.tau[i])
    held_ = fixed is not None and i < len(fixed) and fixed[i]
    if i in (fit.at_bounds or []) and not held_:
        # an uncertainty for a value the data don't determine would be meaningless
        text += " (at a search bound: NOT determined by the data)"
        if i in (fit.beyond_window or []):
            text += "; beyond the measurement window"
        return text
    if getattr(fit, "shared_lifetimes", False):
        if np.isfinite(fit.tau_err[i]):
            text += f" ± {fit.tau_err[i]:.2g} ps (approximate shared-fit uncertainty)"
        else:
            text += " (shared fit; uncertainty unavailable)"
    elif fixed is not None and i < len(fixed) and fixed[i]:
        text += " (held fixed in this fit)"
    elif np.isfinite(fit.tau_err[i]):
        text += f" ± {fit.tau_err[i]:.2g} ps (approximate fit uncertainty)"
    else:
        text += " (uncertainty unavailable)"
    if i in fit.at_bounds:
        text += "; at a search bound"
    if i in fit.beyond_window:
        text += "; beyond the measurement window"
    return text


def check(level, area, title, reason):
    return {"level": level, "area": area, "title": title, "reason": reason}


# ------------------------------------------------------------------ data checks
def data_checks(raw, proc, steps):
    out = []
    t = raw.t
    span = t.max() - t.min()
    steps_on = {s["type"] for s in steps if s.get("enabled", True)}
    calibration = chirp_status(proc, steps)
    out.append(check(GREY if calibration["source"] in ("solvent_reference", "infrared") else YELLOW,
                     "Calibration", calibration["label"], calibration["note"]
                     + (f" Reference: {calibration['reference']}" if calibration["reference"] else "")))
    if t.max() < 0.05 or span > 1e7:
        out.append(check(RED, "Import", "Delay unit looks wrong",
                         f"The delays run from {t.min():.3g} to {t.max():.3g} ps, which is implausible. Reopen the file and check the delay unit."))
    elif t.max() < 2:
        out.append(check(YELLOW, "Import", "Very short delay range",
                         f"The data end at {t.max():.3g} ps. If you expected a longer scan, the delay unit may be wrong (fs instead of ps?)."))
    else:
        out.append(check(GREEN, "Import", "Delay range plausible", f"{t.min():.3g} to {fmt_time(t.max())}, {t.size} delays."))
    big = float(np.percentile(np.abs(raw.D), 99.9))
    if big < 0.01:
        out.append(check(RED, "Import", "Signal is extremely small",
                         f"The largest signals are about {big:.2g} mOD. If the file is in mOD this is noise; if it’s in OD, reopen it and choose OD."))
    elif big > 500:
        out.append(check(RED, "Import", "Signal is extremely large",
                         f"Signals reach about {big:.3g} mOD. If the file was already in mOD, reopen it and choose mOD instead of OD."))
    else:
        out.append(check(GREEN, "Import", "Signal size plausible", f"Largest signals about {big:.3g} mOD."))
    if t.min() >= 0:
        out.append(check(YELLOW, "Corrections", "No data before time zero",
                         "Without delays before the pump arrives, the baseline and noise can’t be checked."))
    else:
        cut = P.pre_pump_cut(proc)                      # safely before the rise, also for broad time responses
        pre = proc.D[proc.t < cut] if (proc.t < cut).sum() >= 3 else None
        noise = P.noise_level(proc)
        if pre is not None:
            # judged on the MEASURED residual baseline, never on whether a correction step exists
            off = float(np.abs(pre.mean(0)).mean())
            peak = float(np.percentile(np.abs(proc.D), 99.5)) if proc.D.size else 0.0
            limit = max(3 * noise / np.sqrt(max(pre.shape[0], 1)), 0.01 * peak, 1e-12)
            skipped = any("nothing subtracted" in wmsg for wmsg in proc.meta.get("warnings", []))
            if off <= limit:
                out.append(check(GREEN, "Corrections", "Baseline flat before time zero",
                                 f"Before the pump arrives the signal averages {off:.2g} mOD, within the noise."))
            else:
                why = (" The background step found no delays before its cutoff, so nothing was subtracted; move the cutoff."
                       if skipped else (" Add background subtraction." if "background" not in steps_on else
                                        " The background step didn’t remove it; check its cutoff."))
                out.append(check(RED if off > 10 * limit else YELLOW, "Corrections", "Baseline offset before time zero",
                                 f"Before the pump arrives the signal averages {off:.2g} mOD instead of 0.{why}"))
        elif "background" in steps_on:
            out.append(check(YELLOW, "Corrections", "Baseline can’t be verified",
                             "Fewer than three delays remain before time zero, so the baseline can’t be measured."))
    try:
        pre_bg = P.apply_pipeline(raw, steps, {}, stop_before_type="background")
        masks = [(s["params"]["lo"], s["params"]["hi"]) for s in steps if s["type"] == "mask" and s.get("enabled", True)]
        missing = [m for m in P.suggest_masks(pre_bg) if not any(a <= m[0] + 1 and m[1] - 1 <= b for a, b in masks)]
        if missing:
            lo, hi, why = missing[0]
            out.append(check(YELLOW, "Corrections", "Possible scatter not removed",
                             f"{lo:.4g}–{hi:.4g} {raw.spec_short} carries signal before time zero ({why}). Consider removing it."))
        else:
            out.append(check(GREEN, "Corrections", "No unremoved scatter found", "No region carries signal before time zero."))
    except Exception:  # noqa: BLE001
        pass
    if proc.spec_unit == "nm" and proc.t.min() < -0.3 and not P.is_infrared(proc):
        try:
            pts = np.array(P.find_onsets(proc, max(proc.t[0], -2.0), min(proc.t[-1], 5.0)))
            c = np.polyfit((pts[:, 0] - pts[:, 0].mean()) / 100, pts[:, 1], 2)
            ww = np.linspace(pts[:, 0].min(), pts[:, 0].max(), 50)
            spread = float(np.ptp(np.polyval(c, (ww - pts[:, 0].mean()) / 100)))
            lvl = GREEN if spread < 0.1 else (YELLOW if spread < 0.3 else RED)
            msg = {GREEN: "Time zero is the same at all wavelengths (within 0.1 ps).",
                   YELLOW: f"Apparent onset varies by {spread:.2g} ps. Review the reference timing and sample dynamics.",
                   RED: f"Apparent onset varies by {spread:.2g} ps. Chirp and wavelength-dependent sample dynamics "
                        "are possible explanations; this check cannot distinguish them."}[lvl]
            out.append(check(lvl, "Corrections", "Apparent timing variation", msg))
        except Exception:  # noqa: BLE001
            pass
    try:
        feats = P.static_features(proc)
    except Exception:  # noqa: BLE001
        feats = []
    if feats:
        txt = "; ".join(f"{lo:.4g}–{hi:.4g} {proc.spec_short} ({abs(sz):.2g} mOD, about {pc:.1f} % of the signal)"
                        for lo, hi, sz, pc in feats[:3])
        out.append(check(YELLOW, "Data quality", "Narrow feature that never changes",
                         f"{txt}: present with the same shape at every delay. Features this narrow are usually instrumental "
                         "(a detector pixel or the probe light), not chemistry. If it appears in other measurements too, remove it "
                         "with Process ▸ Remove region."))
    else:
        out.append(check(GREEN, "Data quality", "No suspicious narrow features", "No sharp spectral feature that stays fixed in time."))
    noise = P.noise_level(proc)
    peak = float(np.percentile(np.abs(proc.D), 99.5))
    snr = peak / max(noise, 1e-12)
    lvl = GREEN if snr > 50 else (YELLOW if snr > 10 else RED)
    out.append(check(lvl, "Data quality", "Signal-to-noise ratio",
                     f"Peak signal is {snr:.0f}× the noise ({noise:.2g} mOD per point)." +
                     ("" if lvl == GREEN else " Results will be less certain; consider averaging more scans.")))
    return out


def scan_checks(stats, irf=0.2):
    out = []
    rel, sh = stats["rel_amp"], stats["onset_shift"]
    worst = int(np.argmax(np.abs(rel)))
    if np.abs(rel).max() < 0.02:
        out.append(check(GREEN, "Scans", "Signal stable across scans", f"All scans agree within {100 * np.abs(rel).max():.1f} %."))
    else:
        pump = stats.get("pump")
        cause = ""
        if pump is not None:
            prel = pump / pump.mean() - 1
            cause = (" Mean pump readings were steady. The cause is unresolved: compare alignment, probe stability "
                     "and sample changes; this check cannot diagnose degradation."
                     if np.abs(prel).max() < 0.005 else " Pump readings also changed; compare them with the signal "
                     "before attributing a cause.")
        lvl = YELLOW if np.abs(rel).max() < 0.1 else RED
        out.append(check(lvl, "Scans", "Signal changes between scans",
                         f"Scan {worst + 1} differs from the average by {100 * rel[worst]:+.1f} %.{cause}"))
    if np.nanmax(np.abs(sh)) < max(0.25 * irf, 0.02):
        out.append(check(GREEN, "Scans", "Time zero stable across scans", f"Within {1000 * np.nanmax(np.abs(sh)):.0f} fs."))
    else:
        k = int(np.nanargmax(np.abs(sh)))
        out.append(check(YELLOW, "Scans", "Time zero shifts between scans",
                         f"Scan {k + 1} has an apparent onset shift of {1000 * sh[k]:+.0f} fs. Check timing and "
                         "signal shape before choosing an alignment in Compare scans."))
    return out


# ------------------------------------------------------------------ fit checks
def fit_checks(fit, noise, window, kind="global"):
    out = []
    if fit is None:
        return [check(GREY, "Fit", "No fit yet", "Run the automatic analysis or a fit.")]
    prob = acceptance_problem(fit)
    if prob is not None:
        kind_, why = prob
        title = "The fit did not converge" if kind_ == "convergence" else "Fit is incomplete or invalid"
        out.append(check(RED, "Fit", title, why.strip() + " These parameters are not a completed fit and must not be reported."))
    alts = getattr(fit, "alternatives", None) or []
    if alts:
        a = alts[0]
        out.append(check(YELLOW, "Fit", "Other converged solutions exist",
                         f"Different starting values also converged to {len(alts)} other solution(s); the closest: "
                         f"{', '.join(fmt_time(x) for x in a['tau'])} with a misfit {a['rss_rel']:+.1%} relative to this one"
                         f"{' (a lifetime at its limit)' if a.get('at_bounds') else ''}. The lifetimes are not unique "
                         "for this model; see the Global fit tab."))
    rms = fit.rms
    if rms is None or not np.isfinite(rms):
        return out
    ratio = rms / max(noise, 1e-12)
    lvl = GREEN if ratio < 2 else (YELLOW if ratio < 4 else RED)
    rs = residual_structure(fit)
    structured = rs is not None and max(rs) >= 0.3
    out.append(check(lvl, "Fit", "Fit quality",
                     f"Residual {rms:.2g} mOD vs noise {noise:.2g} mOD ({ratio:.1f}×)." +
                     {GREEN: (" The residual is as small as the noise, but it is structured (see the residual check); "
                              "this alone does not validate the model." if structured else
                              " The residual magnitude is small; inspect its map for systematic structure. "
                              "This alone does not validate the model."),
                      YELLOW: " Inspect the residual map for systematic structure; its cause is not identified by RMS alone.",
                      RED: " The model misses clear features; consider more components or check the corrections."}[lvl]))
    fwhm = getattr(fit, "fwhm", np.nan)
    if np.isfinite(fwhm) and fwhm == 0:
        out.append(check(GREY, "Fit", "Response not estimated (tail model)",
                         "Zero selects unbroadened time profiles; it is not a measured 0 fs instrument response. "
                         "Use this description only after the prompt response has ended."))
    elif np.isfinite(fwhm):
        if fwhm < 0.03:
            out.append(check(YELLOW, "Fit", "Time resolution (IRF)", f"{1000 * fwhm:.0f} fs FWHM; confirm this narrow "
                             "response with an independent calibration and sufficiently sampled time-zero data."))
        elif fwhm <= 0.6:
            out.append(check(GREEN, "Fit", "Time resolution (IRF)", f"{1000 * fwhm:.0f} fs FWHM."))
        else:
            out.append(check(YELLOW, "Fit", "Broad time resolution (IRF)",
                             f"{fwhm:.2g} ps FWHM, much broader than femtosecond pulses. The data do rise this slowly. Common causes: "
                             "pump and probe travelling at different speeds through the sample (group-velocity mismatch, worse in "
                             "thick cuvettes), a stretched pump pulse, coarse delay steps around time zero, or fast dynamics hidden "
                             "in the rise (in infrared data typically vibrational cooling, which makes bands grow and shift over "
                             f"a few ps). Processes faster than about {fwhm:.2g} ps can’t be resolved in these data."))
    notes = getattr(fit, "notes", None) or []
    if isinstance(fit, FitResult):
        fixed = fit.settings.fixed if isinstance(fit.settings, FitSettings) else None
        if fixed is not None:
            labels = [fmt_time(fit.tau[i]) for i, hold in enumerate(fixed) if hold]
            if labels:
                if getattr(fit, "shared_lifetimes", False):
                    out.append(check(GREY, "Fit", "Shared lifetime estimates",
                                     f"{', '.join(labels)} estimated in the joint fit and held fixed during this "
                                     "dataset's reconstruction. Uncertainties come from the joint fit."))
                else:
                    out.append(check(GREY, "Fit", "Fixed lifetime assumptions",
                                     f"{', '.join(labels)} held fixed; these values were not measured by this fit."))
        if fit.at_bounds:
            out.append(check(YELLOW, "Fit", "Lifetime at a fit bound",
                             "The search reached a lifetime limit: "
                             + ", ".join(fmt_time(fit.tau[i]) for i in fit.at_bounds)
                             + ". This is not a well-determined lifetime; inspect competing fits and the measurement range."))
        if fit.beyond_window:
            out.append(check(YELLOW, "Fit", "Lifetime beyond the measurement window",
                             ", ".join(fmt_time(fit.tau[i]) for i in fit.beyond_window)
                             + ": the data mainly constrain a persistent signal. Do not present this as a measured decay time."))
        if notes:
            out.append(check(YELLOW, "Fit", "Model or representation warning", " ".join(notes)))
    if kind == "target":
        if notes:
            out.append(check(YELLOW, "Fit", "Not everything is determined", notes[0]))
        else:
            out.append(check(GREEN, "Fit", "No undetermined rate found",
                             "The curvature of the fit shows no rate constant that the data leave free, under this model "
                             "and its assumptions (noise level, fixed parameters, fit range). That is not proof the model is right."))
    return out


def summary_sentence(taus, offset, window, decays_fully=None):
    long = [float(x) for x in taus if float(x) > 3 * window]
    taus = [float(x) for x in taus if float(x) <= 3 * window]
    offset = offset or bool(long)          # a lifetime far beyond the window is the long-lived state
    if not taus:
        return (f"No decay resolved within the {fmt_time(window)} measurement window: after the rise, the signal stays "
                "effectively constant (a long-lived state, or a background or drift)." if offset else "No resolvable dynamics.")
    n = len(taus)
    words = {1: "One process", 2: "Two processes", 3: "Three processes", 4: "Four processes", 5: "Five processes"}
    head = words.get(n, f"{n} processes") + f" ({', '.join(fmt_time(x) for x in taus)})"
    if offset:
        return head + (f", then a signal that stays effectively constant to the end of the {fmt_time(window)} window "
                       "(a long-lived state, or a background or drift).")
    return head + "; the signal has decayed by the end of the measurement."


# ------------------------------------------------------------------ robustness
def robustness(ds, st: FitSettings, rebuild_from_raw=None, scans=None, progress=None):
    """Refit the chosen model under perturbations; returns (rows, verdict, reason).
    rows: list of (label, lifetimes). Variants: different starting values, a fit range that skips the
    time-zero region, a shorter final delay, a long-tail starting point when possible,
    and (when individual scans exist) leaving out one scan at a time. Fixed parameters
    and the original fitting window are preserved except for explicit window reductions."""
    base = global_fit(ds.t, ds.w, ds.D, st, mask=ds.mask)
    if not accepted(base):
        return ([("As fitted", None)], RED,
                "The fit itself did not converge (or gave no finite result), so its stability can’t be tested. "
                f"{getattr(base, 'message', '')}".strip())
    order_taus = np.asarray(base.tau, float)              # same order as st.taus, so st.fixed lines up
    fixed = np.array(list(st.fixed) if st.fixed else [False] * len(order_taus), bool)
    if fixed.size != order_taus.size:
        fixed = np.zeros(order_taus.size, bool)
    free = ~fixed
    ref = np.sort(order_taus[free])                          # what is compared: the FREE lifetimes only
    rows = [("As fitted", ref)]
    undetermined = set()
    if order_taus.size == 0:
        return rows, GREY, ("Persistent component only: there is no finite decay time to test. "
                            "Inspect the persistent spectrum and residuals, or compare analysis windows and scans. "
                            "This is a valid model, not a measured infinite molecular lifetime.")
    if not free.any():
        return rows, GREY, ("Every lifetime is fixed, so there is nothing whose stability could be tested. Fixed "
                            "lifetimes are assumptions, not results.")
    rejected = []
    better_starts = []

    def add(label, d, s, compare_objective=False):
        try:
            r = global_fit(d.t, d.w, d.D, s, mask=d.mask)
        except Cancelled:
            raise
        except Exception:  # noqa: BLE001
            rows.append((label, None))
            return
        if not accepted(r):                 # a failed fit is never counted as agreement
            rows.append((label, None))
            rejected.append(label)
            return
        rt = np.asarray(r.tau, float)
        rows.append((label, np.sort(rt[free]) if rt.size == free.size else None))
        # same data and same model from another start: a lower residual means the reported fit isn't the best one
        if compare_objective and r.rss < base.rss - max(abs(base.rss) * 1e-5, 1e-12):
            better_starts.append(label)
        if set(getattr(r, "at_bounds", []) or []) | set(getattr(r, "beyond_window", []) or []):
            undetermined.add(label)       # in this variant some lifetime ran to its limit or past the window
    for f in (0.5, 2.0):
        if progress:
            progress(f"Refitting from starting values ×{f:g}")
        # only free lifetimes get new starting values; fixed ones stay exactly as the user set them
        add(f"Start values ×{f:g}", ds, FitSettings(**{**st.__dict__,
                                                       "taus": [x * f if not fx else x for x, fx in zip(order_taus, fixed)]}),
            compare_objective=True)
    free_idx = np.flatnonzero(free)
    if free_idx.size >= 2:
        # a separate long-tail basin can be missed by uniformly rescaling starts; move only a free component
        values = order_taus.copy()
        j = free_idx[np.argmax(order_taus[free_idx])]
        span = max(float(ds.t[base.rows[-1]] - base.t0), 1e-3)
        values[j] = max(values[j] * 10, span * 10)
        if progress:
            progress("Refitting from a longer-lived starting component")
        add("Long-tail starting value", ds, FitSettings(**{**st.__dict__, "taus": values.tolist()}), compare_objective=True)
    # skip the time-zero region, but never so much that the fastest process is cut away (at most one lifetime)
    skip = base.t0 + min(3 * base.fwhm, float(np.min(order_taus)) if order_taus.size else 3 * base.fwhm)
    if progress:
        progress("Refitting without the time-zero region")
    first_fitted = max(float(st.t_start) if np.isfinite(st.t_start) else -np.inf, float(ds.t.min()))
    if skip > first_fitted:                   # only meaningful if the fit actually includes the time-zero region
        add(f"Fit from {skip:.2g} ps", ds, FitSettings(**{**st.__dict__, "taus": list(order_taus), "t_start": skip,
                                                        "fit_irf": False, "fit_t0": False, "fwhm": base.fwhm, "t0": base.t0}))
    # Fit-window and channel sensitivity (an independent review of real measurements found lifetimes moving by up
    # to 110 % with the window): a later start, the first half of the delay range only, every other wavelength.
    fixed_resp = {"fit_irf": False, "fit_t0": False, "fwhm": base.fwhm, "t0": base.t0}
    after = ds.t[ds.t > base.t0]
    if after.size:
        first = max(float(st.t_start) if np.isfinite(st.t_start) else -np.inf, float(after.min()))
        late = max(base.t0 + 1.0, base.t0 + 2 * (first - base.t0), skip * 1.5)
        if late < base.t0 + 0.5 * (ds.t.max() - base.t0) and (ds.t >= late).sum() >= max(10, len(ref) + 5):
            if progress:
                progress("Refitting with a later start")
            add(f"Later start ({late:.2g} ps)", ds, FitSettings(**{**st.__dict__, "taus": list(order_taus), "t_start": late,
                                                                    **fixed_resp}))
    end = base.t0 + 0.5 * ((st.t_end if np.isfinite(st.t_end) else ds.t.max()) - base.t0)
    if (ds.t <= end).sum() >= max(10, len(ref) + 5):
        if progress:
            progress("Refitting the first half of the delay range")
        add(f"Delays up to {end:.3g} ps only", ds, FitSettings(**{**st.__dict__, "taus": list(order_taus), "t_end": end,
                                                                  **fixed_resp}))
    if ds.w.size >= 8:
        if progress:
            progress("Refitting every other wavelength")
        half = type(ds)(ds.t, ds.w[::2], ds.D[:, ::2], ds.name, ds.spec_unit, dict(ds.meta),
                        mask=None if ds.mask is None else ds.mask[:, ::2])
        add("Every other wavelength", half, FitSettings(**{**st.__dict__, "taus": list(order_taus)}))
    if scans is not None and rebuild_from_raw is not None and scans.shape[0] >= 3:
        for k in range(scans.shape[0]):
            if progress:
                progress(f"Refitting without scan {k + 1}")
            keep = [i for i in range(scans.shape[0]) if i != k]
            try:
                with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
                    __import__("warnings").simplefilter("ignore")
                    d = rebuild_from_raw(np.nanmean(scans[keep], axis=0))   # NaN where no remaining scan measured
                add(f"Without scan {k + 1}", d, FitSettings(**{**st.__dict__, "taus": list(order_taus)}))
            except Cancelled:
                raise                       # Cancel stops the whole test, it is not a failed variant
            except Exception:  # noqa: BLE001
                rows.append((f"Without scan {k + 1}", None))
    devs, labels = [], []
    failed = 0
    for label, taus in rows[1:]:
        if taus is None or len(taus) != len(ref):
            failed += 1
            continue
        devs.append(np.abs(taus / ref - 1))
        labels.append(label)
    if not devs:
        return rows, RED, ("None of the repeated fits converged, so the stability of the result is unknown."
                           + (f" Not converged: {', '.join(rejected)}." if rejected else ""))
    dmax = np.max(devs, axis=0)
    worst = float(dmax.max())
    i = int(np.argmax(dmax))
    lvl = GREEN if worst < 0.05 else (YELLOW if worst < 0.2 else RED)
    wv = labels[int(np.argmax([d[i] for d in devs]))]
    if wv in undetermined and worst > 1:
        reason = (f"In the variant “{wv}” the {fmt_time(ref[i])} lifetime is not determined at all (it runs to its limit "
                  "or beyond that variant’s delay range): this lifetime rests on a narrow part of the data.")
    elif worst > 1:
        reason = (f"Across {len(devs)} repeated fits the {fmt_time(ref[i])} lifetime changed by more than a factor of "
                  f"{1 + worst:.1f} (in the variant “{wv}”).")
    else:
        reason = (f"Across {len(devs)} repeated fits the free lifetimes moved by at most {100 * worst:.1f} % "
                  f"(the {fmt_time(ref[i])} lifetime, in the variant “{wv}”).")
    if fixed.any():
        many = fixed.sum() > 1
        reason += (f" The fixed lifetime{'s' if many else ''} ({', '.join(fmt_time(x) for x in order_taus[fixed])}) "
                   f"stayed fixed and {'are' if many else 'is'} not judged: fixed values are assumptions, not results.")
    if lvl == YELLOW:
        reason += " Treat the last digit with caution."
    elif lvl == RED:
        reason += " This lifetime depends on how the fit is set up and should not be over-interpreted."
    if failed:
        reason += f" {failed} variant(s) could not be fitted or did not converge"
        reason += f" ({', '.join(rejected)})." if rejected else "."
        if failed * 2 >= len(rows) - 1 and lvl == GREEN:
            lvl = YELLOW                    # agreement among a minority of variants is weak evidence
    if better_starts:
        lvl = RED
        reason += (" A different starting value found a lower residual for the same data and model "
                   f"({', '.join(better_starts)}). The original solution is not the best of these trials; "
                   "inspect and refit the competing solutions before reporting lifetimes.")
    return rows, lvl, reason


def acceptance_problem(fit):
    """Why this result may NOT be used as a completed fit, or None if it may. Kept apart from accepted() so the
    interface can say what is actually wrong (convergence, preview, incomplete or non-finite primary result) instead
    of one generic label. Optional derived representations (e.g. EADS of a parallel fit) never count here.
    Returns (kind, message) with kind in {"convergence", "preview", "incomplete", "unknown"}."""
    if fit is None:
        return ("incomplete", "There is no fit result.")
    if bool(getattr(fit, "preview", False)):
        return ("preview", "This is a preview with the starting values, not a fit.")
    if not bool(getattr(fit, "converged", True)):
        return ("convergence", "The optimiser stopped before converging. " + str(getattr(fit, "message", "") or ""))

    def finite(a):
        try:
            return bool(np.all(np.isfinite(np.asarray(a, float))))
        except (TypeError, ValueError):
            return False
    rms = getattr(fit, "rms", None)
    if rms is None or not finite(rms):
        return ("incomplete", "The fit has no finite residual.")
    if hasattr(fit, "tau"):                                      # global and single-trace fits
        try:
            tau = np.asarray(getattr(fit, "tau"), float)
        except (TypeError, ValueError):
            return ("incomplete", "The lifetimes are not numbers.")
        if tau.ndim != 1 or not finite(tau) or np.any(tau <= 0):
            return ("incomplete", "The lifetimes are missing, not finite or not positive.")
        if not finite(getattr(fit, "t0", np.nan)) or not finite(getattr(fit, "fwhm", np.nan)) or getattr(fit, "fwhm", 0) < 0:
            return ("incomplete", "Time zero or the time resolution is not a valid number.")
        if hasattr(fit, "curve"):                                # single-trace fit
            has_model = tau.size > 0 or (getattr(fit, "offset_amp", None) is not None and finite(fit.offset_amp))
            if not has_model:
                return ("incomplete", "The trace model has no component.")
            c = getattr(fit, "curve", None)
            return None if isinstance(c, np.ndarray) and c.ndim == 1 and finite(c) else ("incomplete", "The fitted curve is not finite.")
        st = getattr(fit, "settings", None)
        if type(st).__name__ != "FitSettings":
            return ("incomplete", "The fit settings are missing, so the result can’t be interpreted.")
        if tau.size == 0 and not st.offset:
            return ("incomplete", "The model has neither a lifetime nor a persistent component.")
        F = getattr(fit, "F", None)
        R = getattr(fit, "Res", None)
        if not (isinstance(F, np.ndarray) and F.ndim == 2 and finite(F)):
            return ("incomplete", "The fitted matrix is not finite.")
        if not (isinstance(R, np.ndarray) and R.shape == F.shape and finite(R)):
            return ("incomplete", "The residual matrix is missing or inconsistent.")
        primary = getattr(fit, "EADS" if st.sequential else "DAS", None)     # the spectra this model is defined by
        if not (isinstance(primary, np.ndarray) and primary.ndim == 2 and finite(primary)
                and primary.shape == (tau.size + int(bool(st.offset)), F.shape[1])):
            return ("incomplete", f"The model’s own spectra ({'EADS' if st.sequential else 'DAS'}) are missing or not finite.")
        return None
    if hasattr(fit, "rates"):                                    # target fits (engine and KiMoPack)
        rates = list(getattr(fit, "rates") or [])
        mech = getattr(getattr(fit, "settings", None), "mechanism", None)
        if mech is None:
            return ("incomplete", "The target model (mechanism) is missing.")
        if not rates:
            if len(getattr(mech, "transitions", [None])) != 0:  # only a model WITHOUT transitions may lack rates
                return ("incomplete", "The model has transitions but no fitted rate constants.")
        elif not finite([r[1] for r in rates]):
            return ("incomplete", "Some rate constants are not finite.")
        spectra = getattr(fit, "SAS", None) if hasattr(fit, "SAS") else getattr(fit, "spectra", None)
        if spectra is None or not finite(spectra):
            return ("incomplete", "The species spectra are missing or not finite.")
        return None
    return ("unknown", "Unknown result type.")


def residual_structure(fit, valid=None):
    """Correlation of the residual between neighbouring delays and between neighbouring wavelengths, over the fitted
    rows and measured cells only. Independent noise gives ≈ 0. Values well above 0 mean structure the model leaves:
    a missing process, a spectral shift, an imperfect time-zero model — or noise that is itself correlated (slow
    drift along the delay axis; white-light noise shared across a spectrum along the wavelength axis)."""
    R = getattr(fit, "Res", None)
    if R is None or np.ndim(R) != 2 or min(np.shape(R)) < 3:
        return None
    rows = getattr(fit, "rows", None)
    R = np.asarray(R, float)
    V = np.ones(R.shape, bool) if valid is None else np.asarray(valid, bool)
    if rows is not None and len(rows):
        R, V = R[rows], V[rows]
    R = np.where(V, R, 0.0)

    def cos(a, b, va, vb):
        m = va & vb
        den = np.sqrt((a[m] ** 2).sum() * (b[m] ** 2).sum())
        return float((a[m] * b[m]).sum() / den) if den > 0 else 0.0
    return cos(R[1:], R[:-1], V[1:], V[:-1]), cos(R[:, 1:], R[:, :-1], V[:, 1:], V[:, :-1])


def residual_check(fit, valid=None):
    rs = residual_structure(fit, valid)
    if rs is None:
        return None
    ct, cw = rs
    worst = max(ct, cw)
    txt = f"Correlation of the residual between neighbouring delays {ct:.2f}, between neighbouring wavelengths {cw:.2f} (independent noise gives ≈ 0)."
    if worst < 0.3:
        return check(GREEN, "Fit", "Residuals look like noise", txt + " No clear structure is left.")
    if ct < 0.2 and cw >= 0.3:
        # structure only ALONG each spectrum, none between neighbouring delays: each recorded spectrum is shifted or
        # tilted as a whole (probe/detector fluctuations). A missing process or spectral shift would also correlate
        # neighbouring delays, so this pattern points to the noise, not to the model.
        return check(YELLOW, "Fit", "Noise shared across each spectrum",
                     txt + " The residual is correlated along each spectrum but not between neighbouring delays: each "
                     "recorded spectrum is shifted slightly as a whole (typical of probe or detector fluctuations), which "
                     "a missing process would not do. This doesn’t point to a model problem; it makes the effective noise "
                     "larger than per-point estimates suggest, and the reported uncertainties already treat each spectrum "
                     "as one noise unit. More scans or a reference channel reduce it.")
    lvl = YELLOW if worst < 0.6 else RED
    return check(lvl, "Fit", "Structure left in the residuals" if lvl == YELLOW else "Strong structure left in the residuals",
                 txt + " The residual map shows what the model leaves: a missing process, a spectral shift or an imperfect "
                 "time-zero model, or noise that is itself correlated (drift; white-light noise shared across a spectrum). "
                 "Don’t read the fit as explaining everything but noise; look at the residual map before interpreting the "
                 "lifetimes.")


def accepted(fit):
    """May this result be used as a completed fit (robustness, summaries, exports, figures, series)? See
    acceptance_problem() for the rules. KiMoPack reports no optimiser status, so its results can only be checked for
    completeness and finiteness."""
    return acceptance_problem(fit) is None


# ------------------------------------------------------------------ cross-check with KiMoPack
def crosscheck(ds, fit, kimopack_bridge):
    """Fit the same sequential model independently with KiMoPack and compare the lifetimes."""
    if len(fit.tau) == 0:
        return None, GREY, ("Persistent-only model: no finite lifetime exists for a KiMoPack lifetime comparison. "
                            "Assess the persistent spectrum and residuals instead.")
    K = kimopack_bridge
    if K.load() is None:
        return None, GREY, "KiMoPack is not installed, so no independent cross-check was possible."
    mech = K.Mechanism.sequential(list(fit.tau), fit.settings.offset, bool(fit.settings.artifact))   # the same model
    if ds.mask is not None:              # KiMoPack can't skip single cells: give it only fully measured delays
        rows = ds.mask.all(1)
        ds = type(ds)(ds.t[rows], ds.w, ds.D[rows], ds.name, ds.spec_unit, dict(ds.meta))
    fixed_irf = not getattr(fit.settings, "fit_irf", True)        # e.g. a series with a shared time resolution
    st = K.KMPSettings(kind="target", mechanism=mech, fwhm=fit.fwhm, t0=fit.t0, fit_irf=not fixed_irf)
    r = K.fit(ds, st)
    note = f" Both fits use the shared time resolution ({fit.fwhm:.2g} ps)." if fixed_irf else ""
    kirf = float(r.params.get("resolution", fit.fwhm))
    taus_k = [tau for _, _, tau in r.rates]
    if kirf > 2 * fit.fwhm + 0.2 or any(tau < 0.3 * kirf for tau in taus_k):
        # KiMoPack's free fit collapsed (a very broad time resolution swallowing a lifetime); repeat it with the
        # time resolution held at the value TA Workbench found, so the lifetimes are compared like for like
        st = K.KMPSettings(kind="target", mechanism=mech, fwhm=fit.fwhm, t0=fit.t0, fit_irf=False)
        r = K.fit(ds, st)
        note = (f" KiMoPack’s first fit collapsed (time resolution {kirf:.2g} ps), so it was repeated with the time "
                f"resolution held at {fit.fwhm:.2g} ps.")
    kt = np.sort([tau for _, _, tau in r.rates])
    ref = np.sort(fit.tau)
    if kt.size != ref.size:
        return r, YELLOW, "KiMoPack returned a different number of lifetimes."
    dev = np.abs(kt / ref - 1)
    worst = float(dev.max())
    lvl = GREEN if worst < 0.05 else (YELLOW if worst < 0.2 else RED)
    pairs = ", ".join(f"{fmt_time(a)} vs {fmt_time(b)}" for a, b in zip(ref, kt))
    return r, lvl, (f"TA Workbench vs KiMoPack: {pairs} (largest difference {100 * worst:.1f} %).{note} Agreement means a "
                    "second fitting program finds the same numbers for the same model; it does not show that the model "
                    "or the mechanism is right.")


def robust_ranges(rows):
    """Per lifetime (sorted): (min, max) over all variants that fitted, or None."""
    good = [np.sort(t) for _, t in rows if t is not None]
    if len(good) < 2 or len({len(g) for g in good}) != 1:
        return None
    arr = np.array(good)
    return list(zip(arr.min(0), arr.max(0)))


def summary_with_caveat(summary, fit, robust):
    if robust is None:
        return summary
    rows, lvl, _ = robust
    rng = robust_ranges(rows)
    if lvl == "green" or rng is None:
        return summary
    ref = np.sort(fit.tau)
    parts = []
    for t, (lo, hi) in zip(ref, rng):
        if hi / max(lo, 1e-30) > 1.1:
            parts.append(f"the {fmt_time(t)} value ranged from {fmt_time(lo)} to {fmt_time(hi)} in repeated fits")
    if not parts:
        return summary
    return summary + " Treat the numbers as approximate: " + "; ".join(parts) + "."


def fast_change_check(ds, fit):
    """Model-independent safety net: does the fit reproduce how the spectrum changes between ~1 ps and ~40 ps?
    Compares the early-minus-later difference of the RESIDUALS with its noise. If many channels still differ
    significantly, the data contain a change the model doesn't describe (often a fast process hidden in a broad
    time resolution)."""
    if fit is None or fit.Res.shape != ds.D.shape:
        return None
    t = ds.t - fit.t0
    early, mid = (t > 0.5) & (t < 3), (t > 20) & (t < 60)
    if early.sum() < 3 or mid.sum() < 3:
        return None
    pre = ds.D[ds.t < fit.t0 - 5]
    nz = pre.std(0) if pre.shape[0] >= 5 else np.full(ds.w.size, P.noise_level(ds))
    nz = np.where(nz > 0, nz, np.median(nz[nz > 0]) if np.any(nz > 0) else 1.0)
    se = np.sqrt(nz ** 2 / early.sum() + nz ** 2 / mid.sum())
    V = ds.valid
    def mean(M, rows):
        c = V[rows].sum(0)
        return np.where(c > 0, np.where(V[rows], M[rows], 0.0).sum(0) / np.maximum(c, 1), 0.0)
    z_data = (mean(ds.D, early) - mean(ds.D, mid)) / se
    z_res = (mean(fit.Res, early) - mean(fit.Res, mid)) / se
    need = max(3, int(0.05 * ds.w.size))
    n_data, n_res = int((np.abs(z_data) > 4).sum()), int((np.abs(z_res) > 4).sum())
    if n_data < need:
        return None
    dd = mean(ds.D, early) - mean(ds.D, mid)
    rd = mean(fit.Res, early) - mean(fit.Res, mid)
    frac = float(np.linalg.norm(rd) / max(np.linalg.norm(dd), 1e-30))   # share of the change the fit misses
    if n_res < need or frac < 0.25:
        return check(GREEN, "Fit", "Early spectral changes reproduced",
                     f"The spectrum changes clearly between ~1 ps and ~40 ps, and the fit reproduces {100 * (1 - frac):.0f} % of that change.")
    advice = ("If other measurements from the same setup are loaded, analyse them as a series (shared time resolution); "
              "otherwise set the time resolution in the Global fit tab and refit.")
    if frac < 0.5:
        return check(YELLOW, "Fit", "Early spectral changes only partly reproduced",
                     f"The fit misses about {100 * frac:.0f} % of how the spectrum changes between ~1 ps and ~40 ps. A small extra "
                     "process or a spectral shift (e.g. cooling) may be present; see the alternative model in the report, if any.")
    return check(RED, "Fit", "A fast change in the data is missing from the model",
                 f"Between ~1 ps and ~40 ps the spectrum changes significantly, and the fit misses about {100 * frac:.0f} % of that "
                 f"change. A fast process is probably being hidden in the time resolution ({fit.fwhm:.2g} ps). " + advice)



def holdout_test(ds, fit, block=2, period=4):
    """Prediction of WITHHELD spectra, judged where the tested component can matter.

    The fastest free lifetime τ is tested: blocks of `block` consecutive delays inside its support (from the end of
    the time-zero region to time zero + 5τ) are withheld; the chosen model and the same model without that lifetime
    are fitted to the rest and must predict them. (Measuring the benefit over ALL delays dilutes any fast process into
    a small number, because it has decayed long before most delays.) Returns (level, message, improvement) or None.
    Evidence for this dataset, not proof that the model is right."""
    from .analysis import FitSettings, global_fit
    st = fit.settings
    taus = np.asarray(fit.tau, float)
    fixed = np.array(list(st.fixed) if st.fixed else [False] * taus.size, bool)
    free = np.where(~fixed)[0]
    if free.size == 0 or (taus.size == 1 and not st.offset):
        return None
    drop = free[np.argmin(taus[free])]
    tau_f = float(taus[drop])
    lab = fmt_time(tau_f)
    t = ds.t
    lo = fit.t0 + max(3 * fit.fwhm, 0.0)
    if np.isfinite(st.t_start):
        lo = max(lo, st.t_start)
    region = np.where((t > lo) & (t <= fit.t0 + 5 * tau_f))[0]
    blocks = [region[i:i + block] for i in range(0, region.size, block)]
    chosen = [b for k, b in enumerate(blocks) if k % period == period // 2]
    held = np.concatenate(chosen) if chosen else np.array([], int)      # too few blocks: reported as untestable below
    if held.size < 3:
        return (GREY, f"The {lab} component can’t be tested on withheld spectra: too few delays fall within its decay "
                      f"(only {region.size} measured delays between {fmt_time(max(lo, 0.0))} and {fmt_time(fit.t0 + 5 * tau_f)}).", np.nan)
    V = ds.valid.copy()
    V[held] = False
    test = np.zeros(V.shape, bool)
    test[held] = ds.valid[held]

    def predict(tau_list, fixed_list):
        s = FitSettings(**{**st.__dict__, "taus": list(tau_list), "fixed": list(fixed_list), "fit_irf": False,
                           "fit_t0": False, "fwhm": fit.fwhm, "t0": fit.t0, "robust_errors": False})
        r = global_fit(t, ds.w, ds.D, s, mask=V)
        if not r.converged:
            return None
        return float(np.sqrt(np.mean((ds.D[test] - r.F[test]) ** 2)))
    full = predict(taus, fixed)
    keep = [i for i in range(taus.size) if i != drop]
    simple = predict(taus[keep], fixed[keep]) if keep or st.offset else None
    if full is None or simple is None or simple <= 0:
        return None
    imp = 1 - full / simple
    where = f"{held.size} withheld delays within its decay (up to {fmt_time(fit.t0 + 5 * tau_f)})"
    if imp >= 0.05:
        return (GREEN, f"With the {lab} component, withheld spectra are predicted {100 * imp:.0f} % better ({where}): the "
                       "data support this process. (Evidence for this dataset, not proof the model is right.)", imp)
    if imp >= 0:
        return (YELLOW, f"The {lab} component improves the prediction of withheld spectra by only {100 * imp:.1f} % ({where}): "
                        "the data barely support it.", imp)
    return (RED, f"Withheld spectra are predicted better WITHOUT the {lab} component ({100 * -imp:.1f} %, {where}): "
                 "this component is probably fitting noise.", imp)



def scan_interval(rows):
    """95 % intervals of the free lifetimes from REPEAT SCANS (leave-one-scan-out jackknife, Student-t with n−1
    degrees of freedom), from the robustness rows. Independent repeat scans capture drift that changes from scan to
    scan, which no residual-based estimate can see; in simulations with strong drift these intervals held the true
    lifetime 93–97 % of the time (nominal 95 %), against 80–90 % for residual-based uncertainties.
    Returns list of (low, high) per free lifetime (sorted), and the number of scans; or None if fewer than 3 scans
    were refitted successfully."""
    from scipy.stats import t as student
    if not rows:
        return None
    base = rows[0][1]
    jk = [np.asarray(v, float) for lab, v in rows if lab.startswith("Without scan")]
    n_total = sum(1 for lab, _ in rows if lab.startswith("Without scan"))
    if n_total < 3 or len(jk) != n_total or base is None or any(v is None or v.shape != np.shape(base) for v in jk):
        return None
    th = np.array(jk)
    n = th.shape[0]
    sj = np.sqrt((n - 1) / n * ((th - th.mean(0)) ** 2).sum(0))
    k = float(student.ppf(0.975, n - 1))
    base = np.asarray(base, float)
    return [(float(b - k * s), float(b + k * s)) for b, s in zip(base, sj)], n


def scan_interval_check(rows):
    si = scan_interval(rows)
    if si is None:
        return None
    iv, n = si
    txt = "; ".join(f"{fmt_time(max(lo, 0.0))} – {fmt_time(hi)}" for lo, hi in iv)
    return check(GREEN, "Robustness", "Uncertainty from repeat scans",
                 f"95 % intervals from the {n} repeat scans (leave-one-scan-out, Student-t): {txt}. These include drift that "
                 "changes from scan to scan, which the fit’s own error estimate can’t see; prefer them when they are wider.")



# ------------------------------------------------------------------ checks for series fits with shared lifetimes
def _series_items(dss, taus, sr, offset, artifact, crop=None, every_other=False, fix_response=False):
    """Series items for a refit. crop(k, ds) → boolean row selection (or None for all rows)."""
    from .analysis import SeriesItem
    items = []
    for k, d in enumerate(dss):
        rows = np.ones(d.t.size, bool) if crop is None else crop(k, d)
        cols = slice(None, None, 2) if every_other and d.w.size >= 8 else slice(None)
        D = d.D[rows][:, cols]
        mk = None if d.mask is None else d.mask[rows][:, cols]
        items.append(SeriesItem(d.t[rows], d.w[cols], D, list(taus), bool(offset), bool(artifact), float(sr.t0[k]),
                                float(P.noise_level(d)), mask=mk,
                                fwhm_fixed=float(sr.fwhm[k]) if fix_response else None,
                                t0_fixed=float(sr.t0[k]) if fix_response else None))
    return items


def series_robustness(dss, sr, offset, artifact, shared_irf=False, shared_t0=False, progress=None):
    """Robustness of lifetimes fitted JOINTLY to several datasets: the whole series is refitted from other starting
    values (incl. a long-tail start), with a later start, with the first half of the delays only, with every other
    wavelength and, with three or more datasets, leaving out each dataset in turn. A per-dataset test can't do this:
    in each dataset alone the shared lifetimes are held, and may not even be determinable."""
    from .analysis import series_fit
    base = np.asarray(sr.taus[0], float)
    ref = np.sort(base)
    fw0 = float(np.mean(sr.fwhm))
    rows = [("As fitted (joint)", ref)]
    better, undetermined = [], set()

    def run(label, items, taus, compare=False):
        if progress:
            progress(f"Series robustness: {label}")
        try:
            r = series_fit(items, shared_irf=shared_irf, shared_t0=shared_t0, shared_taus=True, fwhm0=fw0)
        except Cancelled:
            raise
        except Exception:  # noqa: BLE001
            rows.append((label, None))
            return
        if not r.converged or not np.all(np.isfinite(r.taus[0])):
            rows.append((label, None))
            return
        found = np.sort(np.asarray(r.taus[0], float))
        rows.append((label, found))
        # only a DIFFERENT solution with a meaningfully lower misfit (Δχ² > 1) counts; the same solution polished a
        # little further is not evidence of another minimum
        distinct = found.size != ref.size or float(np.max(np.abs(found / ref - 1))) > 0.01
        if compare and distinct and r.cost < sr.cost - max(abs(sr.cost) * 1e-5, 0.5):
            better.append(label)
        if np.any(np.asarray(r.taus[0]) > 50 * max(float(d.t.max()) for d in dss)):
            undetermined.add(label)
    for f in (0.5, 2.0):
        run(f"Start values ×{f:g}", _series_items(dss, base * f, sr, offset, artifact), base * f, compare=True)
    if base.size >= 2:
        lt = base.copy()
        j = int(np.argmax(lt))
        lt[j] = max(lt[j] * 10, 10 * max(float(d.t.max()) for d in dss))
        run("Long-tail starting value", _series_items(dss, lt, sr, offset, artifact), lt, compare=True)
    # as in the single-dataset test: skip the time-zero region, but never so far that the fastest process is gone
    later = [float(sr.t0[k]) + max(min(3 * float(sr.fwhm[k]), float(base.min())), 0.5) for k in range(len(dss))]
    run("Fit after the time-zero region", _series_items(dss, base, sr, offset, artifact, fix_response=True,
        crop=lambda k, d: d.t >= later[k]), base)
    half = [float(sr.t0[k]) + 0.5 * (float(d.t.max()) - float(sr.t0[k])) for k, d in enumerate(dss)]
    run("First half of the delays only", _series_items(dss, base, sr, offset, artifact, fix_response=True,
        crop=lambda k, d: d.t <= half[k]), base)
    run("Every other wavelength", _series_items(dss, base, sr, offset, artifact, every_other=True), base)
    if len(dss) >= 3:
        from .analysis import series_fit as _sf  # noqa: F401
        for k in range(len(dss)):
            keep = [i for i in range(len(dss)) if i != k]
            sub = type(sr)([sr.fwhm[i] for i in keep], sr.fwhm_err, [sr.t0[i] for i in keep], [sr.taus[i] for i in keep],
                           [sr.tau_err[i] for i in keep], sr.shared_irf, sr.shared_t0, sr.shared_taus, sr.cost)
            run(f"Without dataset {k + 1}", _series_items([dss[i] for i in keep], base, sub, offset, artifact), base)
    devs = []
    for lab, v in rows[1:]:
        if v is None or v.size != ref.size:
            continue
        d = np.abs(v / ref - 1)
        devs.append((float(d.max()), int(np.argmax(d)), lab))
    failed = sum(1 for _, v in rows[1:] if v is None)
    if not devs:
        return rows, RED, "None of the joint refits converged, so the stability of the shared lifetimes is unknown."
    worst, i, wv = max(devs)
    lvl = GREEN if worst < 0.05 else (YELLOW if worst < 0.2 else RED)
    if wv in undetermined and worst > 1:
        reason = (f"In the variant “{wv}” the {fmt_time(ref[i])} lifetime is not determined (it runs far beyond the "
                  "measured delays): it rests on a narrow part of the data.")
    else:
        reason = (f"Across {len(devs)} joint refits of the whole series the shared lifetimes moved by at most "
                  f"{100 * worst:.1f} % (the {fmt_time(ref[i])} lifetime, in the variant “{wv}”).")
    if lvl != GREEN:
        reason += " Treat this lifetime as approximate."
    if better:
        lvl = RED
        reason += (f" A lower joint misfit was found from other starting values ({', '.join(better)}): the reported "
                   "solution is not the best of these trials.")
    if failed:
        reason += f" {failed} variant(s) did not converge."
    return rows, lvl, reason


def series_holdout(dss, sr, offset, artifact, shared_irf=False, shared_t0=False, block=2, period=4, phases=None):
    """Prediction of WITHHELD spectra for a series with shared lifetimes. For each shared lifetime τ, blocks of
    delays within its decay (after the time-zero region, up to time zero + 5τ) are withheld in every dataset; the
    series is fitted with and without τ (time resolutions and time zeros held at the joint fit) and must predict
    them. Errors are scaled by each dataset's noise and pooled. Returns (level, message, improvement) per lifetime
    and an overall (level, message, best improvement) — evidence for these data, not proof the model is right."""
    from .analysis import series_fit, global_fit, FitSettings
    taus = np.asarray(sr.taus[0], float)
    results = []
    for j in np.argsort(taus):
        tau = float(taus[j])
        held_all, valid_all = [], []
        for k, d in enumerate(dss):
            lo = float(sr.t0[k]) + 3 * float(sr.fwhm[k])
            region = np.where((d.t > lo) & (d.t <= float(sr.t0[k]) + 5 * tau))[0]
            held_all.append(region)
        if sum(r.size for r in held_all) < 4 * block * period:
            results.append((GREY, f"{fmt_time(tau)}: too few delays within its decay to test it on withheld spectra.", np.nan))
            continue
        num = den = 0.0
        for ph in (range(period) if phases is None else phases):     # every block is withheld exactly once
            masks, helds = [], []
            for k, d in enumerate(dss):
                region = held_all[k]
                blocks = [region[i:i + block] for i in range(0, region.size, block)]
                chosen = [b for i, b in enumerate(blocks) if i % period == ph]
                held = np.concatenate(chosen) if chosen else np.array([], int)
                V = d.valid.copy()
                V[held] = False
                masks.append(V)
                helds.append(held)

            def predict(tl):
                if len(tl) == 0 and not offset:
                    return None
                its = _series_items(dss, tl, sr, offset, artifact, fix_response=True)
                for it, V in zip(its, masks):
                    it.mask = V
                rr = series_fit(its, shared_irf=False, shared_t0=False, shared_taus=True, fwhm0=float(np.mean(sr.fwhm)))
                sse = 0.0
                for k, d in enumerate(dss):
                    if helds[k].size == 0:
                        continue
                    f = global_fit(d.t, d.w, d.D, FitSettings(list(rr.taus[k]), fixed=[True] * len(tl), offset=bool(offset),
                                   artifact=bool(artifact), sequential=False, fwhm=float(sr.fwhm[k]), fit_irf=False,
                                   t0=float(sr.t0[k]), fit_t0=False, robust_errors=False), mask=masks[k])
                    test = np.zeros(d.D.shape, bool)
                    test[helds[k]] = d.valid[helds[k]]
                    sse += float(np.sum(((d.D[test] - f.F[test]) / max(P.noise_level(d), 1e-12)) ** 2))
                return sse
            full = predict(list(taus))
            simple = predict([x for i, x in enumerate(taus) if i != j])
            if full is None or simple is None:
                continue
            num += full
            den += simple
        if den <= 0:
            results.append((GREY, f"{fmt_time(tau)}: could not be tested.", np.nan))
            continue
        imp = 1 - np.sqrt(num / den)
        lvl = GREEN if imp >= 0.05 else (YELLOW if imp >= 0 else RED)     # same thresholds as the single-dataset test
        word = ("supported" if lvl == GREEN else "barely supported" if lvl == YELLOW else "not supported (fits noise)")
        results.append((lvl, f"{fmt_time(tau)}: withheld spectra predicted {100 * imp:+.1f} % better with it ({word})", imp))
    order = {RED: 3, YELLOW: 2, GREEN: 1, GREY: 0}
    tested = [r for r in results if r[0] != GREY]
    overall = max(tested, key=lambda r: order[r[0]])[0] if tested else GREY
    msg = ("Joint test on withheld spectra of all datasets (each lifetime left out in turn): " + "; ".join(r[1] for r in results)
           + ". Evidence for these data, not proof the model is right.")
    return results, (overall, msg, max((r[2] for r in tested), default=np.nan))


SERIES_CROSS_NOTE = ("Not applicable: these lifetimes were determined jointly from several datasets. KiMoPack fits one "
                     "dataset at a time, where shared lifetimes need not be determinable, so a disagreement would not "
                     "indicate an error. The joint robustness and withheld-spectra checks test this fit instead.")
