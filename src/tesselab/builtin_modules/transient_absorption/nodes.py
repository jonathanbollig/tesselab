"""
Transient absorption as Tesselab nodes, computed by the engine of TA Workbench (Arijit Mukherjee; the package tawb/
next to this file is an unchanged copy of its Qt-free part, bridge.py converts between the two).

    TA file ──> Corrections ──┬──> Explorer (view: map with crosshair, spectrum, kinetic)
    Solvent file ──┘          ├──> Chirp (view: the data before the chirp correction, onsets picked there)
                              ├──> SVD and lifetime density ──> SVD view
                              ├──> Automatic analysis ──┬──> Fit view (spectra, kinetic, profiles, residual, report)
                              ├──> Global fit ──────────┘
                              ├──> Target model ──┬──> Target view
                              └──> KiMoPack fit ──┘

Every number comes from the engine, called as TA Workbench's own window calls it (the same functions in the same
order), so the results are the same; tests/test_ta_module.py compares them with the original where it is at hand.
Analysis variables carry what several nodes share: the pump wavelength, the picked chirp onsets, the cursors.
"""
import html
import json
import os
from types import SimpleNamespace

import numpy as np

import tesselab
from tesselab import (P, Plot, PlotSpec, Panel, Axis, Line, Lines, Points, Heatmap, HLine, VLine, Text, Style,
                      Signature, Var, Result, Crosshair, Pick, Cursor, note_only)

from . import bridge
from .bridge import PS, NM
from .tawb import analysis as A
from .tawb import auto, cancel
from .tawb import engine as E
from .tawb import io as tio
from .tawb import kimopack_bridge as KB
from .tawb import processing as tproc
from .tawb import quality as Q

DELAY = Axis("Delay", "s", display="ps", scale="linlog", linthresh=1e-12)
WAVELENGTH = Axis("Wavelength", "m", display=["nm", "cm-1", "eV"])
DA = Axis("ΔA", "OD", display="mOD")
DATA = Signature(dA=Var("delay", "wavelength"), delay=Var("delay", units="s"), wavelength=Var("wavelength", units="m"),
                 help="A ΔA matrix over delay and wavelength.")
OPTIONAL_DATA = dict(dA=Var("delay", "wavelength"), delay=Var("delay", units="s"),
                     wavelength=Var("wavelength", units="m"), optional=True)
FIT = dict(model=Var("delay", "wavelength"), eads=Var("component", "wavelength"), tau=Var("lifetime"))
UNITS = {"auto": "as detected"}


def _engine_call(function, *args, **kwargs):
    """An engine function, with its Cancel flag cleared (it is the process's own; nothing here sets it)."""
    cancel.reset()
    return function(*args, **kwargs)


def _time(seconds):
    return Q.fmt_time(seconds / PS)


def _with_error(seconds, error):
    """A time with its error in one unit: '1.50 ± 0.01 ps', '1.39 ± 0.10 ns'."""
    unit, factor = ("ns", 1e-9) if abs(seconds) >= 1e-9 else ("ps", PS)
    if not np.isfinite(error):
        return f"{seconds / factor:.3g} {unit} (no error estimate)"
    return f"{seconds / factor:.3g} ± {error / factor:.2g} {unit}"


# --- reading -----------------------------------------------------------------------------------------------------------
class TAFile(tesselab.Reader):
    name = "TA file"
    help = ("Reads a transient absorption measurement: a HARPIA experiment file with its scans (.dat), a HARPIA matrix, "
            "a Surface Xplorer file (.ufs or .csv), or any text matrix of delays × wavelengths. Layout and units are "
            "detected; set them here where the detection is wrong.")
    params = [P.Path("file", filter="TA data (*.dat *.ufs *.csv *.txt *.tsv *.asc)", help="The measurement."),
              P.Choice("delay_unit", "auto", options={**UNITS, "fs": "fs", "ps": "ps", "ns": "ns", "us": "µs"},
                       help="The unit of the delays in the file. A wrong delay unit is the most common import error."),
              P.Choice("signal_unit", "auto", options={**UNITS, "mOD": "mOD", "OD": "OD", "uOD": "µOD"},
                       help="The unit of ΔA in the file. A file that does not say is taken as OD when all its values "
                            "are below 0.5."),
              P.Choice("spectral_unit", "auto", options={**UNITS, "nm": "nm", "cm-1": "cm⁻¹", "eV": "eV"},
                       help="The unit of the spectral axis in the file.", advanced=True),
              P.Choice("layout", "auto", options={**UNITS, "rows": "one row per delay", "columns": "one column per delay"},
                       help="Which axis of a text matrix is the delay.", advanced=True)]
    outputs = ["measured"]

    def run(self, inputs, params):
        if not params.file:
            tesselab.diagnostic("info", "No file is set.", code="no-file")
            return {}

        def chosen(value):
            return None if value == "auto" else value

        raw, detected, notes = bridge.read(
            params.file, chosen(params.delay_unit), chosen(params.signal_unit), chosen(params.spectral_unit),
            None if params.layout == "auto" else params.layout == "rows",
            os.path.splitext(os.path.basename(params.file))[0])
        scans = "" if raw.scans is None else f", {raw.scans.shape[0]} scans"
        tesselab.diagnostic("info", f"{detected['format']}: {raw.t.size} delays × {raw.w.size} spectral points{scans}; "
                                    f"delays in {detected['time_unit']}, signal in {detected['signal_unit']}, spectral "
                                    f"axis in {detected['spec_unit']}.", code="format")
        for note in notes:
            tesselab.diagnostic("info", note, code="import-note")
        return {"measured": bridge.to_xr(raw, scans=True)}


# --- corrections -------------------------------------------------------------------------------------------------------
def _ps(name, default, **kwargs):
    return P.Float(name, default, unit="s", display="ps", **kwargs)


def _nm_ranges(name, **kwargs):
    return P.Ranges(name, unit="m", display="nm", **kwargs)


STEPS = [
    P.Step("background", "Background subtraction", [_ps("before", -1e-12, help="Delays up to here are averaged.")],
           help="Subtract, per wavelength, the mean of the delays before the pump arrives."),
    P.Step("solvent", "Solvent subtraction",
           [P.Float("scale", 1.0, help="The solvent signal is multiplied by this."),
            _ps("shift", 0.0, help="The solvent scan is shifted by this delay."),
            _ps("background_before", None, optional=True, help="Subtract the solvent scan's own background first: the "
                                                                "mean of its delays up to here (empty: not).")],
           help="Subtract the solvent scan (the node's solvent input), which removes the coherent artifact."),
    P.Step("spectral_crop", "Spectral range", [P.Range("range", optional=True, unit="m", display="nm")],
           help="Keep only this part of the spectrum."),
    P.Step("mask", "Remove regions", [_nm_ranges("regions")],
           help="Spectral ranges left out, e.g. scattered pump light (also at twice the pump wavelength)."),
    P.Step("time_shift", "Time-zero shift", [_ps("shift", 0.0)], help="Shift all delays: this delay becomes zero."),
    P.Step("delay_crop", "Delay range", [P.Range("range", optional=True, unit="s", display="ps")],
           help="Keep only these delays."),
    P.Step("remove_delays", "Remove delays", [P.Ranges("ranges", unit="s", display="ps")],
           help="Leave out delays (outliers)."),
    P.Step("bin", "Spectral binning", [P.Int("n", 2, min=1)], help="Average every n spectral points."),
    P.Step("bin_time", "Bin delays", [P.Int("n", 2, min=1)], help="Average every n delays."),
    P.Step("smooth", "Spectral smoothing", [P.Int("window", 5, min=3)],
           help="Savitzky–Golay smoothing over this many spectral points."),
    P.Step("smooth_time", "Smooth along delay", [P.Int("n", 1, min=1)], help="Mean over ± n delays."),
    P.Step("scale", "Scale", [P.Float("factor", 1.0)], help="Multiply the signal."),
    P.Step("time_scale", "Rescale delay axis", [P.Float("factor", 1.0)], help="Multiply the delays."),
    P.Step("normalize", "Normalise",
           [P.Choice("mode", "global_max", options={"global_max": "the whole dataset to its maximum",
                                                    "global_min": "the whole dataset to its minimum",
                                                    "traces_max": "each kinetic to its maximum",
                                                    "traces_min": "each kinetic to its minimum",
                                                    "spectra_max": "each spectrum to its maximum",
                                                    "spectra_min": "each spectrum to its minimum"})],
           help="Normalise the signal."),
    P.Step("spec_units", "Spectral axis units", [P.Choice("to", "cm-1", options={"nm": "nm", "cm-1": "cm⁻¹", "eV": "eV"})],
           help="The axis the analysis works on (infrared data: cm⁻¹). Every plot can show any unit regardless."),
    P.Step("rebaseline", "Baseline from signal-free regions",
           [_nm_ranges("regions"), P.Int("order", 0, min=0, max=2, help="0 constant, 1 straight line, 2 quadratic.")],
           help="At every delay a baseline through these ranges is subtracted. It removes offsets that change with "
                "delay, and any real signal inside the ranges."),
    P.Step("wavecal", "Wavelength calibration",
           [P.Float("offset", 0.0, unit="m", display="nm"), P.Float("slope", 1e-9, unit="m", display="nm")],
           help="Wavelength = offset + slope × pixel."),
]


class Corrections(tesselab.Node):
    name = "Corrections"
    help = ("The corrections of a TA measurement, as a list of steps applied from the top down to the untouched "
            "measurement. With the automatic corrections on, missing ones are added: background subtraction, removal "
            "of scattered pump light, and a provisional chirp correction estimated from the sample (infrared data "
            "get wavenumbers and no chirp correction instead). Chirp onsets picked in the Chirp view replace the estimate.")
    inputs = {"measured": DATA,
              "solvent": Signature(**OPTIONAL_DATA, help="A solvent-only scan, for the solvent subtraction step.")}
    params = [P.Bool("automatic", True, label="automatic corrections",
                     help="Add the corrections that are missing (see the node's messages for what was added). Your "
                          "own steps are never changed."),
              P.Float("pump_wavelength", None, optional=True, unit="m", display="nm", label="pump wavelength",
                      help="Used to find scattered pump light. Empty: as the file states it, if it does."),
              P.Steps("steps", [], kinds=STEPS, help="Applied from the top down."),
              P.Points("chirp_onsets", label="chirp onsets",
                       help="(delay, wavelength) where the signal starts, picked in the Chirp view. With more points "
                            "than the polynomial's order they make the chirp correction."),
              P.Int("chirp_order", 2, min=1, max=5, label="chirp polynomial order",
                    help="The order of the polynomial through the picked onsets.")]
    outputs = ["corrected", "before_chirp"]

    def run(self, inputs, params):
        raw = bridge.from_xr(inputs.measured)
        context, solvent_name = {}, None
        if "solvent" in inputs:
            solvent = bridge.from_xr(inputs.solvent)
            context, solvent_name = {"raw": {"solvent": solvent}}, solvent.name
        elif any(step["kind"] == "solvent" and step["on"] for step in params.steps):
            tesselab.warning("The solvent subtraction needs a solvent scan: set the file of the solvent reader.",
                             code="no-solvent")
        steps = bridge.engine_steps(params.steps, raw.spec_unit, params.chirp_onsets or (), params.chirp_order,
                                    solvent_name)
        if 0 < len(params.chirp_onsets or ()) <= params.chirp_order:
            tesselab.warning(f"A chirp polynomial of order {params.chirp_order} needs at least "
                             f"{params.chirp_order + 1} picked onsets; so far the picked ones are not used.",
                             code="chirp-points")
        if params.automatic:
            pump = bridge.sig(params.pump_wavelength / NM) if params.pump_wavelength else \
                tio.setup_info(raw).get("pump_nm")
            steps, notes = auto.propose_corrections(raw, steps, context, pump)
            for note in notes:
                tesselab.diagnostic("info", note, code="auto-correction")
        corrected = tproc.apply_pipeline(raw, steps, context)
        for message in corrected.meta.get("warnings", []):
            tesselab.warning(message, code="processing")
        lines = bridge.describe_steps(steps, raw.spec_unit)
        out = bridge.to_xr(corrected)
        out.attrs["steps"] = json.dumps(steps)
        out.attrs["step_lines"] = json.dumps(lines)
        before = tproc.apply_pipeline(raw, steps, context, stop_before_type="chirp")
        picking = bridge.to_xr(before)
        chirp = bridge.chirp_curve(steps, before)
        if chirp is not None:
            points, curve = chirp
            order = np.argsort(bridge.wavelength_m(before.w, before.spec_unit), kind="stable")
            picking["chirp_time_zero"] = ("wavelength", curve[order] * PS, {"units": "s"})
            if points:
                points = np.asarray(points, float)
                picking["onset_delay"] = ("onset", points[:, 1] * PS, {"units": "s"})
                picking["onset_wavelength"] = ("onset", bridge.wavelength_m(points[:, 0], before.spec_unit),
                                               {"units": "m"})
        return {"corrected": out, "before_chirp": picking}


# --- SVD and lifetime density ----------------------------------------------------------------------------------------
class Screening(tesselab.Node):
    name = "SVD and lifetime density"
    help = ("What the automatic analysis looks at first: the singular value decomposition, each component labelled as "
            "signal, early-time (around time zero) or noise against the noise measured before time zero; and the "
            "lifetime density, a model-free scan of which timescales carry amplitude.")
    inputs = {"corrected": DATA}
    params = [_ps("irf_guess", 0.2e-12, label="time resolution (guess)", min=0.0,
                  help="A first guess of the instrument response (FWHM); it sets what counts as early.")]
    outputs = ["screening"]
    views = ["svd-view"]

    def run(self, inputs, params):
        ds = bridge.from_xr(inputs.corrected)
        guess = bridge.sig(params.irf_guess / PS)
        if ds.mask is not None and not ds.mask.all():  # as auto.analyse: screening needs a complete matrix
            ds = ds.copy()
            ds.D = tproc.fill_from_measured(ds.D, ds.t, ds.mask)
        noise = tproc.noise_level(ds)
        sv = A.svd_analysis(ds.t, ds.D, noise, early_window=max(0.5, 3 * guess))
        n_above = int((sv.s > 1.15 * sv.floor).sum())
        lda = None
        try:
            lda = A.lifetime_density(ds.t, ds.D, max(2 * guess, 0.25), k=max(4, min(10, n_above + 1)))
        except ValueError as error:
            tesselab.warning(f"No lifetime density: {error}", code="no-lda")
        if sv.s[0] < 1.15 * sv.floor:
            tesselab.warning(f"The strongest pattern in the data (singular value {sv.s[0]:.3g}) does not rise clearly "
                             f"above what noise of this size produces ({sv.floor:.3g}).", code="no-signal")
        return {"screening": bridge.svd_to_xr(ds, sv, lda)}


# --- fits ----------------------------------------------------------------------------------------------------------------
TAU_RESULTS = [Result(f"tau_{k}", label=f"τ{k}", unit="s", display="ps", error=f"tau_{k}_err", output="fit", digits=3)
               for k in (1, 2, 3, 4, 5)] + \
              [Result("irf_fwhm", label="IRF", unit="s", display="ps", error="irf_fwhm_err", output="fit", digits=3)]
FIT_INPUTS = {"corrected": DATA,
              "measured": Signature(**OPTIONAL_DATA, help="The measurement as read: for the checks of the data and, "
                                                          "with scans, the leave-one-scan-out refits."),
              "solvent": Signature(**OPTIONAL_DATA, help="The solvent scan, if the corrections subtract one (the "
                                                         "leave-one-scan-out refits repeat the corrections).")}


def _judge(inputs, ds, fit, robustness, report_html="", outcome="ok"):
    """The checks of a fit, in the order TA Workbench's window runs them, and the one-sentence summary. Returns the
    checks Dataset and reports the yellow and red ones as the node's messages."""
    raw = bridge.from_xr(inputs.measured) if "measured" in inputs else None
    steps = json.loads(inputs.corrected.attrs.get("steps", "[]"))
    context = {"raw": {"solvent": bridge.from_xr(inputs.solvent)}} if "solvent" in inputs else {}
    checks = Q.data_checks(raw, ds, steps) if raw is not None else []
    checks += Q.fit_checks(fit, tproc.noise_level(ds), float(ds.t.max()))
    for check in (Q.residual_check(fit, ds.valid), Q.fast_change_check(ds, fit)):
        if check is not None:
            checks.append(check)
    summary = Q.summary_sentence(fit.tau, fit.settings.offset, float(ds.t.max() - fit.t0))
    rows = []
    if robustness:
        def rebuild(matrix):
            again = raw.copy()
            again.D, again.mask = tproc.with_missing(matrix, again.t, raw.mask)
            return tproc.apply_pipeline(again, steps, context)

        try:
            robust = _engine_call(Q.robustness, ds, fit.settings, rebuild if raw is not None else None,
                                  raw.scans if raw is not None else None)
        except Exception as error:  # an extra test never blocks the result (as in TA Workbench)
            robust = ([], Q.GREY, f"The robustness test could not run: {error}")
        rows = robust[0]
        checks.append(Q.check(robust[1], "Robustness", "Stability of the lifetimes", robust[2]))
        try:
            held = Q.holdout_test(ds, fit)
        except Exception:
            held = None
        if held:
            checks.append(Q.check(held[0], "Robustness", "Prediction of withheld spectra", held[1]))
        interval = Q.scan_interval_check(rows) if rows else None
        if interval is not None:
            checks.append(interval)
        summary = Q.summary_with_caveat(summary, fit, robust)
    if outcome == "not_defensible":
        summary = ("No defensible kinetic estimate: no candidate model passed every check. The simplest model is "
                   "shown for inspection only.")
    for check in checks:  # a red check is a warning about the result, not a failure of the node
        if check["level"] in (Q.YELLOW, Q.RED):
            tesselab.diagnostic("info" if check["level"] == Q.YELLOW else "warning",
                                f"{'Caveat' if check['level'] == Q.YELLOW else 'Red check'}: {check['title']}. "
                                f"{check['reason']}", code="check")
    lines = json.loads(inputs.corrected.attrs.get("step_lines", "[]"))
    out = bridge.checks_to_xr(checks, summary, report_html, rows)
    out.attrs["corrections"] = json.dumps(lines)
    return out


class AutomaticAnalysis(tesselab.Node):
    name = "Automatic analysis"
    help = ("Chooses and fits a kinetic model by itself: it measures the noise, counts the components (SVD), takes "
            "starting lifetimes from the lifetime density, fits 1 to 5 lifetimes with and without a long-lived "
            "component and a time-zero artifact, rejects models that fail a sanity rule (not converged, faster than "
            "the time resolution, at a limit, too close, too uncertain) and takes the lowest information criterion. "
            "Then it tests the result: refits from other starts and windows, withheld spectra, residual structure. "
            "It takes from several seconds to a minute, so it runs when asked (Run).")
    inputs = FIT_INPUTS
    params = [_ps("irf_guess", 0.2e-12, label="time resolution (guess)", min=0.0,
                  help="A first guess of the instrument response (FWHM)."),
              _ps("irf_fixed", None, optional=True, label="time resolution (fixed)",
                  help="Hold the time resolution at a measured value (e.g. from a solvent scan). Empty: fitted."),
              _ps("time_zero_fixed", None, optional=True, label="time zero (fixed)", advanced=True,
                  help="Hold time zero. Empty: fitted."),
              P.Bool("robustness", True, label="test robustness",
                     help="Refit under other starting values, fit windows and channels, and leaving out each scan.")]
    outputs = ["fit", "checks"]
    key_results = TAU_RESULTS
    run_on = "button"
    cache = "disk"

    def run(self, inputs, params):
        ds = bridge.from_xr(inputs.corrected)
        guess = bridge.sig(params.irf_guess / PS)
        result = _engine_call(
            auto.analyse, ds, fwhm_guess=guess if 0.03 < guess < 2 else 0.2, sequential=True,
            irf_fixed=None if params.irf_fixed is None else bridge.sig(params.irf_fixed / PS),
            t0_fixed=None if params.time_zero_fixed is None else bridge.sig(params.time_zero_fixed / PS))
        for note in result.notes:
            tesselab.diagnostic("info", note, code="auto-note")
        fit = result.best
        if fit is None:
            tesselab.warning("No signal resolved above the noise; no kinetic model was fitted.", code="no-signal")
            checks = bridge.checks_to_xr([], "No signal resolved above the noise; no kinetic model was fitted.",
                                         result.report_html)
            return {"checks": checks}
        settings = fit.settings  # as the window does before its robustness test: the fitted values are the start
        settings.taus, settings.fwhm, settings.t0 = list(fit.tau), fit.fwhm, fit.t0
        checks = _judge(inputs, ds, fit, params.robustness, result.report_html, result.outcome)
        return {"fit": bridge.fit_to_xr(ds, fit), "checks": checks}


class GlobalFit(tesselab.Node):
    name = "Global fit"
    help = ("A global fit of a model you choose: lifetimes shared by all wavelengths, convolved with a Gaussian "
            "instrument response, optionally a long-lived component and the time-zero artifact. Both sets of spectra "
            "are returned: EADS (sequential, A → B → C) and DAS (parallel). The fit starts from several qualitatively "
            "different points; other solutions it finds are reported. Without starting lifetimes it starts from the "
            "fit connected to its start input (the automatic analysis).")
    inputs = {**FIT_INPUTS,
              "start": Signature(**FIT, optional=True, help="A fit whose lifetimes, time resolution and time zero are "
                                                            "the starting values while no lifetimes are given here.")}
    params = [P.Floats("lifetimes", [], unit="s", display="ps",
                       help="Starting lifetimes, one per component (e.g. '1, 100' ps). Empty: those of the start "
                            "fit, with its long-lived component and artifact."),
              P.Choice("model", "sequential", options={"sequential": "sequential (EADS)", "parallel": "parallel (DAS)"},
                       help="Which spectra the fit is judged on and the views show first. The lifetimes are the same."),
              P.Bool("long_lived", False, label="long-lived component",
                     help="A component that does not decay within the measured window."),
              P.Bool("artifact", True, label="time-zero artifact",
                     help="Model the coherent artifact around time zero separately (a Gaussian and its derivatives)."),
              _ps("irf_fwhm", 0.2e-12, label="time resolution", min=0.0, help="The instrument response (FWHM), or its start."),
              P.Bool("fit_irf", True, label="fit time resolution"),
              _ps("time_zero", 0.0, label="time zero", help="Time zero, or its start."),
              P.Bool("fit_time_zero", True, label="fit time zero"),
              P.Range("fit_range", optional=True, unit="s", display="ps", label="fit range",
                      help="The delays fitted. Empty: all."),
              P.Ints("fixed", [], label="fixed lifetimes", help="The numbers of the lifetimes held (e.g. '2')."),
              P.Bool("several_starts", True, label="several starting points", advanced=True,
                     help="Fit from qualitatively different starts and keep the best (as TA Workbench's Run global fit)."),
              P.Bool("robustness", True, label="test robustness",
                     help="Refit under other starting values, fit windows and channels, and leaving out each scan.")]
    outputs = ["fit", "checks"]

    def run(self, inputs, params):
        ds = bridge.from_xr(inputs.corrected)
        taus = [bridge.sig(tau / PS) for tau in params.lifetimes]
        long_lived, artifact = params.long_lived, params.artifact
        fwhm, t0 = bridge.sig(params.irf_fwhm / PS), bridge.sig(params.time_zero / PS)
        if not taus:
            if "start" not in inputs:
                tesselab.diagnostic("info", "Nothing fitted yet: type starting lifetimes (e.g. '1, 100' ps), or run "
                                    "the automatic analysis, whose result is then the start.", code="no-start")
                return {}
            start = inputs.start
            taus = [float(tau) for tau in start.tau_ps.values]
            long_lived, artifact = bool(start.attrs["long_lived"]), bool(start.attrs["artifact"])
            fwhm, t0 = float(start.irf_fwhm_ps), float(start.time_zero_ps)
            tesselab.diagnostic("info", "Started from the connected fit: " +
                                (", ".join(f"{tau:.3g} ps" for tau in taus) or "no finite lifetime") +
                                (", long-lived component" if long_lived else "") + ".", code="start")
        low, high = _range_ps(params.fit_range)
        settings = A.FitSettings(
            taus=taus, sequential=params.model == "sequential", offset=long_lived, fwhm=fwhm, fit_irf=params.fit_irf,
            t0=t0, fit_t0=params.fit_time_zero, artifact=artifact,
            t_start=low, t_end=high,
            fixed=[k + 1 in params.fixed for k in range(len(taus))] if params.fixed else None)
        fitter = A.multistart_fit if params.several_starts else A.global_fit
        fit = _engine_call(fitter, ds.t, ds.w, ds.D, settings, mask=ds.mask)
        if not Q.accepted(fit):
            tesselab.warning("The optimiser did not converge, so these parameters are not a completed fit and should "
                             f"not be used. {fit.message} Try other starting values or a simpler model.",
                             code="not-converged")
        for k, other in enumerate(getattr(fit, "alternatives", None) or [], 1):
            tesselab.warning(f"Another solution {k}: " + ", ".join(f"{tau:.3g} ps" for tau in other["tau"]) +
                             f"; misfit {other['rss_rel']:+.1%}" +
                             ("; a lifetime at its limit" if other.get("at_bounds") else "") + ".", code="alternative")
        checks = _judge(inputs, ds, fit, params.robustness and Q.accepted(fit))
        return {"fit": bridge.fit_to_xr(ds, fit), "checks": checks}


# --- target models -----------------------------------------------------------------------------------------------------
MECHANISM_HELP = ("The reaction scheme, one arrow per line with its starting time constant in ps:\n"
                  "A -> B: 4\nB -> ground: 600 fixed\nstart: A\n"
                  "States are named as they appear; 'ground' is the ground state; 'fixed' holds a time constant; "
                  "'start:' names what the pump fills (default: the first state; 'start: A=0.7, B=0.3'). "
                  "Back-reactions and branching are more arrows. Empty: the sequential scheme of the connected fit.")
START_FIT = Signature(**FIT, optional=True, help="A global fit: its time resolution and time zero are used, and its "
                                                 "lifetimes make the sequential scheme while no mechanism is written.")


def _mechanism(inputs, params):
    """(Mechanism, time resolution in ps, time zero in ps) of a target node, from its text or the connected fit."""
    start = inputs.fit if "fit" in inputs else None
    if params.mechanism.strip():
        mechanism = bridge.parse_mechanism(params.mechanism, params.artifact)
    elif start is not None:
        mechanism = KB.Mechanism.sequential([float(tau) for tau in start.tau_ps.values],
                                            bool(start.attrs["long_lived"]), params.artifact)
        mechanism.validate()
        tesselab.diagnostic("info", "Mechanism from the connected fit:\n" + bridge.mechanism_text(mechanism),
                            code="mechanism")
    else:
        tesselab.diagnostic("info", "Nothing fitted yet: write a mechanism (e.g. 'A -> B: 4' and 'B -> ground: 600'), "
                            "or get a result from the connected fit, whose sequential scheme is then the start.",
                            code="no-start")
        return None, None, None
    fwhm = bridge.sig(params.irf_fwhm / PS) if params.irf_fwhm is not None else \
        float(start.irf_fwhm_ps) if start is not None else 0.2
    t0 = bridge.sig(params.time_zero / PS) if params.time_zero is not None else \
        float(start.time_zero_ps) if start is not None else 0.0
    return mechanism, fwhm, t0


def _target_params(fit_irf):
    return [P.Str("mechanism", "", multiline=True, help=MECHANISM_HELP),
            P.Bool("artifact", True, label="time-zero artifact", help="Model the coherent artifact separately."),
            _ps("irf_fwhm", None, optional=True, label="time resolution", help="Empty: that of the connected fit."),
            P.Bool("fit_irf", fit_irf, label="fit time resolution"),
            _ps("time_zero", None, optional=True, label="time zero", help="Empty: that of the connected fit."),
            P.Bool("fit_time_zero", fit_irf, label="fit time zero"),
            P.Range("fit_range", optional=True, unit="s", display="ps", label="fit range", help="Empty: all delays.")]


def _range_ps(fit_range):
    if not fit_range:
        return -np.inf, np.inf
    return bridge.sig(fit_range[0] / PS), bridge.sig(fit_range[1] / PS)


class TargetModel(tesselab.Node):
    name = "Target model"
    help = ("Fits a reaction scheme you write: states, arrows between them or to the ground state, what the pump "
            "fills. Populations are exact for any first-order scheme (branching, back-reactions, cycles); the species "
            "spectra are solved for every trial set of time constants. After the fit it says which time constants "
            "the data determine and which they do not.")
    inputs = {"corrected": DATA, "fit": START_FIT}
    params = _target_params(False) + [
        P.Str("constraints", "", multiline=True,
              help="Spectral constraints, one per line, ranges in nm: 'A = 0: 400 - 450' (the spectrum of A is zero "
                   "there), 'B = C: 500 - 520' (two spectra are equal there). Branching ratios usually need one."),
        P.Choice("weight_mode", "none", label="time-zero region",
                 options={"none": "full weight", "uniform": "left out", "gaussian": "down-weighted smoothly"},
                 help="How much the delays around time zero count."),
        _ps("weight_width", 0.3e-12, label="width of that region", min=0.0),
        P.Bool("noise_weight", False, label="trust noisy wavelengths less", help="Weight wavelengths by 1/noise²."),
        P.Bool("chirp_refine", False, label="refine the chirp",
               help="Fit a small residual chirp: rates first, then the chirp, then both.")]
    outputs = ["target"]
    views = ["target-view"]

    def run(self, inputs, params):
        ds = bridge.from_xr(inputs.corrected)
        mechanism, fwhm, t0 = _mechanism(inputs, params)
        if mechanism is None:
            return {}
        low, high = _range_ps(params.fit_range)
        settings = E.TargetSettings(
            mechanism, fwhm=fwhm, fit_irf=params.fit_irf, t0=t0, fit_t0=params.fit_time_zero, t_start=low, t_end=high,
            artifact=params.artifact, chirp_refine=params.chirp_refine, weight_mode=params.weight_mode,
            weight_width=bridge.sig(params.weight_width / PS), noise_weight=params.noise_weight,
            constraints=bridge.parse_constraints(params.constraints, mechanism, ds.spec_unit))
        noise = None
        if params.noise_weight:  # as TA Workbench's panel: the scatter before time zero, per wavelength
            before = ds.D[ds.t < -0.3]
            noise = before.std(0) if before.shape[0] >= 4 else None
        result = _engine_call(E.fit_target, ds.t, ds.w, ds.D, settings, noise=noise, mask=ds.mask)
        for note in result.notes:
            tesselab.diagnostic("warning" if result.converged else "error", note, code="target-note")
        for label, _, tau, rel in result.rates:
            error = "" if not np.isfinite(rel) else f" ± {100 * rel:.0f} %"
            tesselab.diagnostic("info", f"{label}: {Q.fmt_time(tau)}{error}", code="rate")
        for source, target, share in result.branching:
            if share < 0.999:
                tesselab.diagnostic("info", f"{source} → {target}: {100 * share:.0f} % of the decay of {source}",
                                    code="branching")
        return {"target": bridge.target_to_xr(ds, result)}


class KimopackFit(tesselab.Node):
    name = "KiMoPack fit"
    help = ("The same model fitted independently by KiMoPack (Müller et al., J. Phys. Chem. A 2022, 126, 4087; please "
            "cite it when publishing its fits), as a cross-check. Without a mechanism written here it fits the "
            "sequential model of the connected fit and compares the lifetimes. KiMoPack is slow, so it runs when "
            "asked (Run); it must be installed (pip install KiMoPack).")
    inputs = {"corrected": DATA, "fit": START_FIT}
    params = _target_params(True) + [
        P.Choice("optimizer", "nelder", options={"nelder": "Nelder–Mead (KiMoPack's default)",
                                                 "least_squares": "least squares", "ampgo": "AMPGO (global, slow)"},
                 advanced=True)]
    outputs = ["target"]
    run_on = "button"
    cache = "disk"

    def run(self, inputs, params):
        if KB.load() is None:
            tesselab.warning(f"KiMoPack is not installed here ({KB.last_error()}), so there is no independent "
                             f"cross-check. To get it, install it into the environment Tesselab runs in: "
                             f"pip install KiMoPack=={KB.TESTED_VERSION}", code="no-kimopack")
            return {}
        ds = bridge.from_xr(inputs.corrected)
        if not params.mechanism.strip() and "fit" in inputs and params.irf_fwhm is None and params.time_zero is None \
                and not params.fit_range:
            start = inputs.fit  # the cross-check of TA Workbench: the fit's own model, compared lifetime by lifetime
            stand_in = SimpleNamespace(
                tau=start.tau_ps.values, fwhm=float(start.irf_fwhm_ps), t0=float(start.time_zero_ps),
                settings=SimpleNamespace(offset=bool(start.attrs["long_lived"]), artifact=bool(start.attrs["artifact"]),
                                         fit_irf=bool(start.attrs["fit_irf"])))
            result, level, reason = Q.crosscheck(ds, stand_in, KB)
            tesselab.diagnostic({Q.GREEN: "info", Q.GREY: "info", Q.YELLOW: "warning"}.get(level, "error"), reason,
                                code="crosscheck")
            if result is None:
                return {}
        else:
            mechanism, fwhm, t0 = _mechanism(inputs, params)
            if mechanism is None:
                return {}
            low, high = _range_ps(params.fit_range)
            if ds.mask is not None:  # KiMoPack cannot skip single cells: only completely measured delays
                rows = ds.mask.all(1)
                ds = tio.Dataset(ds.t[rows], ds.w, ds.D[rows], ds.name, ds.spec_unit, dict(ds.meta))
            result = KB.fit(ds, KB.KMPSettings(kind="target", mechanism=mechanism, fwhm=fwhm, fit_irf=params.fit_irf,
                                               t0=t0, fit_t0=params.fit_time_zero, t_start=low, t_end=high,
                                               optimizer=params.optimizer))
        for label, _, tau in result.rates:
            tesselab.diagnostic("info", f"{label}: {Q.fmt_time(tau)}", code="rate")
        return {"target": bridge.kimopack_to_xr(ds, result)}


# --- views: explorer and chirp ---------------------------------------------------------------------------------------
def _average(values, index, n):
    """Row `index` of `values`, averaged with n neighbours on each side (missing cells left out)."""
    block = values[max(0, index - n):index + n + 1]
    if np.isfinite(block).any():
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return np.nanmean(block, axis=0)
    return block[0]


def _cuts(data, name, delay, wavelength, average):
    """(spectrum at the delay nearest to `delay`, kinetic at the wavelength nearest to `wavelength`) of the matrix
    `name`, each averaged over `average` neighbours on each side."""
    matrix = data[name].values
    i = int(np.nanargmin(np.abs(data.delay.values - delay)))
    j = int(np.nanargmin(np.abs(data.wavelength.values - wavelength)))
    return _average(matrix, i, average), _average(matrix.T, j, average)


def _same_grid(a, b):
    """Whether a fit belongs to these data (a fit of an older state, or anything else wired in, is not drawn)."""
    return all(name in a for name in ("dA", "model", "residual")) and a.dA.shape == b.dA.shape \
        and np.array_equal(a.delay.values, b.delay.values)


def draw_explorer(ctx):
    if "corrected" not in ctx.inputs:
        return note_only("No corrected data", x=DELAY, y=WAVELENGTH)
    data, p = ctx.inputs.corrected, ctx.params
    fit = ctx.inputs.fit if "fit" in ctx.inputs and _same_grid(ctx.inputs.fit, data) else None
    shown = p.map if fit is not None else "dA"
    source = data if shown == "dA" else fit
    spectrum, kinetic = _cuts(data, "dA", p.cursor_delay, p.cursor_wavelength, p.average)
    spectrum_marks = [Line(spectrum, data.wavelength, name="spectrum")]
    kinetic_marks = [Line(data.delay, kinetic, name="kinetic")]
    if fit is not None:
        model_spectrum, model_kinetic = _cuts(fit, "model", p.cursor_delay, p.cursor_wavelength, p.average)
        spectrum_marks.append(Line(model_spectrum, fit.wavelength, name="fit", style=Style(role="fit")))
        kinetic_marks.append(Line(fit.delay, model_kinetic, name="fit", style=Style(role="fit")))
    label = {"dA": "ΔA", "model": "fit", "residual": "residual"}[shown]
    return PlotSpec(
        panels={"map": Panel(x=DELAY, y=WAVELENGTH, zero_line=False, marks=[
                    Heatmap(source.delay, source.wavelength, source[shown], colorbar=f"{label} [OD]", name=label)]),
                "spectrum": Panel(x=DA, y=WAVELENGTH, marks=spectrum_marks, zero_line=False),
                "kinetic": Panel(x=DELAY, y=DA, marks=kinetic_marks)},
        mosaic=[["map", "spectrum"], ["kinetic", None]], share_x=[["map", "kinetic"]],
        share_y=[["map", "spectrum"]], sizes=([3, 1], [3, 1.4]))


def draw_overlay(ctx):
    marks = []
    for i, (label, other) in enumerate([(ctx.label, ctx)] + [o for o in ctx.others if o[0] != ctx.label]):
        if "corrected" not in other.inputs:
            continue
        _, kinetic = _cuts(other.inputs.corrected, "dA", other.params.cursor_delay, other.params.cursor_wavelength,
                           other.params.average)
        if ctx.params.normalise:
            peak = np.nanmax(np.abs(kinetic)) if np.isfinite(kinetic).any() else 0
            kinetic = kinetic / peak if peak else kinetic
        marks.append(Line(other.inputs.corrected.delay, kinetic, name=label, style=Style(color=f"series:{i}")))
    y = Axis("ΔA (normalised)", "") if ctx.params.normalise else DA
    return PlotSpec(x=DELAY, y=y, marks=marks, legend="top right")


CURSORS = [P.Float("cursor_delay", 1e-12, unit="s", display="ps", label="delay", help="The delay of the spectrum."),
           P.Float("cursor_wavelength", 520e-9, unit="m", display="nm", label="wavelength",
                   help="The wavelength of the kinetic.")]


class Explorer(tesselab.View):
    name = "Explorer"
    help = ("The corrected data as a map, with the spectrum at the delay cursor (right) and the kinetic at the "
            "wavelength cursor (below); with a fit connected, its curves lie over them.")
    inputs = {"corrected": DATA,
              "fit": Signature(model=Var("delay", "wavelength"), optional=True, help="A fit, drawn over the cuts.")}
    params = CURSORS + [
        P.Int("average", 0, min=0, label="averaged neighbours",
              help="Points averaged on each side of the cursors (against noise)."),
        P.Choice("map", "dA", options={"dA": "data", "model": "fit", "residual": "residual"}, redraw=True,
                 help="What the map shows (fit and residual need a fit): a residual shows at a glance what the model "
                      "leaves unexplained."),
        P.Bool("normalise", False, redraw=True, help="Each kinetic divided by its largest value.")]
    plots = [Plot("explorer", "Map with spectrum and kinetic", draw=draw_explorer, span=2, rows=2, settings=["map"],
                  help="Drag the crosshair on the map; the panels share their axes with it. The delay axis is linear "
                       "around time zero and logarithmic beyond. Dashed: the connected fit."),
             Plot("overlay", "Kinetics of the linked experiments", draw=draw_overlay, items="several",
                  settings=["normalise"], help="The kinetic at the wavelength cursor of every linked experiment.")]
    interactions = [Crosshair(x="cursor_delay", y="cursor_wavelength", plots=["explorer"], panel="map",
                              snap_x="delay", snap_y="wavelength")]


def draw_chirp(ctx):
    if "before_chirp" not in ctx.inputs:
        return note_only("No data", x=DELAY, y=WAVELENGTH)
    data = ctx.inputs.before_chirp
    axis = Axis("Delay", "s", display="ps", scale="linlog", linthresh=5e-12)
    marks = [Heatmap(data.delay, data.wavelength, data.dA, colorbar="ΔA [OD]", name="ΔA")]
    picked = np.asarray(ctx.params.chirp_onsets or [], float).reshape(-1, 2)
    if "onset_delay" in data and not len(picked):
        marks.append(Points(data.onset_delay, data.onset_wavelength, name="onsets found",
                            style=Style(color="muted", symbol="o", size=4)))
    if "chirp_time_zero" in data:
        marks.append(Line(data.chirp_time_zero, data.wavelength, name="time zero", style=Style(color="ink", dash="dash")))
    if len(picked):
        marks.append(Points(picked[:, 0], picked[:, 1], name="picked onsets", style=Style(color="ink", symbol="o", size=9)))
    note = "" if "chirp_time_zero" in data else "No chirp correction (infrared data need none)"
    return PlotSpec(x=axis, y=WAVELENGTH, marks=marks, zero_line=False, legend="top right", note=note)


class ChirpView(tesselab.View):
    name = "Chirp"
    help = ("The data before the chirp correction, with the time zero the correction uses at every wavelength. Pick "
            "the onsets of the signal here to replace the automatic estimate.")
    inputs = {"before_chirp": DATA}
    params = [P.Points("chirp_onsets", label="chirp onsets", help="The picked onsets (the Corrections node uses them).")]
    plots = [Plot("chirp", "Before the chirp correction", draw=draw_chirp, span=2,
                  help="Dashed: time zero at every wavelength, as the chirp correction takes it. Small grey points: "
                       "the onsets found automatically. Ctrl+click picks an onset (where the signal starts) yourself, "
                       "Ctrl+right-click removes the nearest; with more picked points than the polynomial's order, "
                       "they replace the automatic estimate.")]
    interactions = [Pick("chirp_onsets", plots=["chirp"])]


# --- views: a fit --------------------------------------------------------------------------------------------------------
def _lifetime_labels(fit):
    labels = []
    for k, tau in enumerate(fit.tau.values):
        flag = " (at its limit)" if bool(fit.at_bounds.values[k]) else \
            " (beyond the window)" if bool(fit.beyond_window.values[k]) else ""
        labels.append(f"τ{k + 1} = {_time(tau)}{flag}")
    return labels + ["long-lived"] * (fit.sizes["component"] - len(labels))


def _kind(ctx, fit):
    choice = ctx.params.spectra
    return ("eads" if fit.attrs.get("sequential", True) else "das") if choice == "model" else choice


def draw_fit_spectra(ctx):
    if "fit" not in ctx.inputs:
        return note_only("No fit yet: run the analysis", x=WAVELENGTH, y=DA)
    fit = ctx.inputs.fit
    kind = _kind(ctx, fit)
    spectra = fit[kind].values
    if not np.isfinite(spectra).all():
        other = "DAS" if kind == "eads" else "EADS"
        return note_only(f"These spectra cannot be computed for this fit (lifetimes too close): see the {other}.",
                         x=WAVELENGTH, y=DA)
    return PlotSpec(x=WAVELENGTH, y=Axis("EADS" if kind == "eads" else "DAS", "OD", display="mOD"),
                    marks=[Lines(fit.wavelength, spectra, labels=_lifetime_labels(fit))], legend="top right")


def draw_fit_kinetic(ctx):
    if "fit" not in ctx.inputs:
        return note_only("No fit yet: run the analysis", x=DELAY, y=DA)
    fit = ctx.inputs.fit
    j = int(np.nanargmin(np.abs(fit.wavelength.values - ctx.params.cursor_wavelength)))
    nm = fit.wavelength.values[j] / NM
    return PlotSpec(x=DELAY, y=DA, legend="top right", marks=[
        Points(fit.delay, fit.dA.values[:, j], name=f"data at {nm:.0f} nm", style=Style(role="measured", size=6)),
        Line(fit.delay, fit.model.values[:, j], name="fit", style=Style(role="fit"))])


def draw_fit_profiles(ctx):
    if "fit" not in ctx.inputs:
        return note_only("No fit yet: run the analysis", x=DELAY)
    fit = ctx.inputs.fit
    kind = _kind(ctx, fit)
    profiles = fit["population" if kind == "eads" else "decay_profile"].values.T
    return PlotSpec(x=DELAY, y=Axis("Population" if kind == "eads" else "Decay profile", ""),
                    marks=[Lines(fit.delay, profiles, labels=_lifetime_labels(fit), legend=False)])


def draw_fit_residual(ctx):
    if "fit" not in ctx.inputs:
        return note_only("No fit yet: run the analysis", x=DELAY, y=WAVELENGTH)
    fit = ctx.inputs.fit
    return PlotSpec(x=DELAY, y=WAVELENGTH, zero_line=False,
                    marks=[Heatmap(fit.delay, fit.wavelength, fit.residual, colorbar="residual [OD]")])


DOTS = {"green": "#2e9e57", "yellow": "#d9a400", "red": "#d1372f", "grey": "#9aa0a6"}


def report_html(ctx):
    """The report of a fit as HTML: the summary sentence, the numbers, every check with its traffic light, the
    refits of the robustness test, the corrections, and the automatic analysis's own account of its choice."""
    parts = []
    checks = ctx.inputs.checks if "checks" in ctx.inputs else None
    fit = ctx.inputs.fit if "fit" in ctx.inputs else None
    if checks is None and fit is None:
        return ("<p>No result yet. Press <b>Run</b> on the automatic analysis; the global fit and the target model "
                "then start from its result, or from lifetimes or a mechanism you type.</p>")
    esc = html.escape
    if checks is not None and checks.attrs.get("summary"):
        parts.append(f"<p style='font-size:large'><b>{esc(checks.attrs['summary'])}</b></p>")
    if fit is not None:
        rows = []
        for k, (tau, error) in enumerate(zip(fit.tau.values, fit.tau_err.values)):
            if bool(fit.at_bounds.values[k]):
                text = f"{_time(tau)}: at its limit, NOT determined by the data"
            else:
                text = _with_error(tau, error)
                text += " (beyond the measured window)" if bool(fit.beyond_window.values[k]) else ""
            rows.append((f"τ{k + 1}", text))
        if fit.attrs.get("long_lived"):
            rows.append(("Long-lived component", "does not decay within the fitted window; no finite lifetime measured"))
        for k, other in enumerate(json.loads(fit.attrs.get("alternatives", "[]")), 1):
            rows.append((f"Other solution {k}", ", ".join(f"{tau:.3g} ps" for tau in other["tau"]) +
                         f"; misfit {other['rss_rel']:+.1%}" + ("; a lifetime at its limit" if other["at_bounds"] else "")))
        fwhm = float(fit.irf_fwhm)
        rows.append(("Time resolution (IRF, FWHM)", "not estimated (the data start after excitation)"
                     if fwhm == 0 and not fit.attrs.get("fit_irf") else
                     _with_error(fwhm, float(fit.irf_fwhm_err)) if fit.attrs.get("fit_irf") else
                     f"{_time(fwhm)} (held)"))
        rows.append(("Time zero", f"{float(fit.time_zero) / PS:.3g} ± {float(fit.time_zero_err) / PS:.2g} ps"))
        rows.append(("RMS residual", f"{float(fit.rms) * 1e3:.3g} mOD"))
        rows.append(("Model", ("sequential" if fit.attrs.get("sequential") else "parallel") +
                     ("; time-zero artifact modelled separately" if fit.attrs.get("artifact") else "")))
        if not bool(fit.converged):
            parts.append(f"<p style='color:{DOTS['red']}'><b>NOT A COMPLETED FIT</b>: the optimiser did not converge. "
                         f"{esc(fit.attrs.get('message', ''))}</p>")
        parts.append("<table cellspacing='0' cellpadding='3'>" + "".join(
            f"<tr><td><b>{esc(a)}</b>&nbsp;&nbsp;</td><td>{esc(b)}</td></tr>" for a, b in rows) + "</table>")
    if checks is not None and checks.sizes.get("check", 0):
        parts.append("<h4>Checks</h4><table cellspacing='0' cellpadding='3'>")
        for level, area, title, reason in zip(checks.level.values, checks.area.values, checks.title.values,
                                              checks.reason.values):
            parts.append(f"<tr><td valign='top'><span style='color:{DOTS.get(str(level), DOTS['grey'])}'>●</span></td>"
                         f"<td valign='top'>{esc(str(area))}</td><td><b>{esc(str(title))}</b><br>{esc(str(reason))}</td></tr>")
        parts.append("</table>")
    if checks is not None and "refit" in checks:
        parts.append("<h4>Refits of the robustness test</h4><table cellspacing='0' cellpadding='3'>")
        for label, taus in zip(checks.refit.values, checks.refit_tau.values):
            found = ", ".join(_time(tau) for tau in taus if np.isfinite(tau)) or "did not converge"
            parts.append(f"<tr><td>{esc(str(label))}&nbsp;&nbsp;</td><td>{esc(found)}</td></tr>")
        parts.append("</table>")
    if checks is not None:
        lines = json.loads(checks.attrs.get("corrections", "[]"))
        if lines:
            parts.append("<h4>Corrections</h4><ul>" + "".join(f"<li>{esc(line)}</li>" for line in lines) + "</ul>")
        if checks.attrs.get("report_html"):
            parts.append("<h4>How the model was chosen</h4>" + checks.attrs["report_html"])
    return "".join(parts)


def report_widget():
    """The report as a widget (level 2: it is text, which a plot description cannot say). Made only in the window."""
    from PySide6 import QtCore, QtWidgets

    class Report(QtWidgets.QTextBrowser):
        """As tall as its text, so that the card scrolls it and not a second scroll bar inside."""

        def __init__(self):
            super().__init__()
            self.setOpenExternalLinks(True)
            self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
            self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self._shown = None

        def update(self, ctx=None):
            if ctx is None:
                return super().update()
            text = report_html(ctx)
            if text != self._shown:
                self._shown = text
                self.setHtml(text)
                self._fit_height()

        def resizeEvent(self, event):
            super().resizeEvent(event)
            self._fit_height()

        def _fit_height(self):
            self.document().setTextWidth(self.viewport().width())
            height = int(self.document().size().height()) + 2 * self.frameWidth() + 4
            if height != self.height():
                self.setFixedHeight(height)

    return Report()


class FitView(tesselab.View):
    name = "Fit view"
    help = ("A global fit: its spectra (EADS or DAS), one kinetic with the fit, the time profiles, the residual, and "
            "the report with every check.")
    inputs = {"fit": Signature(**FIT, optional=True, help="The fit shown."),
              "checks": Signature(level=Var("check", numeric=False), optional=True, help="The fit's checks and report.")}
    params = [CURSORS[1],
              P.Choice("spectra", "model", options={"model": "as the model", "eads": "EADS (sequential)",
                                                    "das": "DAS (parallel)"}, redraw=True,
                       help="Evolution associated spectra (A → B → C) or decay associated spectra (parallel decays).")]
    plots = [Plot("spectra", "Spectra of the components", draw=draw_fit_spectra, settings=["spectra"],
                  help="One spectrum per lifetime, and the long-lived component's. Drag the line to choose the "
                       "wavelength of the kinetic."),
             Plot("kinetic", "Kinetic and fit", draw=draw_fit_kinetic,
                  help="Data (crosses) and fit (dashed) at the chosen wavelength."),
             Plot("profiles", "Time profiles", draw=draw_fit_profiles, settings=["spectra"],
                  help="The populations of the sequential model, or the decay profiles of the parallel one."),
             Plot("residual", "Residual", draw=draw_fit_residual,
                  help="Data minus fit: structure here is something the model misses."),
             Plot("report", "Report and checks", widget=report_widget, span=2,
                  help="The result in one sentence, the numbers, and every check: green passed, yellow usable with a "
                       "caveat, red do not interpret without fixing, grey not applicable.")]
    interactions = [Cursor("cursor_wavelength", axis="x", plots=["spectra"], snap="wavelength", link="wavelength")]


# --- views: SVD, target --------------------------------------------------------------------------------------------------
def _shown_components(screening):
    kinds = [str(kind) for kind in screening.kind.values]
    return max(1, min(5, sum(kind != "noise" for kind in kinds)))


def draw_singular_values(ctx):
    s = ctx.inputs.screening
    kinds = np.array([str(kind) for kind in s.kind.values])
    marks = [HLine(float(s.noise_floor), label="noise floor", style=Style(role="event"))]
    for kind, color, symbol in (("signal", "data", "o"), ("early-time", "warning", "d"), ("noise", "muted", "x")):
        chosen = kinds == kind
        if chosen.any():
            marks.append(Points(s.component.values[chosen], s.singular_value.values[chosen], name=kind,
                                style=Style(color=color, symbol=symbol, size=9)))
    return PlotSpec(x=Axis("Component", ""), y=Axis("Singular value", "", scale="log"), marks=marks,
                    legend="top right", zero_line=False)


def draw_svd_kinetics(ctx):
    s = ctx.inputs.screening
    n = _shown_components(s)
    labels = [f"{k + 1}: {s.kind.values[k]}" for k in range(n)]
    return PlotSpec(x=DELAY, y=Axis("Weighted time vector", "OD", display="mOD"), legend="top right",
                    marks=[Lines(s.delay, s.weighted_kinetic.values.T[:n], labels=labels)])


def draw_svd_spectra(ctx):
    s = ctx.inputs.screening
    n = _shown_components(s)
    labels = [f"{k + 1}: {s.kind.values[k]}" for k in range(n)]
    return PlotSpec(x=WAVELENGTH, y=Axis("Spectral vector", ""), marks=[Lines(s.wavelength, s.spectral_vector.values[:n],
                                                                               labels=labels, legend=False)])


def draw_lifetime_density(ctx):
    s = ctx.inputs.screening
    x = Axis("Lifetime", "s", display="ps", scale="log")
    if "density_strength" not in s:
        return note_only("No lifetime density for these data", x=x)
    marks = [Line(s.lifetime_grid, s.density_strength, name="amplitude")]
    for peak in s.density_peak.values:
        marks.append(VLine(float(peak), style=Style(color="muted", dash="dot")))
    if "fit" in ctx.inputs:
        for k, tau in enumerate(ctx.inputs.fit.tau.values):
            marks.append(VLine(float(tau), label=f"τ{k + 1}", style=Style(role="result", width=1.5)))
    return PlotSpec(x=x, y=Axis("Amplitude", ""), marks=marks, zero_line=False)


class ScreeningView(tesselab.View):
    name = "SVD view"
    help = "How many components the data hold, and at which timescales, before any model."
    inputs = {"screening": Signature(singular_value=Var("component"), weighted_kinetic=Var("delay", "component"),
                                     help="The SVD and the lifetime density."),
              "fit": Signature(tau=Var("lifetime"), optional=True, help="A fit: its lifetimes are marked.")}
    plots = [Plot("values", "Singular values", draw=draw_singular_values,
                  help="Components above the noise floor (measured before time zero) carry signal; those "
                       "concentrated around time zero are marked early-time (the coherent artifact)."),
             Plot("density", "Lifetime density", draw=draw_lifetime_density,
                  help="Which timescales carry amplitude, without a model; dotted: its peaks, the starting lifetimes "
                       "of the automatic analysis. Black: the lifetimes of the connected fit."),
             Plot("kinetics", "Time vectors", draw=draw_svd_kinetics,
                  help="The time course of each component above the noise, scaled by its singular value."),
             Plot("spectra", "Spectral vectors", draw=draw_svd_spectra, help="The spectrum of each of those components.")]


def _state_labels(target):
    labels = []
    for name, lifetime in zip(target.state_label.values, target.state_lifetime.values):
        labels.append(f"{name} (τ = {_time(lifetime)})" if np.isfinite(lifetime) else f"{name} (does not decay)")
    return labels


def draw_target_spectra(ctx):
    if "target" not in ctx.inputs:
        return note_only("No target fit yet", x=WAVELENGTH, y=DA)
    target = ctx.inputs.target
    return PlotSpec(x=WAVELENGTH, y=Axis("Species spectra", "OD", display="mOD"), legend="top right",
                    marks=[Lines(target.wavelength, target.species_spectra, labels=_state_labels(target))])


def draw_target_populations(ctx):
    if "target" not in ctx.inputs:
        return note_only("No target fit yet", x=DELAY)
    target = ctx.inputs.target
    arrows = ";  ".join(f"{label}: {_time(tau)}" for label, tau in zip(target.arrow.values, target.time_constant.values))
    return PlotSpec(x=DELAY, y=Axis("Population", ""), marks=[
        Lines(target.delay, target.population.values.T, labels=_state_labels(target), legend=False),
        Text(0.97, 0.95, arrows, coords="tile", anchor="right")])


def draw_target_kinetic(ctx):
    if "target" not in ctx.inputs:
        return note_only("No target fit yet", x=DELAY, y=DA)
    target = ctx.inputs.target
    j = int(np.nanargmin(np.abs(target.wavelength.values - ctx.params.cursor_wavelength)))
    nm = target.wavelength.values[j] / NM
    return PlotSpec(x=DELAY, y=DA, legend="top right", marks=[
        Points(target.delay, target.dA.values[:, j], name=f"data at {nm:.0f} nm", style=Style(role="measured", size=6)),
        Line(target.delay, target.model.values[:, j], name="fit", style=Style(role="fit"))])


def draw_target_residual(ctx):
    if "target" not in ctx.inputs:
        return note_only("No target fit yet", x=DELAY, y=WAVELENGTH)
    target = ctx.inputs.target
    return PlotSpec(x=DELAY, y=WAVELENGTH, zero_line=False,
                    marks=[Heatmap(target.delay, target.wavelength, target.residual, colorbar="residual [OD]")])


class TargetView(tesselab.View):
    name = "Target view"
    help = "A target model's fit: the spectrum and population of each state, one kinetic with the fit, the residual."
    inputs = {"target": Signature(species_spectra=Var("state", "wavelength"), population=Var("delay", "state"),
                                  optional=True, help="The target fit shown.")}
    params = [CURSORS[1]]
    plots = [Plot("spectra", "Species spectra", draw=draw_target_spectra,
                  help="The spectrum of each state, with its lifetime (1 / the sum of the rates leaving it). Drag the "
                       "line to choose the wavelength of the kinetic."),
             Plot("populations", "Populations", draw=draw_target_populations,
                  help="How the states are filled and emptied; in the corner the time constant of every arrow."),
             Plot("kinetic", "Kinetic and fit", draw=draw_target_kinetic,
                  help="Data (crosses) and fit (dashed) at the chosen wavelength."),
             Plot("residual", "Residual", draw=draw_target_residual, help="Data minus fit.")]
    interactions = [Cursor("cursor_wavelength", axis="x", plots=["spectra"], snap="wavelength", link="wavelength")]


# --- procedure ---------------------------------------------------------------------------------------------------------
def detect(path):
    """A file that holds a TA measurement (a quick look at its first bytes)."""
    return bridge.looks_like_ta(path)


def fill_template(path, base):
    """The procedure's placeholders for a file: its name, and the pump wavelength when the file states one (Surface
    Xplorer files do; the large HARPIA files do not and are not read for it)."""
    values = {"name": os.path.splitext(os.path.basename(path))[0],
              "file": os.path.relpath(path, base).replace("\\", "/"), "pump_wavelength": None, "wavelength": 6e-7}
    try:
        if os.path.getsize(path) < 4_000_000:
            raw, _, _ = bridge.read(path)
            pump = tio.setup_info(raw).get("pump_nm")
            values["pump_wavelength"] = None if pump is None else bridge.sig(pump * NM)
            axis = bridge.wavelength_m(raw.w, raw.spec_unit)
        else:  # a HARPIA experiment file: its wavelengths stand in one of the first lines
            with open(path, errors="replace") as f:
                line = next(line for line in f.readlines(200_000) if line.startswith("Wavelength:"))
            axis = np.array(line.split(":", 1)[1].split(), float) * NM
        values["wavelength"] = bridge.sig(float(np.median(axis)), 4)  # where the kinetic cursor starts
    except Exception:  # the reader node reports what is wrong with the file
        pass
    return values
