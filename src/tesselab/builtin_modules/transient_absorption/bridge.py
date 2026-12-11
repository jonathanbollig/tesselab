"""
Between Tesselab and the TA Workbench engine (the package tawb/ next to this file, an unchanged copy).

Tesselab passes xarray Datasets in SI units between nodes; the engine works on its own Dataset (delays in ps, ΔA in
mOD, the spectral axis in nm, cm-1 or eV). Converting units back and forth would change the last digits, and with them
comparisons such as "delays up to -1 ps". So a dataset made here carries both: what Tesselab shows (delay in s,
wavelength in m, dA in OD, missing cells as NaN) and the engine's own arrays, exactly as the engine made them
(engine_delay, engine_axis, engine_dA, measured). The engine always gets its own arrays back, so every result is
the one TA Workbench gives. No Tesselab import here: usable from a notebook.
"""
import json
import re

import numpy as np
import xarray as xr

from .tawb import io as tio
from .tawb import processing as tproc
from .tawb.kimopack_bridge import Mechanism

PS, MOD, NM = 1e-12, 1e-3, 1e-9


def sig(value, digits=12):
    """A number typed by the user, back from SI: 2.5e-12 s is 2.5 ps, not 2.4999999999999996."""
    return float(f"{float(value):.{digits}g}")


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def wavelength_m(axis, unit):
    """The engine's spectral axis (nm, cm-1 or eV) as wavelengths in m."""
    return tproc.convert_spec(np.asarray(axis, float), unit, "nm") * NM


def to_xr(ds, scans=False) -> xr.Dataset:
    """The engine's Dataset as an xarray Dataset. The wavelength dimension runs along rising wavelength (an axis in
    cm-1 is turned around); from_xr turns it back."""
    wavelength = wavelength_m(ds.w, ds.spec_unit)
    order = np.argsort(wavelength, kind="stable")
    dims = ("delay", "wavelength")
    out = xr.Dataset(
        {"dA": (dims, ds.masked()[:, order] * MOD, {"units": "OD"}),
         "engine_dA": (dims, ds.D[:, order], {"units": "mOD"}),
         "engine_delay": ("delay", ds.t, {"units": "ps"}),
         "engine_axis": ("wavelength", ds.w[order], {"units": ds.spec_unit})},
        coords={"delay": ("delay", ds.t * PS, {"units": "s"}),
                "wavelength": ("wavelength", wavelength[order], {"units": "m"})},
        attrs={"name": ds.name, "spec_unit": ds.spec_unit, "meta": json.dumps(ds.meta, default=_plain)})
    if ds.mask is not None:
        out["measured"] = (dims, ds.mask[:, order])
    if scans and ds.scans is not None:
        out["scans"] = (("scan",) + dims, ds.scans[:, :, order], {"units": "mOD"})
        if ds.scan_pump is not None:
            out["scan_pump"] = (("scan", "delay"), ds.scan_pump)
    return out


def from_xr(data):
    """The engine's Dataset from an xarray Dataset made by to_xr; a ΔA matrix of another source (only dA, delay and
    wavelength in SI) is converted."""
    if "engine_dA" not in data:
        dA = np.asarray(data.dA.transpose("delay", "wavelength").values, float)
        D, mask = tproc.with_missing(dA / MOD, data.delay.values / PS)
        return tio.Dataset(data.delay.values / PS, data.wavelength.values / NM, D, str(data.attrs.get("name", "data")),
                           "nm", {}, mask=mask).sorted()
    order = np.argsort(data.engine_axis.values, kind="stable")
    meta = json.loads(data.attrs.get("meta", "{}"))
    if "gaps" in meta:
        meta["gaps"] = [tuple(gap) for gap in meta["gaps"]]
    return tio.Dataset(
        data.engine_delay.values.copy(), data.engine_axis.values[order].copy(), data.engine_dA.values[:, order].copy(),
        str(data.attrs.get("name", "data")), str(data.attrs.get("spec_unit", "nm")), meta,
        scans=data.scans.values[:, :, order] if "scans" in data else None,
        scan_pump=data.scan_pump.values if "scan_pump" in data else None,
        mask=data.measured.values[:, order].copy() if "measured" in data else None)


def _columns(ds):
    """How to put the engine's columns into Tesselab's order (rising wavelength)."""
    return np.argsort(wavelength_m(ds.w, ds.spec_unit), kind="stable")


def _frame(ds, variables, extra_coords=None, attrs=None):
    coords = {"delay": ("delay", ds.t * PS, {"units": "s"}),
              "wavelength": ("wavelength", wavelength_m(ds.w, ds.spec_unit)[_columns(ds)], {"units": "m"})}
    coords.update(extra_coords or {})
    return xr.Dataset(variables, coords=coords, attrs=attrs or {})


# --- reading -----------------------------------------------------------------------------------------------------------
def read(path, time_unit=None, signal_unit=None, spec_unit=None, rows_are_delays=None, name="data"):
    """A file as the engine reads it: (engine Dataset, what was detected, notes). None: as detected."""
    imported = tio.read_any(path)
    raw = imported.to_dataset(rows_are_delays=rows_are_delays, time_unit=time_unit, signal_unit=signal_unit,
                              spec_unit=spec_unit, name=name)
    detected = {"format": imported.fmt, "time_unit": time_unit or imported.time_unit,
                "signal_unit": signal_unit or imported.signal_unit, "spec_unit": spec_unit or imported.spec_unit,
                "rows_are_delays": imported.rows_are_delays if rows_are_delays is None else rows_are_delays}
    return raw, detected, list(imported.notes) + list(raw.meta.get("import_notes", []))


def looks_like_ta(path) -> bool:
    """A quick look (the first bytes only): a Surface Xplorer .ufs, a HARPIA experiment file, or a text matrix with a
    row of more than ten axis values over a column of numbers. A wide table with a row of column titles is not one."""
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
    except OSError:
        return False
    if head[4:11] == b"Version" and head[:3] == b"\x00\x00\x00":
        return True
    if b"\x00" in head:
        return False
    text = head.decode("latin-1", "replace")
    if text.lstrip().startswith(("Pump-probe", "Pump probe")):
        return True
    lines = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith(("#", "%", "!"))]
    whole = lines[:-1] if len(head) == 4096 else lines  # the last line may be cut
    for first, second in zip(whole[:8], whole[1:9]):
        cells, below = tio._tok(first), tio._tok(second)
        numbers = [c for c in cells[1:] if np.isfinite(tio._num(c))]
        words = [c for c in cells if c.strip() and not np.isfinite(tio._num(c))]
        if len(cells) > 10 and len(words) >= len(cells) / 3:
            return False  # a row of column titles: a table of columns (e.g. UV-Vis spectra), not a matrix under its axis
        if len(cells) > 10 and len(numbers) >= 0.9 * (len(cells) - 1) and below and np.isfinite(tio._num(below[0])):
            return True
    return len(whole) == 1 and len(tio._tok(whole[0])) > 10 and len(head) == 4096  # one very long first row


# --- corrections ---------------------------------------------------------------------------------------------------------
def _spectral(low, high, unit):
    """A wavelength range in m as the engine's range in `unit` (the unit the data have at that step)."""
    return tproc.range_in_unit(sig(low / NM), sig(high / NM), "nm", unit)


def engine_steps(steps, raw_unit, chirp_onsets=(), chirp_order=2, solvent_name=None):
    """Tesselab's list of correction steps ({"kind", "on", ...}, SI units) as the engine's list of step dicts, in the
    same order. A step that says nothing yet (an empty range) is left out. Picked chirp onsets ((delay in s,
    wavelength in m)) become a chirp step at the engine's recommended place."""
    out, unit = [], raw_unit
    for step in steps:
        kind, made = step["kind"], []
        if kind == "background":
            made = [("background", {"before": sig(step["before"] / PS)})]
        elif kind == "solvent" and solvent_name is not None:
            made = [("solvent", {"solvent_id": "solvent", "name": solvent_name, "scale": step["scale"],
                                 "shift": sig(step["shift"] / PS),
                                 "bg_before": None if step["background_before"] is None
                                 else sig(step["background_before"] / PS)})]
        elif kind == "spectral_crop" and step["range"]:
            low, high = _spectral(*step["range"], unit)
            made = [("spectral_crop", {"wmin": low, "wmax": high})]
        elif kind == "mask":
            for region in step["regions"]:
                low, high = _spectral(*region, unit)
                made.append(("mask", {"lo": low, "hi": high, "reason": "removed by hand"}))
        elif kind == "time_shift":
            made = [("time_shift", {"dt": sig(step["shift"] / PS)})]
        elif kind == "delay_crop" and step["range"]:
            made = [("delay_crop", {"tmin": sig(step["range"][0] / PS), "tmax": sig(step["range"][1] / PS)})]
        elif kind == "remove_delays":
            made = [("remove_delays", {"tmin": sig(low / PS), "tmax": sig(high / PS)}) for low, high in step["ranges"]]
        elif kind in ("bin", "bin_time", "smooth_time"):
            made = [(kind, {"n": step["n"]})]
        elif kind == "smooth":
            made = [("smooth", {"window": step["window"]})]
        elif kind in ("scale", "time_scale"):
            made = [(kind, {"factor": step["factor"]})]
        elif kind == "normalize":
            made = [("normalize", {"mode": step["mode"], "at": 0.0})]
        elif kind == "spec_units":
            made = [("spec_units", {"to": step["to"]})]
        elif kind == "rebaseline" and step["regions"]:
            made = [("rebaseline", {"regions": [list(_spectral(*region, unit)) for region in step["regions"]],
                                    "order": step["order"]})]
        elif kind == "wavecal":
            made = [("wavecal", {"offset": sig(step["offset"] / NM), "slope": sig(step["slope"] / NM)})]
        for engine_kind, params in made:
            out.append({"type": engine_kind, "enabled": bool(step["on"]), "params": params})
        if kind == "spec_units" and step["on"]:
            unit = step["to"]
    if len(chirp_onsets) > chirp_order:
        at = tproc.insert_position(out, "chirp")
        unit = raw_unit
        for step in out[:at]:
            if step["enabled"] and step["type"] == "spec_units":
                unit = step["params"]["to"]
        axis = tproc.convert_spec(np.array([sig(w / NM) for _, w in chirp_onsets]), "nm", unit)
        points = [[float(w), sig(t / PS)] for w, (t, _) in zip(axis, chirp_onsets)]
        out.insert(at, tproc.make_step("chirp", points=points, order=int(chirp_order), source="sample_manual"))
    return out


def chirp_curve(steps, ds):
    """The chirp the steps correct, for drawing on the data before that step (`ds`): (points [[axis, ps], ...] or
    None, time zero in ps at every spectral point of ds) or None without an active chirp step."""
    for step in steps:
        if step["type"] == "chirp" and step.get("enabled", True):
            p = step["params"]
            curve = tproc.chirp_fit(p.get("points", []), p.get("order", 2), p.get("coeffs"))
            return p.get("points") or None, curve(ds.w)
    return None


def describe_steps(steps, raw_unit):
    """One line per active step, as TA Workbench's processing list shows them."""
    return [tproc.describe(step, tproc.unit_at(raw_unit, steps, step["type"])) for step in steps
            if step.get("enabled", True)]


# --- results as Datasets ---------------------------------------------------------------------------------------------
def fit_to_xr(ds, fit) -> xr.Dataset:
    """A global fit (the engine's FitResult on the engine Dataset `ds`) as a Dataset: the data, the model and the
    residual, both sets of spectra (EADS of the sequential model, DAS of the parallel one) with their time profiles,
    the lifetimes with errors and flags, time resolution and time zero. Lifetimes also in the engine's ps, for the
    nodes that start from this fit."""
    order = _columns(ds)
    n, components = len(fit.tau), fit.EADS.shape[0]
    labels = [f"τ{i + 1}" for i in range(n)] + ["long-lived"] * (components - n)
    dims = ("delay", "wavelength")

    def spectra(S):
        return (("component", "wavelength"), np.asarray(S, float)[:, order] * MOD, {"units": "OD"})

    variables = {
        "dA": (dims, ds.masked()[:, order] * MOD, {"units": "OD"}),
        "model": (dims, fit.F[:, order] * MOD, {"units": "OD"}),
        "residual": (dims, np.where(ds.valid, fit.Res, np.nan)[:, order] * MOD, {"units": "OD"}),
        "eads": spectra(fit.EADS), "das": spectra(fit.DAS),
        "population": (("delay", "component"), fit.C_seq), "decay_profile": (("delay", "component"), fit.C_par),
        "component_label": ("component", np.array(labels, dtype=str)),
        "tau": ("lifetime", fit.tau * PS, {"units": "s"}), "tau_err": ("lifetime", fit.tau_err * PS, {"units": "s"}),
        "tau_ps": ("lifetime", np.asarray(fit.tau, float), {"units": "ps"}),
        "beyond_window": ("lifetime", np.isin(np.arange(n), list(fit.beyond_window or []))),
        "at_bounds": ("lifetime", np.isin(np.arange(n), list(fit.at_bounds or []))),
        "fitted": ("delay", np.isin(np.arange(ds.t.size), fit.rows)),
        "irf_fwhm": ((), fit.fwhm * PS, {"units": "s"}), "irf_fwhm_err": ((), fit.fwhm_err * PS, {"units": "s"}),
        "irf_fwhm_ps": ((), float(fit.fwhm), {"units": "ps"}),
        "time_zero": ((), fit.t0 * PS, {"units": "s"}), "time_zero_err": ((), fit.t0_err * PS, {"units": "s"}),
        "time_zero_ps": ((), float(fit.t0), {"units": "ps"}),
        "rms": ((), fit.rms * MOD, {"units": "OD"}), "bic": ((), float(fit.bic)),
        "converged": ((), bool(fit.converged))}
    if fit.CA is not None:
        variables["artifact_spectra"] = (("artifact_term", "wavelength"), np.asarray(fit.CA, float)[:, order] * MOD,
                                         {"units": "OD"})
    for i in range(n):
        variables[f"tau_{i + 1}"] = ((), fit.tau[i] * PS, {"units": "s"})
        variables[f"tau_{i + 1}_err"] = ((), fit.tau_err[i] * PS, {"units": "s"})
    st = fit.settings
    alternatives = [{"tau": [float(x) for x in a["tau"]], "rss_rel": float(a["rss_rel"]),
                     "at_bounds": bool(a.get("at_bounds"))} for a in getattr(fit, "alternatives", None) or []]
    attrs = {"sequential": bool(st.sequential), "long_lived": bool(st.offset), "artifact": bool(st.artifact),
             "fit_irf": bool(st.fit_irf), "fit_t0": bool(st.fit_t0), "message": str(fit.message),
             "err_method": str(fit.err_method), "notes": json.dumps(list(fit.notes)),
             "alternatives": json.dumps(alternatives), "spec_unit": ds.spec_unit}
    return _frame(ds, variables, attrs=attrs)


def checks_to_xr(checks, summary="", report_html="", robust_rows=()) -> xr.Dataset:
    """The engine's checks (dicts with level, area, title, reason) as a Dataset of text columns; the one-sentence
    summary and the report (HTML) are attributes; the robustness test's refits are a small table."""
    def column(key):
        return ("check", np.array([str(c[key]) for c in checks], dtype=str))

    out = xr.Dataset({"level": column("level"), "area": column("area"), "title": column("title"),
                      "reason": column("reason")}, attrs={"summary": summary, "report_html": report_html})
    rows = [(label, taus) for label, taus in robust_rows]
    if rows:
        width = max([len(taus) for _, taus in rows if taus is not None] or [0])
        table = np.full((len(rows), width), np.nan)
        for i, (_, taus) in enumerate(rows):
            if taus is not None:
                table[i, :len(taus)] = np.sort(np.asarray(taus, float)) * PS
        out["refit"] = ("variant", np.array([label for label, _ in rows], dtype=str))
        out["refit_tau"] = (("variant", "refit_lifetime"), table, {"units": "s"})
    return out


def svd_to_xr(ds, sv, lda) -> xr.Dataset:
    """The engine's SVD screening and lifetime density analysis as a Dataset. The time vectors are scaled by their
    singular values (weighted_kinetic), so that their sizes can be compared."""
    order = _columns(ds)
    variables = {
        "singular_value": ("component", sv.s), "kind": ("component", np.array(sv.labels, dtype=str)),
        "kinetic_vector": (("delay", "component"), sv.U),
        "weighted_kinetic": (("delay", "component"), sv.U * sv.s[None, :] * MOD, {"units": "OD"}),
        "spectral_vector": (("component", "wavelength"), sv.Vt[:, order]),
        "noise_floor": ((), float(sv.floor)), "noise": ((), sv.noise * MOD, {"units": "OD"}),
        "n_signal": ((), int(sum(label == "signal" for label in sv.labels)))}
    coords = {"component": ("component", np.arange(1, sv.s.size + 1))}
    if lda is not None:
        variables["density_strength"] = ("lifetime_grid", lda.strength)
        variables["density"] = (("lifetime_grid", "wavelength"), lda.density[:, order])
        variables["density_peak"] = ("peak", np.asarray(lda.peaks, float) * PS, {"units": "s"})
        coords["lifetime_grid"] = ("lifetime_grid", lda.taus * PS, {"units": "s"})
    return _frame(ds, variables, coords)


def target_to_xr(ds, result) -> xr.Dataset:
    """A target fit of the engine (TargetResult) as a Dataset: species spectra, populations, model and residual, the
    time constant of every arrow, each state's lifetime and the branching."""
    order = _columns(ds)
    dims = ("delay", "wavelength")
    rates, life = result.rates, result.lifetimes
    variables = {
        "dA": (dims, ds.masked()[:, order] * MOD, {"units": "OD"}),
        "model": (dims, result.F[:, order] * MOD, {"units": "OD"}),
        "residual": (dims, np.where(ds.valid, result.Res, np.nan)[:, order] * MOD, {"units": "OD"}),
        "species_spectra": (("state", "wavelength"), result.SAS[:, order] * MOD, {"units": "OD"}),
        "population": (("delay", "state"), result.conc),
        "state_label": ("state", np.array(result.names, dtype=str)),
        "state_lifetime": ("state", np.array([x[1] for x in life], float) * PS, {"units": "s"}),
        "state_lifetime_rel_err": ("state", np.array([x[2] for x in life], float)),
        "arrow": ("transition", np.array([x[0] for x in rates], dtype=str)),
        "time_constant": ("transition", np.array([x[2] for x in rates], float) * PS, {"units": "s"}),
        "time_constant_rel_err": ("transition", np.array([x[3] for x in rates], float)),
        "irf_fwhm": ((), result.fwhm * PS, {"units": "s"}), "time_zero": ((), result.t0 * PS, {"units": "s"}),
        "rms": ((), result.rms * MOD, {"units": "OD"}), "converged": ((), bool(result.converged))}
    if result.CA is not None:
        variables["artifact_spectra"] = (("artifact_term", "wavelength"), np.asarray(result.CA)[:, order] * MOD,
                                         {"units": "OD"})
    branching = [[a, b, float(f)] for a, b, f in result.branching]
    return _frame(ds, variables, attrs={"branching": json.dumps(branching), "engine": "TA Workbench",
                                        "mechanism": result.settings.mechanism.describe()})


def kimopack_to_xr(ds, result) -> xr.Dataset:
    """A KiMoPack fit (the bridge's KMPResult) as a Dataset with the same names as target_to_xr. KiMoPack fits only
    completely measured delays inside the fit range, so the delays are its own."""
    waves = np.asarray(result.waves, float)
    order = np.argsort(wavelength_m(waves, ds.spec_unit), kind="stable")
    dims = ("delay", "wavelength")
    data = np.asarray(result.fit, float) + np.asarray(result.resid, float)
    life = {name: tau for name, tau in result.lifetimes}
    variables = {
        "dA": (dims, data[:, order] * MOD, {"units": "OD"}),
        "model": (dims, np.asarray(result.fit, float)[:, order] * MOD, {"units": "OD"}),
        "residual": (dims, np.asarray(result.resid, float)[:, order] * MOD, {"units": "OD"}),
        "species_spectra": (("state", "wavelength"), np.asarray(result.spectra, float)[:, order] * MOD, {"units": "OD"}),
        "population": (("delay", "state"), np.asarray(result.conc, float)),
        "state_label": ("state", np.array([str(n) for n in result.names], dtype=str)),
        "state_lifetime": ("state", np.array([life.get(n, np.nan) for n in result.names], float) * PS, {"units": "s"}),
        "arrow": ("transition", np.array([x[0] for x in result.rates], dtype=str)),
        "time_constant": ("transition", np.array([x[2] for x in result.rates], float) * PS, {"units": "s"}),
        "irf_fwhm": ((), float(result.params.get("resolution", np.nan)) * PS, {"units": "s"}),
        "time_zero": ((), float(result.params.get("t0", np.nan)) * PS, {"units": "s"}),
        "rms": ((), result.rms * MOD, {"units": "OD"}), "r2": ((), float(result.r2))}
    coords = {"delay": ("delay", np.asarray(result.times, float) * PS, {"units": "s"}),
              "wavelength": ("wavelength", wavelength_m(waves, ds.spec_unit)[order], {"units": "m"})}
    branching = [[a, b, float(f)] for a, b, f in result.branching]
    return xr.Dataset(variables, coords=coords, attrs={"branching": json.dumps(branching), "engine": "KiMoPack"})


# --- the mechanism of a target model, as text ------------------------------------------------------------------------
GROUND = ("ground", "gs", "g", "0", "s0")
_ARROW = re.compile(r"^(.+?)\s*(?:->|→|=>)\s*(.+?)\s*[:,]\s*([0-9.eE+-]+)\s*(ps|ns|fs)?\s*(fixed)?$", re.I)
_UNIT = {"fs": 1e-3, "ps": 1.0, "ns": 1e3}


def parse_mechanism(text, artifact=True) -> Mechanism:
    """A reaction scheme, one arrow per line with its starting time constant:

        A -> B: 4
        B -> ground: 600 ps fixed
        start: A

    States are named as they appear; `ground` (or GS) is the ground state; `fixed` holds a time constant; a unit
    (fs, ps, ns) may follow the number, ps without. `start:` names the states the pump fills (`start: A=0.7, B=0.3`);
    without it the first state. Back-reactions and branching are simply more arrows."""
    states, transitions, start = [], [], None

    def index(name):
        name = name.strip()
        if name.lower() in GROUND:
            return -1
        if name not in states:
            states.append(name)
        return states.index(name)

    for number, line in enumerate(text.splitlines(), 1):
        line = line.split("#")[0].strip()
        if not line:
            continue
        if line.lower().startswith(("start:", "start ", "start=")):
            start = re.split(r"[:= ]", line, maxsplit=1)[1]
            continue
        match = _ARROW.match(line)
        if not match:
            raise ValueError(f"Mechanism, line {number}: “{line}” is not an arrow. Write for example “A -> B: 4” "
                             f"(a time constant in ps) or “B -> ground: 600 fixed”.")
        source, target, value, unit, fixed = match.groups()
        if source.strip().lower() in GROUND:
            raise ValueError(f"Mechanism, line {number}: an arrow cannot start at the ground state.")
        i = index(source)
        transitions.append({"from": i, "to": index(target), "tau": float(value) * _UNIT[(unit or "ps").lower()],
                            "fixed": bool(fixed)})
    if not states:
        raise ValueError("The mechanism has no arrow yet. Write one per line, for example “A -> B: 4”.")
    initial = [0.0] * len(states)
    if start is None:
        initial[0] = 1.0
    else:
        for part in re.split(r"[,;]", start):
            name, _, share = part.partition("=")
            name = name.strip()
            if not name:
                continue
            if name not in states:
                raise ValueError(f"Mechanism: the start state “{name}” has no arrow.")
            initial[states.index(name)] = float(share) if share.strip() else 1.0
    mechanism = Mechanism(states, transitions, initial, artifact)
    mechanism.validate()
    return mechanism


def mechanism_text(mechanism) -> str:
    """A Mechanism as the text parse_mechanism reads."""
    lines = []
    for t in mechanism.transitions:
        target = "ground" if t["to"] < 0 else mechanism.states[t["to"]]
        lines.append(f"{mechanism.states[t['from']]} -> {target}: {t['tau']:.4g}" + (" fixed" if t.get("fixed") else ""))
    return "\n".join(lines)


_CONSTRAINT = re.compile(r"^(.+?)\s*=\s*(.+?)\s*(?:[:,]|\bin\b|\bat\b)\s*([0-9.eE+]+)\s*(?:-|–|to)\s*([0-9.eE+]+)\s*(nm)?$",
                         re.I)


def parse_constraints(text, mechanism, unit) -> list:
    """Spectral constraints of a target fit, one per line, ranges in nm:

        A = 0: 400 - 450        the spectrum of A is zero there
        B = C: 500 - 520        the spectra of B and C are equal there

    Returned as the engine's list, the ranges in the data's spectral unit."""
    out = []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.split("#")[0].strip()
        if not line:
            continue
        match = _CONSTRAINT.match(line)
        if not match:
            raise ValueError(f"Constraints, line {number}: write “A = 0: 400 - 450” or “A = B: 500 - 520” (nm).")
        a, b, low, high, _ = match.groups()
        for name in (a, b):
            if name.strip() != "0" and name.strip() not in mechanism.states:
                raise ValueError(f"Constraints, line {number}: there is no state “{name.strip()}”.")
        low, high = tproc.range_in_unit(float(low), float(high), "nm", unit)
        if b.strip() == "0" or a.strip() == "0":
            state = a if b.strip() == "0" else b
            out.append({"type": "zero", "a": mechanism.states.index(state.strip()), "b": 0, "lo": low, "hi": high})
        else:
            out.append({"type": "equal", "a": mechanism.states.index(a.strip()),
                        "b": mechanism.states.index(b.strip()), "lo": low, "hi": high})
    return out
