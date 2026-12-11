"""Connection to KiMoPack (Müller et al., J. Phys. Chem. A 2022, 126, 4087; doi:10.1021/acs.jpca.2c00907).

TA Workbench hands its corrected data and starting values to KiMoPack's TA object and runs
KiMoPack's Fit_Global. Target mechanisms drawn in the mechanism editor are turned into Python
source code for a KiMoPack "external model" function; the same source is executed here and
written into exported notebooks, so the in-app fit and the notebook are identical.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import types
from dataclasses import dataclass, field

import numpy as np

TESTED_VERSION = "7.14.1"
_pf = None
_err = None


# ------------------------------------------------------------------ loading KiMoPack
def load():
    """Import KiMoPack quietly. Returns the plot_func module or None (see last_error())."""
    global _pf, _err
    if _pf is not None:
        return _pf
    try:
        import matplotlib
        matplotlib.use("Agg")           # KiMoPack must never open its own plot windows inside the app
        try:
            import tkinter  # noqa: F401
        except ImportError:             # KiMoPack only uses tkinter for file dialogs we never open
            tk = types.ModuleType("tkinter")
            tk.filedialog = types.ModuleType("tkinter.filedialog")
            tk.Tk = object
            sys.modules["tkinter"] = tk
            sys.modules["tkinter.filedialog"] = tk.filedialog
        with _quiet():
            import KiMoPack.plot_func as pf
        _pf = pf
    except Exception as e:  # noqa: BLE001
        _err = f"{type(e).__name__}: {e}"
        _pf = None
    return _pf


def last_error():
    return _err


def version():
    try:
        from importlib.metadata import version as v
        return v("KiMoPack")
    except Exception:  # noqa: BLE001
        return "unknown"


import threading
_LOCK = threading.RLock()


@contextlib.contextmanager
def _quiet():
    """KiMoPack prints a lot. Swallow it (and survive windowed apps where sys.stdout is None).
    Redirecting sys.stdout is global, so KiMoPack calls are serialised with a lock: overlapping calls from
    different threads could otherwise restore each other's redirection and leave output permanently hidden."""
    with _LOCK:
        buf = io.StringIO()
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = buf
        sys.stderr = buf
        try:
            yield buf
        finally:
            sys.stdout, sys.stderr = old_out, old_err


# ------------------------------------------------------------------ mechanism → model source
@dataclass
class Mechanism:
    states: list                       # names, e.g. ["A", "B", "C"]
    transitions: list                  # dicts: {"from": i, "to": j or -1 (ground), "tau": ps, "fixed": bool}
    initial: list                      # initial population of each state (relative)
    artifact: bool = True              # add time-zero artifact columns (IRF and derivatives)

    def to_dict(self):
        return {"states": list(self.states), "transitions": [dict(t) for t in self.transitions],
                "initial": list(self.initial), "artifact": self.artifact}

    @staticmethod
    def from_dict(d):
        return Mechanism(list(d["states"]), [dict(t) for t in d["transitions"]], list(d["initial"]), d.get("artifact", True))

    @staticmethod
    def sequential(taus, offset, artifact=True):
        n = len(taus) + (1 if offset else 0)
        names = [chr(ord("A") + i) for i in range(n)]
        tr = []
        for i, t in enumerate(taus):
            tr.append({"from": i, "to": i + 1 if i + 1 < n else -1, "tau": float(t), "fixed": False})
        return Mechanism(names, tr, [1.0] + [0.0] * (n - 1), artifact)

    def validate(self):
        n = len(self.states)
        if n < 1:
            raise ValueError("Add at least one state.")
        for s in self.states:
            if not isinstance(s, str) or len(s) > 40 or any(ord(ch) < 32 or ch in "\\`" for ch in s):
                raise ValueError("State names must be plain text of up to 40 characters (no line breaks, tabs, "
                                 "backslashes or backticks).")
        if len(set(self.states)) != n or any(not s.strip() for s in self.states):
            raise ValueError("Every state needs a unique, non-empty name.")
        for t in self.transitions:
            if not (0 <= t["from"] < n) or not (-1 <= t["to"] < n) or t["to"] == t["from"]:
                raise ValueError("Each arrow must go from one state to a different state or to the ground state.")
            if not t["tau"] > 0:
                raise ValueError("Every arrow needs a positive time constant.")
        if sum(abs(x) for x in self.initial) <= 0:
            raise ValueError("At least one state must be populated at time zero.")

    def describe(self):
        parts = []
        for t in self.transitions:
            to = "ground" if t["to"] < 0 else self.states[t["to"]]
            parts.append(f"{self.states[t['from']]} → {to}")
        return ", ".join(parts) or "no transitions"


MODEL_TEMPLATE = """import numpy as np
import pandas as pd

# Target model generated by TA Workbench for KiMoPack.
# The mechanism (states, arrows, initial populations) is stored as data below; nothing here is free text.
STATES = {states!r}
TRANSITIONS = {transitions!r}   # (from, to, parameter); to = -1 means decay to the ground state
P0 = {p0!r}                      # population created by the pump in each state
ARTIFACT = {artifact!r}          # add IRF-shaped columns that absorb the coherent artifact

{propagate_source}


def tawb_target_model(times, pardf):
    \"\"\"KiMoPack external model: returns the population of every state at each time.\"\"\"
    times = np.asarray(times, float)
    t0 = float(pardf["t0"])
    sigma = max(float(pardf["resolution"]), 1e-4) / 2.3548200450309493   # resolution = IRF FWHM
    n = len(STATES)
    K = np.zeros((n, n))
    for i, j, name in TRANSITIONS:
        k = float(pardf[name])
        K[i, i] -= k
        if j >= 0:
            K[j, i] += k
    p0 = np.asarray(P0, float) / max(sum(P0), 1e-30)
    P = populations(K, p0, times - t0, sigma).T
    c = pd.DataFrame(P, index=times, columns=list(STATES))
    if ARTIFACT:
        x = (times - t0) / sigma
        g = np.exp(-0.5 * x * x)
        c["artifact (IRF)"] = g
        c["artifact (1st derivative)"] = -x * g / 0.6065
        c["artifact (2nd derivative)"] = (x * x - 1) * g
    c.index.name = "time"
    return c
"""


def _propagate_source():
    from . import propagate
    return propagate.SOURCE.strip()          # stored as text: works without the .py file (frozen programs)


def model_source(m: Mechanism) -> str:
    m.validate()
    tr = [(t["from"], t["to"], f"k{q}") for q, t in enumerate(m.transitions)]
    return MODEL_TEMPLATE.format(states=[str(s) for s in m.states], transitions=tr,
                                 p0=[float(x) for x in m.initial], artifact=bool(m.artifact),
                                 propagate_source=_propagate_source())


def model_function(m: Mechanism):
    ns = {}
    exec(compile(model_source(m), "<tawb_target_model>", "exec"), ns)  # noqa: S102 - code we generated
    return ns["tawb_target_model"]


# ------------------------------------------------------------------ fitting
@dataclass
class KMPSettings:
    kind: str = "target"               # "target", "exponential" (DAS), "consecutive" (EADS)
    mechanism: Mechanism | None = None
    taus: list = field(default_factory=list)       # for built-in models
    offset: bool = False                            # built-in: 'infinite'
    fwhm: float = 0.2
    fit_irf: bool = True
    t0: float = 0.0
    fit_t0: bool = True
    t_start: float = -np.inf
    t_end: float = np.inf
    optimizer: str = "nelder"          # "nelder" (KiMoPack default), "least_squares", "ampgo"
    confidence: float | None = None    # e.g. 0.68 for KiMoPack's F-test confidence intervals (slow)


@dataclass
class KMPResult:
    settings: KMPSettings
    names: list                        # species / component names (no artifact)
    spectra: np.ndarray                # (n, nw) on the fitted wavelengths
    conc: np.ndarray                   # (nt_fit, n)
    times: np.ndarray
    waves: np.ndarray
    fit: np.ndarray                    # (nt_fit, nw) fitted matrix
    resid: np.ndarray
    params: dict                       # name -> value
    errors: dict                       # name -> (lower, upper) if confidence intervals were computed
    rates: list                        # (label, k, tau) for each transition / decay
    lifetimes: list                    # (state, total lifetime) for target models
    branching: list                    # (from, to, fraction)
    rms: float
    r2: float
    log: str = ""


def build_parameters(st: KMPSettings, t_last: float):
    """KiMoPack's default Nelder–Mead works best on unbounded parameters (KiMoPack itself keeps
    rates non-negative); explicit bounds make lmfit rescale the search and the fit can wander off."""
    import lmfit
    par = lmfit.Parameters()
    if st.kind == "target":
        for q, t in enumerate(st.mechanism.transitions):
            par.add(f"k{q}", value=1.0 / t["tau"], vary=not t.get("fixed", False))
    else:
        for q, t in enumerate(st.taus):
            par.add(f"k{q}", value=1.0 / t, vary=True)
        if st.offset:
            par.add("infinite", value=1, vary=False)
    par.add("t0", value=st.t0, vary=st.fit_t0)
    par.add("resolution", value=st.fwhm, vary=st.fit_irf)
    return par


def make_ta(ds):
    import pandas as pd
    pf = load()
    if pf is None:
        raise RuntimeError(f"KiMoPack could not be loaded: {last_error()}")
    df = pd.DataFrame(np.asarray(ds.D, float), index=pd.Index(np.asarray(ds.t, float), name="Time in ps"),
                      columns=pd.Index(np.asarray(ds.w, float), name="Wavelength in nm" if ds.spec_unit == "nm" else "Wavenumber in cm-1"))
    with _quiet():
        ta = pf.TA("tawb", ds=df)
    return ta


def fit(ds, st: KMPSettings) -> KMPResult:
    pf = load()
    if pf is None:
        raise RuntimeError(f"KiMoPack could not be loaded: {last_error()}")
    ta = make_ta(ds)
    if np.isfinite(st.t_start) or np.isfinite(st.t_end):
        ta.timelimits = [st.t_start if np.isfinite(st.t_start) else float(ds.t[0]),
                         st.t_end if np.isfinite(st.t_end) else float(ds.t[-1])]
    ta.par = build_parameters(st, float(ds.t[-1]))
    if st.kind == "target":
        f = model_function(st.mechanism)

        def mod(times, pardf):          # lets Cancel stop KiMoPack between model evaluations
            from . import cancel
            cancel.check()
            return f(times, pardf)
        ta.mod = mod
    else:
        ta.mod = st.kind
    kw = {}
    if st.optimizer == "least_squares":
        kw["other_optimizers"] = "least_squares"
    elif st.optimizer == "ampgo":
        kw["use_ampgo"] = True
    if st.confidence:
        kw["confidence_level"] = float(st.confidence)
    with _quiet() as buf:
        ta.Fit_Global(**kw)
    log = buf.getvalue()
    re_ = ta.re
    if "DAC" not in re_ or "c" not in re_:
        raise RuntimeError("KiMoPack did not return a result. Its message was:\n" + log[-1500:])
    dac, c = re_["DAC"], re_["c"]
    cols = [str(x) for x in c.columns]
    keep = [k for k, n in enumerate(cols) if not n.startswith("artifact")]
    names = [cols[k] for k in keep]
    spectra = np.asarray(dac.values, float).T[keep]
    conc = np.asarray(c.values, float)[:, keep]
    A, AC = np.asarray(re_["A"].values, float), np.asarray(re_["AC"].values, float)
    resid = A - AC
    vals = {k: float(v.value) for k, v in ta.par_fit.items()}
    errs = {}
    ci = re_.get("fit_results_rates")
    if st.confidence and ci is not None:
        try:
            for name in ci.index:
                row = ci.loc[name]
                lo = [row[k] for k in row.index if "lower" in str(k).lower()]
                hi = [row[k] for k in row.index if "upper" in str(k).lower()]
                if lo and hi:
                    errs[str(name)] = (float(lo[0]), float(hi[0]))
        except Exception:  # noqa: BLE001
            pass
    rates, lifetimes, branching = [], [], []
    if st.kind == "target":
        m = st.mechanism
        tot = np.zeros(len(m.states))
        for q, t in enumerate(m.transitions):
            k = vals[f"k{q}"]
            to = "ground" if t["to"] < 0 else m.states[t["to"]]
            rates.append((f"{m.states[t['from']]} → {to}", k, 1 / k if k > 0 else np.inf))
            tot[t["from"]] += k
        for i, s in enumerate(m.states):
            lifetimes.append((s, 1 / tot[i] if tot[i] > 0 else np.inf))
        for q, t in enumerate(m.transitions):
            i = t["from"]
            if tot[i] > 0:
                to = "ground" if t["to"] < 0 else m.states[t["to"]]
                branching.append((m.states[i], to, vals[f"k{q}"] / tot[i]))
    else:
        for q in range(len(st.taus)):
            k = vals[f"k{q}"]
            rates.append((f"component {q + 1}", k, 1 / k if k > 0 else np.inf))
    return KMPResult(st, names, spectra, conc, np.asarray(c.index.values, float), np.asarray(dac.index.values, float),
                     AC, resid, vals, errs, rates, lifetimes, branching, float(np.sqrt(np.mean(resid ** 2))),
                     float(re_.get("r2", np.nan)), log)


# ------------------------------------------------------------------ notebook export
def _cell(kind, src):
    c = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def write_notebook(path: str, ds, st: KMPSettings, steps_description: list, name: str):
    """Write a runnable KiMoPack notebook plus the corrected data it loads (CSV next to it)."""
    base = os.path.splitext(path)[0]
    data_file = base + "_corrected_data.csv"
    with open(data_file, "w", newline="", encoding="utf-8") as f:
        f.write("delay_ps," + ",".join(f"{x:.8g}" for x in ds.w) + "\n")
        for ti, row in zip(ds.t, ds.D):
            f.write(f"{ti:.8g}," + ",".join(f"{x:.8g}" for x in row) + "\n")
    cells = [_cell("markdown", f"# KiMoPack analysis of {name}\n\nExported from TA Workbench. The data below were already "
                               "corrected in TA Workbench with these steps, in order:\n\n"
                               + "\n".join(f"{i + 1}. {d}" for i, d in enumerate(steps_description)) +
                               "\n\nKiMoPack reference: C. Müller, T. Pascher, A. Eriksson, P. Chabera, J. Uhlig, "
                               "*J. Phys. Chem. A* **2022**, 126, 4087. doi:10.1021/acs.jpca.2c00907"),
             _cell("code", "import numpy as np\nimport pandas as pd\nimport lmfit\nimport KiMoPack.plot_func as pf\n%matplotlib inline"),
             _cell("code", f"df = pd.read_csv({os.path.basename(data_file)!r}, index_col=0)\n"
                           "df.columns = df.columns.astype(float)\n"
                           f"df.index.name = 'Time in ps'\ndf.columns.name = {('Wavelength in nm' if ds.spec_unit == 'nm' else 'Wavenumber in cm-1')!r}\n"
                           f"ta = pf.TA({name!r}, ds=df)")]
    if st.kind == "target":
        cells.append(_cell("markdown", f"## Target model\n\nMechanism: {st.mechanism.describe()}. Parameters k0, k1, … are the "
                                       "rate constants of the arrows in that order (1/ps)."))
        cells.append(_cell("code", model_source(st.mechanism) + "\nta.mod = tawb_target_model"))
    else:
        cells.append(_cell("code", f"ta.mod = {st.kind!r}"))
    lines = ["ta.par = lmfit.Parameters()"]
    if st.kind == "target":
        for q, t in enumerate(st.mechanism.transitions):
            lines.append(f"ta.par.add('k{q}', value={1 / t['tau']:.6g}, min=0, vary={not t.get('fixed', False)})")
    else:
        for q, t in enumerate(st.taus):
            lines.append(f"ta.par.add('k{q}', value={1 / t:.6g}, min=0, vary=True)")
        if st.offset:
            lines.append("ta.par.add('infinite', value=1, vary=False)")
    lines.append(f"ta.par.add('t0', value={st.t0:.6g}, vary={st.fit_t0})")
    lines.append(f"ta.par.add('resolution', value={st.fwhm:.6g}, min=0.01, vary={st.fit_irf})")
    if np.isfinite(st.t_start) or np.isfinite(st.t_end):
        lines.append(f"ta.timelimits = [{st.t_start if np.isfinite(st.t_start) else float(ds.t[0]):.6g}, "
                     f"{st.t_end if np.isfinite(st.t_end) else float(ds.t[-1]):.6g}]")
    cells.append(_cell("code", "\n".join(lines)))
    kw = ""
    if st.optimizer == "least_squares":
        kw = "other_optimizers='least_squares'"
    elif st.optimizer == "ampgo":
        kw = "use_ampgo=True"
    if st.confidence:
        kw = (kw + ", " if kw else "") + f"confidence_level={st.confidence}"
    cells.append(_cell("code", f"ta.Fit_Global({kw})\nta.Plot_fit_output()"))
    cells.append(_cell("code", "ta.re['fit_results_times']"))
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    return data_file


# ------------------------------------------------------------------ identifiability
def identifiability(r: KMPResult, k_svd: int = 10):
    """Which rate constants (and combinations) the data actually pin down.

    Uses the fitted target model with variable projection on the top SVD components and looks at the
    curvature of the error surface in log-rate space. Returns (per-rate relative uncertainty, notes)."""
    st = r.settings
    if st.kind != "target":
        return {}, []
    m = st.mechanism
    f = model_function(m)
    A = r.fit + r.resid
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    kk = min(k_svd, s.size)
    R = U[:, :kk] * s[:kk]
    names = [f"k{q}" for q, t in enumerate(m.transitions) if not t.get("fixed", False) and r.params[f"k{q}"] > 0]
    if not names:
        return {}, []
    base = dict(r.params)
    x0 = np.log(np.array([base[n] for n in names]))

    def resid(x):
        p = dict(base)
        p.update({n: float(np.exp(v)) for n, v in zip(names, x)})
        C = f(r.times, p).values
        Am, *_ = np.linalg.lstsq(C, R, rcond=None)
        return (R - C @ Am).ravel()

    r0 = resid(x0)
    J = np.empty((r0.size, x0.size))
    for i in range(x0.size):
        h = 1e-4
        x = x0.copy()
        x[i] += h
        J[:, i] = (resid(x) - r0) / h
    rss = float(r.resid.size * r.rms ** 2)
    dof = max(r.resid.size - x0.size, 1)
    H = J.T @ J
    try:
        cov = np.linalg.pinv(H) * rss / dof
    except np.linalg.LinAlgError:
        return {}, ["The uncertainty analysis failed."]
    rel = {n: float(np.sqrt(max(cov[i, i], 0))) for i, n in enumerate(names)}   # σ of ln k ≈ relative error
    notes = []
    ev, evec = np.linalg.eigh(H)
    flat = ev < 1e-6 * ev.max()
    label = {f"k{q}": f"{m.states[t['from']]} → {'ground' if t['to'] < 0 else m.states[t['to']]}" for q, t in enumerate(m.transitions)}
    # branching: is the total decay of a state determined while its channels are not?
    for i, s_name in enumerate(m.states):
        outs = [f"k{q}" for q, t in enumerate(m.transitions) if t["from"] == i and f"k{q}" in names]
        if len(outs) < 2:
            continue
        ks = np.array([base[n] for n in outs])
        g = np.zeros(len(names))
        for n, k in zip(outs, ks):
            g[names.index(n)] = k / ks.sum()
        tot_err = float(np.sqrt(max(g @ cov @ g, 0)))
        ch_err = max(rel[n] for n in outs)
        if ch_err > 0.3 and tot_err < 0.3:
            notes.append(f"The data fix how fast {s_name} decays overall (lifetime {1 / ks.sum():.3g} ps, ±{100 * tot_err:.0f} %), "
                         f"but not how that decay splits between {' and '.join(label[n].split(' → ')[1] for n in outs)}. "
                         "Changing the branching ratio is compensated by rescaling the species spectra, so every split fits "
                         "equally well. To determine it you need extra information, such as a known spectrum for one species "
                         "(for example the ground-state bleach from steady-state absorption) or a quantum yield.")
    for n in names:
        if rel[n] > 0.5 and not any(label[n].split(" → ")[0] in x and "splits" in x for x in notes):
            notes.append(f"The rate {label[n]} is poorly determined by the data (uncertainty above 50 %).")
    if flat.any() and not notes:
        notes.append("Some combination of rate constants is not determined by the data; try fixing one of them.")
    return rel, notes
