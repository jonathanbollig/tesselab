"""
Compare the transient absorption module with TA Workbench on real measurements (read-only: nothing is written next
to the data). For each file: TA Workbench's own source (load, automatic corrections, automatic analysis, the manual
global fit and the sequential target model, called as in its examples/run_engine.py), and the module's procedure
computed by Tesselab's engine; lifetimes, errors, time resolution, time zero, spectra and the checks' verdicts must
be the same. Also checks that the module's copy of the engine equals the source, file by file.

    python tools/compare_ta.py <folder that contains the tawb package> <data file> [<data file> ...]

Needs TA Workbench's source and real data: it is the author's check, not a test.
"""
import filecmp
import os
import sys
import time
import warnings

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
COPY = os.path.join(REPO, "src", "tesselab", "builtin_modules", "transient_absorption", "tawb")
PROCEDURE = "org.tesselab.transient-absorption/ta-analysis"


def original(path):
    """What TA Workbench itself gives for a file, in its own units (ps, mOD)."""
    import numpy as np
    from tawb import analysis as A, auto, engine as E, io, processing as P, quality as Q
    from tawb.kimopack_bridge import Mechanism
    raw = io.read_any(path).to_dataset(name=os.path.splitext(os.path.basename(path))[0])
    steps, _ = auto.propose_corrections(raw, [], {}, io.setup_info(raw).get("pump_nm"))
    ds = P.apply_pipeline(raw, steps, {})
    fit = auto.analyse(ds).best
    out = {"corrected": ds.masked(), "delay": ds.t, "axis": ds.w}
    if fit is None:
        return out
    out.update(tau=fit.tau.copy(), tau_err=fit.tau_err.copy(), fwhm=fit.fwhm, t0=fit.t0, eads=fit.EADS, das=fit.DAS,
               model=fit.F)
    start = A.FitSettings(taus=list(fit.tau), sequential=True, offset=fit.settings.offset,
                          artifact=fit.settings.artifact, fwhm=fit.fwhm, fit_irf=True, t0=fit.t0, fit_t0=True)
    manual = A.multistart_fit(ds.t, ds.w, ds.D, start, mask=ds.mask)
    out.update(manual_tau=manual.tau, manual_fwhm=manual.fwhm)
    mechanism = Mechanism.sequential(list(manual.tau), manual.settings.offset, True)
    target = E.fit_target(ds.t, ds.w, ds.D, E.TargetSettings(mechanism, fwhm=manual.fwhm, fit_irf=False, t0=manual.t0,
                                                             fit_t0=False), noise=None, mask=ds.mask)
    out.update(target_lifetimes=np.array([x[1] for x in target.lifetimes]), sas=target.SAS)
    settings = fit.settings
    settings.taus, settings.fwhm, settings.t0 = list(fit.tau), fit.fwhm, fit.t0
    def rebuild(matrix):
        again = raw.copy()
        again.D, again.mask = P.with_missing(matrix, again.t, raw.mask)
        return P.apply_pipeline(again, steps, {})
    out["robustness"] = Q.robustness(ds, settings, rebuild, raw.scans)[1]
    return out


def module(engine, registry, path):
    """The same from the module's procedure, converted back to ps and mOD."""
    import numpy as np
    from tesselab.procedures import new_analysis
    analysis = new_analysis(registry, PROCEDURE, path)
    results = engine.compute(analysis, force=["automatic"])
    for name in ("file", "corrections", "automatic", "global_fit", "target"):
        errors = [d["message"] for d in results[name].diagnostics if d["level"] == "error" and d.get("code") != "check"]
        if not results[name].ok or errors:
            raise RuntimeError(f"{name}: {results[name].error or errors}")
    corrected = results["corrections"].outputs["corrected"]
    order = np.argsort(corrected.engine_axis.values, kind="stable")  # the engine's order (rising in its own unit)
    out = {"corrected": corrected.dA.values[:, order] * 1e3, "delay": corrected.engine_delay.values,
           "axis": corrected.engine_axis.values[order]}
    if "fit" not in results["automatic"].outputs:
        return out
    fit = results["automatic"].outputs["fit"]
    manual, target = results["global_fit"].outputs["fit"], results["target"].outputs["target"]
    checks = results["automatic"].outputs["checks"]
    out.update(tau=fit.tau.values * 1e12, tau_err=fit.tau_err.values * 1e12, fwhm=float(fit.irf_fwhm) * 1e12,
               t0=float(fit.time_zero) * 1e12, eads=fit.eads.values[:, order] * 1e3, das=fit.das.values[:, order] * 1e3,
               model=fit.model.values[:, order] * 1e3, manual_tau=manual.tau.values * 1e12,
               manual_fwhm=float(manual.irf_fwhm) * 1e12, target_lifetimes=target.state_lifetime.values * 1e12,
               sas=target.species_spectra.values[:, order] * 1e3,
               robustness=str(checks.level.values[list(checks.title.values).index("Stability of the lifetimes")]))
    return out


def main(source, paths):
    import numpy as np
    sys.path.insert(0, source)
    from tesselab.engine import Engine
    from tesselab.modules import Registry
    warnings.filterwarnings("ignore")
    names = sorted(n for n in os.listdir(COPY) if n.endswith(".py"))
    changed = [n for n in names if not filecmp.cmp(os.path.join(COPY, n), os.path.join(source, "tawb", n), shallow=False)]
    print(f"engine copy: {len(names)} files, " + ("all equal to the source" if not changed else f"DIFFERENT: {changed}"))
    registry = Registry(user=False, entry_points=False)
    engine = Engine(registry)  # only read: analyses are made in memory, nothing is saved next to the data
    bad = bool(changed)
    for path in paths:
        start = time.time()
        theirs, ours = original(path), module(engine, registry, os.path.abspath(path))
        worst, lines = 0.0, []
        for key in theirs:
            if key not in ours:
                lines.append(f"    {key}: missing in the module")
                bad = True
            elif isinstance(theirs[key], str):
                if theirs[key] != ours[key]:
                    lines.append(f"    {key}: {theirs[key]} / {ours[key]}")
                    bad = True
            else:
                a, b = np.asarray(theirs[key], float), np.asarray(ours[key], float)
                if a.shape != b.shape:
                    lines.append(f"    {key}: shapes {a.shape} / {b.shape}")
                    bad = True
                    continue
                both = np.isfinite(a) & np.isfinite(b)
                if not np.array_equal(np.isfinite(a), np.isfinite(b)) and not np.array_equal(np.isinf(a), np.isinf(b)):
                    lines.append(f"    {key}: different missing cells")
                    bad = True
                scale = np.abs(a[both]).max() if both.any() else 0.0
                difference = float(np.abs(a[both] - b[both]).max() / scale) if scale else 0.0
                worst = max(worst, difference)
                if difference > 1e-9:
                    lines.append(f"    {key}: differs by {difference:.2g} (relative)")
                    bad = True
        taus = ", ".join(f"{x:.4g}" for x in theirs.get("tau", [])) if "tau" in theirs else "no signal"
        print(f"{os.path.basename(path)}: τ = {taus} ps; largest relative difference {worst:.1g} "
              f"({time.time() - start:.0f} s)" + ("" if not lines else "\n" + "\n".join(lines)))
    print("DIFFERENT" if bad else "the same")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2:]))
