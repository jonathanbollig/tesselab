"""The transient absorption module: its nodes give what the engine of TA Workbench gives (the module's tawb/ is an
unchanged copy; where TA Workbench's source is at hand, both are compared), the automatic analysis recovers the
synthetic sample's lifetimes, and what the user sets (steps, picked onsets, a mechanism as text) reaches the engine
in the engine's units."""
import filecmp
import os
import shutil
import sys

import numpy as np
import pytest

from tesselab.engine import Engine
from tesselab.modules import Registry, package_name
from tesselab.procedures import find_experiments, new_analysis

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULE = os.path.join(REPO, "src", "tesselab", "builtin_modules", "transient_absorption")
PROCEDURE = "org.tesselab.transient-absorption/ta-analysis"
# TA Workbench's source (the folder that contains its tawb package): the author's copy, or TAWB_SOURCE
SOURCE = os.environ.get("TAWB_SOURCE") or os.path.join(REPO, "notes", "TA_inspo", "TA_Workbench")


@pytest.fixture(scope="module")
def registry():
    return Registry(user=False, entry_points=False)


@pytest.fixture(scope="module")
def bridge(registry):
    """The module's bridge.py, imported the way Tesselab imports a module's code."""
    registry.node_class("org.tesselab.transient-absorption/corrections")
    return sys.modules[package_name("org.tesselab.transient-absorption") + ".bridge"]


@pytest.fixture
def ta(tmp_path, registry):
    path = shutil.copy(os.path.join(MODULE, "sample", "ta_matrix.csv"), tmp_path)
    return Engine(registry, str(tmp_path / "cache")), new_analysis(registry, PROCEDURE, path)


@pytest.fixture(scope="module")
def analysed(tmp_path_factory, registry):
    """The sample through the whole procedure, the automatic analysis included (about half a minute, once)."""
    root = tmp_path_factory.mktemp("ta")
    path = shutil.copy(os.path.join(MODULE, "sample", "ta_matrix.csv"), root)
    analysis = new_analysis(registry, PROCEDURE, path)
    return Engine(registry, str(root / "cache")).compute(analysis, force=["automatic"])


def test_the_procedure_recognizes_ta_files_only(tmp_path, registry):
    shutil.copy(os.path.join(MODULE, "sample", "ta_matrix.csv"), tmp_path)
    (tmp_path / "notes.csv").write_text("name,value\nthickness,1\nvolume,2\n")
    (tmp_path / "trace.txt").write_text("time power\n0 1.0\n1 1.1\n2 1.2\n")
    (tmp_path / "spectra.csv").write_text(  # a wide table with column titles (UV-Vis spectra) is no TA matrix
        ",".join(f"sample{k},," for k in range(8)) + "\n" + ",".join(["Wavelength (nm),Abs"] * 8) + "\n"
        + "".join(",".join(f"{w},{0.1 * k}" for k in range(8)) + "\n" for w in range(200, 210)))
    found = find_experiments([str(tmp_path)], registry.procedures().values(),
                             detect=lambda p, f: registry.function(p.module, p.detect)(f))[PROCEDURE]
    assert [os.path.basename(f) for f in found] == ["ta_matrix.csv"]


def test_the_automatic_analysis_recovers_the_lifetimes(analysed):
    fit = analysed["automatic"].outputs["fit"]
    assert fit.tau.values == pytest.approx([1.5e-12, 80e-12], rel=0.05)  # the synthetic sample's lifetimes
    assert not fit.attrs["long_lived"] and bool(fit.converged)
    checks = analysed["automatic"].outputs["checks"]
    assert checks.attrs["summary"].startswith("Two processes")
    assert "Stability of the lifetimes" in list(checks.title.values)
    assert set(checks.level.values) <= {"green", "yellow", "red", "grey"}


def test_the_manual_fit_and_the_target_model_start_from_it(analysed):
    automatic = analysed["automatic"].outputs["fit"]
    manual = analysed["global_fit"].outputs["fit"]
    assert manual.tau.values == pytest.approx(automatic.tau.values, rel=0.02)
    assert manual.eads.shape == manual.das.shape == (2, manual.sizes["wavelength"])
    target = analysed["target"].outputs["target"]  # A -> B -> ground, from the manual fit
    assert list(target.state_label.values) == ["A", "B"]
    assert target.state_lifetime.values == pytest.approx(manual.tau.values, rel=0.02)
    assert list(target.arrow.values) == ["A → B", "B → ground"]


def test_picked_onsets_make_the_chirp_correction(ta):
    """Onsets picked where the synthetic chirp puts time zero: the chirp step uses exactly them."""
    engine, analysis = ta
    wavelengths = np.array([460e-9, 520e-9, 580e-9, 640e-9, 690e-9])
    analysis.vars["chirp_onsets"] = [[0.6e-12 * ((w * 1e9 - 450) / 250) ** 2, w] for w in wavelengths]
    result = engine.compute(analysis, names=["corrections"])["corrections"]
    assert result.ok, result.diagnostics
    before = result.outputs["before_chirp"]
    assert before.chirp_time_zero.values == pytest.approx(
        0.6e-12 * ((before.wavelength.values * 1e9 - 450) / 250) ** 2, abs=2e-14)
    assert before.onset_wavelength.values == pytest.approx(wavelengths)
    assert "sample_manual" in result.outputs["corrected"].attrs["steps"]


def test_a_written_mechanism_is_fitted(ta):
    engine, analysis = ta
    analysis.nodes["global_fit"]["params"].update(lifetimes=[1e-12, 100e-12])  # no automatic analysis needed
    analysis.nodes["target"]["params"].update(mechanism="hot -> relaxed: 1\nrelaxed -> ground: 100\nstart: hot")
    results = engine.compute(analysis, names=["target"])
    assert results["target"].ok, results["target"].diagnostics
    target = results["target"].outputs["target"]
    assert list(target.state_label.values) == ["hot", "relaxed"]
    assert target.state_lifetime.values == pytest.approx([1.5e-12, 80e-12], rel=0.05)
    analysis.nodes["target"]["params"].update(mechanism="hot to relaxed 1")
    assert "is not an arrow" in engine.compute(analysis, names=["target"])["target"].error


def test_steps_reach_the_engine_in_its_units(bridge):
    steps = [{"kind": "background", "on": True, "before": -2.5e-12},
             {"kind": "spec_units", "on": True, "to": "cm-1"},
             {"kind": "spectral_crop", "on": True, "range": [5.8e-6, 6.5e-6]},
             {"kind": "mask", "on": False, "regions": [[6e-6, 6.1e-6]]},
             {"kind": "delay_crop", "on": True, "range": None}]
    made = bridge.engine_steps(steps, "nm")
    assert [s["type"] for s in made] == ["background", "spec_units", "spectral_crop", "mask"]  # an empty range: no step
    assert made[0]["params"]["before"] == -2.5  # ps, exactly as typed
    assert made[2]["params"] == pytest.approx({"wmin": 1e7 / 6500, "wmax": 1e7 / 5800})  # after the unit step: cm-1
    assert not made[3]["enabled"]
    # picked onsets (delay in s, wavelength in m) become the engine's chirp step, before the unit step
    onsets = [[1e-13, 500e-9], [2e-13, 600e-9], [4e-13, 700e-9]]
    made = bridge.engine_steps(steps, "nm", onsets, 2)
    chirp = next(s for s in made if s["type"] == "chirp")
    assert chirp["params"]["points"] == [[500.0, 0.1], [600.0, 0.2], [700.0, 0.4]]
    assert not [s for s in bridge.engine_steps(steps, "nm", onsets[:2], 2) if s["type"] == "chirp"]  # too few points


def test_a_dataset_goes_to_the_engine_and_back_unchanged(bridge):
    from numpy.random import default_rng
    engine_io = sys.modules[bridge.__package__ + ".tawb.io"]
    rng = default_rng(0)
    mask = np.ones((5, 4), bool)
    mask[0, 1] = False
    ds = engine_io.Dataset(np.array([-1.0, 0.1, 0.3, 1.7, 30.0]), np.array([1500.0, 1600.0, 1700.0, 1750.0]),
                           rng.normal(size=(5, 4)), "x", "cm-1", {"gaps": [(1, 2)], "warnings": ["w"]}, mask=mask)
    data = bridge.to_xr(ds)
    assert np.all(np.diff(data.wavelength.values) > 0)  # shown along rising wavelength, in SI
    assert data.wavelength.values[-1] == pytest.approx(1e-2 / 1500)
    assert np.isnan(data.dA.values).sum() == 1
    back = bridge.from_xr(data)
    for name in ("t", "w", "D", "mask"):
        assert np.array_equal(getattr(back, name), getattr(ds, name)), name  # to the last bit
    assert back.spec_unit == "cm-1" and back.meta == ds.meta


def test_mechanism_text(bridge):
    mechanism = bridge.parse_mechanism("A -> B: 4\nA -> ground: 0.02 ns   # branching\nB → A: 600 ps fixed\nstart: A=0.7, B=0.3")
    assert mechanism.states == ["A", "B"] and mechanism.initial == [0.7, 0.3]
    assert mechanism.transitions == [{"from": 0, "to": 1, "tau": 4.0, "fixed": False},
                                     {"from": 0, "to": -1, "tau": 20.0, "fixed": False},
                                     {"from": 1, "to": 0, "tau": 600.0, "fixed": True}]
    assert bridge.parse_mechanism(bridge.mechanism_text(mechanism)).transitions == mechanism.transitions
    constraints = bridge.parse_constraints("A = 0: 400 - 450\nA = B: 500-520 nm", mechanism, "nm")
    assert constraints == [{"type": "zero", "a": 0, "b": 0, "lo": 400.0, "hi": 450.0},
                           {"type": "equal", "a": 0, "b": 1, "lo": 500.0, "hi": 520.0}]
    for text, message in (("", "no arrow"), ("A -> B", "not an arrow"), ("ground -> A: 1", "cannot start"),
                          ("A -> B: 1\nstart: C", "start state")):
        with pytest.raises(ValueError, match=message):
            bridge.parse_mechanism(text)


@pytest.mark.skipif(not os.path.isdir(os.path.join(SOURCE, "tawb")), reason="TA Workbench's source is not here")
def test_the_same_as_ta_workbench(ta):
    """The module's copy of the engine equals the source file by file, and a fit through Tesselab's nodes equals the
    same calls on the source (tools/compare_ta.py does this for real measurements, the automatic analysis included)."""
    copy = os.path.join(MODULE, "tawb")
    for name in sorted(n for n in os.listdir(copy) if n.endswith(".py")):
        assert filecmp.cmp(os.path.join(copy, name), os.path.join(SOURCE, "tawb", name), shallow=False), name
    engine, analysis = ta
    analysis.nodes["global_fit"]["params"].update(lifetimes=[1e-12, 100e-12])
    ours = engine.compute(analysis, names=["global_fit"])["global_fit"].outputs["fit"]
    sys.path.insert(0, SOURCE)
    try:
        from tawb import analysis as A, auto, io, processing as P
        raw = io.read_any(os.path.join(os.path.dirname(analysis.path), "ta_matrix.csv")).to_dataset(name="ta_matrix")
        steps, _ = auto.propose_corrections(raw, [], {}, None)
        ds = P.apply_pipeline(raw, steps, {})
        theirs = A.multistart_fit(ds.t, ds.w, ds.D, A.FitSettings(taus=[1.0, 100.0], artifact=True), mask=ds.mask)
    finally:
        sys.path.remove(SOURCE)
    assert ours.tau.values == pytest.approx(theirs.tau * 1e-12, rel=1e-12)
    assert ours.tau_err.values == pytest.approx(theirs.tau_err * 1e-12, rel=1e-12)
    assert float(ours.irf_fwhm) == pytest.approx(theirs.fwhm * 1e-12, rel=1e-12)
    assert ours.eads.values == pytest.approx(theirs.EADS * 1e-3, rel=1e-12, abs=1e-18)
    assert ours.model.values == pytest.approx(theirs.F * 1e-3, rel=1e-12, abs=1e-18)


def test_crosshair_pick_and_report_in_the_window(ta, qapp_ta):
    from tesselab.gui.window import Window
    engine, analysis = ta
    analysis.nodes["global_fit"]["params"].update(lifetimes=[1e-12, 100e-12])  # a fit without the slow automatic one
    analysis.save()
    window = Window(os.path.dirname(analysis.path), [], inline=True)
    window.resize(1400, 1000)
    window.show()
    card = window.open_analysis(analysis.path)
    for _ in range(5):
        qapp_ta.processEvents()
    group = card.groups["explorer"]
    crosshair = [item for interaction, param, item in group.interactions]
    assert len(crosshair) == 2  # the two lines of the crosshair on the map
    crosshair[0].on_change(5e-12, True)  # the delay line dragged to 5 ps
    assert card.analysis.vars["delay"] == 5e-12
    # a pick in the Chirp view sets the variable that Corrections uses
    card.set_open("chirp", True)
    card.groups["chirp"]._pick("chirp_onsets", 1e-13, 500e-9, True)
    assert card.analysis.vars["chirp_onsets"] == [[1e-13, 500e-9]]
    for _ in range(5):
        qapp_ta.processEvents()
    assert card.engine.resolve_params(card.analysis, "corrections")[0]["chirp_onsets"] == [[1e-13, 500e-9]]
    card.undo()
    assert not card.analysis.vars["chirp_onsets"]
    # the report is a widget of the fit's view: the automatic one waits for Run, the manual fit's is written
    card.set_open("global_fit_view", True)
    for _ in range(10):
        qapp_ta.processEvents()
    waiting = card.groups["automatic_view"].tiles["report"].widget.toPlainText()
    assert "No result yet" in waiting
    report = card.groups["global_fit_view"].tiles["report"].widget.toPlainText()
    assert "Two processes" in report and "Checks" in report and "Time resolution" in report
    for c in list(window.cards()):  # nothing to save: closing asks no question (a real dialog would block here)
        c.saved_content = c.analysis.state()
    window.close()


@pytest.fixture(scope="module")
def qapp_ta():
    pytest.importorskip("PySide6")
    from PySide6 import QtWidgets
    from tesselab.gui import theme
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    theme.apply(app, "light")
    return app


def test_kimopack_finds_the_same_lifetimes(analysed, registry, tmp_path):
    """The independent cross-check, where KiMoPack is installed (it is not a dependency of Tesselab)."""
    pytest.importorskip("KiMoPack")
    path = shutil.copy(os.path.join(MODULE, "sample", "ta_matrix.csv"), tmp_path)
    analysis = new_analysis(registry, PROCEDURE, path)
    results = Engine(registry, str(tmp_path / "cache")).compute(analysis, force=["automatic", "kimopack"])
    ours = results["automatic"].outputs["fit"].tau.values
    theirs = results["kimopack"].outputs["target"].time_constant.values
    assert theirs == pytest.approx(ours, rel=0.02)
