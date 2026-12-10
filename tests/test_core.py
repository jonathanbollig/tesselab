"""The core without a window: parameters, signatures, plot descriptions, modules, analyses, the engine."""
import json
import os

import numpy as np
import pytest
import xarray as xr

from tesselab import P, Signature, Var, PlotSpec, Axis, Line, Lines, Panel, Heatmap
from tesselab import units
from tesselab.analysis import Analysis, CycleError, Source, describe_changes, instantiate
from tesselab.engine import Engine, Key
from tesselab.modules import Registry
from tesselab.signature import bind, bindings


# --- parameters and units ----------------------------------------------------------------------------------------
def test_units():
    assert units.to_display(260e-9, "m", "nm") == pytest.approx(260)
    assert units.from_display(260, "m", "nm") == pytest.approx(260e-9)
    assert units.to_display(0.002, "OD", "mOD") == pytest.approx(2)
    assert units.to_display(120, "s", "min") == pytest.approx(2)
    assert units.to_display(500e-9, "m", "cm-1") == pytest.approx(20000)
    assert units.to_display(500e-9, "m", "eV") == pytest.approx(2.4797, abs=1e-4)
    assert units.from_display(units.to_display(400e-9, "m", "eV"), "m", "eV") == pytest.approx(400e-9)
    with pytest.raises(ValueError):
        units.to_display(1, "m", "kg")


def test_describe_changes():
    """The lines the unsaved dialog shows: values, bindings, nodes, connections, variables."""
    before = {"label": "a", "comment": "", "vars": {"lam": 2.6e-7},
              "nodes": {"t": {"node": "m/table", "params": {"file": "x.csv"}},
                        "s": {"node": "m/svd", "inputs": {"data": "t.table"}, "params": {"n": 3, "w": {"var": "lam"}}},
                        "old": {"node": "m/plot"}}}
    after = json.loads(json.dumps(before))
    after["vars"]["lam"] = 2.7e-7
    after["nodes"]["s"]["params"]["n"] = 4
    after["nodes"]["s"]["params"]["w"] = 1.0
    after["nodes"]["s"]["inputs"]["data"] = None
    after["nodes"]["s"]["pos"] = [3, 4]
    del after["nodes"]["old"]
    after["nodes"]["new"] = {"node": "m/mcr", "label": "MCR"}
    assert describe_changes(before, before) == []
    assert describe_changes(None, after) == ["New: not saved yet"]
    assert describe_changes(before, after) == [
        "lam: 2.6e-07 → 2.7e-07", "s · n: 3 → 4", "s · w: unbound from lam, 1", "s · data: disconnected",
        "Removed old", "Added MCR", "Boxes moved in the graph"]


def test_param_text_round_trips():
    lam = P.Float("lambda_spectrum", 260e-9, unit="m", display="nm")
    assert lam.to_text(260e-9) == "260"
    assert lam.from_text("265.5") == pytest.approx(265.5e-9)
    assert P.Ints("ignore").from_text("0-3, 7") == [0, 1, 2, 3, 7]
    assert P.Ints("ignore").to_text([0, 1, 2, 3, 7]) == "0-3, 7"
    r = P.Range("baseline", unit="m", display="nm", optional=True)
    assert r.from_text("385-398") == pytest.approx([385e-9, 398e-9])
    assert r.from_text("") is None
    assert P.Range("delay", unit="s").from_text("-5 - -1") == [-5.0, -1.0]
    ranges = P.Ranges("ranges", unit="m", display="nm").from_text("385-398, 330-340")
    assert np.allclose(ranges, [[385e-9, 398e-9], [330e-9, 340e-9]], rtol=1e-12, atol=0)
    assert P.Paths("files").from_text("powers/*.csv") == "powers/*.csv"
    assert P.Paths("files").from_text("a.csv, b.csv") == ["a.csv", "b.csv"]
    with pytest.raises(ValueError):
        P.Int("n", 5, min=2).check(1)
    with pytest.raises(ValueError):
        P.Float("x", 1.0).check(float("nan"))
    with pytest.raises(ValueError):
        P.Choice("mode", options=["a", "b"]).check("c")


def test_steps_parameter():
    steps = P.Steps("processing", kinds=[P.Step("background", params=[P.Range("window", unit="s", optional=True)]),
                                         P.Step("chirp", params=[P.Points("onsets"), P.Int("order", 3)])])
    value = steps.check([{"kind": "chirp", "onsets": [[1, 2]]}, {"kind": "background", "on": False}])
    assert value == [{"kind": "chirp", "on": True, "onsets": [[1.0, 2.0]], "order": 3},
                     {"kind": "background", "on": False, "window": None}]
    assert P.find([steps], "processing.chirp.onsets").name == "onsets"
    with pytest.raises(ValueError):
        steps.check([{"kind": "unknown"}])


# --- signatures ----------------------------------------------------------------------------------------------------
def uv_like():
    return xr.Dataset({"absorbance": (("spectrum", "wavelength"), np.arange(12.0).reshape(3, 4))},
                      coords={"wavelength": ("wavelength", [1.0, 2, 3, 4], {"units": "m"}),
                              "total_absorbed_energy": ("spectrum", [0.0, 1, 2]),
                              "total_irradiation_time": ("spectrum", [0.0, 10, 20])})


def test_signature_binds_by_shape():
    signature = Signature(matrix=Var("n", "m"), row_pos=Var("n", optional=True), col_pos=Var("m", units="m"))
    options = bindings(signature, uv_like())
    assert all(o["matrix"] == "absorbance" and o["col_pos"] == "wavelength" for o in options)
    assert {o["row_pos"] for o in options} == {"total_absorbed_energy", "total_irradiation_time"}
    bound = bind(signature, uv_like(), {"row_pos": "total_irradiation_time"})
    assert bound.matrix.dims == ("n", "m")
    assert list(bound.row_pos.values) == [0, 10, 20]
    assert list(bound.col_pos.values) == [1, 2, 3, 4]
    assert bound.attrs["tesselab_dims"] == {"n": "spectrum", "m": "wavelength"}


def test_signature_transposes_and_rejects():
    data = uv_like().transpose("wavelength", "spectrum")
    bound = bind(Signature(matrix=Var("n", "m")), data, {"matrix": "absorbance"})
    assert bound.matrix.shape == (4, 3) or bound.matrix.dims == ("n", "m")
    with pytest.raises(ValueError):
        bind(Signature(cube=Var("a", "b", "c")), data)


# --- plot descriptions ---------------------------------------------------------------------------------------------
def test_plotspec_validates_and_exports():
    spec = PlotSpec(x=Axis("Wavelength", "m", display="nm"), y=Axis("Absorbance", "OD"),
                    marks=[Line([1, 2, 3], [4, 5, 6], name="a"), Lines([1, 2], [[1, 2], [3, 4]])])
    data = spec.to_dict()
    json.dumps(data)
    assert data["panels"]["main"]["marks"][0]["y"] == [4.0, 5.0, 6.0]
    with pytest.raises(ValueError):
        Line([1, 2], [1, 2, 3])
    with pytest.raises(ValueError):
        Axis("x", "m", display="kg")
    with pytest.raises(ValueError):
        PlotSpec(panels={"a": Panel()}, mosaic=[["a", "b"]])
    big = Line(np.arange(10000.0), np.sin(np.arange(10000.0)))
    assert len(big.to_dict()["x"]) <= 4000
    heat = Heatmap([1, 2], [1, 2, 3], np.zeros((2, 3)))
    assert heat.color_limits() == (-1.0, 1.0)


# --- modules, analyses, engine ---------------------------------------------------------------------------------------
def test_builtin_modules_are_found():
    registry = Registry(user=False, entry_points=False)
    assert "org.tesselab.table" in registry.modules
    assert registry.procedures()["kufner.uv-photochemistry/quantum-yield"].name == "kufner quantum yield"
    assert "org.tesselab.chemometrics/svd" in registry.nodes()
    assert registry.node_class("org.tesselab.chemometrics/svd").name == "SVD"


def table_and_svd(work):
    analysis = Analysis(path=work.new_analysis_path("mix"))
    analysis.doc["label"] = "mix"
    analysis.add("org.tesselab.table/csv", "table", params={"file": "data/mix.csv", "x_unit": "m"})
    analysis.add("org.tesselab.chemometrics/svd", "svd", inputs={"data": "table.table"})
    return analysis


def test_engine_computes_and_reuses(work):
    registry = Registry(user=False, entry_points=False)
    engine = Engine(registry, work.cache)
    analysis = table_and_svd(work)
    results = engine.compute(analysis)
    assert results["table"].ok, results["table"].diagnostics
    assert results["svd"].ok, results["svd"].diagnostics
    svd = results["svd"].outputs["svd"]
    assert svd.singular_values.values[2] > 10 * svd.singular_values.values[3]  # three components
    assert results["svd"].key_results["residual"][0] < 1
    # nothing changed: the same results
    again = engine.compute(analysis)
    assert again["svd"] is results["svd"]
    # a parameter of svd changes: svd runs again, the table does not
    analysis.nodes["svd"]["params"]["components"] = 2
    third = engine.compute(analysis)
    assert third["table"] is results["table"] and third["svd"] is not results["svd"]
    # a file changes: everything runs again
    path = work.absolute("data/mix.csv")
    with open(path, "a") as f:
        f.write("401," + ",".join(["0"] * 20) + "\n")
    fourth = engine.compute(analysis)
    assert fourth["table"] is not results["table"]


def test_engine_reports_errors_without_crashing(work):
    engine = Engine(Registry(user=False, entry_points=False), work.cache)
    analysis = table_and_svd(work)
    analysis.nodes["table"]["params"]["file"] = "data/missing.csv"
    results = engine.compute(analysis)
    assert results["table"].status == "error" and "missing" in results["table"].error
    assert results["svd"].status == "blocked"


def test_cycles_are_refused(work):
    analysis = table_and_svd(work)
    analysis.add("org.tesselab.chemometrics/svd", "svd2", inputs={"data": "svd.svd"})
    with pytest.raises(CycleError):
        analysis.set_input("svd", "data", "svd2.svd")
    assert analysis.nodes["svd"]["inputs"]["data"] == "table.table"  # the refused change was not kept


def test_analysis_file_round_trip(work):
    analysis = table_and_svd(work)
    analysis.vars["k"] = 3
    analysis.nodes["svd"]["params"]["components"] = {"var": "k"}
    analysis.save()
    loaded = Analysis.load(analysis.path, Registry(user=False, entry_points=False))
    assert loaded.content() == analysis.content()
    engine = Engine(Registry(user=False, entry_points=False), work.cache)
    values, problems = engine.resolve_params(loaded, "svd")
    assert values["components"] == 3 and not problems


def test_links_between_analyses_are_live_with_a_warning(work):
    registry = Registry(user=False, entry_points=False)
    engine = Engine(registry, work.cache)
    source = table_and_svd(work)
    source.save()
    target = Analysis(path=work.new_analysis_path("target"))
    rel = engine.link_path(target, source.path)
    assert rel == "mix.tesselab.json"  # relative to the folder of the linking analysis's file
    target.add("org.tesselab.chemometrics/svd", "svd", inputs={"data": f"{rel}#table.table"})
    results = engine.compute(target)
    assert results["svd"].ok, results["svd"].diagnostics
    engine.remember_links(target)
    target.save()
    assert not [d for d in engine.compute(target)["svd"].diagnostics if d["code"] == "link-changed"]
    # the source analysis changes so that its output changes: the target warns until it is saved again
    source.nodes["table"]["params"]["y_unit"] = "OD"
    source.save()
    loaded = Analysis.load(target.path, registry)
    assert [d for d in engine.compute(loaded)["svd"].diagnostics if d["code"] == "link-changed"]
    engine.remember_links(loaded)
    assert not [d for d in engine.compute(loaded)["svd"].diagnostics if d["code"] == "link-changed"]


def test_early_cutoff(work):
    """A node whose input data stay the same is not run again, even if the node before it ran again."""
    engine = Engine(Registry(user=False, entry_points=False), work.cache)
    analysis = table_and_svd(work)
    first = engine.compute(analysis)
    path = work.absolute("data/mix.csv")
    stat = os.stat(path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))  # the file is touched: the table runs again ...
    second = engine.compute(analysis)
    assert second["table"] is not first["table"]
    assert second["svd"] is first["svd"]  # ... but gives the same data, so SVD is reused


def test_procedure_instantiation():
    doc = instantiate({"label": "{name}", "nodes": {"a": {"node": "m/n", "params": {"f": "{file}", "x": "{x}"}}}},
                      {"name": "S1", "file": "data/a.csv", "x": [1, 2]})
    assert doc["label"] == "S1" and doc["nodes"]["a"]["params"] == {"f": "data/a.csv", "x": [1, 2]}
    assert doc["view"]["order"] == ["a"]


def test_source_parsing():
    s = Source.parse({"from": "analyses/b.json#mean.spectrum", "seen": "abc"})
    assert (s.file, s.instance, s.output, s.seen) == ("analyses/b.json", "mean", "spectrum", "abc")
    assert Source.parse("irr.spectra").to_json() == "irr.spectra"


def test_signature_placeholder_that_is_another_dimension():
    """SVD's output has the dims n, m and component; MCR binds its weights (n, component) as (n, m)."""
    data = xr.Dataset({"weights": (("n", "component"), np.ones((4, 2))), "residual": (("n", "m"), np.zeros((4, 3)))})
    bound = bind(Signature(matrix=Var("n", "m")), data, {"matrix": "weights"})
    assert bound.matrix.dims == ("n", "m") and bound.matrix.shape == (4, 2)
    assert bound.residual.dims == ("n", "m_")


# --- found by the audit of 2026-11-22 ---------------------------------------------------------------------------
def test_float_range_messages_with_one_open_end():
    with pytest.raises(ValueError, match=r"-1 is outside 0 … ∞"):
        P.Float("x", 1.0, min=0).check(-1)
    with pytest.raises(ValueError, match=r"3 is outside -∞ … 2"):
        P.Float("x", 1.0, max=2).check(3)
    with pytest.raises(ValueError, match=r"100 nm is outside 200 … 360 nm"):
        P.Float("wl", 2.6e-7, unit="m", display="nm", min=2e-7, max=3.6e-7).check(1e-7)


def test_result_memory_is_bounded():
    from tesselab.engine import NodeResult, ResultMemory
    memory = ResultMemory(max_bytes=1000, max_count=3)
    result = lambda n: NodeResult("", {"out": xr.Dataset({"a": ("i", np.zeros(n))})})
    for fp in "abc":
        memory[fp] = result(10)  # 80 bytes each
    memory["a"]  # used: kept
    memory["d"] = result(10)
    assert "b" not in memory and {"a", "c", "d"} <= {fp for fp in "abcd" if fp in memory}
    memory["e"] = result(100)  # 800 bytes: the oldest go until it fits
    assert memory.nbytes <= 1000 and "e" in memory and "c" not in memory
    memory["f"] = result(1000)  # alone bigger than the budget: still kept (it is the result in use)
    assert len(memory) == 1 and "f" in memory
    memory.clear()
    assert len(memory) == 0 and memory.nbytes == 0


def test_disk_cache_keeps_types_and_hashes(tmp_path):
    from tesselab import cache
    from tesselab.engine import content_hash
    ds = xr.Dataset({"a": (("t", "c"), np.arange(6, dtype=np.int64).reshape(3, 2) * 2 ** 40, {"n": 3})},
                    coords={"t": [0.1, 0.2, 0.3], "c": np.array(["x", "y"]), "label": ("t", np.array(["p", "q", "r"]))},
                    attrs={"k": np.int64(2), "flag": True})
    assert cache.store(str(tmp_path), "ab" * 16, {"outputs": {"m": ds}, "seconds": 1.0},
                       hashes={"m": content_hash(ds)})
    back = cache.load(str(tmp_path), "ab" * 16)
    m = back["outputs"]["m"]
    assert m["a"].dtype == np.int64 and m["c"].dtype.kind == "U" and m.identical(ds)
    assert back["hashes"]["m"] == content_hash(ds)
    objects = xr.Dataset({"o": ("i", np.array([{"a": 1}], dtype=object))})
    assert not cache.store(str(tmp_path), "cd" * 16, {"outputs": {"o": objects}})
    assert cache.load(str(tmp_path), "cd" * 16) is None


def test_saving_notices_changes_made_elsewhere(work):
    analysis = table_and_svd(work)
    assert not analysis.changed_on_disk()  # not saved yet
    analysis.save()
    assert not analysis.changed_on_disk()
    other = Analysis.load(analysis.path, Registry(user=False, entry_points=False))
    other.doc["comment"] = "edited in another window"
    other.save()
    assert analysis.changed_on_disk()
    analysis.save()
    assert not analysis.changed_on_disk()


def test_write_json_leaves_no_temporary_file(tmp_path):
    from tesselab.analysis import write_json
    with pytest.raises(TypeError):
        write_json(str(tmp_path / "x.json"), {"bad": object()})
    assert os.listdir(tmp_path) == []


def test_graph_files_keep_the_sample_apart():
    """split() puts nodes, connections, bindings, positions and default values into the graph, and the sample's
    own values, links and view into the analysis file; merge() puts them together again."""
    from tesselab.graph import merge, own_from_template, split
    doc = {"label": "x", "vars": {"lam": 2.6e-7}, "view": {"order": ["a", "b"], "open": ["b"]}, "results": {},
           "nodes": {"a": {"node": "m/a", "inputs": {}, "pos": [0, 0],
                           "params": {"file": "d/1.csv", "k": 3, "w": {"var": "lam"}}},
                     "b": {"node": "m/b", "inputs": {"x": "a.out", "y": "analyses/o.json#a.out"}, "params": {"n": 1}}},
           "own": {"a": ["file"]}}
    graph, sample = split(doc)
    assert graph["nodes"]["a"]["params"] == {"k": 3, "w": {"var": "lam"}} and graph["nodes"]["a"]["pos"] == [0, 0]
    assert graph["nodes"]["b"]["inputs"] == {"x": "a.out", "y": None}  # a link is the sample's
    assert sample["params"] == {"a": {"file": "d/1.csv"}} and sample["inputs"] == {"b": {"y": "analyses/o.json#a.out"}}
    assert sample["view"] == {"open": ["b"]} and graph["order"] == ["a", "b"] and graph["vars"] == {"lam": 2.6e-7}
    whole = merge(graph, sample)
    assert whole["nodes"] == doc["nodes"] and whole["own"] == {"a": ["file"]}
    # a value changed without being marked counts as the sample's own: it is never pushed into the graph
    whole["nodes"]["b"]["params"]["n"] = 2
    graph2, sample2 = split(whole, graph)
    assert graph2["nodes"]["b"]["params"]["n"] == 1 and sample2["params"]["b"] == {"n": 2}
    # another sample on the same graph: its own values, the graph's structure and values
    other = merge(graph2, {"label": "y", "params": {"a": {"file": "d/2.csv"}}, "vars": {"lam": 3e-7}})
    assert other["nodes"]["a"]["params"]["file"] == "d/2.csv" and other["vars"] == {"lam": 3e-7}
    assert other["nodes"]["b"]["params"]["n"] == 1 and other["nodes"]["b"]["inputs"]["y"] is None
    assert own_from_template({"nodes": {"a": {"params": {"file": "{file}", "k": 3}}}}) == {"a": ["file"]}


def test_experiments_are_found_and_saved_next_to_the_data(work):
    """A procedure recognizes experiments (a folder, or a single file); an analysis made from it is saved next to the
    data and holds only the procedure, its version and its own values; it reads back the same."""
    import shutil
    from tesselab.procedures import analysis_path, find_experiments, new_analysis
    shutil.copytree(work.absolute("data"), work.absolute("data2"))
    registry = Registry(user=False, entry_points=False)
    table = registry.procedure("org.tesselab.table/table")
    found = find_experiments([work.root], [table])[table.full_id]
    assert [os.path.relpath(p, work.root) for p in found] == ["data/mix.csv", "data2/mix.csv"]
    a = new_analysis(registry, table.full_id, found[0])
    assert a.path == analysis_path(table, found[0]) == work.absolute("data/mix.csv.table.tesselab.json")
    assert a.is_own("table", "file") and not a.edited and a.nodes["table"]["params"]["file"] == "mix.csv"
    a.save()
    with open(a.path) as f:
        saved = json.load(f)
    assert saved["procedure"] == table.full_id and saved["procedure_version"] == table.module.version
    assert "nodes" not in saved and "graph" not in saved and saved["params"] == {"table": {"file": "mix.csv"}}
    loaded = Analysis.load(a.path, registry)
    assert loaded.content() == a.content() and not loaded.edited
    assert Engine(registry, work.cache).compute(loaded)["table"].ok
    # changed steps: an edited procedure, whose graph the file keeps
    loaded.add("org.tesselab.chemometrics/svd", "svd", inputs={"data": "table.table"}, pos=(14, 0))
    assert loaded.edited
    loaded.save()
    again = Analysis.load(a.path, registry)
    assert again.edited and again.nodes["svd"]["pos"] == [14, 0] and again.content() == loaded.content()
    # moving a box is no edit of the steps, but its place is kept
    b = new_analysis(registry, table.full_id, found[1])
    b.nodes["table"]["pos"] = [3, 3]
    assert not b.edited
    b.save()
    assert Analysis.load(b.path, registry).nodes["table"]["pos"] == [3, 3]
    # a value changed by the user is the analysis's own, not an edit of the steps
    b.nodes["table"]["params"]["y_unit"] = "OD"
    b.set_own("table", "y_unit")  # (as the window does for every value set)
    assert not b.edited and b.file_doc()["params"]["table"]["y_unit"] == "OD"


def test_a_saved_procedure_works_other_experiments(work):
    """Save as procedure: the edited steps become a procedure of the user's own, which recognizes and fills in data
    like the procedure it was made from."""
    import shutil
    from tesselab.procedures import find_experiments, new_analysis, save_procedure
    shutil.copytree(work.absolute("data"), work.absolute("data2"))
    registry = Registry(user=True, entry_points=False)
    a = new_analysis(registry, "org.tesselab.table/table", work.absolute("data/mix.csv"))
    a.add("org.tesselab.chemometrics/svd", "svd", inputs={"data": "table.table"})
    full_id = save_procedure(registry, a, "Table with SVD")
    mine = registry.procedure(full_id)
    assert mine.user and mine.based_on == "org.tesselab.table/table" and mine.version == "1"
    assert [os.path.relpath(p, work.root) for p in find_experiments([work.root], [mine])[full_id]] == \
        ["data/mix.csv", "data2/mix.csv"]
    b = new_analysis(registry, full_id, work.absolute("data2/mix.csv"))
    assert "svd" in b.nodes and b.nodes["table"]["params"]["file"] == "mix.csv" and not b.edited
    assert b.path.endswith("mix.csv.table-with-svd.tesselab.json")
    b.save()
    assert Analysis.load(b.path, registry).content() == b.content()
    assert save_procedure(registry, a, "Table with SVD") == full_id and registry.procedure(full_id).version == "2"


def test_a_file_of_another_procedure_version_says_so(work):
    """A file saved with another version of its procedure opens with the installed one and says so; saving it
    records the installed version."""
    from tesselab.analysis import write_json
    from tesselab.procedures import new_analysis
    registry = Registry(user=False, entry_points=False)
    a = new_analysis(registry, "org.tesselab.table/table", work.absolute("data/mix.csv"))
    assert a.version_change is None
    a.save()
    with open(a.path) as f:
        doc = json.load(f)
    now = doc["procedure_version"]
    doc["procedure_version"] = "0.0.1"
    write_json(a.path, doc)
    old = Analysis.load(a.path, registry)
    assert old.version_change == ("0.0.1", now) and not old.edited
    old.save()
    assert old.version_change is None and Analysis.load(a.path, registry).version_change is None


def test_analyses_of_older_tesselab_files(work):
    """A whole analysis document (no procedure) still opens; one that named a graph file says why it cannot."""
    from tesselab.analysis import AnalysisError, write_json
    write_json(work.absolute("old.json"), {"tesselab": 1, "label": "o", "graph": "../graphs/x.json", "params": {}})
    with pytest.raises(AnalysisError, match="graph files"):
        Analysis.load(work.absolute("old.json"))
    whole = table_and_svd(work)
    whole.save()
    with open(whole.path) as f:
        assert "graph" in json.load(f)  # no procedure: the file holds the whole graph
    assert Analysis.load(whole.path).content() == whole.content()


# --- views and previews --------------------------------------------------------------------------------------------
def test_views_hold_their_inputs_and_draw_what_there_is(work):
    """A view is done in the main process: its result holds its bound inputs (no worker, no copy); a source without a
    result leaves the input out (a warning), never blocks it; a view is never offered as a source."""
    registry = Registry(user=False, entry_points=False)
    analysis = Analysis(path=work.new_analysis_path("v"))
    analysis.add("org.tesselab.table/csv", "table", params={"file": "data/mix.csv"})
    analysis.add("org.tesselab.chemometrics/svd", "svd", inputs={"data": "table.table"})
    analysis.add("org.tesselab.chemometrics/svd-view", "view", inputs={"svd": "svd.svd"})
    engine = Engine(registry, work.cache)
    results = engine.compute(analysis)
    assert results["view"].ok and results["view"].holds_inputs
    assert results["view"].outputs["svd"].singular_values.values.tobytes() == \
        results["svd"].outputs["svd"].singular_values.values.tobytes()
    ctx = engine.draw_context(analysis, "view", results["view"])
    assert "svd" in ctx.inputs and not ctx.out
    choices = engine.input_choices(analysis, "svd", "data", results)
    assert [s.instance for s, _ in choices] == ["table"]  # not the view, whose result holds the SVD
    analysis.nodes["table"]["params"]["file"] = "data/nothing.csv"
    results = engine.compute(analysis)
    assert results["svd"].status == "blocked"
    assert results["view"].ok and "svd" not in results["view"].outputs
    assert any(d["level"] == "warning" for d in results["view"].diagnostics)


def test_previews_follow_the_shape():
    from tesselab import preview
    data = xr.Dataset({"spectrum": ("wavelength", np.ones(200)),
                       "few": (("nucleoside", "wavelength"), np.ones((4, 200))),
                       "map": (("delay", "wavelength"), np.ones((300, 200))),
                       "phi0": ((), 0.0123, {"units": ""})},
                      coords={"wavelength": ("wavelength", np.linspace(200e-9, 400e-9, 200), {"units": "m"}),
                              "nucleoside": list("ACGU")})
    assert preview.variables(data) == ["spectrum", "few", "map"]
    assert preview.scalars(data) == [("phi0", "0.0123")]
    line = preview.preview_spec(data, "spectrum").panels["main"]
    assert line.x.display == "nm" and line.marks[0].kind == "line"
    lines = preview.preview_spec(data, "few").panels["main"]
    assert lines.marks[0].kind == "lines" and len(lines.marks[0].y) == 4
    assert preview.preview_spec(data, "map").panels["main"].marks[0].kind == "heatmap"


def test_kinds_are_checked():
    """Plots belong to views; a view has no outputs."""
    import tesselab
    from tesselab.check import Report, _check_declarations

    class Bad(tesselab.Node):
        name = "Bad"
        outputs = ["x"]
        plots = [tesselab.Plot("p", "P", draw=lambda ctx: None)]

    class BadView(tesselab.View):
        name = "Bad view"
        outputs = ["x"]

    report = Report("x")
    _check_declarations(report, "m/bad", Bad)
    _check_declarations(report, "m/bad-view", BadView)
    errors = [m for level, m in report.entries if level == "error"]
    assert any("plots and interactions belong to views" in m for m in errors)
    assert any("a view has no outputs" in m for m in errors)


def test_mark_roles_come_from_the_theme():
    """A mark's role gives its look in the theme; what the module sets itself wins; a user's theme can change a role."""
    from tesselab import Style
    from tesselab.colors import THEMES, mark_style
    assert mark_style(THEMES["light"], Style(role="fit")) == {"color": "muted", "width": 2, "dash": "dash"}
    assert mark_style(THEMES["light"], Style(role="fit", width=3))["width"] == 3
    assert mark_style(THEMES["dark"], Style(role="reference"))["color"] != THEMES["light"]["marks"]["reference"]["color"]
    assert mark_style(THEMES["light"], Style(color="data")) == {"color": "data"}
    with pytest.raises(ValueError):
        Style(role="loud")


def test_a_task_made_for_older_module_code_does_not_run(tmp_path):
    """A module edited after a task was made for it (an editor or an LLM saving in quick steps): the worker does not
    run the task with the new code, the result is not kept under the old fingerprint, and once the registry has
    read the module again (refresh) the task for the new code runs."""
    from tesselab import worker
    from tesselab.scaffold import new_module
    folder = new_module(str(tmp_path / "curve"))
    registry = Registry(extra=[folder], user=False, builtin=False, entry_points=False)
    engine = Engine(registry)
    analysis = Analysis()
    analysis.add("my.curve/read", "read", params={"file": os.path.join(folder, "sample", "example", "curve.csv")})
    key = Key(analysis, "read")
    state, task = engine.prepare(key, {})
    assert state == "run"
    with open(os.path.join(folder, "analysis.py"), "a", encoding="utf-8") as f:
        f.write("\n# edited\n")
    raw = worker.run_task(task)
    assert raw.get("stale")
    assert engine.finish(key, task, raw).status == "error" and task["fingerprint"] not in engine.memory
    assert registry.refresh() == ["my.curve"]
    state, again = engine.prepare(key, {})
    assert again["fingerprint"] != task["fingerprint"]
    result = engine.finish(key, again, worker.run_task(again))
    assert result.ok and again["fingerprint"] in engine.memory
    assert registry.refresh() == []  # nothing changed since


def test_cli_help_and_version(capsys):
    """--help and --version print and return; an unknown option is an error, not a path that opens the window."""
    from tesselab import __version__
    from tesselab.cli import main
    assert main(["--version"]) == 0
    assert __version__ in capsys.readouterr().out
    assert main(["--help"]) == 0
    assert "tesselab check" in capsys.readouterr().out
    assert main(["--no-such-option"]) == 2
    assert "unknown option" in capsys.readouterr().err


def test_only_placeholders_make_a_procedure_value_the_samples():
    from tesselab.graph import own_from_template
    template = {"nodes": {"a": {"params": {"file": "data/{name}.csv", "steps": [{"kind": "background"}],
                                           "lam": {"var": "lam"}, "plain": 3}}}}
    assert own_from_template(template) == {"a": ["file"]}


def test_link_warnings_go_into_a_copy_of_a_shared_result():
    from tesselab.engine import NodeResult, with_link_warnings
    result = NodeResult("fp")
    warning = {"level": "warning", "message": "changed", "code": "link-changed"}
    shown = with_link_warnings(result, [warning])
    assert shown is not result and shown.diagnostics == [warning] and result.diagnostics == []
    assert with_link_warnings(result, []) is result


def test_a_module_saved_half_way_is_stale_not_an_error(tmp_path):
    """A syntax error of the next version of a module (an editor saving in steps) is not kept as the result of the
    version the task was made for."""
    from tesselab import worker
    from tesselab.scaffold import new_module
    folder = new_module(str(tmp_path / "curve"))
    registry = Registry(extra=[folder], user=False, builtin=False, entry_points=False)
    engine = Engine(registry)
    analysis = Analysis()
    analysis.add("my.curve/read", "read", params={"file": os.path.join(folder, "sample", "example", "curve.csv")})
    state, task = engine.prepare(Key(analysis, "read"), {})
    worker._forget(task)  # (this process may have imported the module for another test)
    with open(os.path.join(folder, "nodes.py"), "a", encoding="utf-8") as f:
        f.write("\ndef broken(:\n")
    assert worker.run_task(task).get("stale")


def test_bind_swaps_and_chains_variables():
    data = xr.Dataset({"a": ("n", [1.0, 2.0]), "b": ("n", [3.0, 4.0]), "c": ("n", [5.0, 6.0])})
    swapped = bind(Signature(a=Var("n"), b=Var("n")), data, {"a": "b", "b": "a"})
    assert list(swapped.a.values) == [3, 4] and list(swapped.b.values) == [1, 2]
    chained = bind(Signature(b=Var("n"), c=Var("n")), data, {"b": "a", "c": "b"})
    assert list(chained.b.values) == [1, 2] and list(chained.c.values) == [3, 4]


def test_a_folder_pattern_and_export_names(tmp_path):
    from tesselab.export import file_name
    from tesselab.procedures import _matches
    (tmp_path / "powers").mkdir()
    (tmp_path / "notes").write_text("")
    assert _matches(str(tmp_path), "powers/", {}) and not _matches(str(tmp_path), "notes/", {})
    assert _matches(str(tmp_path), "notes", {})
    assert file_name("../../x/y") == "_.._x_y" and file_name("5_UC@2") == "5_UC@2" and file_name("..") == "analysis"


def test_list_parameters_refuse_nan_and_huge_ranges():
    for check in (lambda: P.Range("r").check([float("nan"), 1]), lambda: P.Floats("f").check([1, float("inf")]),
                  lambda: P.Points("p").check([[0, float("nan")]]), lambda: P.Ints("i").from_text("0-1000000000"),
                  lambda: P.Range("r", unit="m", display="cm-1").from_text("0 - 100")):
        with pytest.raises(ValueError):
            check()


def test_cli_needs_a_folder_after_modules():
    from tesselab.cli import main
    assert main(["--modules"]) == 2


@pytest.mark.skipif(not __import__("sys").platform.startswith("linux"), reason="the app menu entry is Linux only so far")
def test_cli_desktop_writes_and_removes_the_menu_entry(capsys):
    """tesselab desktop writes the entry and its icon under XDG_DATA_HOME (a temporary folder here); the entry starts
    this environment's Tesselab by an absolute path; --remove takes both away."""
    import sys
    from pathlib import Path
    from tesselab import desktop
    from tesselab.cli import main
    assert main(["desktop"]) == 0
    entry, icon = desktop.entry_path(), desktop.icon_path()
    assert str(entry).startswith(os.environ["XDG_DATA_HOME"])
    assert icon.read_bytes() == desktop.ICON.read_bytes()
    lines = dict(line.split("=", 1) for line in entry.read_text().splitlines() if "=" in line)
    assert lines["Icon"] == "tesselab" and lines["Exec"].endswith(" %f")
    assert Path(lines["TryExec"]).is_absolute() and Path(lines["TryExec"]).parent == Path(sys.executable).parent
    assert desktop.quote("/a b/$x\\y") == '"/a b/\\\\$x\\\\\\\\y"'  # quoted, $ and \ escaped, then \ doubled
    assert main(["desktop", "--remove"]) == 0
    assert not entry.exists() and not icon.exists()
