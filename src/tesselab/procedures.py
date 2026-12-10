"""
Procedures and experiments: what the window lists and opens.

An experiment is a data folder (or a single data file) that a procedure recognizes (its recognize globs and its
detect function, modules.ProcedureInfo). Working an experiment through a procedure makes an analysis, which is saved
next to the data: in the experiment folder as <procedure id>.tesselab.json, or beside a data file as
<file name>.<procedure id>.tesselab.json (analysis_path). Several procedures can work on the same experiment, each
with its own file. Nothing is written until the user saves.

A new analysis is the procedure's document with its {placeholders} filled in from the data (the procedure's fill
function, function(path, folder) -> values, paths relative to `folder`, where the analysis file lies; by default
name, folder and file). The values filled in are the analysis's own (graph.own_from_template); everything else comes
from the procedure, so the file holds little (analysis.py).

A user's own procedure (Save as procedure) is a JSON file in user_procedure_folder(); it borrows recognize, detect
and fill from the procedure it was made from.
"""
import fnmatch
import json
import os
import re

from tesselab.analysis import Analysis, instantiate, new_doc, write_json
from tesselab.graph import clone, merge, normal, own_from_template, split
from tesselab.modules import read_procedure, user_procedure_folder

SUFFIX = ".tesselab.json"
SKIP = {"__pycache__", "node_modules"}


def natural_key(text):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


# --- where analyses are saved --------------------------------------------------------------------------------------
def analysis_path(procedure, experiment) -> str:
    """The analysis file of an experiment worked through a procedure, next to the data."""
    experiment = os.path.abspath(experiment)
    if os.path.isdir(experiment):
        return os.path.join(experiment, procedure.id + SUFFIX)
    return f"{experiment}.{procedure.id}{SUFFIX}"


def is_analysis_file(path) -> bool:
    return path.endswith(SUFFIX)


# --- recognizing experiments ---------------------------------------------------------------------------------------
def _matches(folder, pattern, names_cache):
    """Whether some file or folder in `folder` matches a glob relative to it (e.g. 'powers/*.csv', 'data/*.csv')."""
    folder_only = pattern.endswith("/")  # 'powers/': a folder of that name
    directory, _, name_pattern = pattern.rstrip("/").rpartition("/")
    path = os.path.join(folder, directory) if directory else folder
    if path not in names_cache:
        try:
            names_cache[path] = os.listdir(path)
        except OSError:
            names_cache[path] = []
    return any(fnmatch.fnmatch(n.lower(), name_pattern.lower()) and (not folder_only or
                                                                    os.path.isdir(os.path.join(path, n)))
               for n in names_cache[path])


def recognizes(procedure, path, names_cache=None) -> bool:
    """Whether the procedure's globs fit a folder (procedure.experiment "folder") or a file's name ("file")."""
    rules = procedure.recognize
    if not rules or not ("all" in rules or "any" in rules):
        return False
    if procedure.experiment == "file":
        if is_analysis_file(path):
            return False
        name = os.path.basename(path).lower()
        fits = lambda p: fnmatch.fnmatch(name, p.lower())  # noqa: E731
        return all(fits(p) for p in rules.get("all", [])) and \
            ("any" not in rules or any(fits(p) for p in rules["any"]))
    cache = {} if names_cache is None else names_cache
    if "all" in rules and not all(_matches(path, p, cache) for p in rules["all"]):
        return False
    if "any" in rules and not any(_matches(path, p, cache) for p in rules["any"]):
        return False
    return True


def find_experiments(folders, procedures, detect=None, max_depth=6) -> dict[str, list[str]]:
    """{procedure full id: [experiment path, ...]}: the folders (with their subfolders, the folder itself too) and
    files that the procedures recognize, in natural order. The folders inside a recognized folder are not searched
    further; hidden folders are skipped. detect(procedure, path): the closer look of procedures that have a detect
    function (it imports module code)."""
    found = {p.full_id: [] for p in procedures}
    by_folder = [p for p in procedures if p.recognize and p.experiment == "folder"]
    by_file = [p for p in procedures if p.recognize and p.experiment == "file"]

    def accepted(procedure, path, cache=None):
        return recognizes(procedure, path, cache) and \
            (not procedure.detect or detect is None or _safe(detect, procedure, path))

    for root in folders:
        root = os.path.abspath(root)
        for folder, dirs, files in os.walk(root):
            depth = folder[len(root):].count(os.sep)
            cache = {}
            matching = [p for p in by_folder if accepted(p, folder, cache)]
            for p in matching:
                if folder not in found[p.full_id]:
                    found[p.full_id].append(folder)
            for name in sorted(files, key=natural_key):
                path = os.path.join(folder, name)
                for p in by_file:
                    if accepted(p, path) and path not in found[p.full_id]:
                        found[p.full_id].append(path)
            if matching:
                dirs.clear()
                continue
            dirs[:] = sorted((d for d in dirs if d not in SKIP and not d.startswith(".")), key=natural_key) \
                if depth < max_depth else []
    return found


def _safe(detect, procedure, path) -> bool:
    try:
        return bool(detect(procedure, path))
    except Exception:
        return False


# --- procedures' graphs -------------------------------------------------------------------------------------------
def graph_of(raw, registry=None) -> dict:
    """The graph of a procedure's document (graph.split): what every analysis made from it shares. The values a
    procedure fills in from the data ({placeholders}) are no part of it, they are each analysis's own. registry: to
    note the version and schema of each node the procedure does not name."""
    if "tesselab_graph" in raw:  # a user's procedure holds a graph already
        return normal(raw)
    doc = instantiate(raw, {})
    doc["own"] = own_from_template(raw)
    if registry is not None:
        with_versions(registry, doc)
    return split(doc)[0]


def with_versions(registry, doc):
    """The version of the nodes an analysis is made with (where the procedure names none)."""
    for entry in doc["nodes"].values():
        try:
            info = registry.node(entry["node"])
            entry.setdefault("version", info.module.version)
            entry.setdefault("schema", registry.node_class(entry["node"]).schema)
        except Exception:  # a node of a module that is missing or cannot be used: the engine says so
            pass
        entry.setdefault("inputs", {})
        entry.setdefault("params", {})


def installed_graph(registry, full_id):
    """The graph of an installed procedure, None if it is not installed (or its module cannot be used)."""
    if registry is None:
        return None
    procedure = registry.procedures().get(full_id)
    if procedure is None:
        return None
    try:
        return graph_of(read_procedure(procedure), registry)
    except (OSError, json.JSONDecodeError):
        return None


def installed_version(registry, full_id):
    """The version of an installed procedure, None if it is not installed."""
    procedure = registry.procedures().get(full_id) if registry is not None else None
    return procedure.version if procedure is not None else None


def origin(registry, procedure):
    """The module's procedure that recognizes and fills in the data (a user's procedure: the one it was made
    from)."""
    return registry.procedure(procedure.based_on) if procedure.user else procedure


# --- new analyses -------------------------------------------------------------------------------------------------
def new_analysis(registry, full_id, experiment) -> Analysis:
    """An experiment worked through a procedure, in memory (not saved yet); its path is where it will be saved."""
    procedure = registry.procedure(full_id)
    if not procedure.module.available:
        raise RuntimeError(f"Module {procedure.module.id!r} cannot be used: {'; '.join(procedure.module.problems)}")
    source = origin(registry, procedure)
    experiment = os.path.abspath(experiment)
    path = analysis_path(procedure, experiment)
    folder = os.path.dirname(path)
    name = os.path.basename(os.path.normpath(experiment))
    values = {"name": name if os.path.isdir(experiment) else os.path.splitext(name)[0],
              "folder": os.path.relpath(experiment, folder).replace("\\", "/"),
              "file": os.path.relpath(experiment, folder).replace("\\", "/")}
    if source.fill:
        values.update(registry.function(source.module, source.fill)(experiment, folder))
    raw = read_procedure(source)
    filled = instantiate(raw, values)
    if not filled.get("label"):
        filled["label"] = values["name"]
    filled["own"] = own_from_template(raw)
    with_versions(registry, filled)
    _, sample = split(filled, graph_of(raw, registry))
    base = graph_of(read_procedure(procedure), registry)
    doc = merge(base, sample)
    doc.setdefault("provenance", {})["procedure"] = full_id
    if not doc["view"].get("open"):  # the procedure says which groups are open; else the last node
        doc["view"]["open"] = list(doc["view"]["order"])[-1:]
    return Analysis(doc, path, base, {"id": full_id, "version": procedure.version,
                                             "saved_version": None, "graph": base})


def empty_analysis(label) -> Analysis:
    """A new analysis without nodes and without a procedure (its file will hold its whole graph)."""
    return Analysis(new_doc(label))


# --- the user's own procedures --------------------------------------------------------------------------------------
def procedure_file_name(name) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "-", name.strip().lower()).strip("-") or "procedure"


def save_procedure(registry, analysis, name) -> str:
    """Save an analysis's steps as a procedure of the user's own (user_procedure_folder()/<name>.json); a file of
    that name is replaced, its version counted up. Returns the procedure's full id."""
    procedure = registry.procedure(analysis.procedure["id"])
    based_on = procedure.based_on if procedure.user else procedure.full_id
    file_id = procedure_file_name(name)
    taken = {p.id for p in registry.procedures().values() if not p.user}
    if file_id in taken:  # the file next to the data is named by the id: never the same as a module's procedure
        file_id += "-own"
    path = os.path.join(user_procedure_folder(), file_id + ".json")
    version = 1
    try:
        with open(path, encoding="utf-8") as f:
            version = int(json.load(f).get("version", 0)) + 1
    except (OSError, ValueError, json.JSONDecodeError, AttributeError):
        pass
    graph = clone(analysis.procedure_graph())
    graph["label"] = name
    write_json(path, {"tesselab_procedure": 1, "name": name, "based_on": based_on, "version": str(version),
                      "help": f"Made from {procedure.name}.", "graph": graph})
    return f"user/{file_id}"
