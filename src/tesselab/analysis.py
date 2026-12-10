"""
Analyses: one experiment worked through one procedure. In memory an analysis is one document, a graph of node
instances with their values:

    {"tesselab": 2, "label": "5_UC@2", "comment": "", "vars": {"lambda": 2.6e-7},
     "nodes": {"qy": {"node": "<module id>/<node id>", "version": "1.2.0", "schema": 3,
                      "inputs": {"spectra": "irr.spectra"},
                      "params": {"lambda_spectrum": {"var": "lambda"}, "fit_num": 5}}},
     "results": {...}, "view": {"order": [...], "open": [...]}, "provenance": {...}}

An input is a source: "<instance>.<output>"; or {"from": source, "bind": {signature variable: data variable},
"seen": fingerprint}; a link into another analysis is "<path of its file, relative to this file's folder>#<instance>.
<output>" (its "seen" is the fingerprint of that result when this file was last saved, see engine.py); an input with
many=True takes a list of sources. A parameter is a value or {"var": name}, an analysis variable. A node may have a
"pos": [x, y], its place in the graph window (grid units). The graph has no cycles, also not through links to other
analyses. Fields Tesselab does not know are kept.

The analysis file lies next to the data (procedures.analysis_path) and holds only what the procedure does not:

    {"tesselab": 2, "procedure": "<module id>/<procedure id>", "procedure_version": "0.3.0",
     "label": ..., "params": {node: {parameter: value}}, "vars": {...}, "inputs": {node: {input: link}},
     "results": ..., "view": ..., "graph": {...}}

params are the analysis's own values (graph.py: filled in from the data or changed by the user); "graph" is there
only when the analysis's graph differs from the procedure's (an edited procedure, or moved boxes). An analysis
without a procedure keeps its whole graph there. Analysis.base is the graph the document was merged with: the
procedure's, or the one from the file.

The procedure's version is the module's (a user's procedure: its own count). A file saved with another version than
the one installed now opens with the installed procedure: its steps and default values are the new ones (unless the
file keeps its own steps), so its results may change; Analysis.version_change says so, and the window asks before
it opens such a file. Saving writes the installed version.
"""
import json
import os
import re

from tesselab.graph import clone, is_var, merge, normal, split

FORMAT = 2
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")



class AnalysisError(ValueError):
    pass


class CycleError(AnalysisError):
    pass


class Source:
    """Where an input comes from: an output of an instance, in this analysis (file None) or in another one."""

    def __init__(self, instance, output, file=None, bind=None, seen=None):
        self.instance, self.output, self.file, self.bind, self.seen = instance, output, file, bind or {}, seen

    @classmethod
    def parse(cls, value) -> "Source":
        if isinstance(value, Source):
            return value
        bind = seen = None
        if isinstance(value, dict):
            bind, seen, value = value.get("bind"), value.get("seen"), value.get("from")
        if not isinstance(value, str):
            raise AnalysisError(f"An input source must be text like 'steps.spectra', not {value!r}.")
        file, _, ref = value.rpartition("#")
        instance, _, output = ref.partition(".")
        if not instance or not output:
            raise AnalysisError(f"An input source looks like '<node>.<output>', not {value!r}.")
        return cls(instance, output, file or None, bind, seen)

    def ref(self) -> str:
        return (f"{self.file}#" if self.file else "") + f"{self.instance}.{self.output}"

    def to_json(self):
        if not self.bind and not self.seen:
            return self.ref()
        data = {"from": self.ref()}
        if self.bind:
            data["bind"] = dict(self.bind)
        if self.seen:
            data["seen"] = self.seen
        return data

    def __repr__(self):
        return f"Source({self.ref()!r})"


def sources_of(value) -> list[Source]:
    """The sources of one input (a list for many=True inputs); none for an unconnected input."""
    if value is None:
        return []
    if isinstance(value, list):
        return [Source.parse(v) for v in value]
    return [Source.parse(value)]


class Analysis:
    def __init__(self, doc=None, path=None, base=None, procedure=None):
        """base: the graph the document was merged with (graph.split takes the sample apart from it), None for an
        analysis without a procedure. procedure: {"id", "version", "graph"}: the procedure it was made from, its
        version then, and the procedure's graph as installed now (None if it is not installed)."""
        self.doc = doc if doc is not None else new_doc("New analysis")
        self.path = os.path.abspath(path) if path else None
        self.base = normal(base) if base is not None else None
        self.procedure = procedure
        if base is not None:
            self.doc.setdefault("own", {})
        written = self.doc.get("tesselab", FORMAT)
        self.doc["tesselab"] = max(written, FORMAT)
        self.doc.setdefault("label", "")
        self.doc.setdefault("comment", "")
        self.doc.setdefault("vars", {})
        self.doc.setdefault("nodes", {})
        self.doc.setdefault("results", {})
        view = self.doc.setdefault("view", {})
        view.setdefault("order", list(self.doc["nodes"]))
        view.setdefault("open", [])
        self.read_only = written > FORMAT  # written by a newer Tesselab: shown, not saved over
        self.disk_stamp = _stamp(self.path)  # the file as read or last saved (changed_on_disk)

    # --- files -------------------------------------------------------------------------------------------------
    @classmethod
    def load(cls, path, registry=None) -> "Analysis":
        """Read an analysis file. registry: the modules, for the procedure the file names (needed unless the file
        holds its whole graph)."""
        with open(path, encoding="utf-8") as f:
            try:
                doc = json.load(f)
            except json.JSONDecodeError as error:
                raise AnalysisError(f"{path}: not a valid analysis file ({error}).") from None
        if not isinstance(doc, dict):
            raise AnalysisError(f"{path}: not an analysis file.")
        if "nodes" in doc:  # a whole document (written by hand, or by Tesselab before procedures)
            return cls(doc, path)
        if isinstance(doc.get("graph"), str):
            raise AnalysisError(f"{path} was made by an older Tesselab that kept graphs in graph files; it cannot "
                                f"be read any more. Open the experiment again to make a new analysis.")
        if "graph" not in doc and "procedure" not in doc:
            raise AnalysisError(f"{path}: not an analysis file (no procedure and no graph).")
        procedure = None
        if doc.get("procedure"):
            from tesselab.procedures import installed_graph, installed_version
            saved = str(doc.get("procedure_version", ""))
            procedure = {"id": doc["procedure"], "saved_version": saved,
                         "version": installed_version(registry, doc["procedure"]) or saved,
                         "graph": installed_graph(registry, doc["procedure"])}
            if "graph" not in doc and procedure["graph"] is None:
                raise AnalysisError(f"{path}: the procedure {doc['procedure']} is not installed.")
        base = doc.get("graph") if "graph" in doc else procedure["graph"]
        sample = {k: v for k, v in doc.items() if k not in ("graph", "procedure", "procedure_version")}
        whole = merge(base, sample)
        if procedure is None:  # no procedure: the file holds the whole graph, there are no own values
            whole.pop("own", None)
            return cls(whole, path)
        return cls(whole, path, base, procedure)

    @property
    def version_change(self):
        """(version saved, version installed) when the file was saved with another version of its procedure."""
        if not self.procedure:
            return None
        saved, now = self.procedure.get("saved_version"), self.procedure["version"]
        return (saved, now) if saved and now and saved != now else None

    def file_doc(self) -> dict:
        """What the analysis file holds (see the module's docstring)."""
        graph, sample = split(self.doc, self.base)
        doc = {"tesselab": FORMAT}
        if self.procedure:
            doc["procedure"], doc["procedure_version"] = self.procedure["id"], self.procedure["version"]
        doc.update(sample)
        if self.procedure is None or self.procedure.get("graph") is None or graph != normal(self.procedure["graph"]):
            doc["graph"] = graph
        return doc

    def save(self, path=None):
        path = os.path.abspath(path or self.path)
        if self.read_only:
            raise AnalysisError(f"{path} was written by a newer Tesselab and is shown read-only.")
        write_json(path, self.file_doc())
        if self.procedure:
            self.procedure["saved_version"] = self.procedure["version"]
        self.path = path
        self.disk_stamp = _stamp(path)

    def changed_on_disk(self) -> bool:
        """Whether the file was changed by someone else (another window, a sync client) since it was read or last
        saved here: saving would overwrite that."""
        return self.path is not None and _stamp(self.path) not in (None, self.disk_stamp)

    # --- the procedure ------------------------------------------------------------------------------------------
    @property
    def edited(self) -> bool:
        """Whether the steps differ from the procedure's (nodes, connections, bindings, variables), not counting
        positions, labels and values: an edited procedure, which the user may save as a procedure of their own."""
        if not self.procedure or self.procedure.get("graph") is None:
            return False
        return shape(split(self.doc, self.base)[0]) != shape(self.procedure["graph"])

    def procedure_graph(self) -> dict:
        """The graph this analysis's steps make now (to save as a procedure): every value the procedure itself
        had, the analysis's own values (from its data) left out."""
        return split(self.doc, self.base)[0]

    def state(self):
        """What makes this analysis unsaved when it changes."""
        return self.content()

    def is_own(self, name, key) -> bool:
        """Whether the analysis sets this parameter itself (always without a procedure)."""
        return self.base is None or key in self.doc.get("own", {}).get(name, [])

    def set_own(self, name, key, own=True):
        if self.base is None:
            return
        keys = self.doc.setdefault("own", {}).setdefault(name, [])
        if own and key not in keys:
            keys.append(key)
        elif not own and key in keys:
            keys.remove(key)
        if not keys:
            del self.doc["own"][name]

    def graph_value(self, name, key):
        """(found, value): the procedure's value of a parameter (not found: the module's default applies)."""
        params = (self.base or {}).get("nodes", {}).get(name, {}).get("params", {})
        return (key in params and not is_var(params[key])), params.get(key)

    def reset_param(self, name, key):
        """The parameter takes the procedure's value again."""
        found, value = self.graph_value(name, key)
        self.set_own(name, key, False)
        if found:
            self.nodes[name]["params"][key] = clone(value)
        else:
            self.nodes[name].get("params", {}).pop(key, None)

    @property
    def label(self) -> str:
        return self.doc.get("label") or (os.path.splitext(os.path.basename(self.path))[0] if self.path else "")

    @property
    def nodes(self) -> dict:
        return self.doc["nodes"]

    @property
    def vars(self) -> dict:
        return self.doc["vars"]

    def content(self) -> dict:
        """What makes the analysis what it is (for undo and 'unsaved'): everything but results, view, provenance and
        the fingerprints of linked results."""
        def without_seen(value):
            if value is None:
                return None
            if isinstance(value, list):
                return [without_seen(v) for v in value]
            source = Source.parse(value)
            return Source(source.instance, source.output, source.file, source.bind).to_json()

        doc = clone({k: v for k, v in self.doc.items() if k not in ("results", "view", "provenance")})
        for instance in doc["nodes"].values():
            for name, value in list(instance.get("inputs", {}).items()):
                instance["inputs"][name] = without_seen(value)
        return doc

    def restore(self, content):
        """Undo/redo: put back a state from content()."""
        keep = {k: v for k, v in self.doc.items() if k in ("results", "view", "provenance")}
        # the fingerprints of linked results seen at the last save stay (they are no part of the content)
        seen = {s.ref(): s.seen for _, _, s in self.links() if s.seen}
        self.doc = clone(content)
        self.doc.update(keep)
        for name, key, source in self.links():
            if source.ref() in seen:
                value = self.nodes[name]["inputs"][key]
                if isinstance(value, list):
                    self.nodes[name]["inputs"][key] = [
                        Source(s.instance, s.output, s.file, s.bind, seen.get(s.ref())).to_json()
                        for s in sources_of(value)]
                else:
                    self.nodes[name]["inputs"][key] = Source(source.instance, source.output, source.file,
                                                             source.bind, seen[source.ref()]).to_json()
        order = self.doc["view"].setdefault("order", [])
        self.doc["view"]["order"] = [n for n in order if n in self.nodes] + [n for n in self.nodes if n not in order]

    # --- editing -----------------------------------------------------------------------------------------------
    def add(self, node_id, name=None, inputs=None, params=None, version="", schema=1, label=None, pos=None) -> str:
        base = name or node_id.rpartition("/")[2].replace("-", "_")
        base = re.sub(r"[^A-Za-z0-9_]", "_", base) or "node"
        if not NAME.fullmatch(base):
            base = "n_" + base
        name, i = base, 2
        while name in self.nodes:
            name, i = f"{base}{i}", i + 1
        entry = {"node": node_id, "version": version, "schema": schema,
                 "inputs": {k: (v.to_json() if isinstance(v, Source) else v) for k, v in (inputs or {}).items()},
                 "params": dict(params or {})}
        if label:
            entry["label"] = label
        if pos is not None:
            entry["pos"] = [int(pos[0]), int(pos[1])]
        self.nodes[name] = entry
        self.doc["view"]["order"].append(name)
        return name

    def remove(self, name):
        """Remove an instance; inputs that came from it become unconnected."""
        del self.nodes[name]
        self.doc.get("own", {}).pop(name, None)
        self.doc["view"]["order"] = [n for n in self.doc["view"]["order"] if n != name]
        self.doc["view"]["open"] = [n for n in self.doc["view"]["open"] if n != name]
        self.doc["results"].pop(name, None)
        for instance in self.nodes.values():
            for key, value in list(instance.get("inputs", {}).items()):
                kept = [s for s in sources_of(value) if s.file or s.instance != name]
                if isinstance(value, list):
                    instance["inputs"][key] = [s.to_json() for s in kept]
                elif not kept:
                    instance["inputs"][key] = None

    def set_input(self, name, input_name, source):
        """source: a Source, a source string, a list of them (many=True), or None (unconnected)."""
        if isinstance(source, list):
            value = [Source.parse(s).to_json() for s in source]
        elif source is None:
            value = None
        else:
            value = Source.parse(source).to_json()
        old = self.nodes[name].setdefault("inputs", {}).get(input_name)
        self.nodes[name]["inputs"][input_name] = value
        try:
            self.order()
        except CycleError:
            self.nodes[name]["inputs"][input_name] = old
            raise

    def inputs_of(self, name) -> dict[str, list[Source]]:
        return {key: sources_of(value) for key, value in self.nodes[name].get("inputs", {}).items()}

    def dependencies(self, name) -> list[str]:
        """Instances of this analysis that `name` takes inputs from."""
        found = []
        for sources in self.inputs_of(name).values():
            for source in sources:
                if source.file is None and source.instance not in found:
                    found.append(source.instance)
        return found

    def downstream(self, name) -> list[str]:
        """`name` and every instance that depends on it, directly or not."""
        result, changed = [name], True
        while changed:
            changed = False
            for other in self.nodes:
                if other not in result and any(d in result for d in self.dependencies(other)):
                    result.append(other)
                    changed = True
        return result

    def order(self) -> list[str]:
        """The instances so that each comes after those it takes inputs from (CycleError if impossible)."""
        done, visiting, result = set(), set(), []

        def visit(name, path):
            if name in done:
                return
            if name in visiting:
                raise CycleError("The graph would loop: " + " → ".join(path + [name]))
            visiting.add(name)
            for dependency in self.dependencies(name):
                if dependency in self.nodes:
                    visit(dependency, path + [name])
            visiting.discard(name)
            done.add(name)
            result.append(name)

        for name in self.doc["view"].get("order", []) + list(self.nodes):
            if name in self.nodes:
                visit(name, [])
        return result

    def links(self) -> list[tuple[str, str, Source]]:
        """(instance, input, source) of every input that comes from another analysis."""
        return [(name, key, source) for name in self.nodes for key, sources in self.inputs_of(name).items()
                for source in sources if source.file]


def shape(graph) -> tuple:
    """What a graph's steps are, without positions, labels and values (Analysis.edited)."""
    graph = normal(graph)
    nodes = {name: {"node": e.get("node"), "inputs": e.get("inputs", {}), "off": e.get("off", False),
                    "bound": {k: v for k, v in e.get("params", {}).items() if is_var(v)}}
             for name, e in graph["nodes"].items()}
    return nodes, sorted(graph["vars"])


def new_doc(label) -> dict:
    return {"tesselab": FORMAT, "label": label, "comment": "", "vars": {}, "nodes": {}, "results": {},
            "view": {"order": [], "open": []}}


def _stamp(path):
    """(modification time, size) of a file, None if there is none."""
    try:
        info = os.stat(path)
    except (OSError, TypeError):
        return None
    return info.st_mtime_ns, info.st_size


def write_json(path, doc):
    """Write through a temporary file and a rename: a file that is open elsewhere (Windows, sync clients) is never
    left half-written."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = f"{path}.tmp{os.getpid()}"
    try:
        with open(temporary, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)  # no half-written leftovers next to the user's files
        raise


def instantiate(template, values) -> dict:
    """A procedure's document (an analysis document with {placeholders}) with the placeholders filled in. A string that is only
    a placeholder takes the value with its type (a list, a number, None); inside a longer string it is formatted."""
    def fill(item):
        if isinstance(item, str):
            whole = re.fullmatch(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", item)
            if whole and whole.group(1) in values:
                return clone(values[whole.group(1)])
            return re.sub(r"\{([A-Za-z_][A-Za-z0-9_]*)\}",
                          lambda m: str(values[m.group(1)]) if m.group(1) in values else m.group(0), item)
        if isinstance(item, list):
            return [fill(v) for v in item]
        if isinstance(item, dict):
            return {k: fill(v) for k, v in item.items()}
        return item
    doc = fill(clone(template))
    for key, value in new_doc("").items():
        doc.setdefault(key, clone(value))
    if not doc["view"].get("order"):
        doc["view"]["order"] = list(doc["nodes"])
    return doc


def describe_changes(before, after, node_title=None, value_text=None, var_text=None, default=None) -> list[str]:
    """What changed between two states of an analysis (Analysis.content()), as short lines for the person who is
    about to lose or keep them: "fit num: 5 → 6", "Added Δ spectra". before None: never saved. The callbacks give
    names and values as the window shows them: node_title(instance, its entry), value_text(instance, parameter, value) ->
    (label, text), var_text(variable, value) -> text, default(instance, parameter): the value a parameter has when
    it is not set; without them the raw names and values are used."""
    node_title = node_title or (lambda name, entry: entry.get("label") or name)
    value_text = value_text or (lambda name, key, value: (key.replace("_", " "), short_value(value)))
    var_text = var_text or (lambda var, value: short_value(value))
    default = default or (lambda name, key: None)
    if before is None:
        return ["New: not saved yet"]
    lines = []
    if before.get("label") != after.get("label"):
        lines.append(f"Renamed: {before.get('label') or '–'} → {after.get('label') or '–'}")
    if before.get("comment", "") != after.get("comment", ""):
        lines.append("Comment changed")
    old_vars, new_vars = before.get("vars", {}), after.get("vars", {})
    for var in dict.fromkeys([*old_vars, *new_vars]):
        if var not in old_vars:
            lines.append(f"New variable {var} = {var_text(var, new_vars[var])}")
        elif var not in new_vars:
            lines.append(f"Variable {var} removed")
        elif old_vars[var] != new_vars[var]:
            lines.append(f"{var}: {var_text(var, old_vars[var])} → {var_text(var, new_vars[var])}")
    old_nodes, new_nodes = before.get("nodes", {}), after.get("nodes", {})
    moved = False
    for name in dict.fromkeys([*old_nodes, *new_nodes]):
        if name not in old_nodes:
            lines.append(f"Added {node_title(name, new_nodes[name])}")
            continue
        if name not in new_nodes:
            lines.append(f"Removed {node_title(name, old_nodes[name])}")
            continue
        old, new = old_nodes[name], new_nodes[name]
        title = node_title(name, new)
        old_params, new_params = old.get("params", {}), new.get("params", {})
        for key in dict.fromkeys([*old_params, *new_params]):
            a = old_params[key] if key in old_params else default(name, key)
            b = new_params[key] if key in new_params else default(name, key)
            if a == b:
                continue
            label, shown_b = value_text(name, key, b)
            if is_var(b):
                lines.append(f"{title} · {label}: bound to {b['var']}")
            elif is_var(a):
                lines.append(f"{title} · {label}: unbound from {a['var']}, {shown_b}")
            else:
                lines.append(f"{title} · {label}: {value_text(name, key, a)[1]} → {shown_b}")
        old_inputs, new_inputs = old.get("inputs", {}), new.get("inputs", {})
        for key in dict.fromkeys([*old_inputs, *new_inputs]):
            if old_inputs.get(key) != new_inputs.get(key):
                lines.append(f"{title} · {key.replace('_', ' ')}: connected differently" if new_inputs.get(key)
                             else f"{title} · {key.replace('_', ' ')}: disconnected")
        if bool(old.get("off")) != bool(new.get("off")):
            lines.append(f"{title} switched {'off' if new.get('off') else 'on'}")
        if old.get("label") != new.get("label"):
            lines.append(f"Renamed {node_title(name, old)} → {title}")
        rest = lambda entry: {k: v for k, v in entry.items() if k not in ("params", "inputs", "off", "label", "pos")}
        if rest(old) != rest(new):
            lines.append(f"{title}: other settings")
        moved = moved or old.get("pos") != new.get("pos")
    if moved:
        lines.append("Boxes moved in the graph")
    others = lambda doc: {k: v for k, v in doc.items() if k not in ("label", "comment", "vars", "nodes", "own")}
    if others(before) != others(after) or (not lines and before != after):
        lines.append("Other changes")
    return lines


def short_value(value, room=32) -> str:
    """A JSON value in a few characters (a list of picked points is long)."""
    if isinstance(value, float):
        text = f"{value:.6g}"
    elif isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= room else text[:room - 1] + "…"
