"""
An analysis's graph apart from its sample. The graph is what a procedure is made of (its nodes, their connections,
which parameters follow an analysis variable, the parameters' default values, where the nodes sit in the graph
window); the sample is what one experiment sets itself (the values filled in from its data, every value changed by the
user, variables' values, links to other analyses, results, view).

    graph:  {"tesselab_graph": 1, "label": "Quantum yield", "comment": "",
             "vars": {"lambda": 2.6e-7},
             "nodes": {"qy": {"node": "<module id>/<node id>", "version": "1.2.0", "schema": 3, "pos": [22, 0],
                              "inputs": {"spectra": "steps.spectra"},
                              "params": {"lambda_spectrum": {"var": "lambda"}, "fit_num": 5}}},
             "order": ["spectra", "powers", "steps", "qy"]}
    sample: {"label": "5_UC@2", "params": {"spectra": {"folder": "."}, "qy": {"fit_num": 4}},
             "vars": {"lambda": 2.55e-7}, "inputs": {"steps": {"spectra": "../buffer/table.tesselab.json#t.table"}},
             "results": {...}, "view": {...}}

The sample's "params" are the parameters the analysis sets itself, its own parameters: the values a procedure fills
in from the data (data paths among them) and every value changed in this analysis; any other parameter takes the
procedure's value. Variables' values and links to other analyses are always the analysis's own. Positions are in grid
units (GRID pixels in the graph window). An analysis file (analysis.py) holds the sample, and the graph too only
when it differs from the procedure's.

In memory an analysis is always whole (merge() puts graph and sample together), so the engine and the nodes see no
difference; split() takes it apart again. A parameter bound to a variable in the graph stays bound.
"""
import copy
import re

FORMAT = 1
GRID = 20
NODE_KEYS = ("node", "version", "schema", "label", "pos", "off")  # a node's entry in the graph, besides inputs and
# params; off: a view switched off (not shown)
_MISSING = object()


class GraphError(ValueError):
    pass


def clone(value):
    """A copy of a document (dicts, lists, numbers, strings: what a JSON file holds), about six times faster than
    copy.deepcopy, which every edit used a dozen times (dragging λ spent a tenth of each step on it, 2026-11-24).
    Anything else is copied by deepcopy."""
    kind = type(value)
    if kind is dict:
        return {key: clone(item) for key, item in value.items()}
    if kind is list:
        return [clone(item) for item in value]
    if value is None or kind in (str, int, float, bool):
        return value
    return copy.deepcopy(value)


def is_var(value) -> bool:
    return isinstance(value, dict) and set(value) == {"var"}


def is_link(value) -> bool:
    """Whether an input (one source or a list) comes from another analysis ("../other/x.tesselab.json#node.output")."""
    values = value if isinstance(value, list) else [value]
    return any("#" in (v.get("from", "") if isinstance(v, dict) else v or "") for v in values)


def normal(doc) -> dict:
    """A graph document with every key, each node with inputs and params, order only of existing nodes (then the
    others): two graphs compare equal exactly when they mean the same."""
    doc = clone(doc or {})
    doc.setdefault("tesselab_graph", FORMAT)
    doc.setdefault("label", "")
    doc.setdefault("comment", "")
    doc.setdefault("vars", {})
    doc.pop("var_pos", None)  # (places of variable boxes, no longer drawn)
    nodes = doc.setdefault("nodes", {})
    for entry in nodes.values():
        entry.setdefault("inputs", {})
        entry.setdefault("params", {})
    order = doc.get("order", [])
    doc["order"] = [n for n in order if n in nodes] + [n for n in nodes if n not in order]
    return doc


def merge(graph, sample) -> dict:
    """The whole analysis document from a graph and an analysis file's sample. doc["own"] lists the parameters the
    analysis sets itself ({node: [parameter, ...]})."""
    graph = normal(graph)
    doc = {k: clone(v) for k, v in sample.items() if k not in ("params", "inputs", "vars", "own")}
    nodes, own = {}, {}
    for name, g in graph["nodes"].items():
        entry = clone(g)
        for key, value in sample.get("inputs", {}).get(name, {}).items():
            entry["inputs"][key] = clone(value)
        for key, value in sample.get("params", {}).get(name, {}).items():
            if not is_var(entry["params"].get(key)):  # bound to a variable in the graph: bound everywhere
                entry["params"][key] = clone(value)
                own.setdefault(name, []).append(key)
        nodes[name] = entry
    doc["nodes"], doc["own"] = nodes, own
    doc["vars"] = {name: clone(sample.get("vars", {}).get(name, value)) for name, value in graph["vars"].items()}
    view = doc.setdefault("view", {})
    view["order"] = list(graph["order"])
    view.setdefault("open", [])
    for key, value in (("label", ""), ("comment", ""), ("results", {})):
        doc.setdefault(key, value)
    return doc


def split(doc, base=None) -> tuple[dict, dict]:
    """(graph, sample) of a whole analysis document. base: the graph the document was made from (its parameter values
    stay the graph's where the analysis sets its own). A parameter not marked as the analysis's own but changed from
    the graph's value counts as its own too: a sample's value is never pushed into the graph by mistake."""
    base = normal(base)
    own = doc.get("own", {})
    nodes, params, inputs = {}, {}, {}
    for name, entry in doc["nodes"].items():
        old = base["nodes"].get(name, {})
        same = old.get("node") == entry.get("node")
        old_params = old.get("params", {}) if same else {}
        g = {k: clone(entry[k]) for k in NODE_KEYS if k in entry}
        g["inputs"], g["params"] = {}, {}
        for key, value in entry.get("inputs", {}).items():
            if is_link(value):  # the analysis's own; the graph keeps the connection it had
                inputs.setdefault(name, {})[key] = clone(value)
                kept = old.get("inputs", {}).get(key) if same else None
                g["inputs"][key] = None if is_link(kept) else clone(kept)
            else:
                g["inputs"][key] = clone(value)
        for key, value in entry.get("params", {}).items():
            default = old_params.get(key, _MISSING)
            graph_value = default is not _MISSING and not is_var(default)
            if is_var(value):
                g["params"][key] = clone(value)
            elif key in own.get(name, ()) or (graph_value and default != value):
                params.setdefault(name, {})[key] = clone(value)
                if graph_value:
                    g["params"][key] = clone(default)
            else:
                g["params"][key] = clone(value)
        nodes[name] = g
    graph = {k: clone(v) for k, v in base.items() if k not in ("nodes", "vars", "order")}
    graph["nodes"] = nodes
    variables = doc.get("vars", {})
    graph["vars"] = {k: clone(base["vars"][k] if k in base["vars"] else v) for k, v in variables.items()}
    graph["order"] = list(doc.get("view", {}).get("order", []))
    sample = {k: clone(v) for k, v in doc.items() if k not in ("nodes", "own", "var_pos")}
    sample["view"] = {k: v for k, v in sample.get("view", {}).items() if k != "order"}
    sample["params"], sample["inputs"], sample["vars"] = params, inputs, clone(variables)
    return normal(graph), sample


def _has_placeholder(value) -> bool:
    """Whether a string inside the value is or holds a {placeholder} (not any dict: {"var": ...}, steps)."""
    if isinstance(value, str):
        return re.search(r"\{[A-Za-z_][A-Za-z0-9_]*\}", value) is not None
    if isinstance(value, dict):
        return any(_has_placeholder(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_placeholder(v) for v in value)
    return False


def own_from_template(template) -> dict:
    """{node: [parameters]} whose value in a template is filled in from the data (a {placeholder}): the sample's."""
    own = {}
    for name, entry in template.get("nodes", {}).items():
        for key, value in entry.get("params", {}).items():
            if _has_placeholder(value):
                own.setdefault(name, []).append(key)
    return own
