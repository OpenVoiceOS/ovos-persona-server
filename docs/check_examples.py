"""Compare the flag, variable, route and legacy-path tables of the docs with the source.

Reads the sources as AST and the pages as text. Imports only the standard library.
"""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "ovos_persona_server"
errors = []


def tree(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def tables(page, *header):
    """Rows of every table of ``page`` whose first columns are ``header``."""
    rows, active = [], False
    for line in (ROOT / page).read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            active = False
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if tuple(cells[:len(header)]) == header:
            active = True
        elif active and not set(cells[0]) <= set(" :-"):
            rows.append(cells)
    return rows


def plain(cell):
    return cell.strip("`")


def compare(what, documented, source):
    for key in sorted(set(documented) | set(source)):
        if documented.get(key, "<not documented>") != source.get(key, "<not in source>"):
            errors.append(f"{what} {key}: docs={documented.get(key, '<not documented>')!r} "
                          f"source={source.get(key, '<not in source>')!r}")
    print(f"{what}: compared {len(documented)} documented with {len(source)} in source")


def flags():
    source = {}
    for node in ast.walk(tree(PKG / "__main__.py")):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            kw = {k.arg: k.value for k in node.keywords}
            if getattr(kw.get("action"), "value", None) == "store_true":
                default = "off"
            else:
                value = kw["default"].value if "default" in kw else None
                default = "none" if value is None else str(value)
            source[node.args[0].value] = default
    documented = {}
    for flag, default, _ in tables("docs/configuration.md", "Flag", "Default"):
        documented[plain(flag)] = "none" if default == "the first persona" else plain(default)
    compare("flag", documented, source)


def variables():
    source = {}
    for node in ast.walk(tree(PKG / "config.py")):
        if not (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "get"
                and ast.unparse(node.func.value) == "os.environ"):
            continue
        name = node.args[0].value
        default = "none"
        if len(node.args) > 1:
            arg = node.args[1]
            if isinstance(arg, ast.Constant):
                default = arg.value or "none"
            elif isinstance(arg, ast.Attribute):
                default = arg.attr.upper()
            else:  # os.path.expanduser("...")
                default = arg.args[0].value
        if source.get(name, "none") == "none":
            source[name] = default
    documented = {plain(r[0]): plain(r[1])
                  for r in tables("docs/configuration.md", "Variable", "Default")}
    compare("variable", documented, source)


def router_routes():
    """``{router name: [(method, path), ...]}`` from the route decorators."""
    routes, prefixes = {}, {}
    for path in PKG.glob("*.py"):
        module = tree(path)
        for node in ast.walk(module):
            if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                    and getattr(node.value.func, "id", "") == "APIRouter"):
                for kw in node.value.keywords:
                    if kw.arg == "prefix":
                        prefixes[node.targets[0].id] = kw.value.value
        for node in ast.walk(module):
            if isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef):
                for dec in node.decorator_list:
                    if (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute)
                            and dec.func.attr in ("get", "post", "delete")):
                        name = dec.func.value.id
                        routes.setdefault(name, []).append(
                            (dec.func.attr.upper(), prefixes.get(name, "") + dec.args[0].value))
            elif isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_api_route":
                if node.args:  # the UTCP manual routes; the legacy clones pass path=
                    method = next(k.value.elts[0].value for k in node.keywords if k.arg == "methods")
                    routes.setdefault(node.func.value.id, []).append((method, node.args[0].value))
    return routes


def route_tables():
    routes = router_routes()
    mounted = set()
    for node in ast.walk(tree(PKG / "__init__.py")):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "include_router":
            arg = node.args[0]
            mounted.add("router" if isinstance(arg, ast.Call) else arg.id)
    source = {}
    for name in mounted:
        if name == "gemini_router":
            source.update({f"{m} /gemini/v1beta/models{p}": True for m, p in routes["_models_router"]})
        else:
            source.update({f"{m} {p}": True for m, p in routes[name]})
    documented = {}
    for page in ("docs/api-compatibility.md", "docs/rag.md", "docs/ai-agents.md"):
        for row in tables(page, "Method", "Path"):
            documented[f"{row[0]} {plain(row[1])}"] = True
    compare("route", documented, source)


def legacy_paths():
    source = {}
    for node in ast.walk(tree(PKG / "deprecated_routers.py")):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_legacy_router":
            kw = {k.arg: k.value.value for k in node.keywords}
            source[kw["new_prefix"]] = kw["canonical_prefix"]
    documented = {plain(a): plain(b) for a, b in
                  tables("docs/api-compatibility.md", "Legacy prefix", "Use instead")}
    compare("legacy prefix", documented, source)


flags()
variables()
route_tables()
legacy_paths()
for error in errors:
    print("DIFF", error)
print(f"check_examples: {len(errors)} differences")
sys.exit(1 if errors else 0)
