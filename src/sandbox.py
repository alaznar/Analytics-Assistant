import ast
import builtins
import io
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class SandboxError(Exception):
    pass


# --------- AST Guard ---------

FORBIDDEN_NAMES = {
    "open", "exec", "eval", "compile", "__import__",
    "input", "help", "dir", "globals", "locals", "vars",
}

FORBIDDEN_MODULES = {
    "os", "sys", "subprocess", "pathlib", "socket", "requests", "http", "urllib",
    "importlib", "pickle", "shutil",
}

FORBIDDEN_ATTR_PREFIXES = {
    "__",  # blocks __class__, __dict__, etc
}

FORBIDDEN_ATTR_EXACT = {
    "to_csv", "to_excel", "to_parquet", "to_json",
    "savefig",  # allow plt.savefig? we'll block to avoid file writes
}


class SafeAstVisitor(ast.NodeVisitor):
    def visit_Import(self, node):
        raise SandboxError("Imports no permitidos en el sandbox.")

    def visit_ImportFrom(self, node):
        raise SandboxError("Imports no permitidos en el sandbox.")

    def visit_Call(self, node: ast.Call):
        # Block calling forbidden builtins by name
        if isinstance(node.func, ast.Name):
            fn = node.func.id
            if fn in FORBIDDEN_NAMES:
                raise SandboxError(f"Llamada no permitida: {fn}()")

        # Block calling module.function if module forbidden
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            mod = node.func.value.id
            if mod in FORBIDDEN_MODULES:
                raise SandboxError(f"Uso de módulo no permitido: {mod}")

        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute):
        # Block dunder access and some dangerous methods
        if any(node.attr.startswith(p) for p in FORBIDDEN_ATTR_PREFIXES):
            raise SandboxError("Acceso a atributos __dunder__ no permitido.")
        if node.attr in FORBIDDEN_ATTR_EXACT:
            raise SandboxError(f"Acceso a método/atributo no permitido: {node.attr}")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name):
        # Also block referencing forbidden names, not only calls
        if node.id in FORBIDDEN_NAMES:
            raise SandboxError(f"Referencia no permitida: {node.id}")
        self.generic_visit(node)


def validate_code(code: str) -> None:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise SandboxError(f"Código inválido (syntax error): {e}") from e

    SafeAstVisitor().visit(tree)


# --------- Execution ---------

@dataclass
class SandboxResult:
    value: Any
    stdout: str
    figures: List[Any]


def _safe_builtins() -> Dict[str, Any]:
    allowed = {
        "abs": abs,
        "min": min,
        "max": max,
        "sum": sum,
        "len": len,
        "range": range,
        "enumerate": enumerate,
        "sorted": sorted,
        "round": round,
        "list": list,
        "dict": dict,
        "set": set,
        "tuple": tuple,
        "float": float,
        "int": int,
        "str": str,
        "bool": bool,
        "print": print,
    }
    return allowed


def run_user_code_safely(df: pd.DataFrame, code: str) -> SandboxResult:
    """
    Ejecuta código generado por el LLM con:
    - Validación AST (sin imports, sin dunders, sin open/eval/exec, etc.)
    - Builtins limitados
    - Variables disponibles: df, pd, np, plt
    - El resultado final debe estar en `result`
    - Captura stdout y recoge figuras matplotlib creadas
    """
    validate_code(code)

    # Capture stdout
    old_stdout = builtins.print
    buf = io.StringIO()

    def _print(*args, **kwargs):
        old_stdout(*args, **kwargs)
        print(*args, **kwargs, file=buf)

    # Reset existing figures to only return new ones
    plt.close("all")
    before = set(plt.get_fignums())

    # Restricted env
    g: Dict[str, Any] = {
        "__builtins__": _safe_builtins(),
        "pd": pd,
        "np": np,
        "plt": plt,
        "df": df,
        "print": _print,
    }
    l: Dict[str, Any] = {}

    try:
        exec(code, g, l)
    except SandboxError:
        raise
    except Exception as e:
        raise SandboxError(f"Error ejecutando el código: {e}") from e

    # result can be in locals or globals (depending exec)
    result = l.get("result", g.get("result", None))

    after = set(plt.get_fignums())
    new_fig_nums = sorted(list(after - before))
    figs = [plt.figure(n) for n in new_fig_nums]

    stdout = buf.getvalue().strip()

    return SandboxResult(value=result, stdout=stdout, figures=figs)
