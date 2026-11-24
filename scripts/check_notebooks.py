"""Notebook check used by CI (M9).

* ``--syntax`` (default: every notebook in notebooks/): parse every code cell with ``ast`` (IPython magics and shell
  lines are skipped). Needs nothing beyond the standard library and ``nbformat``-free JSON reading.
* ``--execute NB [NB ...]``: run the notebooks top to bottom in a fresh kernel with ``nbclient`` (working directory =
  notebooks/) and fail on the first error. The executed notebook is NOT written back, but code inside it may still write
  files (notebook 03 rewrites reports/figures/3a_*.png), so run it in a scratch clone if that matters.

    python scripts/check_notebooks.py --syntax
    python scripts/check_notebooks.py --execute notebooks/03_audit_and_zone3_diagnostics.ipynb
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def syntax_errors(path: Path) -> list[str]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    errors = []
    for i, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("%", "!"))]
        try:
            ast.parse("\n".join(lines))
        except SyntaxError as exc:
            errors.append(f"{path.name}: code cell {i + 1}: {exc.msg} (line {exc.lineno})")
    return errors


def execute(path: Path, timeout: int) -> None:
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(path, as_version=4)
    t0 = time.time()
    NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}).execute()
    errs = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
    if errs:
        raise SystemExit(f"{path.name}: {len(errs)} error outputs")
    n = sum(c.cell_type == "code" for c in nb.cells)
    print(f"{path.name}: executed {n} code cells without error in {time.time() - t0:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--syntax", nargs="*", default=None, help="notebooks to parse (default: all in notebooks/)")
    ap.add_argument("--execute", nargs="*", default=[], help="notebooks to execute")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per cell")
    a = ap.parse_args()
    if a.syntax is None and not a.execute:
        a.syntax = []
    if a.syntax is not None:
        paths = [Path(p) for p in a.syntax] or sorted((ROOT / "notebooks").glob("*.ipynb"))
        errors = [e for p in paths for e in syntax_errors(p)]
        for e in errors:
            print("SYNTAX ERROR", e)
        if errors:
            sys.exit(1)
        print(f"syntax OK: {len(paths)} notebooks")
    for p in a.execute:
        execute(Path(p).resolve(), a.timeout)


if __name__ == "__main__":
    main()
