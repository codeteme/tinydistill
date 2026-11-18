"""Refresh the repo-code copies embedded in a notebook.

A notebook that runs on a machine without the repo (the course TPU, Colab)
carries `%%writefile <path>` cells.  This replaces each such cell's body with
the current contents of <path>, so edit `src/` and `scripts/`, then run:

    python scripts/embed_src.py notebooks/experiment_6_full.ipynb
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def embed(notebook_path: Path) -> list[str]:
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    refreshed = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code" or not cell["source"]:
            continue
        first = cell["source"][0].strip()
        if not first.startswith("%%writefile "):
            continue
        target = first.split(maxsplit=1)[1]
        body = (REPO / target).read_text(encoding="utf-8")
        cell["source"] = [f"%%writefile {target}\n", *body.splitlines(keepends=True)]
        cell["outputs"], cell["execution_count"] = [], None
        refreshed.append(target)
    notebook_path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return refreshed


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python scripts/embed_src.py NOTEBOOK [NOTEBOOK ...]")
    for name in sys.argv[1:]:
        print(name, "<-", ", ".join(embed(Path(name))) or "no %%writefile cells")
