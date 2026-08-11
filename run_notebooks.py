"""Execute notebooks headlessly, reporting per-cell wall time and errors.

Use this to re-warm every notebook before a session, or after switching
RAG_PROVIDER, so nothing is discovered live:

    .venv/bin/python run_notebooks.py rag_from_scratch_1_to_4.ipynb

Outputs are written back into the notebook, so what you see in Jupyter is what
already ran successfully.
"""

import sys
import time

import nbformat
from nbclient import NotebookClient

for path in sys.argv[1:]:
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=1800, kernel_name="python3")

    failures = []
    print(f"\n===== {path} =====")
    with client.setup_kernel():
        for index, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            start = time.time()
            try:
                client.execute_cell(cell, index)
                status = "ok"
            except Exception as exc:  # noqa: BLE001
                status = f"FAILED {type(exc).__name__}"
                failures.append((index, str(exc)[:2000]))
            first_line = cell.source.strip().splitlines()[0][:52]
            elapsed = time.time() - start
            print(
                f"cell {index:>3}  {elapsed:7.1f}s  {status:<24} {first_line}",
                flush=True,
            )

    nbformat.write(nb, path)

    print(f"{path}: {len(failures)} failed cell(s)")
    for index, message in failures:
        print(f"\n--- cell {index} ---\n{message}")
