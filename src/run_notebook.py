import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

path = Path(sys.argv[1]).resolve()
mulai = int(sys.argv[2]) if len(sys.argv) > 2 else 0
nb = nbformat.read(path, as_version=4)
client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}})
t = time.perf_counter()
try:
    with client.setup_kernel():
        for i in range(mulai, len(nb.cells)):
            if nb.cells[i].cell_type == "code":
                client.execute_cell(nb.cells[i], i)
                nbformat.write(nb, path)
                print(f"sel {i} selesai, {(time.perf_counter() - t) / 60:.1f} menit", flush=True)
    print(f"SELESAI dalam {(time.perf_counter() - t) / 60:.1f} menit")
finally:
    n = 0
    for c in nb.cells:
        if c.cell_type == "code" and c.get("execution_count") is not None:
            n += 1
            c["execution_count"] = n
            for o in c.get("outputs", []):
                if "execution_count" in o:
                    o["execution_count"] = n
    nbformat.write(nb, path)
