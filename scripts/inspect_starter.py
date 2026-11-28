import json
from pathlib import Path

nb_path = Path("/home/syed/PhD/Zindi_BENIN/starter_notebook.ipynb")
with open(nb_path, encoding="utf-8") as f:
    nb = json.load(f)

for i, cell in enumerate(nb["cells"]):
    if i >= 15:
        src = "".join(cell["source"])
        print(f"=== Cell {i} ({cell.get('cell_type')}) ===")
        print(src)
        print("=" * 40)
