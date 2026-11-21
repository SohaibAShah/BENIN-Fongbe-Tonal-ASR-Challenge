import json
from pathlib import Path

nb_path = Path("/home/syed/PhD/Zindi_BENIN/starter_notebook.ipynb")
with open(nb_path, encoding="utf-8") as f:
    nb = json.load(f)

for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code":
        src = "".join(cell["source"])
        if any(k in src for k in ["BASE_MODEL", "AdamW", "Adafactor", "batch_size", "freeze", "DataLoader"]):
            print(f"=== Cell {i} ===")
            print(src)
            print("=" * 40)
