import os
from pathlib import Path
import pandas as pd

df = pd.read_csv("Train_religious.csv")
found = sum(os.path.exists(p) for p in df["audio_path"])
total = len(df)
dur = df["duration"].sum() / 3600.0
print(f"Verified: {found} / {total} files exist ({found/total*100:.1f}%). Total duration: {dur:.2f} hours")
