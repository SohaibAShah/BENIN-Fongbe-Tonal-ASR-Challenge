import sys
sys.path.insert(0, ".")
import pandas as pd
from normalize import tonal_target

df = pd.read_csv("Train_reliable.csv")
df["target"] = df.transcription.map(tonal_target).str.strip()
chars = sorted(set("".join(df.target)) - {" "})
print("Total chars:", len(chars))
print(chars)
