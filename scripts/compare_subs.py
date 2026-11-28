import pandas as pd

df1 = pd.read_csv("submissions/sub_mms_300m_baseline.csv")
df2 = pd.read_csv("submissions/sub_mms_300m_with_lm.csv")

diff_mask = df1["Target"] != df2["Target"]
diff_count = diff_mask.sum()
pct = (diff_count / len(df1)) * 100.0

print(f"Total test rows: {len(df1)}")
print(f"Predictions modified by LM beam search: {diff_count} / {len(df1)} ({pct:.2f}%)")

print("\nSample differences:")
sample_diffs = df1[diff_mask].head(5)
for idx, row in sample_diffs.iterrows():
    id_ = row["ID"]
    t1 = row["Target"]
    t2 = df2.loc[idx, "Target"]
    print(f"\nID: {id_}")
    print(f"  Baseline (Greedy)  : {t1}")
    print(f"  + 3-Gram LM (Beam) : {t2}")
