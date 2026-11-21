import pandas as pd

for name in ["Train_reliable.csv", "Train_uncertain.csv", "Train_religious.csv", "Test.csv"]:
    df = pd.read_csv(name)
    print("=" * 60)
    print(f"FILE: {name}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print("Sample row:")
    print(df.iloc[0].to_dict())
    if "duration" in df.columns:
        print(f"Total hours: {df['duration'].sum() / 3600:.2f} h")
        if "speaker_id" in df.columns:
            print(f"Unique speakers: {df['speaker_id'].nunique()}")
        if "recommended_validation" in df.columns:
            print(f"Recommended validation rows: {(df['recommended_validation'] == 1).sum()}")
    print("=" * 60)
