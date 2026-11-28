import pandas as pd
from pathlib import Path

test = pd.read_csv("Test.csv")
print("Test head:")
print(test.head(10))

# Check directory structure of test audio paths
test_dirs = test.audio_path.map(lambda x: Path(x).parent.as_posix()).value_counts()
print("\nTest audio directories:")
print(test_dirs)

# Check speakers in Train_reliable
train_rel = pd.read_csv("Train_reliable.csv")
print("\nTrain_reliable speaker_id counts:")
print(train_rel.speaker_id.value_counts().head(10))
print(f"Total unique speakers in Train_reliable: {train_rel.speaker_id.nunique()}")

# Check speakers in Train_religious
train_bib = pd.read_csv("Train_religious.csv")
print("\nTrain_religious speaker_id counts:")
print(train_bib.speaker_id.value_counts())
print(f"Books in Train_religious: {train_bib.book.nunique()}")

# Check Train_uncertain
train_unc = pd.read_csv("Train_uncertain.csv")
print("\nTrain_uncertain speaker_id counts:")
print(train_unc.speaker_id.value_counts().head(10))
print(f"Total unique speakers in Train_uncertain: {train_unc.speaker_id.nunique()}")
print(f"Protocols in Train_uncertain: {train_unc.protocol.value_counts()}")
