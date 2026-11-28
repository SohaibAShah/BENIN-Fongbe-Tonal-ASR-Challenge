import pandas as pd
from pathlib import Path

df = pd.read_csv('Train_uncertain.csv')
print(f'Total rows in Train_uncertain.csv: {len(df)}')
df['exists'] = df.audio_path.map(lambda p: Path(p).exists())
available = df[df.exists].copy()
print(f'Available audio files on disk: {len(available)} ({available.duration.sum()/3600:.1f} hours)')

print('\nBreakdown of available by protocol:')
print(available.protocol.value_counts())

print('\nTop speakers in available:')
print(available.speaker_id.value_counts().head(10))

print('\nDuration summary of available:')
print(available.duration.describe())
