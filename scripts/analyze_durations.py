import pandas as pd
import soundfile as sf
from pathlib import Path
from tqdm import tqdm

test = pd.read_csv('Test.csv')
print(f'Computing durations for {len(test)} test samples...')
durations = []
for p in test['audio_path']:
    info = sf.info(p)
    durations.append(info.duration)
test['duration'] = durations
print('Test duration stats:')
print(test['duration'].describe())

rel = pd.read_csv('Train_reliable.csv')
print('\nReliable duration stats:')
print(rel['duration'].describe())

bib = pd.read_csv('Train_religious.csv')
print('\nReligious duration stats:')
print(bib['duration'].describe())

unc = pd.read_csv('Train_uncertain.csv')
print('\nUncertain duration stats:')
print(unc['duration'].describe())
