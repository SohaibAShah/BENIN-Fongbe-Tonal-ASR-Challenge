import sys
from pathlib import Path
sys.path.insert(0, '.')
import pandas as pd
from normalize import tonal_target

corpus_path = Path('data/processed/fongbe_corpus_normalized.txt')
with open(corpus_path, 'r', encoding='utf-8') as f:
    corpus_lines = set(f.read().splitlines())

print(f'Total unique sentences in LM corpus: {len(corpus_lines):,}')

for name in ['Train_reliable.csv', 'Train_religious.csv', 'Train_uncertain.csv']:
    df = pd.read_csv(name)
    print(f'\nChecking {name} ({len(df)} rows)...')
    targets = df.transcription.dropna().map(tonal_target).str.strip().tolist()
    in_corpus = sum(1 for t in targets if t in corpus_lines)
    print(f' -> {in_corpus:,} / {len(targets):,} ({in_corpus/len(targets)*100:.1f}%) in LM corpus')
