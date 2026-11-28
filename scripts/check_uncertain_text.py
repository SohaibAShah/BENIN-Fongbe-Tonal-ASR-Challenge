import pandas as pd
unc = pd.read_csv('Train_uncertain.csv')
p1 = unc[unc.protocol == 'p1']
print(f'Total uncertain rows: {len(unc)}')
print(f'Protocol p1 rows: {len(p1)}')
print('Sample p1 transcriptions:')
for t in p1.transcription.head(10):
    print(' -', str(t)[:100])
