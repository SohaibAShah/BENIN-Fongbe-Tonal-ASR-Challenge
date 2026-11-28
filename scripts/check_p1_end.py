import pandas as pd
df = pd.read_csv('Train_uncertain.csv')
p1 = df[df.protocol == 'p1']
print(f'p1 count: {len(p1)}')
print(f'p1 first ID: {p1.id.iloc[0]}, last ID: {p1.id.iloc[-1]}')
