import urllib.request

base = 'https://storage.googleapis.com/fongbe/'
total = 0
for i in range(11):
    fname = f'audio_train_uncertain_{i:03d}.tar'
    req = urllib.request.Request(base + fname, method='HEAD', headers={'User-Agent': 'Mozilla/5.0'})
    try:
        with urllib.request.urlopen(req) as resp:
            sz = int(resp.headers.get('Content-Length', 0))
            total += sz
            print(f'{fname}: {sz / (1024*1024):.1f} MB')
    except Exception as e:
        print(f'{fname}: {e}')

print(f'Total uncertain audio archive size: {total / (1024*1024*1024):.2f} GB')
