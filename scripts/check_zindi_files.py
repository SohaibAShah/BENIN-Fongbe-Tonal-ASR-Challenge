import urllib.request
import json

url = 'https://api.zindi.africa/v1/competitions/frugal-tonal-asr-challenge-for-fongbe'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
try:
    with urllib.request.urlopen(req) as resp:
        res = json.loads(resp.read().decode('utf-8'))
    d = res.get('data', {})
    print("Competition ID:", d.get('id'))
    print("Files in data dict:")
    for k in ['files', 'dataset', 'file_structure', 'attachments']:
        if k in d:
            print(f" {k}: {d[k]}")
    pages = d.get('pages', [])
    for p in pages:
        if 'data' in p.get('title', '').lower():
            print("=== Data Page Content ===")
            print(p.get('content_html', ''))
except Exception as e:
    print('Error:', e)
