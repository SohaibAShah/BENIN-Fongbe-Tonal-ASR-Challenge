"""Re-fetch zero-byte uncertain WAVs by streaming GCS archives and extracting only those members."""
import tarfile, urllib.request
from pathlib import Path
ROOT = Path("/home/syed/PhD/Zindi_BENIN")
need = {p.name for p in (ROOT / "audio/train_uncertain").glob("*.wav") if p.stat().st_size == 0}
print("need", len(need), flush=True)
for idx in ["004", "005", "006", "007", "008", "009", "010"]:
    if not need:
        break
    url = f"https://storage.googleapis.com/fongbe/audio_train_uncertain_{idx}.tar"
    print("streaming", url, flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "fongbe-fetch"})) as r:
        with tarfile.open(fileobj=r, mode="r|") as tf:
            first = None
            for m in tf:
                name = Path(m.name).name
                if first is None and m.isfile():
                    first = name; print(" first member", m.name, flush=True)
                if m.isfile() and name in need:
                    data = tf.extractfile(m).read()
                    tmp = ROOT / "audio/train_uncertain" / (name + ".part")
                    tmp.write_bytes(data); tmp.rename(ROOT / "audio/train_uncertain" / name)
                    need.discard(name)
                    if len(need) % 200 == 0:
                        print(" remaining", len(need), flush=True)
                    if not need:
                        break
            print(" last member seen", m.name, flush=True)
print("DONE remaining", len(need), flush=True)
