"""Stream GCS uncertain archives 006-010 and extract WAVs straight into audio/train_uncertain/.
Resumable: skips members already present with non-zero size. Retries each archive on network errors."""
import tarfile, time, urllib.request
from pathlib import Path

ROOT = Path("/home/syed/PhD/Zindi_BENIN")
DST = ROOT / "audio" / "train_uncertain"
for idx in ["006", "007", "008", "009", "010"]:
    url = f"https://storage.googleapis.com/fongbe/audio_train_uncertain_{idx}.tar"
    for attempt in range(1, 6):
        try:
            n_new = n_skip = 0
            t0 = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "fongbe-fetch"})
            with urllib.request.urlopen(req, timeout=120) as r, tarfile.open(fileobj=r, mode="r|") as tf:
                for m in tf:
                    if not m.isfile() or not m.name.endswith(".wav"):
                        continue
                    out = DST / Path(m.name).name
                    if out.exists() and out.stat().st_size > 0:
                        n_skip += 1
                        continue
                    tmp = out.with_suffix(".part")
                    tmp.write_bytes(tf.extractfile(m).read())
                    tmp.rename(out)
                    n_new += 1
                    if n_new % 1000 == 0:
                        print(f"{idx}: {n_new} new ({time.time() - t0:.0f}s)", flush=True)
            print(f"DONE {idx}: new={n_new} skipped={n_skip} in {time.time() - t0:.0f}s", flush=True)
            break
        except Exception as e:
            print(f"{idx} attempt {attempt} failed: {e!r}; retrying", flush=True)
            time.sleep(30)
print("ALL ARCHIVES DONE", flush=True)
