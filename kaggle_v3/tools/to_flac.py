"""Convert training + test WAVs to FLAC tarballs for Kaggle upload (resumable)."""
import tarfile
from multiprocessing import Pool
from pathlib import Path
import soundfile as sf

ROOT = Path("/home/syed/PhD/Zindi_BENIN")
OUT = ROOT / "kaggle_v3" / "staging"
SPLITS = ["train_reliable", "train_religious", "train_uncertain", "test"]

def conv(wav):
    dst = OUT / "flac" / wav.relative_to(ROOT).with_suffix(".flac")
    if dst.exists():
        try:
            if sf.info(str(dst)).frames == sf.info(str(wav)).frames:
                return 0
        except Exception:
            pass
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    data, sr = sf.read(str(wav), dtype="int16")
    sf.write(str(tmp), data, sr, format="FLAC", subtype="PCM_16")
    tmp.rename(dst)
    return 1

if __name__ == "__main__":
    ds = OUT / "ds_audio"
    ds.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        tar_path = ds / f"{split}.tar"
        done_flag = ds / f".{split}.done"
        if done_flag.exists():
            print("skip", split, flush=True)
            continue
        wavs = sorted((ROOT / "audio" / split).glob("*.wav"))
        n_new = 0
        with Pool(4) as p:
            for i, r in enumerate(p.imap_unordered(conv, wavs, chunksize=64)):
                n_new += r
                if i % 5000 == 0:
                    print(split, i, len(wavs), flush=True)
        n_flac = len(list((OUT / "flac" / "audio" / split).glob("*.flac")))
        assert n_flac == len(wavs), (split, n_flac, len(wavs))
        with tarfile.open(tar_path, "w") as tf:
            tf.add(OUT / "flac" / "audio" / split, arcname=f"audio/{split}")
        done_flag.touch()
        print("tarred", split, n_flac, "new", n_new, flush=True)
    print("ALL DONE", flush=True)
