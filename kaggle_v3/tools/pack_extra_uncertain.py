"""FLAC-convert uncertain clips unc_031842+ (p2/p3 + extra p1, not in fongbe-v3-audio) and tar them
as audio/train_uncertain/*.flac for the Kaggle dataset fongbe-v4-audio-extra."""
import tarfile
from multiprocessing import Pool
from pathlib import Path
import soundfile as sf

ROOT = Path("/home/syed/PhD/Zindi_BENIN")
STAGE = ROOT / "kaggle_v3" / "staging" / "ds_audio_extra"
TMP = ROOT / "kaggle_v3" / "staging" / "flac_extra" / "audio" / "train_uncertain"

def conv(wav):
    dst = TMP / (wav.stem + ".flac")
    if dst.exists() and dst.stat().st_size > 0:
        return
    data, sr = sf.read(str(wav), dtype="int16")
    tmp = dst.with_suffix(".tmp")
    sf.write(str(tmp), data, sr, format="FLAC", subtype="PCM_16")
    tmp.rename(dst)

if __name__ == "__main__":
    TMP.mkdir(parents=True, exist_ok=True); STAGE.mkdir(parents=True, exist_ok=True)
    wavs = sorted(p for p in (ROOT / "audio/train_uncertain").glob("unc_*.wav") if p.stem > "unc_031841")
    print("to convert", len(wavs), flush=True)
    with Pool(3) as pool:
        for i, _ in enumerate(pool.imap_unordered(conv, wavs, chunksize=64)):
            if i % 5000 == 0: print(i, flush=True)
    assert len(list(TMP.glob("*.flac"))) == len(wavs)
    with tarfile.open(STAGE / "train_uncertain_extra.tar", "w") as tf:
        tf.add(TMP, arcname="audio/train_uncertain")
    print("PACKED", len(wavs), flush=True)
