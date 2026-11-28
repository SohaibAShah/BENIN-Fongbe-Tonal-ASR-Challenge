import pandas as pd
import os
import sys

def check():
    df = pd.read_csv("data/raw/Test.csv")
    total_audio_bytes = 0
    cum = []
    for p in df["audio_path"]:
        s = os.path.getsize(p)
        total_audio_bytes += s
        cum.append(total_audio_bytes)
    
    # Check pid 592191 io
    try:
        with open("/proc/592191/io", "r") as f:
            lines = f.readlines()
        io_dict = {}
        for line in lines:
            parts = line.strip().split(": ")
            if len(parts) == 2:
                io_dict[parts[0]] = int(parts[1])
        read_bytes = io_dict.get("read_bytes", 0)
        # Note: model and LM were also read at start (~2.4GB virtual / mmap, but direct read_bytes is audio)
        # Let's find index where cum >= read_bytes
        idx = 0
        for i, c in enumerate(cum):
            if c >= read_bytes:
                idx = i
                break
        pct = (idx / len(df)) * 100
        print(f"Total test items: {len(df)}")
        print(f"Total audio bytes: {total_audio_bytes / 1e9:.2f} GB")
        print(f"Read bytes: {read_bytes / 1e9:.2f} GB")
        print(f"Estimated current sample: {idx} / {len(df)} ({pct:.1f}%)")
    except Exception as e:
        print("Error reading /proc:", e)

if __name__ == "__main__":
    check()
