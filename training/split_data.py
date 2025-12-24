import random
import shutil
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("split")

TRAIN_P = 0.7
VAL_P   = 0.15
TEST_P  = 0.15

random.seed(42)

classes = [p for p in RAW.iterdir() if p.is_dir()]
if not classes:
    raise SystemExit(f"No class folders found under {RAW.resolve()}")

for cls_dir in classes:
    wavs = sorted(list(cls_dir.glob("*.wav")))
    if not wavs:
        print(f"⚠️ No WAVs in {cls_dir}")
        continue

    random.shuffle(wavs)
    n = len(wavs)
    n_train = int(n * TRAIN_P)
    n_val = int(n * VAL_P)

    split_map = {
        "train": wavs[:n_train],
        "val": wavs[n_train:n_train + n_val],
        "test": wavs[n_train + n_val:]
    }

    for split_name, files in split_map.items():
        dst = OUT / split_name / cls_dir.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, dst / f.name)

print("✅ Split complete.")
