from pathlib import Path
import random
import torch
from torch.utils.data import Dataset, DataLoader
import librosa
import numpy as np

LABELS = ["hungry", "burping", "belly_pain", "sleepy", "discomfort"]

class CryDataset(Dataset):
    def __init__(self, root: Path, augment: bool = False, max_len_sec: float = 6.0, sr: int = 16000):
        self.root = Path(root)
        self.augment = augment
        self.max_len_sec = max_len_sec
        self.sr = sr

        self.items = []
        for label in LABELS:
            for wav in (self.root / label).glob("*.wav"):
                self.items.append((wav, label))

        if not self.items:
            raise ValueError(f"No WAVs under {root}")

        self.label2idx = {l:i for i,l in enumerate(LABELS)}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]

        # ✅ librosa load (no torchaudio)
        y, sr = librosa.load(path, sr=self.sr, mono=True)

        # random crop up to max_len_sec
        max_len = int(self.max_len_sec * self.sr)
        if len(y) > max_len:
            start = random.randint(0, len(y) - max_len)
            y = y[start:start+max_len]
        else:
            # pad
            pad = max_len - len(y)
            y = np.pad(y, (0, pad))

        # mel spectrogram (matches your “Audio → Mel → TCN” idea)
        mel = librosa.feature.melspectrogram(y=y, sr=self.sr, n_mels=64, n_fft=1024, hop_length=256)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-8)

        x = torch.tensor(mel_db, dtype=torch.float32)         # (64, T)
        y = torch.tensor(self.label2idx[label], dtype=torch.long)
        return x, y

def build_loaders(split_root="split", batch=32, num_workers=0, max_len_sec=6.0):
    split_root = Path(split_root)
    train_ds = CryDataset(split_root/"train", augment=True, max_len_sec=max_len_sec)
    val_ds   = CryDataset(split_root/"val", augment=False, max_len_sec=max_len_sec)
    test_ds  = CryDataset(split_root/"test", augment=False, max_len_sec=max_len_sec)

    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=num_workers)
    val_dl   = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=num_workers)
    test_dl  = DataLoader(test_ds, batch_size=batch, shuffle=False, num_workers=num_workers)

    return train_dl, val_dl, test_dl, train_ds.label2idx
