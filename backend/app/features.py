import numpy as np
import librosa

def pcm16_to_mel(pcm_bytes, sr=16000):
    y = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=64, n_fft=1024, hop_length=256
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-8)
    return mel_db
