import json
import torch
from .model_tcn import TCN
from .features import pcm16_to_mel

class CryClassifier:
    def __init__(self, ckpt_path: str, labels_path: str):
        with open(labels_path, "r") as f:
            label2idx = json.load(f)
        self.idx2label = [""] * len(label2idx)
        for k, v in label2idx.items():
            self.idx2label[int(v)] = k

        self.model = TCN(n_classes=len(self.idx2label))
        self.model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        self.model.eval()

    @torch.inference_mode()
    def predict(self, pcm_bytes: bytes):
        mel = pcm16_to_mel(pcm_bytes)     # (64, T)
        x = torch.tensor(mel).float().unsqueeze(0)  # (1, 64, T)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)[0]
        idx = int(torch.argmax(probs).item())
        return {"label": self.idx2label[idx], "confidence": float(probs[idx].item())}
