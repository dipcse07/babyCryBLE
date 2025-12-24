"""
Causal Temporal Convolution Network for 64-mel cry classification.
"""
import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm   # modern import

class Chomp1d(nn.Module):
    def __init__(self, chomp): super().__init__(); self.chomp = chomp
    def forward(self, x):     return x[:, :, :-self.chomp]

class TemporalBlock(nn.Module):
    def __init__(self, Cin, Cout, k, dil, p):
        super().__init__()
        pad = (k-1)*dil
        self.net = nn.Sequential(
            weight_norm(nn.Conv1d(Cin, Cout, k, padding=pad, dilation=dil)),
            Chomp1d(pad), nn.ReLU(), nn.Dropout(p),
            weight_norm(nn.Conv1d(Cout, Cout, k, padding=pad, dilation=dil)),
            Chomp1d(pad), nn.ReLU(), nn.Dropout(p),
        )
        self.down = nn.Conv1d(Cin, Cout, 1) if Cin != Cout else nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x): return self.relu(self.net(x) + self.down(x))

class TCN(nn.Module):
    def __init__(self, n_mels=64, n_classes=5, levels=5, ch=128, k=3, p=0.1):
        super().__init__()
        layers, in_ch = [], n_mels
        for i in range(levels):
            layers.append(TemporalBlock(in_ch, ch, k, 2**i, p))
            in_ch = ch
        self.tcn  = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1),
                                  nn.Flatten(),
                                  nn.Linear(ch, n_classes))
    def forward(self, m):        # m: (B,1,64,T)
        x = m.squeeze(1)         # → (B,64,T)
        return self.head(self.tcn(x))
