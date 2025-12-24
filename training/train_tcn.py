"""
Train TCN on split/train; best checkpoint saved to checkpoints/best_tcn.pth
"""

from pathlib import Path
import json
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from cry_dataset import build_loaders
from model_tcn import TCN
from kornia.losses import FocalLoss

# ─── hyper-parameters ────────────────────────────────────────────────
BATCH    = 32
EPOCHS   = 40
PATIENCE = 6
LR       = 1e-3
MAX_LEN  = 6.0   # seconds per random crop


def main():
    # ── prepare output directory ─────────────────────────────────────
    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)

    # ── build dataloaders (this creates label2idx) ───────────────────
    train_dl, val_dl, _, label2idx = build_loaders(
        "split",
        batch=BATCH,
        num_workers=0,
        max_len_sec=MAX_LEN
    )

    # ── save label mapping ONCE ──────────────────────────────────────
    with open(ckpt_dir / "labels.json", "w") as f:
        json.dump(label2idx, f, indent=2)
    print("✓ labels.json saved")

    # ── device ───────────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── model ────────────────────────────────────────────────────────
    model = TCN(n_classes=len(label2idx)).to(device)

    # ── optimizer & scheduler ────────────────────────────────────────
    opt = optim.AdamW(model.parameters(), lr=LR)
    sched = optim.lr_scheduler.ReduceLROnPlateau(
        opt, patience=2, factor=0.5
    )

    # ── class weighting (adjust if needed) ───────────────────────────
    class_weights = torch.tensor(
        [1.2, 1.0, 1.1, 1.3, 0.9],
        dtype=torch.float32,
        device=device
    )

    crit = FocalLoss(
        alpha=0.25,
        gamma=2.0,
        weight=class_weights,
        reduction="mean",
    ).to(device)

    # ── tensorboard ──────────────────────────────────────────────────
    tb = SummaryWriter("runs/cry_tcn")

    # ── training loop ────────────────────────────────────────────────
    best_acc = 0.0
    best_epoch = 0

    for ep in range(1, EPOCHS + 1):
        # ---- train ---------------------------------------------------
        model.train()
        running = 0.0

        for xb, yb in train_dl:
            xb = xb.to(device)
            yb = yb.to(device)

            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()

            running += loss.item()

        train_loss = running / len(train_dl)
        tb.add_scalar("train/loss", train_loss, ep)

        # ---- validate ------------------------------------------------
        model.eval()
        correct = 0
        total = 0
        vloss = 0.0

        with torch.no_grad():
            for xb, yb in val_dl:
                xb = xb.to(device)
                yb = yb.to(device)

                out = model(xb)
                vloss += crit(out, yb).item()
                correct += (out.argmax(1) == yb).sum().item()
                total += yb.numel()

        acc = correct / total
        vloss /= len(val_dl)

        tb.add_scalar("val/acc", acc, ep)
        tb.add_scalar("val/loss", vloss, ep)

        sched.step(vloss)

        print(
            f"Epoch {ep:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_acc={acc*100:5.2f}%"
        )

        # ---- save best ----------------------------------------------
        if acc > best_acc:
            best_acc = acc
            best_epoch = ep
            torch.save(
                model.state_dict(),
                ckpt_dir / "best_tcn.pth"
            )
            print(f"✓ new best ({best_acc*100:.2f}%) — saved")

        # ---- early stopping -----------------------------------------
        if ep - best_epoch >= PATIENCE:
            print(
                f"Early stop: no val improvement for {PATIENCE} epochs."
            )
            break


if __name__ == "__main__":
    main()
