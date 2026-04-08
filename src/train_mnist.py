import argparse, csv, os, pathlib, time
from datetime import datetime

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.cnn_mnist import SmallCNN
from seed import set_seed


def train_one_epoch(model, loader, opt, device):
    model.train()
    total_loss, total_acc, total_n = 0.0, 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()

        bs = y.size(0)
        total_loss += loss.item() * bs
        total_acc  += (logits.argmax(1) == y).float().sum().item()
        total_n    += bs
    return total_loss / total_n, total_acc / total_n


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, total_acc, total_n = 0.0, 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)

        bs = y.size(0)
        total_loss += loss.item() * bs
        total_acc  += (logits.argmax(1) == y).float().sum().item()
        total_n    += bs
    return total_loss / total_n, total_acc / total_n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--optimizer", choices=["adam", "adamw"], default="adamw")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outdir", default="runs/mnist")
    p.add_argument("--log_csv", default="runs/mnist/sweep_results.csv",
                   help="CSV file to append per-run summary rows.")
    args = p.parse_args()

    # Setup
    set_seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)

    # Data
    tfm = transforms.Compose([transforms.ToTensor()])
    train_ds = datasets.MNIST(root="data", train=True, download=True, transform=tfm)
    test_ds  = datasets.MNIST(root="data", train=False, download=True, transform=tfm)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader  = DataLoader(test_ds, batch_size=args.batch_size)

    # Model & optimizer
    model = SmallCNN().to(args.device)
    if args.optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        # L2 is coupled with Adam's adaptive scaling
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Training loop
    best_acc, best_loss = 0.0, float("inf")
    best_path = os.path.join(args.outdir, f"best_{args.optimizer}.pt")
    hist = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, opt, args.device)
        te_loss, te_acc = evaluate(model, test_loader, args.device)

        hist["train_loss"].append(tr_loss); hist["train_acc"].append(tr_acc)
        hist["test_loss"].append(te_loss);  hist["test_acc"].append(te_acc)

        if te_acc > best_acc:
            best_acc = te_acc
            best_loss = te_loss
            torch.save({"model": model.state_dict(), "args": vars(args)}, best_path)

        dt = time.time() - t0
        print(
            f"ep {ep:02d}/{args.epochs} | "
            f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
            f"test loss {te_loss:.4f} acc {te_acc:.4f} | "
            f"{args.optimizer} lr={args.lr} wd={args.weight_decay} | {dt:.1f}s"
        )

    # Optional quick plots
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        xs = np.arange(1, args.epochs + 1)
        plt.figure()
        plt.plot(xs, hist["train_loss"], label="train_loss")
        plt.plot(xs, hist["test_loss"], label="test_loss")
        plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(args.outdir, f"loss_{args.optimizer}.png"))

        plt.figure()
        plt.plot(xs, hist["train_acc"], label="train_acc")
        plt.plot(xs, hist["test_acc"], label="test_acc")
        plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(args.outdir, f"acc_{args.optimizer}.png"))
        print(f"Saved plots to {args.outdir}")
    except Exception as e:
        print(f"(Skipping plots) {e}")

    print(f"Best test acc: {best_acc:.4f} | ckpt: {best_path}")

    # CSV logging (append a single row per run with BEST metrics)
    csv_path = pathlib.Path(args.log_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "optimizer": args.optimizer,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "best_test_acc": round(float(best_acc), 6),
        "best_test_loss": round(float(best_loss), 6),
        "checkpoint": os.path.abspath(best_path),
    }
    file_exists = csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
