import argparse, os, csv
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import make_regression, make_classification
from sklearn.preprocessing import StandardScaler

from models.linear import LinearRegressionModel, LogisticRegressionModel
from seed import set_seed


FIELDNAMES = ["task", "optimizer", "lr", "weight_decay", "epochs", "best_test_loss"]


def make_linear_dataset(n_samples: int, n_features: int, seed: int, standardize_y: bool = True):
    X, y = make_regression(n_samples=n_samples, n_features=n_features, noise=10.0, random_state=seed)
    # Standardize features for scale-invariant MSE
    X = StandardScaler().fit_transform(X)
    if standardize_y:
        y = (y - y.mean()) / (y.std() + 1e-8)
    y = y.reshape(-1, 1)
    return X, y


def make_logistic_dataset(n_samples: int, n_features: int, seed: int):
    X, y = make_classification(n_samples=n_samples, n_features=n_features, n_classes=2, random_state=seed)
    # Standardize features (helps stability)
    X = StandardScaler().fit_transform(X)
    return X, y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["linear", "logistic"], default="linear")
    p.add_argument("--optimizer", choices=["adam", "adamw"], default="adamw")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outdir", default="runs/tabular")
    p.add_argument("--standardize_y", action="store_true", help="Standardize y for linear regression (default off)")
    args = p.parse_args()

    set_seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)

    # ------------------ data ------------------
    N, D = 2000, 10
    if args.task == "linear":
        X, y = make_linear_dataset(N, D, args.seed, standardize_y=args.standardize_y)
        model = LinearRegressionModel(in_features=D)
        loss_fn = F.mse_loss

        # dtypes
        X = X.astype(np.float32)
        y = y.astype(np.float32)

        # torch tensors
        y_dtype = torch.float32

    else:  # logistic
        X, y = make_logistic_dataset(N, D, args.seed)
        model = LogisticRegressionModel(in_features=D, num_classes=2)
        loss_fn = model.loss_fn

        # dtypes
        X = X.astype(np.float32)
        y = y.astype(np.int64)

        y_dtype = torch.long

    # train/test split (75/25)
    X_train_np, y_train_np = X[:1500], y[:1500]
    X_test_np,  y_test_np  = X[1500:], y[1500:]

    # convert to torch
    X_train = torch.from_numpy(X_train_np)
    X_test  = torch.from_numpy(X_test_np)
    y_train = torch.from_numpy(y_train_np).to(y_dtype)
    y_test  = torch.from_numpy(y_test_np).to(y_dtype)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=args.batch_size, shuffle=True)
    test_loader  = DataLoader(TensorDataset(X_test, y_test), batch_size=args.batch_size)

    # ------------------ model/opt ------------------
    model = model.to(args.device)
    if args.optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # ------------------ train/eval ------------------
    best_loss = float("inf")
    csv_path = os.path.join(args.outdir, "tabular_results.csv")

    for ep in range(1, args.epochs + 1):
        # train
        model.train()
        total = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(args.device), yb.to(args.device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            total += loss.item() * yb.size(0)
        tr_loss = total / len(train_loader.dataset)

        # eval
        model.eval()
        total = 0.0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(args.device), yb.to(args.device)
                pred = model(xb)
                loss = loss_fn(pred, yb)
                total += loss.item() * yb.size(0)
        te_loss = total / len(test_loader.dataset)

        if te_loss < best_loss:
            best_loss = te_loss
            torch.save(model.state_dict(), os.path.join(args.outdir, f"best_{args.task}_{args.optimizer}.pt"))

        print(f"ep {ep:02d}/{args.epochs} | train_loss={tr_loss:.4f} | test_loss={te_loss:.4f}")

    # ------------------ log results ------------------
    row = {
        "task": args.task,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "epochs": args.epochs,
        "best_test_loss": float(best_loss),
    }

    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
