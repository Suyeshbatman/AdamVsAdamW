import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import argparse, os

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="runs/mnist/sweep_results.csv")
    p.add_argument("--outdir", default="runs/mnist")
    args = p.parse_args()

    if not os.path.exists(args.csv):
        raise FileNotFoundError(f"CSV file not found: {args.csv}")

    df = pd.read_csv(args.csv)
    print("Loaded entries:", len(df))
    print(df.head())

    # Ensure numeric parsing
    df["weight_decay"] = df["weight_decay"].astype(float)
    df["best_test_acc"] = df["best_test_acc"].astype(float)

    # Sort for better plotting
    df = df.sort_values(by=["optimizer", "weight_decay"])

    plt.figure(figsize=(7, 5))
    sns.lineplot(
        data=df,
        x="weight_decay",
        y="best_test_acc",
        hue="optimizer",
        marker="o",
        linewidth=2.2,
    )

    plt.xscale("log")
    plt.xlabel("Weight Decay (log scale)")
    plt.ylabel("Best Test Accuracy")
    plt.title("Accuracy vs Weight Decay: Adam vs AdamW (MNIST)")
    plt.grid(True, which="both", linestyle="--", alpha=0.6)
    plt.legend(title="Optimizer")
    plt.tight_layout()

    os.makedirs(args.outdir, exist_ok=True)
    out_path = os.path.join(args.outdir, "accuracy_vs_weight_decay.png")
    plt.savefig(out_path, dpi=200)
    print(f"✅ Saved plot: {out_path}")

if __name__ == "__main__":
    main()
