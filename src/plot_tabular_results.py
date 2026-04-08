import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import argparse, os

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="runs/tabular/tabular_results.csv")
    p.add_argument("--outdir", default="runs/tabular")
    args = p.parse_args()

    if not os.path.exists(args.csv):
        raise FileNotFoundError(f"CSV not found: {args.csv}")

    df = pd.read_csv(args.csv)
    print("Loaded entries:", len(df))

    # Make sure numeric columns are parsed properly
    df["weight_decay"] = df["weight_decay"].astype(float)
    df["best_test_loss"] = df["best_test_loss"].astype(float)

    plt.figure(figsize=(7, 5))
    sns.lineplot(
        data=df,
        x="weight_decay",
        y="best_test_loss",
        hue="optimizer",
        style="task",
        markers=True,
        dashes=False,
    )
    plt.xscale("log")
    plt.xlabel("Weight Decay (log scale)")
    plt.ylabel("Best Test Loss")
    plt.title("Adam vs AdamW on Tabular Tasks")
    plt.grid(True, which="both", linestyle="--", alpha=0.6)
    plt.legend(title="Optimizer / Task")
    plt.tight_layout()

    os.makedirs(args.outdir, exist_ok=True)
    out_path = os.path.join(args.outdir, "tabular_sweep_plot.png")
    plt.savefig(out_path, dpi=200)
    print(f"Saved plot: {out_path}")

if __name__ == "__main__":
    main()
