# Gradient Descent in ML: Adam vs AdamW

This project explores gradient descent and its adaptive variants with a focus on **Adam** and **AdamW**.  

# Create and activate a virtual environment:

python -m venv .venv

.venv\Scripts\Activate.ps1

# Install dependencies:

pip install -r requirements.txt

# Run single Adam / AdamW baselines:

# Adam (with coupled L2 regularization)
python src/train_mnist.py --optimizer adam  --lr 3e-4 --weight_decay 1e-2 --epochs 5

# AdamW (decoupled weight decay)
python src/train_mnist.py --optimizer adamw --lr 3e-4 --weight_decay 1e-2 --epochs 5

This will:
Train the CNN for 5 epochs
Print train/test loss and accuracy per epoch
Save:
    Best checkpoint: runs/mnist/best_<optimizer>.pt
    Loss & accuracy plots: loss_<optimizer>.png, acc_<optimizer>.png

# Weight-decay sweep on MNIST

powershell -ExecutionPolicy Bypass -File run_weight_decay_sweep.ps1

This runs:
Adam and AdamW
For multiple weight_decay values: 0, 1e-5, 1e-4, 5e-4, 1e-3
All runs append to sweep_results.csv

# Plot Accuracy vs Weight Decay (MNIST)
python src/plot_accuracy_vs_weight_decay.py

<!-- # Tabular Experiments (Linear & Logistic)
# Linear regression (MSE loss)
python src/train_tabular.py --task linear --optimizer adam  --lr 1e-3 --weight_decay 1e-3 --epochs 20
python src/train_tabular.py --task linear --optimizer adamw --lr 1e-3 --weight_decay 1e-3 --epochs 20

# Logistic regression (binary cross-entropy)
python src/train_tabular.py --task logistic --optimizer adam  --lr 1e-3 --weight_decay 1e-3 --epochs 20
python src/train_tabular.py --task logistic --optimizer adamw --lr 1e-3 --weight_decay 1e-3 --epochs 20

Each run:
Prints train/test loss per epoch
Saves best checkpoint to runs/tabular/best_<task>_<optimizer>.pt
Logs a row into:
runs/tabular/tabular_results.csv

# Plot tabular results
python src/plot_tabular_results.py -->



