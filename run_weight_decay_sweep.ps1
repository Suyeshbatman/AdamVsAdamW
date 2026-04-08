# run_weight_decay_sweep.ps1
# $optimizers = @("adam", "adamw")
# $decays = @(0, 1e-5, 1e-4, 5e-4, 1e-3)
# $lr = 3e-4
# $epochs = 5

# foreach ($opt in $optimizers) {
#     Write-Host "===== Running optimizer: $opt ====="
#     foreach ($wd in $decays) {
#         Write-Host ">>> Training with weight_decay=$wd"
#         python src/train_mnist.py --optimizer $opt --lr $lr --weight_decay $wd --epochs $epochs
#     }
# }


# run_weight_decay_sweep.ps1
$optimizers = @("adam", "adamw")
$decays = @(0, 1e-5, 1e-4, 5e-4, 1e-3)
$lr = 3e-4
$epochs = 5

# ensure output dir exists
$logDir = "runs\mnist\logs"
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir | Out-Null }

foreach ($opt in $optimizers) {
    Write-Host "===== Running optimizer: $opt ====="
    foreach ($wd in $decays) {
        # normalize filename (e.g., 1e-05 -> 1e-05)
        $wdStr = ($wd.ToString()).Replace('.', 'p')
        $logFile = Join-Path $logDir ("${opt}_wd-${wdStr}.txt")

        Write-Host ">>> Training with weight_decay=$wd (logging to $logFile)"
        python src/train_mnist.py --optimizer $opt --lr $lr --weight_decay $wd --epochs $epochs `
          *>&1 | Tee-Object -FilePath $logFile
    }
}
