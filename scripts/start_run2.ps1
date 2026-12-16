# Run 2: fine-tune train-23 at 1024 px (CLAHE + blur 5, same preprocessing as train-23).
# Starts detached; the terminal may be closed. Keep the laptop plugged in and awake.
# Resume after an interruption:
#   .venv\Scripts\python.exe scripts\train_detector.py --resume --name ft_baseline_1024
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$args = @(
  "scripts\train_detector.py",
  "--data", "experiments\ablation\baseline_1024\dataset_nc2.yaml",
  "--weights", "runs\detect\train-23\weights\best.pt",
  "--imgsz", "1024", "--batch", "4", "--epochs", "40", "--patience", "10",
  "--name", "ft_baseline_1024"
)
$p = Start-Process -FilePath $py -ArgumentList $args -WorkingDirectory $root -WindowStyle Hidden -PassThru `
  -RedirectStandardOutput "experiments\train_ft_baseline_1024.log" `
  -RedirectStandardError "experiments\train_ft_baseline_1024.err.log"
"Run 2 started, PID $($p.Id). Progress: runs\detect\ft_baseline_1024\results.csv"
