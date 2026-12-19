# Run 2: fine-tune train-23 at 1024 px (CLAHE + blur 5, same preprocessing as train-23).
# Runs in the foreground so the progress bar is visible; keep this terminal open.
# Stop with Ctrl+C. Resume after an interruption (Ctrl+C, shutdown, crash):
#   .venv\Scripts\python.exe scripts\train_detector.py --resume --name ft_baseline_1024
# Keep the laptop plugged in and set Sleep to "Never" while it trains.
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
& $py scripts\train_detector.py `
  --data experiments\ablation\baseline_1024\dataset_nc2.yaml `
  --weights runs\detect\train-23\weights\best.pt `
  --imgsz 1024 --batch 4 --epochs 40 --patience 10 `
  --name ft_baseline_1024
"Selesai. Hasil per epoch: runs\detect\ft_baseline_1024\results.csv"
