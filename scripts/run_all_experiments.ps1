# Batch runner for all 14 main experiments (Exp-1 x2, Exp-2 x6, Exp-3 x6)
param(
    [ValidateSet("all", "exp1", "exp2", "exp3_keep", "exp3_strip", "neural")]
    [string]$Stage = "all"
)

$ErrorActionPreference = "Stop"
$py = "E:\conda\envs\matharxiv_proj\python.exe"
$env:HF_HOME = "E:\cache\huggingface"
$env:TORCH_HOME = "E:\cache\torch"
$env:TOKENIZERS_PARALLELISM = "false"
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_DISABLE_XET = "1"

$seeds = @(42, 2026, 7)

function Run-Train([string]$Config, [int]$Seed) {
    Write-Host "`n>>> Training $Config (seed=$Seed) at $(Get-Date -Format 'HH:mm:ss')"
    & $py -m mal.training.train --config $Config --seed $Seed
    if ($LASTEXITCODE -ne 0) {
        throw "Training failed for $Config seed=$Seed (exit=$LASTEXITCODE)"
    }
}

if ($Stage -in @("all", "exp1")) {
    Run-Train "configs/exp1_tfidf_keep.yaml" 42
    Run-Train "configs/exp1_tfidf_strip.yaml" 42
}

if ($Stage -in @("all", "exp2", "neural")) {
    foreach ($s in $seeds) {
        Run-Train "configs/exp2_textcnn_keep.yaml" $s
        Run-Train "configs/exp2_textcnn_strip.yaml" $s
    }
}

if ($Stage -in @("all", "exp3_keep", "neural")) {
    foreach ($s in $seeds) {
        Run-Train "configs/exp3_scibert_keep.yaml" $s
    }
}

if ($Stage -in @("all", "exp3_strip", "neural")) {
    foreach ($s in $seeds) {
        Run-Train "configs/exp3_scibert_strip.yaml" $s
    }
}

Write-Host "`n>>> Updating Val summary CSVs..."
& $py -m mal.evaluation.summarize
Write-Host ">>> Batch stage '$Stage' completed cleanly at $(Get-Date -Format 'HH:mm:ss')"
