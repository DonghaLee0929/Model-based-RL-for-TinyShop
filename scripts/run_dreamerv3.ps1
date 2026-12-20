# Training (DreamerV3 schedule, agent/dreamerv3.py). Example:
#   .\scripts\run_dreamerv3.ps1 -Logdir results\run -Processes 16
#   .\scripts\run_dreamerv3.ps1 -Logdir results\run -Processes 16 -Extra "dreamerv3.train_ratio=128"
param([string]$Logdir = "results\run_dreamerv3", [int]$Processes = 4, [string[]]$Extra = @(), [switch]$Resume)
$env:PYTHONIOENCODING = "utf-8"
Set-Location (Split-Path $PSScriptRoot -Parent)
$a = @("-m", "agent.train", "--logdir", $Logdir)
if ($Resume) { $a += "--resume" }
$a += "collect.processes=$Processes"
$a += $Extra
python @a
