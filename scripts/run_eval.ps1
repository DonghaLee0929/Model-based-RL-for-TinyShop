# HW2-condition evaluation (seed 42, 101 daily batches) + world-model checks. Example:
#   .\scripts\run_eval.ps1 -Logdir results\run -Rules
param([string]$Logdir = "results\run", [string]$Ckpt = "latest.pt", [switch]$Rules)
$env:PYTHONIOENCODING = "utf-8"
Set-Location (Split-Path $PSScriptRoot -Parent)
$a = @("-m", "agent.evaluate", "--logdir", $Logdir, "--ckpt", $Ckpt)
if ($Rules) { $a += "--rules" }
python @a
