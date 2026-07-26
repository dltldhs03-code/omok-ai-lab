$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $projectRoot
python -m training.train --model resnet8-96 --epochs 20 --batch-size 128 --workers 2
