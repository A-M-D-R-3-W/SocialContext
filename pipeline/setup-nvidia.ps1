param(
    [string]$Python = "python"
)

# Preserve the original NVIDIA setup command.
& (Join-Path $PSScriptRoot "setup.ps1") -Python $Python -Device nvidia
