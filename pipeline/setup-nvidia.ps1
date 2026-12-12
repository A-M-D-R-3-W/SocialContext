param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$venvDirectory = Join-Path $PSScriptRoot ".venv"
$venvPython = Join-Path $venvDirectory "Scripts/python.exe"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "Install Git and make sure it is on PATH before running setup."
}

& $Python -c "import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12), 'Use Python 3.10, 3.11, or 3.12.'"
if ($LASTEXITCODE -ne 0) { throw "A supported Python interpreter is required. Use -Python to select it." }

if (-not (Test-Path -LiteralPath $venvPython)) {
    & $Python -m venv $venvDirectory
    if ($LASTEXITCODE -ne 0) { throw "Could not create the virtual environment." }
}

& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "Could not update pip." }

# CUDA 12.8 supports the RTX 50 series as well as the older NVIDIA card in this machine.
& $venvPython -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw "Could not install CUDA PyTorch." }

& $venvPython -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "Could not install pipeline dependencies." }

& $venvPython -m pip check
if ($LASTEXITCODE -ne 0) { throw "The installed dependencies are incompatible." }

& $venvPython -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable: check the NVIDIA driver.'; print('PyTorch:', torch.__version__); x = torch.ones(1, device='cuda:0'); print('GPU:', torch.cuda.get_device_name(0), '| CUDA test:', (x + x).item())"
if ($LASTEXITCODE -ne 0) { throw "The NVIDIA functionality check failed." }

Write-Host "Setup complete. From the repository root, run:"
Write-Host '.\pipeline\.venv\Scripts\python.exe .\pipeline\yolo26_socialcontextpipeline_simplified.py --max-frames 10'
