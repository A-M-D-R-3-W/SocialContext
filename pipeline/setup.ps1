param(
    [string]$Python = "python",
    [ValidateSet("nvidia", "cpu")]
    [string]$Device = "nvidia"
)

$ErrorActionPreference = "Stop"
$venvDirectory = Join-Path $PSScriptRoot ".venv"
if ($Device -eq "cpu") {
    $venvDirectory = Join-Path $PSScriptRoot ".venv-cpu"
}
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

$torchIndex = "https://download.pytorch.org/whl/cu128"
if ($Device -eq "cpu") {
    $torchIndex = "https://download.pytorch.org/whl/cpu"
}
& $venvPython -m pip install torch==2.7.1 torchvision==0.22.1 --index-url $torchIndex
if ($LASTEXITCODE -ne 0) { throw "Could not install PyTorch for $Device." }

& $venvPython -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "Could not install pipeline dependencies." }

& $venvPython -m pip check
if ($LASTEXITCODE -ne 0) { throw "The installed dependencies are incompatible." }

if ($Device -eq "cpu") {
    & $venvPython -c "import torch; print('PyTorch:', torch.__version__); x = torch.ones(1, device='cpu'); print('CPU test:', (x + x).item())"
} else {
    & $venvPython -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable: check the NVIDIA driver.'; print('PyTorch:', torch.__version__); x = torch.ones(1, device='cuda:0'); print('GPU:', torch.cuda.get_device_name(0), '| CUDA test:', (x + x).item())"
}
if ($LASTEXITCODE -ne 0) { throw "The $Device functionality check failed." }

Write-Host "Setup complete. From the repository root, run:"
Write-Host "& '$venvPython' .\pipeline\yolo26_socialcontextpipeline_simplified.py --max-frames 10"
