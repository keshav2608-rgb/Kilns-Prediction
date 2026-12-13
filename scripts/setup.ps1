$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed.' }
}
$projectPython = Join-Path (Get-Location) '.venv\Scripts\python.exe'
& $projectPython -m pip install --disable-pip-version-check --retries 0 --only-binary=:all: -r requirements-laptop.in
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed; no lock file generated.' }
& $projectPython scripts/check_setup.py
if ($LASTEXITCODE -ne 0) { throw 'Environment checks failed; no lock file generated.' }
& $projectPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency consistency check failed.' }
& $projectPython -c "import pathlib,subprocess,sys; pathlib.Path('requirements-laptop.lock.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')"
if ($LASTEXITCODE -ne 0) { throw 'Lock generation failed.' }
& $projectPython -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw 'Integrity tests failed.' }
& $projectPython scripts/check_setup.py
if ($LASTEXITCODE -ne 0) { throw 'Final environment check failed.' }
Write-Output 'Environment ready. Next: .\.venv\Scripts\python.exe scripts/download_data.py'
