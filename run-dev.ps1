<#
  run-dev.ps1 - open the exgentic dev container from Windows.

    .\run-dev.ps1                    # interactive bash in the container (cwd /app)
    .\run-dev.ps1 exgentic --help    # run a single command instead
    .\run-dev.ps1 pytest tests/core -q

  Bind mount : this repository -> /app
  Volumes    : exgentic-venv -> /app/.venv, exgentic-state -> /root/.exgentic
  .env       : passed with --env-file when present (never baked into the image)

  Overrides: $env:EXGENTIC_IMAGE, $env:EXGENTIC_WSL_DISTRO, $env:EXGENTIC_PORTS
#>
[CmdletBinding()]
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Command)

# Native commands write progress/warnings to stderr (wsl.exe always prints a
# NAT-mode notice), so keep this at Continue and check $LASTEXITCODE instead.
$ErrorActionPreference = 'Continue'

$repo  = Split-Path -Parent $MyInvocation.MyCommand.Path
$image = if ($env:EXGENTIC_IMAGE) { $env:EXGENTIC_IMAGE } else { 'exgentic:dev' }
$distro = $env:EXGENTIC_WSL_DISTRO
$ports = if ($env:EXGENTIC_PORTS) { $env:EXGENTIC_PORTS } else { '8080:8080' }

# C:\x\y -> /mnt/c/x/y
function ConvertTo-WslPath([string]$Path) {
    $full = [IO.Path]::GetFullPath($Path) -replace '\\', '/'
    if ($full -match '^([A-Za-z]):(.*)$') { return "/mnt/$($Matches[1].ToLower())$($Matches[2])" }
    throw "Not a local drive path: $Path"
}
$repoWsl = ConvertTo-WslPath $repo

$wsl = @()
if ($distro) { $wsl += @('-d', $distro) }
$wsl += @('-u', 'ashy', '--')
$docker = $wsl + @('docker')

& wsl.exe @docker image inspect $image 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Image $image not found - building it (first run only, a few minutes)..."
    & wsl.exe @docker build -t $image $repoWsl
    if ($LASTEXITCODE -ne 0) { throw "docker build failed" }
}

# -it only when a real console is attached (so `run-dev.ps1 cmd` also works
# from scripts / redirected shells).
$tty = if ([Console]::IsInputRedirected -or [Console]::IsOutputRedirected) { @('-i') } else { @('-it') }

$run = $docker + @(
    'run', '--rm') + $tty + @(
    '-v', "${repoWsl}:/app",
    '-v', 'exgentic-venv:/app/.venv',
    '-v', 'exgentic-state:/root/.exgentic',
    '--add-host=host.docker.internal:host-gateway',
    '-p', $ports,
    '-w', '/app'
)
if (Test-Path (Join-Path $repo '.env')) { $run += @('--env-file', "$repoWsl/.env") }
$run += $image
$run += if ($Command) { $Command } else { @('bash') }

& wsl.exe @run
exit $LASTEXITCODE
