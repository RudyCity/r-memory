# r-memory installer (Windows PowerShell).
#
#   powershell -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/RudyCity/r-memory/main/install.ps1 | iex"
#
# Downloads the latest GitHub release tarball, verifies its SHA-256
# against the release SHA256SUMS.txt when present, installs production
# dependencies, and creates r-memory*.cmd wrappers in
# %LOCALAPPDATA%\Programs\r-memory\bin. Requires bun or node >= 18.
# Pass -AddToPath to append the bin directory to your user PATH.

param([switch]$AddToPath)

$ErrorActionPreference = 'Stop'
$Repo = 'RudyCity/r-memory'
$Prefix = Join-Path $env:LOCALAPPDATA 'Programs\r-memory'
$Lib = Join-Path $Prefix 'lib\r-memory'

$Runtime = if (Get-Command bun -ErrorAction SilentlyContinue) { 'bun' }
  elseif (Get-Command node -ErrorAction SilentlyContinue) { 'node' }
  else { throw 'r-memory: bun or node >= 18 is required' }

Write-Host "r-memory: resolving latest release from $Repo ..."
$release = Invoke-RestMethod "https://api.github.com/repos/$Repo/releases/latest" -Headers @{ 'User-Agent' = 'r-memory-installer' }
$asset = $release.assets | Where-Object { $_.name -like '*.tgz' } | Select-Object -First 1
if (-not $asset) { throw 'r-memory: no .tgz asset on the latest release' }

$Tmp = Join-Path $env:TEMP ("r-memory-install-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force $Tmp | Out-Null
try {
  $tgz = Join-Path $Tmp $asset.name
  Write-Host "r-memory: downloading $($asset.name) ..."
  Invoke-WebRequest $asset.browser_download_url -OutFile $tgz

  $sums = $release.assets | Where-Object { $_.name -eq 'SHA256SUMS.txt' } | Select-Object -First 1
  if ($sums) {
    Write-Host 'r-memory: verifying SHA-256 ...'
    Invoke-WebRequest $sums.browser_download_url -OutFile (Join-Path $Tmp 'SHA256SUMS.txt')
    $expected = (Select-String -Path (Join-Path $Tmp 'SHA256SUMS.txt') -Pattern ([regex]::Escape($asset.name)) | Select-Object -First 1).Line.Split()[0]
    $actual = (Get-FileHash $tgz -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($expected -and $actual -ne $expected.ToLowerInvariant()) { throw 'r-memory: SHA-256 mismatch' }
  }

  Write-Host "r-memory: installing into $Lib ..."
  if (Test-Path $Lib) { Remove-Item -Recurse -Force $Lib }
  New-Item -ItemType Directory -Force $Lib | Out-Null
  tar -xzf $tgz -C $Lib --strip-components=1
  if ($LASTEXITCODE -ne 0) { throw 'r-memory: tar extraction failed' }

  Push-Location $Lib
  try {
    if ($Runtime -eq 'bun') { bun install --production --ignore-scripts | Out-Null }
    else { npm install --omit=dev | Out-Null }
  } finally { Pop-Location }

  $Bin = Join-Path $Prefix 'bin'
  New-Item -ItemType Directory -Force $Bin | Out-Null
  $map = @{ 'r-memory' = 'cli.js'; 'r-memory-mcp' = 'mcp.js'; 'r-memory-serve' = 'server.js' }
  foreach ($name in $map.Keys) {
    $entry = $map[$name]
    $cmd = "@echo off`r`n$Runtime `"$Lib\dist\$entry`" %*`r`n"
    Set-Content (Join-Path $Bin "$name.cmd") $cmd -Encoding ascii
  }

  if ($AddToPath) {
    $userPath = [Environment]::GetEnvironmentVariable('PATH', 'User')
    if ($userPath -notlike "*$Bin*") {
      [Environment]::SetEnvironmentVariable('PATH', "$userPath;$Bin", 'User')
      Write-Host "r-memory: added $Bin to your user PATH (restart your terminal)."
    }
  }
  Write-Host "r-memory: installed. Run: r-memory recall ""deploy window"""
} finally {
  Remove-Item -Recurse -Force $Tmp -ErrorAction SilentlyContinue
}
