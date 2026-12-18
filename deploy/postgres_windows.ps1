<#
.SYNOPSIS
  Give a Windows-hosted LiteLLM proxy the database that virtual keys need: a loopback-only
  PostgreSQL cluster run as a Windows service, a `litellm` role and database, and DATABASE_URL
  in the proxy's env file. Idempotent: each step is skipped when already done.

.DESCRIPTION
  LiteLLM answers "DB not connected" on /key/generate and refuses non-master keys when no
  database is configured, so per-caller keys with budgets need this. Steps:
    1. initdb (scram-sha-256, UTF8, superuser `postgres`) into -DataDir, unless it has PG_VERSION.
    2. postgresql.conf: listen_addresses = 'localhost', port = -Port. Nothing listens beyond loopback.
    3. Grant the service account (NT AUTHORITY\NetworkService) modify rights on -DataDir.
    4. Register and start the Windows service -ServiceName (start type automatic).
    5. Create role and database `litellm` (owner litellm) when missing.
    6. Append DATABASE_URL to -EnvFile when it has none. The host is `localhost`, not an IP literal,
       so deploy/check_deployment.py's no-ip-literal invariant still passes.
  Passwords are random, written only to files under -SecretsDir (ACL: the current user, SYSTEM and
  Administrators) and to -EnvFile; they are never printed.

  The proxy itself needs the `prisma` package pinned by its LiteLLM checkout (pyproject.toml) in its
  virtualenv, and a restart; LiteLLM applies its own migrations at start. See README "Virtual keys".

.EXAMPLE
  .\postgres_windows.ps1 -PgHome <pgsql-dir> -DataDir <data-dir> `
      -SecretsDir <secrets-dir> -EnvFile $env:LOCALAPPDATA\litellm\.env -Port 5433
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $PgHome,
    [Parameter(Mandatory)] [string] $DataDir,
    [Parameter(Mandatory)] [string] $SecretsDir,
    [Parameter(Mandatory)] [string] $EnvFile,
    [int] $Port = 5433,
    [string] $ServiceName = 'litellm-postgres',
    [string] $ServiceAccount = 'NT AUTHORITY\NetworkService'
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$bin = Join-Path $PgHome 'bin'
foreach ($exe in 'initdb.exe', 'pg_ctl.exe', 'psql.exe') {
    if (-not (Test-Path (Join-Path $bin $exe))) { throw "missing $exe under $bin" }
}

function New-Secret {
    $bytes = New-Object byte[] 24
    [System.Security.Cryptography.RandomNumberGenerator]::Fill($bytes)
    -join ($bytes | ForEach-Object { $_.ToString('x2') })
}

function Get-OrCreateSecret([string] $name) {
    $path = Join-Path $SecretsDir $name
    if (-not (Test-Path $path)) { Set-Content -Path $path -Value (New-Secret) -NoNewline -Encoding ascii }
    (Get-Content -Path $path -Raw).Trim()
}

# Secrets directory: owner, SYSTEM and Administrators only.
if (-not (Test-Path $SecretsDir)) { New-Item -ItemType Directory -Path $SecretsDir | Out-Null }
$me = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
& icacls $SecretsDir /inheritance:r /grant:r "${me}:(OI)(CI)F" 'SYSTEM:(OI)(CI)F' 'Administrators:(OI)(CI)F' | Out-Null
$superPw = Get-OrCreateSecret 'postgres.pw'
$appPw = Get-OrCreateSecret 'litellm.pw'

# 1. Cluster.
if (-not (Test-Path (Join-Path $DataDir 'PG_VERSION'))) {
    $pwFile = Join-Path $SecretsDir 'postgres.pw'
    & (Join-Path $bin 'initdb.exe') -D $DataDir -U postgres -A scram-sha-256 -E UTF8 --locale=C --pwfile=$pwFile
    if ($LASTEXITCODE -ne 0) { throw "initdb failed ($LASTEXITCODE)" }
    Write-Host "initdb: created $DataDir"
} else { Write-Host "initdb: $DataDir already initialised" }

# 2. Loopback only, chosen port.
$conf = Join-Path $DataDir 'postgresql.conf'
$text = Get-Content -Path $conf -Raw
$text = [regex]::Replace($text, "(?m)^#?\s*listen_addresses\s*=.*$", "listen_addresses = 'localhost'")
$text = [regex]::Replace($text, "(?m)^#?\s*port\s*=.*$", "port = $Port")
Set-Content -Path $conf -Value $text -NoNewline -Encoding utf8

# 3. Service account rights on the data directory.
& icacls $DataDir /grant "${ServiceAccount}:(OI)(CI)M" | Out-Null

# 4. Service.
if (-not (Get-Service -Name $ServiceName -ErrorAction SilentlyContinue)) {
    & (Join-Path $bin 'pg_ctl.exe') register -N $ServiceName -U $ServiceAccount -D $DataDir -S auto -w
    if ($LASTEXITCODE -ne 0) { throw "pg_ctl register failed ($LASTEXITCODE)" }
}
if ((Get-Service -Name $ServiceName).Status -ne 'Running') { Start-Service -Name $ServiceName }
Write-Host "service: $ServiceName $((Get-Service -Name $ServiceName).Status)"

# 5. Role and database.
$env:PGPASSWORD = $superPw
try {
    $psql = Join-Path $bin 'psql.exe'
    $common = @('-h', 'localhost', '-p', "$Port", '-U', 'postgres', '-d', 'postgres', '-v', 'ON_ERROR_STOP=1', '-tAq')
    $hasRole = & $psql @common -c "SELECT 1 FROM pg_roles WHERE rolname = 'litellm'"
    if ($hasRole -ne '1') {
        # The password is passed through a psql variable, so it never appears in the command line.
        "CREATE ROLE litellm LOGIN PASSWORD :'pw';" | & $psql @common -v "pw=$appPw" -f -
        if ($LASTEXITCODE -ne 0) { throw 'create role failed' }
        Write-Host 'role: litellm created'
    } else { Write-Host 'role: litellm exists' }
    $hasDb = & $psql @common -c "SELECT 1 FROM pg_database WHERE datname = 'litellm'"
    if ($hasDb -ne '1') {
        & $psql @common -c 'CREATE DATABASE litellm OWNER litellm'
        if ($LASTEXITCODE -ne 0) { throw 'create database failed' }
        Write-Host 'database: litellm created'
    } else { Write-Host 'database: litellm exists' }
} finally { Remove-Item Env:\PGPASSWORD -ErrorAction SilentlyContinue }

# 6. DATABASE_URL for the proxy.
$envText = if (Test-Path $EnvFile) { Get-Content -Path $EnvFile -Raw } else { '' }
if ($envText -match '(?m)^\s*DATABASE_URL\s*=') {
    Write-Host "env: DATABASE_URL already set in $EnvFile (left unchanged)"
} else {
    $sep = if ($envText -and -not $envText.EndsWith("`n")) { "`r`n" } else { '' }
    Add-Content -Path $EnvFile -Value "${sep}DATABASE_URL=postgresql://litellm:${appPw}@localhost:${Port}/litellm" -Encoding utf8
    Write-Host "env: DATABASE_URL appended to $EnvFile"
}
