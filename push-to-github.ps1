<#
.SYNOPSIS
    Commit the SmartVoyage project and push it to GitHub.

.DESCRIPTION
    Uses the existing "origin" remote when present. If it is missing, pass
    -RemoteUrl or enter it when prompted. The script refuses to commit common
    sensitive files (for example .env, private keys, and credential files).

.EXAMPLE
    .\push-to-github.ps1

.EXAMPLE
    .\push-to-github.ps1 -RemoteUrl https://github.com/your-id/SmartVoyage.git
#>

[CmdletBinding()]
param(
    [string]$RemoteUrl,
    [string]$Branch = 'main',
    [string]$CommitMessage = 'chore: upload SmartVoyage project',
    [string]$UserName,
    [string]$UserEmail
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Fail([string]$Message) {
    Write-Host "ERROR: $Message" -ForegroundColor Red
    exit 1
}

function Get-GitConfigValue([string]$Key) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $value = & git config --get $Key 2>$null
        if ($LASTEXITCODE -ne 0) { return $null }
        if ($null -eq $value) { return $null }
        return ([string]($value | Select-Object -First 1)).Trim()
    }
    finally {
        $ErrorActionPreference = $previous
    }
}

function Invoke-GitQuiet([string[]]$Arguments) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $null = & git @Arguments 2>&1
        return $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previous
    }
}

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Fail 'Git is not installed or is not available in PATH.'
}

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $root

if (-not (Test-Path -LiteralPath (Join-Path $root '.git'))) {
    Write-Host 'No Git repository found here. Initializing one...'
    $initExit = Invoke-GitQuiet -Arguments @('init', '-q')
    if ($initExit -ne 0) { Fail 'git init failed.' }
}

if ([string]::IsNullOrWhiteSpace($Branch) -or $Branch -notmatch '^[A-Za-z0-9._/-]+$') {
    Fail 'The branch name is invalid.'
}

$currentBranch = & git branch --show-current
if ($LASTEXITCODE -ne 0) { Fail 'Could not read the current branch.' }
$currentBranch = ([string]($currentBranch | Select-Object -First 1)).Trim()
if ([string]::IsNullOrWhiteSpace($currentBranch) -or $currentBranch -ne $Branch) {
    $checkoutExit = Invoke-GitQuiet -Arguments @('checkout', '-B', $Branch)
    if ($checkoutExit -ne 0) { Fail "Could not switch to branch '$Branch'." }
}

# Make sure a commit identity exists for this repository.
$configuredName = Get-GitConfigValue 'user.name'
if ([string]::IsNullOrWhiteSpace($UserName)) { $UserName = $configuredName }
if ([string]::IsNullOrWhiteSpace($UserName)) {
    $UserName = Read-Host 'Git user.name is not configured. Enter the name to use'
}
if ([string]::IsNullOrWhiteSpace($UserName)) { Fail 'A Git user.name is required.' }

$configuredEmail = Get-GitConfigValue 'user.email'
if ([string]::IsNullOrWhiteSpace($UserEmail)) { $UserEmail = $configuredEmail }
if ([string]::IsNullOrWhiteSpace($UserEmail)) {
    $UserEmail = Read-Host 'Git user.email is not configured. Enter the email to use'
}
if ([string]::IsNullOrWhiteSpace($UserEmail)) { Fail 'A Git user.email is required.' }

if ([string]::IsNullOrWhiteSpace($configuredName) -or $configuredName -ne $UserName.Trim()) {
    & git config user.name $UserName.Trim()
    if ($LASTEXITCODE -ne 0) { Fail 'Could not save local Git user.name.' }
}
if ([string]::IsNullOrWhiteSpace($configuredEmail) -or $configuredEmail -ne $UserEmail.Trim()) {
    & git config user.email $UserEmail.Trim()
    if ($LASTEXITCODE -ne 0) { Fail 'Could not save local Git user.email.' }
}

# Resolve the remote to push to.
$remotes = @(& git remote)
$hasOrigin = $remotes -contains 'origin'
if (-not $hasOrigin) {
    if ([string]::IsNullOrWhiteSpace($RemoteUrl)) {
        $RemoteUrl = Read-Host 'Enter the GitHub repository URL (for example, https://github.com/you/SmartVoyage.git)'
    }
    if ([string]::IsNullOrWhiteSpace($RemoteUrl)) { Fail 'A Git remote URL is required.' }
    & git remote add origin $RemoteUrl.Trim()
    if ($LASTEXITCODE -ne 0) { Fail 'Could not add the origin remote.' }
    Write-Host 'Added remote origin.'
}
elseif (-not [string]::IsNullOrWhiteSpace($RemoteUrl)) {
    $existingUrl = & git remote get-url origin
    if ($LASTEXITCODE -ne 0) { Fail 'Could not read the origin remote URL.' }
    if (([string]$existingUrl).Trim() -ne $RemoteUrl.Trim()) {
        & git remote set-url origin $RemoteUrl.Trim()
        if ($LASTEXITCODE -ne 0) { Fail 'Could not update the origin remote URL.' }
        Write-Host 'Updated remote origin.'
    }
}

# Stage everything and check the staged file names before committing.
& git add -A
if ($LASTEXITCODE -ne 0) { Fail 'git add -A failed.' }

$stagedOutput = @(& git diff --cached --name-only --diff-filter=ACMR)
if ($LASTEXITCODE -ne 0) { Fail 'Could not inspect staged files.' }
$staged = @($stagedOutput | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
$sensitive = @($staged | Where-Object {
    $path = ($_ -replace '\\', '/')
    $isEnvFile = $path -match '(^|/)\.env(\..+)?$'
    $isAllowedExample = $path -match '(^|/)\.env\.example$'
    $looksSecret = $path -match '(?i)\.(pem|key|p12|pfx|crt|cer|jks|keystore)$' `
        -or $path -match '(?i)(^|/)(credentials|secrets)\.(json|ya?ml|toml)$' `
        -or $path -match '(?i)(^|/)id_(rsa|dsa|ecdsa|ed25519)$'
    return (($isEnvFile -and -not $isAllowedExample) -or $looksSecret)
})
if ($sensitive.Count -gt 0) {
    & git rm --cached --quiet -- $sensitive | Out-Null
    Write-Host 'Refusing to commit potentially sensitive files:' -ForegroundColor Red
    $sensitive | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
    Write-Host 'Add them to .gitignore, make sure they are not tracked, and run the script again.'
    exit 1
}

& git diff --cached --quiet
$diffExit = $LASTEXITCODE
if ($diffExit -eq 1) {
    & git commit -m $CommitMessage
    if ($LASTEXITCODE -ne 0) { Fail 'git commit failed.' }
    Write-Host ("Committed $($staged.Count) changed file(s).") -ForegroundColor Cyan
}
elseif ($diffExit -eq 0) {
    Write-Host 'No new changes to commit.'
}
else {
    Fail 'Could not inspect the staged changes.'
}

Write-Host "Pushing branch '$Branch' to origin..."
& git push -u origin $Branch
if ($LASTEXITCODE -ne 0) {
    Write-Host ''
    Write-Host 'Push failed.' -ForegroundColor Red
    Write-Host 'If the remote already has commits, integrate them first:'
    Write-Host "    git pull --rebase origin $Branch"
    Write-Host 'Resolve any conflicts, then run this script again.'
    Write-Host 'If GitHub asks for authentication, sign in with Git Credential Manager or run: gh auth login'
    exit 1
}

Write-Host "Done. Branch '$Branch' has been pushed to GitHub." -ForegroundColor Green
exit 0
