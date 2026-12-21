# One pass of the Cairn loop. As shipped it only writes files under -Out: no router label, no Loci finding, no project.
# Switch on per effect with -WriteLabels and -Promote; both do nothing until the grader in the loop policy qualifies.
param(
    [Parameter(Mandatory)][string]$Code,          # a pinned checkout of this repository
    [Parameter(Mandatory)][string]$Trial,         # holds collected\, pipeline_policy.json, loop_policy.json
    [string]$Out = (Join-Path $Trial 'loop'),
    [string]$LearnDir, [string]$LociUrl, [string[]]$CostLedger = @(),
    [switch]$WriteLabels, [switch]$Promote
)
$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force $Out | Out-Null
Set-Location $Code
$a = @('-m', 'loci_litellm.cairn_loop', '--workdir', (Join-Path $Trial 'collected'), '--out', $Out,
       '--policy', (Join-Path $Trial 'pipeline_policy.json'), '--loop-policy', (Join-Path $Trial 'loop_policy.json'))
if ($LearnDir) { $a += '--learn-dir', $LearnDir }
if ($LociUrl) { $a += '--loci-url', $LociUrl }
foreach ($file in $CostLedger) { $a += '--cost-ledger', $file }
if ($WriteLabels) { $a += '--write-labels' }
if ($Promote) { $a += '--promote' }
$text = & py @a 2>&1
$exit = $LASTEXITCODE
Set-Content -Path (Join-Path $Out 'last_run.txt') -Value (@("$(Get-Date -Format s) exit=$exit") + $text)
exit $exit
