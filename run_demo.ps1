param(
    [string[]]$InputPixc = @(),
    [string]$Date = '2023-10-22',
    [string]$Output = 'outputs/demo_20231022',
    [string]$Python = 'python',
    [switch]$ConfirmInputs
)
Push-Location $PSScriptRoot
try {
    if ($InputPixc.Count -eq 0) {
        $manifest = Get-Content -Raw (Join-Path $PSScriptRoot 'demo_inputs.json') | ConvertFrom-Json
        if ($Date -ne $manifest.date) {
            throw 'Supply -InputPixc explicitly when choosing a date other than the default demo date.'
        }
        $InputPixc = @($manifest.files | ForEach-Object {
            Join-Path (Join-Path $PSScriptRoot $manifest.relative_directory) $_.name
        })
    }
    $demoArgs = @('-m', 'stair.cli', '--date', $Date, '--input') + $InputPixc + @('--output', $Output)
    if ($ConfirmInputs) { $demoArgs += '--confirm-inputs' }
    & $Python @demoArgs
    if ($LASTEXITCODE -ne 0) { throw "Demo failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}
