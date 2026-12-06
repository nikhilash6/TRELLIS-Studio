# Real installer functions with fixture receipts only: no process, WSL or download.
$ErrorActionPreference='Stop'
$scripts=Join-Path $PSScriptRoot '..\installer\windows'
. (Join-Path $scripts 'Install-Components.ps1')
$tempRoot=[IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\')
$folder=Join-Path $tempRoot ('trellis-component-state-'+[Guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($folder)
try {
    $cases=0
    function Read-Host([string]$Prompt) { return $script:answer }
    foreach ($value in @('ACCEPT','accept','AcCePt','  accept  ')) {
        $script:answer=$value
        if (-not (Read-GuidedConsent 'Fixture terms')) { throw 'Explicit acceptance casing/spacing was rejected.' }
        $cases++
    }
    foreach ($value in @('',' ','yes','ACCEPTED','do not accept')) {
        $script:answer=$value
        if (Read-GuidedConsent 'Fixture terms') { throw 'A non-acceptance was treated as consent.' }
        $cases++
    }
    $setupStatePath=Join-Path $folder 'config\component-install.json'
    foreach ($previous in @('ready','failed','deferred','installing','missing')) {
        $setupState=@{schema=1;components=@{};licenses=@{dinov3='retained-evidence'};requested=@('pixal3d')}
        if ($previous -ne 'missing') { $setupState.components.pixal3d=@{status=$previous;message='Old attempt'} }
        $script:verified=0;$script:installed=0
        Invoke-GuidedComponent 'pixal3d' {$script:installed++} {$script:verified++}
        if ($script:verified -ne 1 -or $script:installed -ne 0 -or $setupState.components.pixal3d.status -ne 'ready') {
            throw "Current verification must reconcile the previous $previous state without installation."
        }
        if ((Read-GuidedSetupJson $setupStatePath).licenses.dinov3 -cne 'retained-evidence') { throw 'Reconciliation changed consent.' }
        $cases++
    }
    $script:verified=0;$script:installed=0
    Invoke-GuidedComponent 'pixal3d' {$script:installed++} {$script:verified++;throw 'Fixture missing file'}
    if ($script:verified -ne 1 -or $script:installed -ne 1 -or $setupState.components.pixal3d.status -ne 'ready') {
        throw 'An unsuccessful verification must prepare only the requested component.'
    }
    $cases++
    $script:verified=0;$script:installed=0
    Invoke-GuidedComponent 'pixal3d' {$script:installed++} {$script:verified++} 'Read and accept the current model agreement first.'
    if ($script:verified -ne 0 -or $script:installed -ne 0 -or $setupState.components.pixal3d.status -ne 'deferred') {
        throw 'Missing consent must defer both verification and installation without accepting it.'
    }
    $cases++
    Invoke-GuidedComponent 'pixal3d' {throw 'Fixture install failure'} {throw 'Fixture verify failure'}
    if ($setupState.components.pixal3d.status -ne 'failed' -or
        $setupState.licenses.dinov3 -cne 'retained-evidence') { throw 'Failure or consent evidence was lost.' }
    $cases++
    $launcher=Join-Path $scripts 'Launch-Installed.ps1'
    $parseErrors=$null;$parseTokens=$null
    $launcherAst=[Management.Automation.Language.Parser]::ParseFile($launcher,[ref]$parseTokens,[ref]$parseErrors)
    $waitFunction=$launcherAst.Find({param($node) $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Wait-ComponentReviewIdle'},$true)
    . ([scriptblock]::Create($waitFunction.Extent.Text))
    $script:answer='';$script:attempts=0
    if (-not (Wait-ComponentReviewIdle { $script:attempts++; if ($script:attempts -eq 1) { throw 'Fixture: Studio is still open' } }) -or $script:attempts -ne 2) { throw 'The handoff did not wait for explicit retry.' }
    $cases++
    $script:answer=' cancel ';$script:attempts=0
    if ((Wait-ComponentReviewIdle { $script:attempts++;throw 'Fixture: generation is active' }) -or $script:attempts -ne 1) { throw 'Cancelling the handoff should preserve running work.' }
    $cases++
    foreach ($name in @('Install-Studio.ps1','Start-Studio.ps1','installer/windows/Install-Components.ps1',
                        'installer/windows/Launch-Installed.ps1','installer/windows/Install-Kimodo.ps1')) {
        $errors=$null;$tokens=$null
        [void][Management.Automation.Language.Parser]::ParseFile((Join-Path (Split-Path $PSScriptRoot -Parent) $name),[ref]$tokens,[ref]$errors)
        if ($errors.Count) { throw "PowerShell syntax failed for $name`: $errors" }
    }
    Write-Host "PASS: $cases consent/reconciliation cases and five real PowerShell syntax checks; no runtime launched."
} finally {
    $resolved=[IO.Path]::GetFullPath($folder)
    if ((Split-Path -Parent $resolved) -cne $tempRoot -or
        (Split-Path -Leaf $resolved) -notmatch '^trellis-component-state-[0-9a-f]{32}$') { throw 'Unsafe fixture cleanup path.' }
    Remove-Item -LiteralPath $resolved -Recurse -Force
}
