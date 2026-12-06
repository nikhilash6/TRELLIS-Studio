$ErrorActionPreference='Stop'
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$scriptPath=Join-Path $root 'installer\windows\check-idle.ps1'
$tokens=$null; $errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($scriptPath,[ref]$tokens,[ref]$errors)
if ($errors.Count) { throw ($errors | Out-String) }
# Load functions only. The production entry point, process discovery, HTTP calls,
# and termination commands never run outside the synthetic mocks below.
foreach ($function in $ast.FindAll({param($node) $node -is [Management.Automation.Language.FunctionDefinitionAst]},$false)) {
    . ([scriptblock]::Create($function.Extent.Text))
}
$taskRoot='C:\synthetic\Studio Path'
$taskApiPort=47860
$taskScripts=@{app='app.py';bridge='trellis_mcp.py';setup='Install-Studio.ps1';pixal='pixal3d_setup.py';
    launcher='installer\windows\Launch-Installed.ps1';server='server_app.py';serverSetup='server_setup.py'}
$IgnoreCurrentProcess=$false; $IgnoreTray=$false
$script:checks=0
function Check([bool]$Condition,[string]$Message) {
    $script:checks++
    if (-not $Condition) { throw $Message }
}
function Reject([scriptblock]$Code,[string]$Match) {
    $script:checks++
    try { & $Code; throw 'Expected rejection was absent.' }
    catch { if ($_.Exception.Message -notmatch $Match) { throw } }
}
function New-Owner([int]$Id,[int]$Parent,[string]$Role,[string]$Arguments='') {
    [pscustomobject]@{ProcessId=$Id;ParentProcessId=$Parent;
        CreationDate=([datetime]'2026-01-01T00:00:00Z').AddSeconds($Id);
        ExecutablePath='C:\synthetic\Python\python.exe';
        CommandLine=('"C:\synthetic\Python\python.exe" -u "'+(Join-Path $taskRoot $taskScripts[$Role])+'" '+$Arguments)}
}
function New-Listener([int]$Port,[int]$Owner,[string]$Address='127.0.0.1') {
    [pscustomobject]@{LocalPort=$Port;OwningProcess=$Owner;LocalAddress=$Address}
}
function Get-CimInstance {
    param($ClassName,$Filter)
    if ($ClassName -ne 'Win32_Process') { throw 'Unexpected mocked CIM class.' }
    if ($Filter -like 'Name LIKE*') { return @($script:owners.Values) }
    $match=[regex]::Match($Filter,'^ProcessId=(\d+)$')
    if (-not $match.Success) { throw 'Unexpected mocked process filter.' }
    return $script:owners[[int]$match.Groups[1].Value]
}
function Get-NetTCPConnection {
    param($State,$LocalAddress,$LocalPort,$ErrorAction)
    if ($State -ne 'Listen' -or $LocalAddress -ne '127.0.0.1') { throw 'Unexpected mocked listener query.' }
    return @($script:listeners | Where-Object { $_.LocalAddress -eq $LocalAddress -and (-not $LocalPort -or $_.LocalPort -eq $LocalPort) })
}
function Invoke-RestMethod {
    param($Uri,$TimeoutSec,$Method)
    $script:requests+=@($Uri)
    if ($Uri -eq 'http://127.0.0.1:47861/health') { return $script:health }
    if ($Uri -eq 'http://127.0.0.1:47860/api/status') { return $script:state }
    throw 'Unexpected mocked HTTP request; no network request was made.'
}
function Get-Process {
    param($Id,$ErrorAction)
    if ($Id -ne 102) { throw 'Unexpected mocked process handle.' }
    $process=[pscustomobject]@{Id=$Id;Handle=900102}
    $process | Add-Member ScriptMethod WaitForExit { param($Timeout) $script:waited+=@($Timeout); return $true }
    return $process
}
function Stop-Process {
    param($InputObject)
    $script:stopped+=@($InputObject.Id)
}
function Reset-Fixture {
    $script:owners=@{
        101=(New-Owner 101 90 'bridge' '--transport streamable-http');
        102=(New-Owner 102 101 'bridge' '--transport streamable-http');
        201=(New-Owner 201 90 'app');202=(New-Owner 202 201 'app')}
    $script:listeners=@((New-Listener 47861 102),(New-Listener 47860 202))
    $script:health=[pscustomobject]@{service='trellis-studio-mcp';transport='streamable-http';api_url='http://127.0.0.1:47860'}
    $script:state=[pscustomobject]@{local=$true;active=$false;export_active=$false}
    $script:requests=@();$script:stopped=@();$script:waited=@()
}
function Find-FixtureListener([string]$Role) {
    Get-LocalStudioListener $Role @(Get-StudioProcesses) $script:listeners
}

foreach ($role in @('app','bridge','pixal','server','serverSetup')) {
    $path=Join-Path $taskRoot $taskScripts[$role]
    Check (Test-StudioArgument ('"C:\synthetic\Python\python.exe" -IB -u "'+$path+'"') $role) 'Exact quoted Python script must be recognized.'
    Check (-not (Test-StudioArgument ('python.exe "'+$path+'.old"') $role)) 'A path suffix must not match.'
    Check (-not (Test-StudioArgument ('python.exe -c "'+$path+'"') $role)) 'A path inside Python code is not ownership.'
    Check (-not (Test-StudioArgument ('python.exe -m "'+$path+'"') $role)) 'A module argument is not script ownership.'
    Check (-not (Test-StudioArgument ('python.exe --unrelated "'+$path+'"') $role)) 'Unknown preceding options must fail closed.'
    Check (-not (Test-StudioArgument ('python.exe '+$path) $role)) 'An unquoted path containing spaces is not an executable script argument.'
    Check (-not (Test-StudioArgument ('python.exe "C:\synthetic\Other Studio\'+$taskScripts[$role]+'"') $role)) 'Another installation must be ignored.'
}
$savedRoot=$taskRoot; $taskRoot='C:\synthetic\Studio'
Check (Test-StudioArgument ('python.exe '+(Join-Path $taskRoot 'trellis_mcp.py')) 'bridge') 'Safe unquoted paths without spaces remain supported.'
$taskRoot=$savedRoot
Check (Test-HttpBridgeArgument ('python.exe "'+(Join-Path $taskRoot 'trellis_mcp.py')+'" --transport=streamable-http')) 'The explicit HTTP transport must match.'
Check (-not (Test-HttpBridgeArgument ('python.exe "'+(Join-Path $taskRoot 'trellis_mcp.py')+'"'))) 'The default STDIO transport is client-owned.'
Check (-not (Test-HttpBridgeArgument ('python.exe "'+(Join-Path $taskRoot 'trellis_mcp.py')+'" --transport stdio'))) 'Explicit STDIO must remain client-owned.'

foreach ($option in @('-X utf8','-c','-m')) {
    Reset-Fixture
    $script:owners=@{301=(New-Owner 301 91 'bridge')}
    $script:owners[301].CommandLine='python.exe '+$option+' "'+(Join-Path $taskRoot 'trellis_mcp.py')+'"'
    $unverified=@(Get-StudioProcesses)
    Check ($unverified.Count -eq 1 -and $unverified[0].Role -eq 'unverified') 'Unusual options or a cited path must remain visible and block removal without authorizing a stop.'
    Check (-not (Get-LocalStudioListener 'bridge' $unverified @())) 'An unverified command must never become a stoppable bridge.'
    Check ($script:stopped.Count -eq 0) 'Unverified command discovery must have no side effects.'
}

Reset-Fixture
$processes=@(Get-StudioProcesses)
Check ($processes.Count -eq 4) 'Both venv forwarding parents and real children must be identified.'
$bridge=Find-FixtureListener 'bridge';$app=Find-FixtureListener 'app'
Check ($bridge.OwningProcess -eq 102 -and $app.OwningProcess -eq 202) 'Only the actual listener child is selected.'
Assert-LocalBridgeTarget $bridge $app
Check ($script:requests.Count -eq 2) 'The bridge target and the local API must both be verified.'
Stop-LocalStudioBridge $bridge $app
Check ($script:stopped.Count -eq 1 -and $script:stopped[0] -eq 102) 'Only the verified HTTP listener is stopped, never its venv parent or API.'
Check ($script:waited.Count -eq 1 -and $script:waited[0] -eq 5000) 'The selected bridge must be confirmed exited.'

Reset-Fixture
$script:owners=@{101=(New-Owner 101 90 'bridge');102=(New-Owner 102 101 'bridge');
    301=(New-Owner 301 91 'bridge');302=(New-Owner 302 301 'bridge')}
$script:listeners=@()
Reject { Find-FixtureListener 'bridge' } '2 client session\(s\), 4 Python process\(es\).*Disconnect or close'
Check ($script:stopped.Count -eq 0) 'Four Python processes from two STDIO clients must never be killed.'
Reset-Fixture
$script:owners[301]=New-Owner 301 91 'bridge'
Reject { Find-FixtureListener 'bridge' } 'separate MCP client.*preserved'
Check ($script:stopped.Count -eq 0) 'A mixed managed/client-owned installation must remain untouched.'
Reset-Fixture
$script:listeners+=@((New-Listener 47862 101))
Reject { Find-FixtureListener 'bridge' } 'MCP clients still use'
Reset-Fixture
$script:listeners[0].LocalAddress='0.0.0.0'
Reject { Find-FixtureListener 'bridge' } 'identity could not be verified'
Reset-Fixture
$script:owners[102].CommandLine=$script:owners[102].CommandLine.Replace('streamable-http','stdio')
Reject { Find-FixtureListener 'bridge' } 'not the managed local HTTP bridge'
Reset-Fixture
$script:owners[101].ParentProcessId=102
Reject { Find-FixtureListener 'bridge' } 'ancestry changed'

foreach ($change in @('time','command','owner','missing')) {
    Reset-Fixture
    $bridge=Find-FixtureListener 'bridge'
    switch ($change) {
        'time' {$script:owners[102].CreationDate=$script:owners[102].CreationDate.AddSeconds(1)}
        'command' {$script:owners[102].CommandLine='python.exe "C:\synthetic\Other Studio\trellis_mcp.py"'}
        'owner' {$script:listeners[0].OwningProcess=999}
        'missing' {$script:owners.Remove(102)}
    }
    Reject { Assert-ListenerOwner $bridge 'bridge' } 'listener changed'
    Check ($script:stopped.Count -eq 0) 'PID reuse, changed arguments or changed listener must never trigger termination.'
}
foreach ($url in @('https://127.0.0.1:47860','http://localhost:47860','http://127.0.0.1:47899',
    'http://studio.example.com:47860','http://127.0.0.1:47860/other','http://127.0.0.1:47860/?other=1',
    'http://127.0.0.1:47860/#other','http://synthetic@127.0.0.1:47860','not a URL')) {
    Reset-Fixture
    $script:health.api_url=$url
    $bridge=Find-FixtureListener 'bridge';$app=Find-FixtureListener 'app'
    Reject { Stop-LocalStudioBridge $bridge $app } 'another or unverified Studio session'
    Check ($script:stopped.Count -eq 0) 'A remote, authenticated, different-port or ambiguous MCP target must remain untouched.'
}
foreach ($field in @('service','transport')) {
    Reset-Fixture
    $script:health.$field='unrecognized'
    $bridge=Find-FixtureListener 'bridge';$app=Find-FixtureListener 'app'
    Reject { Stop-LocalStudioBridge $bridge $app } 'another or unverified Studio session'
    Check ($script:stopped.Count -eq 0) 'An unrecognized health endpoint cannot authorize a stop.'
}
foreach ($mode in @('active','export_active','remote','unknown')) {
    Reset-Fixture
    if ($mode -eq 'remote') { $script:state.local=$false }
    elseif ($mode -eq 'unknown') { $script:state.PSObject.Properties.Remove('export_active') }
    else { $script:state.$mode=$true }
    $bridge=Find-FixtureListener 'bridge';$app=Find-FixtureListener 'app'
    Reject { Stop-LocalStudioBridge $bridge $app } 'processing a job or cannot confirm'
    Check ($script:stopped.Count -eq 0) 'A generation, export, remote API or unverifiable idle state must preserve the bridge.'
}
Reset-Fixture
$bridge=Find-FixtureListener 'bridge';$app=Find-FixtureListener 'app'
$script:listeners[1].OwningProcess=999
Reject { Stop-LocalStudioBridge $bridge $app } 'target belongs to another Studio session'
Check ($script:stopped.Count -eq 0) 'Another process on the API port must prevent termination.'
Reset-Fixture
$bridge=Find-FixtureListener 'bridge'
Reject { Stop-LocalStudioBridge $bridge $null } 'target belongs to another Studio session'
Check ($script:stopped.Count -eq 0) 'An API listener without verified local app ownership must be preserved.'
Reset-Fixture
$bridge=Find-FixtureListener 'bridge'
$script:listeners=@($script:listeners | Where-Object LocalPort -ne 47860)
Stop-LocalStudioBridge $bridge $null
Check ($script:stopped.Count -eq 1 -and $script:stopped[0] -eq 102) 'The installation-owned HTTP bridge can stop after its expected local API has exited.'

$source=[IO.File]::ReadAllText($scriptPath)
Check ($source.Contains("@('server','serverSetup','proxy','tray')")) 'Uninstall must preserve the existing server/proxy/tray blocking guard.'
Check ($source.Contains("Where-Object Role -eq 'unverified'")) 'Unverified launches must block removal, rather than disappear from discovery.'
Check ($source.Contains('/api/shutdown?idle_only=true')) 'The API shutdown must retain its authoritative idle-only check.'
$setup=[IO.File]::ReadAllText((Join-Path $root 'installer\windows\StudioSetup.nsi'))
Check ($setup.Contains('!define MUI_UNCONFIRMPAGE_TEXT_TOP "$(UninstallKeepData)"')) 'Retention must be visible before uninstall starts.'
Check ($setup.Contains('!define MUI_FINISHPAGE_RUN_FUNCTION un.OpenRetainedFolder')) 'The finish page needs an explicit retained-folder action.'
$finish=$setup.Substring($setup.IndexOf('!define MUI_FINISHPAGE_TITLE "$(UninstallKeptTitle)"'))
$finish=$finish.Substring(0,$finish.IndexOf('!insertmacro MUI_UNPAGE_FINISH'))
Check ($finish.Contains('!define MUI_FINISHPAGE_RUN_NOTCHECKED')) 'Opening retained data must require an explicit choice.'
Check ($setup.Contains('ExecShell "open" "$INSTDIR"')) 'The action opens the actual retained installation path.'
Check ($setup.Contains('No downloaded data will be deleted.')) 'The retained model/environment/cache behavior must be explicit.'
Check ($setup -notmatch '(?im)^\s*(?:RMDir|Delete)\s+/[rR](?:\s|$)') 'Uninstall must not introduce recursive data removal.'
Write-Output ('PASS: '+$script:checks+' hermetic uninstall ownership, MCP target/idle, client preservation and retention checks; no live processes or network used.')
