param(
    [Parameter(Mandatory=$true)][string]$InstallRoot,
    [switch]$IgnoreCurrentProcess,
    [switch]$IgnoreTray,
    [ValidateSet('Check','ProbeUninstall','StopForUninstall')][string]$Action='Check'
)
$ErrorActionPreference='Stop'
$taskRoot=[IO.Path]::GetFullPath($InstallRoot).TrimEnd([IO.Path]::DirectorySeparatorChar)
$taskApiPort=if ($env:TRELLIS_PORT) { [int]$env:TRELLIS_PORT }
    elseif (Test-Path -LiteralPath (Join-Path $taskRoot '.trellis-setup-test')) { 7890 }
    elseif (Test-Path -LiteralPath (Join-Path $taskRoot '.trellis-guided-setup')) { 7870 }
    else { 7860 }
$taskScripts=@{
    app='app.py'; bridge='trellis_mcp.py'; setup='Install-Studio.ps1'
    pixal='pixal3d_setup.py'; launcher='installer\windows\Launch-Installed.ps1'
    server='server_app.py'; serverSetup='server_setup.py'
}
function Test-StudioArgument([string]$CommandLine,[string]$Role) {
    if (-not $CommandLine) { return $false }
    $scriptPath=Join-Path $taskRoot $taskScripts[$Role]
    $path=[regex]::Escape($scriptPath)
    if ($Role -in @('app','bridge','pixal','server','serverSetup')) {
        # Match the Python script argument, never a path mentioned in -c code,
        # a module argument, or an option belonging to another application.
        $argument='"'+$path+'"'
        if ($scriptPath -notmatch '\s') { $argument+='|'+$path }
        return [regex]::IsMatch($CommandLine,('^\s*(?:"[^"]+"|[^\s"]+)\s+(?:-[BIuESs]+\s+)*(?:'+$argument+')(?=\s|$)'),[Text.RegularExpressions.RegexOptions]::IgnoreCase)
    }
    return [regex]::IsMatch($CommandLine,('(?:^|\s)(?:"'+$path+'"|'+$path+')(?=\s|$)'),[Text.RegularExpressions.RegexOptions]::IgnoreCase)
}
function Test-HttpBridgeArgument([string]$CommandLine) {
    return (Test-StudioArgument $CommandLine 'bridge') -and [regex]::IsMatch($CommandLine,
        '(?:^|\s)--transport(?:=|\s+)(?:"streamable-http"|streamable-http)(?=\s|$)',
        [Text.RegularExpressions.RegexOptions]::IgnoreCase)
}
function Test-UnverifiedStudioReference([string]$CommandLine,[string]$Role) {
    if (-not $CommandLine -or $Role -notin @('app','bridge','pixal','server','serverSetup')) { return $false }
    $path=[regex]::Escape((Join-Path $taskRoot $taskScripts[$Role]))
    return [regex]::IsMatch($CommandLine,('(?:^|\s)(?:"'+$path+'"|'+$path+')(?=\s|$)'),[Text.RegularExpressions.RegexOptions]::IgnoreCase)
}
function Get-StudioProcesses {
    foreach ($taskProcess in (Get-CimInstance -ClassName Win32_Process -Filter "Name LIKE 'python%.exe' OR Name = 'powershell.exe' OR Name = 'pwsh.exe' OR Name = 'TRELLIS Studio Tray.exe' OR Name = 'caddy.exe'")) {
        if ($IgnoreCurrentProcess -and $taskProcess.ProcessId -eq $PID) { continue }
        if($taskProcess.ExecutablePath -ieq (Join-Path $taskRoot 'TRELLIS Studio Tray.exe')) {
            if(-not $IgnoreTray){[pscustomobject]@{Role='tray'; Id=$taskProcess.ProcessId; Parent=$taskProcess.ParentProcessId}}
            continue
        }
        if($taskProcess.ExecutablePath -ieq (Join-Path $taskRoot 'bin\caddy\caddy.exe')) {
            [pscustomobject]@{Role='proxy'; Id=$taskProcess.ProcessId; Parent=$taskProcess.ParentProcessId}
            continue
        }
        foreach ($role in $taskScripts.Keys) {
            if (Test-StudioArgument $taskProcess.CommandLine $role) {
                [pscustomobject]@{ Role=$role; Id=$taskProcess.ProcessId; Parent=$taskProcess.ParentProcessId;
                    Created=$taskProcess.CreationDate; CommandLine=$taskProcess.CommandLine }
                break
            }
            if (Test-UnverifiedStudioReference $taskProcess.CommandLine $role) {
                # Keep unusual launch options visible, but never authorize a stop
                # from a script path merely mentioned in another command.
                [pscustomobject]@{ Role='unverified'; Id=$taskProcess.ProcessId; Parent=$taskProcess.ParentProcessId }
                break
            }
        }
    }
}
function Assert-NoComponentLock {
    $lockPath=Join-Path $taskRoot '.component-install.lock'
    if (Test-Path -LiteralPath $lockPath) {
        try { $handle=[IO.File]::Open($lockPath,'Open','ReadWrite','None'); $handle.Dispose() }
        catch [IO.IOException] { throw 'The TRELLIS component installer is running.' }
    }
}
function Get-LocalStudioListener([string]$Role,$Processes,$Connections) {
    $owners=@($Processes | Where-Object Role -eq $Role)
    if (-not $owners.Count) { return }
    $listeners=@($Connections | Where-Object { $_.OwningProcess -in $owners.Id })
    if ($listeners.Count -ne 1) {
        if ($Role -eq 'bridge') {
            $sessions=@($owners | Where-Object { $_.Parent -notin $owners.Id }).Count
            throw "MCP clients still use this installation ($sessions client session(s), $($owners.Count) Python process(es)). Disconnect or close the clients configured with this folder's trellis_mcp.py, then retry. No client process was stopped."
        }
        throw "This copy has a $Role process without a unique local listener. Close Studio and any MCP clients, then retry."
    }
    $listener=$listeners[0]
    $owner=$owners | Where-Object Id -eq $listener.OwningProcess
    if (-not $owner.Created -or $listener.LocalAddress -ne '127.0.0.1') { throw 'The local process identity could not be verified. No process was stopped.' }
    if ($Role -eq 'bridge' -and -not (Test-HttpBridgeArgument $owner.CommandLine)) {
        throw 'This MCP connection is not the managed local HTTP bridge. Disconnect its client before uninstalling; it was preserved.'
    }
    $memberIds=@($listener.OwningProcess)
    # On Windows a Python venv can have a forwarding parent with the same script.
    while ($true) {
        $parent=($owners | Where-Object Id -eq $memberIds[-1]).Parent
        if ($parent -in $memberIds) { throw 'Process ancestry changed. Close Studio and its MCP clients, then retry.' }
        if ($parent -notin $owners.Id) { break }
        $memberIds+=@($parent)
    }
    if (@($owners | Where-Object { $_.Id -notin $memberIds }).Count) {
        if ($Role -eq 'bridge') { throw 'A separate MCP client still uses this installation. Disconnect or close that client, then retry. Its process was preserved.' }
        throw "Another $Role session uses this installation. Close it before uninstalling."
    }
    return [pscustomobject]@{LocalPort=$listener.LocalPort; LocalAddress=$listener.LocalAddress;
                            OwningProcess=$listener.OwningProcess; Created=$owner.Created}
}
function Assert-ListenerOwner($Listener,[string]$Role) {
    $owner=Get-CimInstance Win32_Process -Filter "ProcessId=$($Listener.OwningProcess)"
    $current=@(Get-NetTCPConnection -State Listen -LocalAddress '127.0.0.1' -LocalPort $Listener.LocalPort -ErrorAction SilentlyContinue)
    if (-not $Listener.Created -or -not $owner -or $owner.CreationDate -ne $Listener.Created -or
        -not (Test-StudioArgument $owner.CommandLine $Role) -or $current.Count -ne 1 -or $current[0].OwningProcess -ne $Listener.OwningProcess) {
        throw "The $Role listener changed; no unrelated process was stopped."
    }
}
function Assert-LocalBridgeTarget($Bridge,$App) {
    Assert-ListenerOwner $Bridge 'bridge'
    $health=Invoke-RestMethod -Uri ('http://127.0.0.1:'+$Bridge.LocalPort+'/health') -TimeoutSec 4
    $target=$null
    $expectedPort=if ($App) { $App.LocalPort } else { $taskApiPort }
    if ($health.service -ne 'trellis-studio-mcp' -or $health.transport -ne 'streamable-http' -or
        -not [Uri]::TryCreate([string]$health.api_url,[UriKind]::Absolute,[ref]$target) -or
        $target.Scheme -ne 'http' -or $target.Host -ne '127.0.0.1' -or $target.Port -ne $expectedPort -or
        $target.UserInfo -or $target.Query -or $target.Fragment -or $target.AbsolutePath -ne '/') {
        throw 'The MCP bridge targets another or unverified Studio session. Disconnect its client or stop that session explicitly; it was preserved.'
    }
    $listeners=@(Get-NetTCPConnection -State Listen -LocalAddress '127.0.0.1' -LocalPort $target.Port -ErrorAction SilentlyContinue)
    if ($listeners.Count) {
        if ($listeners.Count -ne 1 -or -not $App -or $listeners[0].OwningProcess -ne $App.OwningProcess) {
            throw 'The MCP target belongs to another Studio session. No process was stopped.'
        }
        Assert-ListenerOwner $App 'app'
        $state=Invoke-RestMethod -Uri ('http://127.0.0.1:'+$target.Port+'/api/status') -TimeoutSec 4
        if (-not $state.local -or -not $state.PSObject.Properties['export_active'] -or $state.active -or $state.export_active) {
            throw 'Studio is processing a job or cannot confirm an idle shutdown. Wait for it to finish; no bridge was stopped.'
        }
    }
}
function Stop-LocalStudioBridge($Bridge,$App) {
    $bridgeProcess=Get-Process -Id $Bridge.OwningProcess -ErrorAction SilentlyContinue
    if (-not $bridgeProcess) { return }
    # Hold the process handle before revalidating its PID/creation time/listener.
    [void]$bridgeProcess.Handle
    Assert-LocalBridgeTarget $Bridge $App
    Assert-ListenerOwner $Bridge 'bridge'
    Stop-Process -InputObject $bridgeProcess
    if (-not $bridgeProcess.WaitForExit(5000)) { throw 'The local HTTP MCP bridge did not stop in time.' }
}

if ($Action -eq 'Check') {
    $running=@(Get-StudioProcesses)
    if (@($running | Where-Object Role -in @('server','serverSetup','proxy')).Count) {
        throw 'TRELLIS Server is running from this folder. Use Stop TRELLIS Server before changing this installation.'
    }
    if ($running.Count) { throw "TRELLIS Studio is running from this folder (process $($running[0].Id))." }
    Assert-NoComponentLock
    return
}

try {
    Assert-NoComponentLock
    $running=@(Get-StudioProcesses)
    if (-not $running.Count) { exit 0 }
    if (@($running | Where-Object Role -in @('server','serverSetup','proxy','tray')).Count) {
        throw 'Stop the server or Desktop from its tray menu, quit the tray icon and close setup before uninstalling.'
    }
    if (@($running | Where-Object Role -eq 'unverified').Count) {
        throw 'A Python command references this installation, but its launch could not be verified. Close its client or process explicitly before retrying. No process was stopped.'
    }
    if (@($running | Where-Object { $_.Role -notin @('app','bridge') }).Count) { throw 'The launcher or component installer is still running.' }
    $connections=@(Get-NetTCPConnection -State Listen -LocalAddress '127.0.0.1' -ErrorAction SilentlyContinue)
    $app=Get-LocalStudioListener 'app' $running $connections
    $bridge=Get-LocalStudioListener 'bridge' $running $connections
    if ($app) {
        Assert-ListenerOwner $app 'app'
        $url='http://127.0.0.1:'+$app.LocalPort
        $state=Invoke-RestMethod -Uri ($url+'/api/status') -TimeoutSec 4
        if (-not $state.local -or -not $state.PSObject.Properties['export_active']) { throw 'This version cannot confirm an idle shutdown.' }
        if ($state.active -or $state.export_active) { exit 11 }
    }
    # Validate all effects before offering the stop action. External STDIO
    # clients and bridges targeting another server are never terminated here.
    if ($bridge) { Assert-LocalBridgeTarget $bridge $app }
    if ($Action -eq 'ProbeUninstall') { exit 10 }
    if ($app) {
        $server=Get-Process -Id $app.OwningProcess
        Assert-ListenerOwner $app 'app'
        try { Invoke-RestMethod -Method Post -Uri ($url+'/api/shutdown?idle_only=true') -TimeoutSec 5 | Out-Null }
        catch {
            if ($_.Exception.Response -and [int]$_.Exception.Response.StatusCode -eq 409) { exit 11 }
            throw
        }
        if (-not $server.WaitForExit(20000)) { throw 'Studio did not stop in time.' }
    }
    if ($bridge) {
        Stop-LocalStudioBridge $bridge $app
    }
    for ($attempt=0; $attempt -lt 10; $attempt++) {
        if (-not @(Get-StudioProcesses).Count) { Assert-NoComponentLock; exit 0 }
        Start-Sleep -Milliseconds 350
    }
    throw 'A process for this installation is still running.'
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 12
}
