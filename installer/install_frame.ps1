# install_frame.ps1 - SSH installer: run on the PC, installs UmeFrame on the Steam Frame.
# Copies this source folder to the Frame, builds it there, registers the driver with the Frame's SteamVR.
#
#   powershell -ExecutionPolicy Bypass -File installer\install_frame.ps1                    (default steamos@frame.local)
#   powershell -ExecutionPolicy Bypass -File installer\install_frame.ps1 -Target steamos@192.168.1.50 -NoRestart
#   powershell -ExecutionPolicy Bypass -File installer\install_frame.ps1 -Uninstall
#
# Tracking models (optional; left out, the Frame's handtracking.conf is kept as it is):
#   -Models umetrack                 UmeTrack (third_party/umetrack/README.md)
#   -Models meta                     Meta's own Quest 3 models, built here on the PC from firmware you choose:
#   -Models meta -Firmware <URL>     the BASE URL of your firmware archive (its main address),
#                                    not a link to one firmware file. The builds the tools were tested on are picked
#                                    from it (Quest 3 53145330025800520 for the hand, detector and microgesture
#                                    models; 53145330026600520 for the surface touchpad and keyboard) and only their
#                                    ODM partitions are fetched. Without -Firmware you're asked, unless models built
#                                    on an earlier run are there (-Rebuild to build again).
#   -FirmwareZip <path|URL>          advanced, instead of -Firmware: OTA zips you already have (repeat it or separate
#                                    with commas). Both builds above, or Meta's models come without the surface
#                                    touchpad and keyboard.
#   -Python <exe>                    Python 3.11-3.13 to build with (default: py -3, python, python3). Needs the
#                                    packages in requirements.txt; you're offered a pip install if they're missing.
# Meta's models hold Meta's weights: they're built and kept in %LOCALAPPDATA%\frame-hand-tracking (private, never
# shared) and copied only to your Frame. Nothing Meta-owned ships with this repo.
#
# Needs Windows' built-in OpenSSH client (ssh/scp) and SSH enabled on the Frame. The first run puts an SSH key on the
# Frame (asking for its password once); later runs need no password. -NoSshKey: no key (the password is asked for
# twice, for the copy and the remote run).
param(
    [string]$Target = "steamos@frame.local",
    [switch]$NoRestart,   # don't restart SteamVR on the Frame afterwards (it restarts by default)
    [switch]$Restart,     # old switch, still accepted (restarting is now the default)
    [switch]$Uninstall,
    [ValidateSet("", "umetrack", "meta")]
    [string]$Models = "",
    [string[]]$Firmware = @(),
    [string[]]$FirmwareZip = @(),
    [string]$Python = "",
    [switch]$Rebuild,
    [switch]$NoSshKey
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$restartArg = if ($NoRestart) { "" } else { "--restart-steamvr" }

# Use Windows' own tar and OpenSSH when they're there. Other copies on PATH (Git, MSYS2, devkitPro, Cygwin) read
# "C:\..." as a remote host:path and fail ("Cannot connect to C: resolve failed").
function Find-Tool([string]$name, [string[]]$preferred) {
    foreach ($p in $preferred) { if ($p -and (Test-Path -LiteralPath $p -PathType Leaf)) { return $p } }
    $c = Get-Command $name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $c) { throw "$name not found (Windows OpenSSH client / tar)" }
    return $c.Source
}
$sys32 = Join-Path $env:SystemRoot "System32"
$tarExe = Find-Tool "tar" @((Join-Path $sys32 "tar.exe"))
$sshExe = Find-Tool "ssh" @((Join-Path $sys32 "OpenSSH\ssh.exe"))
$scpExe = Find-Tool "scp" @((Join-Path $sys32 "OpenSSH\scp.exe"))
Set-Alias -Name tar -Value $tarExe -Scope Script
Set-Alias -Name ssh -Value $sshExe -Scope Script
Set-Alias -Name scp -Value $scpExe -Scope Script
if ($tarExe -notlike "$sys32*") { Write-Host "[fht] Note: using $tarExe (Windows' own tar.exe not found)" }

# ---- SSH key: the Frame's password once, on the first run ---------------------------------------------------------
# The same key the release installer makes, without a passphrase: a key of yours with one (and no ssh-agent holding
# it) asks for it on every connection, which looks just like the Frame asking for its password.
$frameKey = Join-Path $env:USERPROFILE ".ssh\frame_hand_tracking_ed25519"
$keyOpts = @()
function Test-KeyLogin {
    if (-not (Test-Path -LiteralPath $frameKey)) { return $false }
    $ErrorActionPreference = "Continue"  # Windows PowerShell treats ssh's stderr as an error under "Stop"
    & $sshExe -o BatchMode=yes -o ConnectTimeout=15 -i $frameKey -o IdentitiesOnly=yes $Target true 2>&1 | Out-Null
    return ($LASTEXITCODE -eq 0)
}
function Add-FrameKey {
    if (-not (Test-Path -LiteralPath $frameKey)) {
        $kg = Join-Path $sys32 "OpenSSH\ssh-keygen.exe"
        if (-not (Test-Path -LiteralPath $kg)) {
            $c = Get-Command ssh-keygen -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
            if (-not $c) { Write-Host "[fht] ssh-keygen not found; carrying on without an SSH key"; return }
            $kg = $c.Source
        }
        New-Item -ItemType Directory -Force -Path (Split-Path $frameKey) | Out-Null
        # One command line as written, so -N "" reaches ssh-keygen as an empty passphrase in every PowerShell
        $p = Start-Process -FilePath $kg -NoNewWindow -Wait -PassThru `
            -ArgumentList "-q -t ed25519 -N `"`" -C frame-hand-tracking -f `"$frameKey`""
        if ($p.ExitCode -ne 0) { Write-Host "[fht] Couldn't make an SSH key; carrying on with the password"; return }
        Write-Host "[fht] Made an SSH key for the Frame: $frameKey"
    }
    Write-Host "[fht] Adding this PC's SSH key to the Frame (enter the Frame's password; the last time it should ask)"
    # No double quotes in it (Windows PowerShell mangles them on the way to ssh). awk drops Windows' \r and blank
    # lines; the permissions are sshd's rule (it ignores authorized_keys others can write to).
    $cmd = 'umask 077; mkdir -p ~/.ssh; awk ''{sub(/\r$/,e)} NF'' > ~/.ssh/.fht_key; touch ~/.ssh/authorized_keys; ' +
           'chmod go-w ~; chmod 700 ~/.ssh; chmod 600 ~/.ssh/authorized_keys; ' +
           'grep -qxFf ~/.ssh/.fht_key ~/.ssh/authorized_keys || cat ~/.ssh/.fht_key >> ~/.ssh/authorized_keys; ' +
           'rm -f ~/.ssh/.fht_key'
    $ErrorActionPreference = "Continue"
    (Get-Content -LiteralPath "$frameKey.pub" | Select-Object -First 1) |
        & $sshExe -o ConnectTimeout=15 -o PubkeyAuthentication=no $Target $cmd
}
if (-not $NoSshKey) {
    $keyWorks = Test-KeyLogin
    if (-not $keyWorks) {
        Add-FrameKey
        $keyWorks = Test-KeyLogin
        if ($keyWorks) { Write-Host "[fht] SSH key works: no more passwords" }
        elseif (Test-Path -LiteralPath $frameKey) { Write-Host "[fht] The Frame didn't accept the SSH key; you'll be asked for its password" }
    }
    if ($keyWorks) { $keyOpts = @("-i", $frameKey, "-o", "IdentitiesOnly=yes") }
}

# ---- Meta's models: build on the PC from the user's own firmware choice -------------------------------------------
# Python with $ErrorActionPreference relaxed: Windows PowerShell 5.1 turns anything a program writes to stderr (a
# missing-package traceback, pip's or torch's warnings) into a terminating error under "Stop". The exit code decides.
# -Quiet: capture the output (quick checks); otherwise it goes straight to the console, as it's written.
function Invoke-Py([string]$exe, [string[]]$argv, [switch]$Quiet) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        if ($Quiet) {
            $out = @(& $exe @argv 2>&1 | ForEach-Object { "$_" })
            return [pscustomobject]@{ Code = $LASTEXITCODE; Output = $out }
        }
        $unbuf = $env:PYTHONUNBUFFERED
        $env:PYTHONUNBUFFERED = "1"  # stdout goes through Out-Host (a pipe): keep it line by line
        try { & $exe @argv | Out-Host; $code = $LASTEXITCODE } finally { $env:PYTHONUNBUFFERED = $unbuf }
        return [pscustomobject]@{ Code = $code; Output = @() }
    } finally { $ErrorActionPreference = $old }
}

function Find-Python {
    $cands = if ($Python) { @(@{ exe = $Python; pre = @() }) } else {
        # The build packages are pinned to versions with wheels for Python 3.11-3.13: ask the py launcher for those
        # first (plain "py -3" is the newest Python installed, which can be too new).
        @(@{ exe = "py"; pre = @("-3.13") }, @{ exe = "py"; pre = @("-3.12") }, @{ exe = "py"; pre = @("-3.11") },
          @{ exe = "py"; pre = @("-3") }, @{ exe = "python"; pre = @() }, @{ exe = "python3"; pre = @() })
    }
    foreach ($c in $cands) {
        if (-not (Get-Command $c.exe -ErrorAction SilentlyContinue)) { continue }
        # The Windows Store "python" stub isn't a real Python; ask for the version to be sure.
        $pre = $c.pre
        $r = Invoke-Py $c.exe (@($pre) + @("-c", "import sys; print('%d.%d' % sys.version_info[:2])")) -Quiet
        if ($r.Code -ne 0) { continue }
        $v = ($r.Output | Select-Object -Last 1)
        $parts = "$v".Trim().Split('.')
        if ($parts.Count -eq 2 -and [int]$parts[0] -eq 3 -and [int]$parts[1] -ge 11 -and [int]$parts[1] -le 13) { return $c }
        Write-Host "[fht] Skipping $($c.exe) $(@($c.pre) -join ' '): Python $("$v".Trim()), the build needs 3.11-3.13"
    }
    throw "Python 3.11-3.13 not found (install 3.12 from python.org, or pass -Python <path to python.exe>)"
}

function Build-MetaModels([string]$stage) {
    $py = Find-Python
    $exe = $py.exe; $pre = $py.pre
    $pyName = (@($exe) + $pre) -join ' '
    Write-Host "[fht] Building Meta's models with $pyName"
    $chk = Invoke-Py $exe (@($pre) + @("-c", "import torch, onnx, onnxruntime, numpy, msgpack, truststore")) -Quiet
    if ($chk.Code -ne 0) {
        $why = $chk.Output | Where-Object { $_ -match 'Error' } | Select-Object -Last 1
        if ($why) { Write-Host "[fht] $pyName can't load the build packages: $why" }
        $req = Join-Path $repo "requirements.txt"
        $ans = Read-Host "[fht] The build needs the Python packages in requirements.txt (torch, onnx, onnxruntime, numpy, msgpack, truststore; a few hundred MB). Install them with pip now? [Y/n]"
        if ($ans -and $ans -notmatch '^[Yy]') { throw "Install them with: $pyName -m pip install -r `"$req`"" }
        if ((Invoke-Py $exe (@($pre) + @("-m", "pip", "install", "-r", $req))).Code -ne 0) { throw "pip install failed" }
    }
    $fab = Join-Path $repo "docs\meta_runtime\tools\fetch_and_build.py"
    $work = Join-Path $env:LOCALAPPDATA "frame-hand-tracking\meta-build"
    $fabArgs = @()
    $archive = $null
    foreach ($f in $Firmware) {
        if ($f -match '^zip:') {  # -FirmwareZip
            $z = $f.Substring(4)
            if ($z -match '^https?://') { $fabArgs += @("--zip", $z); continue }
            if (-not (Test-Path -LiteralPath $z -PathType Leaf)) { throw "Firmware zip not found: $z" }
            $fabArgs += @("--zip", (Resolve-Path -LiteralPath $z).Path)
            continue
        }
        if ($archive) { throw "Only one archive URL at a time (got $archive and $f)" }
        $archive = $f; $fabArgs += @("--archive", $f)
    }
    if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }  # no stale files from an earlier build
    $b = Invoke-Py $exe (@($pre) + @($fab) + @($fabArgs) + @("--out", $work, "--stage", $stage))
    if ($b.Code -ne 0) { throw "Building Meta's models failed (see above). Downloads and unpacked firmware are kept in $work for a retry." }
}

$metaTar = $null
if (-not $Uninstall -and $Models -eq "meta") {
    $stage = Join-Path $env:LOCALAPPDATA "frame-hand-tracking\meta-models"
    # Use -FirmwareZip for a Quest OTA zip.
    $isFile = { param($u) $u -match '\.zip($|\?)' -or -not ($u -match '^https?://') }
    $Firmware = @($Firmware | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim().Trim('"') } | Where-Object { $_ })
    foreach ($f in $Firmware) {
        if (& $isFile $f) {
            throw "-Firmware takes your firmware archive's BASE URL (its main address). Use -FirmwareZip for an OTA zip ($f)."
        }
    }
    $zips = @($FirmwareZip | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim().Trim('"') } | Where-Object { $_ })
    $Firmware += @($zips | ForEach-Object { "zip:$_" })
    $cached = Test-Path (Join-Path $stage "fwdpe_1view_int8.onnx")
    if ($Firmware.Count -eq 0 -and (-not $cached -or $Rebuild)) {
        Write-Host "[fht] Meta's models are built from Quest 3 firmware you provide (nothing Meta-owned ships with this repo)."
        Write-Host "[fht] Give the BASE URL of your firmware archive (its main address)."
        Write-Host "      The installer selects the build and fetches only the required parts."
        for ($try = 0; $try -lt 3 -and $Firmware.Count -eq 0; $try++) {
            $ans = (Read-Host "[fht] Firmware archive base URL").Trim().Trim('"')
            if (-not $ans) { throw "No firmware archive given" }
            if (& $isFile $ans) {
                Write-Host "[fht] Use -FirmwareZip for OTA zips, or enter the archive's base URL."
            } else {
                $Firmware = @($ans)
            }
        }
        if ($Firmware.Count -eq 0) { throw "No firmware archive base URL given" }
    }
    if ($Firmware.Count -gt 0) {
        Build-MetaModels $stage
    } else {
        Write-Host "[fht] Using Meta's models built earlier ($stage; -Rebuild or -Firmware to build again)"
        if (-not (Test-Path (Join-Path $stage "skb_v*.onnx"))) {
            Write-Host "[fht] They're from before the desk keyboard came in: add -Rebuild to get it"
        }
    }
    # The image backbones split off for ncnn (the Frame makes their 8-bit copies); without them the tracker runs the
    # whole networks in ONNX Runtime, so a failure here only costs speed.
    $py = Find-Python
    $pre = $py.pre
    & $py.exe @pre (Join-Path $repo "tools\umetrack\split_backbone.py") $stage
    if ($LASTEXITCODE -ne 0) { Write-Host "[fht] Couldn't split off the image backbones (see above): the Frame will run Meta's models in ONNX Runtime alone (slower)" }
    $metaTar = Join-Path $env:TEMP "fht-meta-models.tar.gz"
    if (Test-Path $metaTar) { Remove-Item $metaTar }
    tar --exclude 'emm_*.onnx' -czf $metaTar -C $stage .
    if ($LASTEXITCODE -ne 0) { throw "Couldn't pack Meta's models" }
}

# Keeping the Frame's models (no -Models), but Meta's there may predate ncnn: they then run the slower way (~3x slower
# to find hands), and nothing in this run would fix it. Offer the split from the copy built on this PC (no rebuild,
# same models, the Frame's model choice untouched).
if (-not $Uninstall -and -not $Models) {
    $stage = Join-Path $env:LOCALAPPDATA "frame-hand-tracking\meta-models"
    if (Test-Path (Join-Path $stage "fwdpe_1view_int8.onnx")) {
        $d = '~/.local/share/frame-hand-tracking/models/umetrack'
        $probe = "if ls $d/fwdpe_*.onnx >/dev/null 2>&1; then [ -f $d/fwdpe_backbone.table ] && echo ncnn || echo onnx; else echo none; fi"
        $ErrorActionPreference = "Continue"
        $state = (& $sshExe @keyOpts $Target $probe 2>$null | Select-Object -Last 1)
        $ErrorActionPreference = "Stop"
        if ("$state".Trim() -eq "onnx") {
            $ans = Read-Host "[fht] Meta's models on the Frame run the slower way (no ncnn copy; installed before it came in). Make the faster copy from the ones built on this PC? A few seconds, nothing rebuilt [Y/n]"
            if (-not $ans -or $ans -match '^[Yy]') {
                $py = Find-Python
                $pre = $py.pre
                & $py.exe @pre (Join-Path $repo "tools\umetrack\split_backbone.py") $stage
                if ($LASTEXITCODE -ne 0) {
                    Write-Host "[fht] Couldn't split off the image backbones (see above): Meta's models stay the slower way"
                } else {
                    $metaTar = Join-Path $env:TEMP "fht-meta-models.tar.gz"
                    if (Test-Path $metaTar) { Remove-Item $metaTar }
                    tar --exclude 'emm_*.onnx' -czf $metaTar -C $stage .
                    if ($LASTEXITCODE -ne 0) { throw "Couldn't pack Meta's models" }
                }
            }
        }
    }
}

$files = @("$PSScriptRoot\frame_install.sh")
if (-not $Uninstall) {
    # Pack the source (no build output, captures, models, git data, or Lumi's analysis workspace and archives).
    $tarball = Join-Path $env:TEMP "fht-src.tar.gz"
    if (Test-Path $tarball) { Remove-Item $tarball }
    Write-Host "[fht] Packing source from $repo"
    tar -czf $tarball -C $repo --exclude=./build --exclude=./build-* --exclude=./captures --exclude=./.git --exclude=./models `
        --exclude="./Hand Tracking Analysis" --exclude="./Claude outputs" --exclude="*.zip" .
    $files += $tarball
    if ($metaTar) { $files += $metaTar }
}

Write-Host "[fht] Copying to $Target"
scp @keyOpts @files "${Target}:"
$scpExit = $LASTEXITCODE
if ($metaTar) { Remove-Item $metaTar -ErrorAction SilentlyContinue }  # Meta's weights: don't leave a copy in TEMP
if ($scpExit -ne 0) { throw "scp failed (is SSH enabled on the Frame, and is $Target right?)" }

$dir = ".cache/fht-install"
$prep = "mkdir -p $dir && mv -f frame_install.sh $dir/"
if ($Uninstall) {
    $run = "$prep && bash $dir/frame_install.sh uninstall $restartArg"
} else {
    Write-Host "[fht] Building on the Frame"
    $modelArgs = ""
    if ($Models) { $modelArgs = "--models $Models" }
    if ($metaTar) {
        $prep += " && mv -f fht-meta-models.tar.gz $dir/"
        $modelArgs += " --meta-models $dir/fht-meta-models.tar.gz"
    }
    $run = "$prep && mv -f fht-src.tar.gz $dir/ && bash $dir/frame_install.sh install $dir/fht-src.tar.gz $restartArg $modelArgs"
}
ssh @keyOpts -t $Target $run
exit $LASTEXITCODE
