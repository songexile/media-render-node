param(
    [Parameter(Mandatory=$true)][string]$Revision,
    [string]$Server = $env:MS_DEPLOY_SERVER,
    [string]$DeployDir = $(if ($env:MS_DEPLOY_DIR) { $env:MS_DEPLOY_DIR } else { '~/music_slideshow' }),
    [string]$Releases = $(if ($env:MS_DEPLOY_RELEASES) { $env:MS_DEPLOY_RELEASES } else { '~/slideshow-releases' }),
    [switch]$Apply
)
$ErrorActionPreference = 'Stop'
if (-not $Server) { throw 'Set -Server or $env:MS_DEPLOY_SERVER (user@host).' }
$repo = Split-Path $PSScriptRoot -Parent
$options = @('-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=10')
function Assert-Success {
    if ($LASTEXITCODE -ne 0) { throw "Deployment stopped (exit $LASTEXITCODE)" }
}
git -C $repo fetch origin
Assert-Success
$target = git -C $repo rev-parse --verify --end-of-options "$Revision^{commit}"
Assert-Success
$published = git -C $repo branch -r --contains $target --list 'origin/*'
Assert-Success
if (!$published) { throw 'Publish the commit to origin first.' }
$base = ssh @options $Server "cd $DeployDir && if test -f $Releases/current; then cat $Releases/current; else git -C $DeployDir rev-parse HEAD; fi"
Assert-Success
if ($base -notmatch '^[a-f0-9]{40}$') { throw 'Invalid live revision' }
Write-Output "live $base -> $target"
$id = [guid]::NewGuid().ToString('N')
$remote = "$Releases/$id"
$tmp = Join-Path ([IO.Path]::GetTempPath()) $id
New-Item -ItemType Directory -Path $tmp | Out-Null
$archive = Join-Path $tmp 'release.tar.gz'
$manifest = Join-Path $tmp 'base.txt'
$scope = @('music_slideshow','config','styles','tests','systemd','scripts/deploy_vm.py','scripts/deploy-vm.ps1','scripts/deploy-vm.sh')
$included = git -C $repo ls-tree --name-only $target -- @scope
Assert-Success
if (!$included -or $included -notcontains 'music_slideshow') { throw 'Incomplete release' }
git -C $repo -c core.autocrlf=false archive -o $archive $target -- @included
Assert-Success
$files = git -C $repo ls-tree -r $base -- @scope
Assert-Success
[IO.File]::WriteAllLines($manifest, [string[]]$files)
ssh @options $Server "umask 077 && mkdir -p $Releases && mkdir $remote"
Assert-Success
scp @options $archive $manifest "$PSScriptRoot/deploy_vm.py" "${Server}:$remote/"
Assert-Success
$mode = if ($Apply) { 'apply' } else { 'plan' }
ssh @options $Server "cd $remote && MS_DEPLOY_DIR=$DeployDir $DeployDir/.venv/bin/python -B deploy_vm.py $base $target $mode"
Assert-Success
