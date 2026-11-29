<#
.SYNOPSIS
Entfernt Docker-Container, -Images, -Volumes und Build-Cache ab einem Alter.

.DESCRIPTION
Standardmaessig ein Trockenlauf: das Skript listet nur auf, was es loeschen
wuerde. Erst `-s` fuehrt aus.

Volumes werden einzeln geprueft, nicht ueber `docker volume prune`: dessen
Filter kennt nur Labels, kein Alter. Container und Images gehen ueber
`inspect`, weil das `docker ... ls`-Zeitformat je nach Locale nicht parsbar ist.

Ein Volume, das ein Container benutzt, lehnt Docker von sich aus ab; das
Skript meldet es und macht weiter.

.EXAMPLE
.\database\graphdb\prune-docker-older-than.ps1
.EXAMPLE
.\database\graphdb\prune-docker-older-than.ps1 -Months 5 -Force
.EXAMPLE
.\database\graphdb\prune-docker-older-than.ps1 -Days 30 -Protect "neo4j-kg-*","*baseline*" -Force
#>
param(
    [int]$Months = 5,
    [int]$Days = 0,
    [string[]]$Protect = @(),
    [switch]$IncludeBuildCache,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw "docker nicht im PATH."
}
docker info --format "{{.ServerVersion}}" | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Docker-Daemon nicht erreichbar." }

$cutoff = if ($Days -gt 0) {
    (Get-Date).AddDays(-$Days)
} else {
    (Get-Date).AddMonths(-$Months)
}
$ageHours = [int]((Get-Date) - $cutoff).TotalHours

Write-Host ""
Write-Host "Stichtag: $($cutoff.ToString('yyyy-MM-dd HH:mm')) - alles Aeltere ist Kandidat." -ForegroundColor Cyan
if ($Protect) { Write-Host "Geschuetzt: $($Protect -join ', ')" -ForegroundColor Cyan }
if (-not $Force) {
    Write-Host "TROCKENLAUF - es wird nichts geloescht. Mit -Force ausfuehren." -ForegroundColor Yellow
}
Write-Host ""

function Test-Protected([string]$Name) {
    foreach ($pattern in $Protect) {
        if ($Name -like $pattern) { return $true }
    }
    return $false
}

# Docker liefert RFC3339; [datetime] parst das zuverlaessig, `docker ... ls`
# dagegen gibt lokalisierte Strings aus.
function Get-CreatedAt([string]$Kind, [string]$Id) {
    $raw = docker $Kind inspect $Id --format "{{.Created}}" 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $raw) { return $null }
    try { return [datetime]::Parse($raw.Trim()) } catch { return $null }
}

$plan = [System.Collections.Generic.List[object]]::new()

Write-Host "Pruefe gestoppte Container..."
foreach ($id in (docker ps -a -q --filter "status=exited" --filter "status=created" --filter "status=dead")) {
    $name = (docker inspect $id --format "{{.Name}}").TrimStart('/')
    if (Test-Protected $name) { continue }
    $created = Get-CreatedAt "container" $id
    if ($created -and $created -lt $cutoff) {
        $plan.Add([pscustomobject]@{ Art="Container"; Id=$id; Name=$name; Erstellt=$created })
    }
}

Write-Host "Pruefe Volumes..."
foreach ($name in (docker volume ls -q)) {
    if (Test-Protected $name) { continue }
    $raw = docker volume inspect $name --format "{{.CreatedAt}}" 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $raw) { continue }
    try { $created = [datetime]::Parse($raw.Trim()) } catch { continue }
    if ($created -lt $cutoff) {
        $plan.Add([pscustomobject]@{ Art="Volume"; Id=$name; Name=$name; Erstellt=$created })
    }
}

Write-Host "Pruefe Images..."
foreach ($id in (docker image ls -a -q | Sort-Object -Unique)) {
    # Kein Quoting im Go-Template: PowerShell reicht escapte Anfuehrungszeichen
    # nicht unveraendert an docker weiter, `join` scheitert dann am Parser.
    $raw = docker image inspect $id --format "{{.RepoTags}}" 2>$null
    $tags = if ($raw) { $raw.Trim().Trim([char[]]@('[',']')) } else { "" }
    if (-not $tags) { $tags = "<untagged>" }
    if (Test-Protected $tags) { continue }
    $created = Get-CreatedAt "image" $id
    if ($created -and $created -lt $cutoff) {
        $plan.Add([pscustomobject]@{ Art="Image"; Id=$id; Name=$tags; Erstellt=$created })
    }
}

if ($plan.Count -eq 0) {
    Write-Host ""
    Write-Host "Nichts aelter als der Stichtag gefunden." -ForegroundColor Green
} else {
    Write-Host ""
    $plan | Sort-Object Art, Erstellt | Format-Table Art, Name, @{n='Erstellt';e={$_.Erstellt.ToString('yyyy-MM-dd')}} -AutoSize
    Write-Host "$($plan.Count) Objekte." -ForegroundColor Cyan
}

if ($Force -and $plan.Count -gt 0) {
    Write-Host ""
    $failed = 0
    foreach ($item in $plan) {
        switch ($item.Art) {
            "Container" { docker rm $item.Id 2>&1 | Out-Null }
            "Volume"    { docker volume rm $item.Id 2>&1 | Out-Null }
            "Image"     { docker rmi $item.Id 2>&1 | Out-Null }
        }
        if ($LASTEXITCODE -eq 0) {
            Write-Host "  entfernt: $($item.Art) $($item.Name)"
        } else {
            # Meist: Volume noch in Benutzung oder Image von einem Container referenziert.
            Write-Host "  uebersprungen (in Benutzung): $($item.Art) $($item.Name)" -ForegroundColor DarkYellow
            $failed++
        }
    }
    if ($failed) { Write-Host "$failed Objekte waren in Benutzung." -ForegroundColor DarkYellow }
}

if ($IncludeBuildCache) {
    Write-Host ""
    if ($Force) {
        Write-Host "Raeume Build-Cache aelter als ${ageHours}h..."
        docker builder prune -a -f --filter "until=${ageHours}h"
    } else {
        Write-Host "Wuerde Build-Cache aelter als ${ageHours}h raeumen (docker builder prune)." -ForegroundColor Yellow
    }
}

Write-Host ""
docker system df
Write-Host ""
Write-Host "Wichtig: Das gibt Platz INNERHALB von Docker frei." -ForegroundColor Yellow
Write-Host "Die WSL2-Festplatte auf C: schrumpft dadurch NICHT. Dafuer danach:" -ForegroundColor Yellow
Write-Host "  wsl --shutdown" -ForegroundColor Yellow
Write-Host "  wsl --manage docker-desktop --set-sparse true" -ForegroundColor Yellow
