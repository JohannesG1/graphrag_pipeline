<#
.SYNOPSIS
Setzt Docker Desktops WSL2-Datenverzeichnis auf ein anderes Laufwerk.

.DESCRIPTION
Die Einstellung wird direkt in `settings-store.json` gesetzt, nicht ueber die
Oberflaeche -- diese stuerzt auf diesem Rechner beim Oeffnen der Einstellungen
ab und schreibt die Aenderung dann nicht.

WICHTIG: Das ist ein Neuanfang, kein Umzug. Docker legt am neuen Ort eine
leere Festplatte an; Images, Container und Volumes am alten Ort bleiben dort
als verwaiste Datei liegen. Das Skript nennt sie am Ende zum Loeschen. Ein
echter Umzug ginge nur ueber die Oberflaeche und wuerde die vorhandenen
Gigabyte mitkopieren -- hier ohnehin nicht gewollt.

.EXAMPLE
.\database\graphdb\move-docker-data-to.ps1 -TargetDir D:\DockerData
#>
param(
    [string]$TargetDir = "D:\DockerData",
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$settingsPath = Join-Path $env:APPDATA "Docker\settings-store.json"
if (-not (Test-Path $settingsPath)) { throw "Nicht gefunden: $settingsPath" }

$running = Get-Process "Docker Desktop","com.docker.backend" -ErrorAction SilentlyContinue
if ($running -and -not $Force) {
    throw "Docker laeuft noch. Erst beenden, sonst ueberschreibt es die Datei beim Beenden. Mit -Force beendet das Skript die Prozesse selbst."
}
if ($running) {
    Write-Host "Beende Docker-Prozesse..."
    $running | Stop-Process -Force
    Start-Sleep -Seconds 3
}
Write-Host "Fahre WSL herunter..."
wsl --shutdown
Start-Sleep -Seconds 3

$settings = Get-Content $settingsPath -Raw | ConvertFrom-Json
$old = $settings.CustomWslDistroDir
Write-Host "Bisher: $(if ($old) { $old } else { '<Standard>' })"

# Sicherungskopie: die Datei enthaelt jede Einstellung, nicht nur diese.
$backup = "$settingsPath.bak-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
Copy-Item $settingsPath $backup
Write-Host "Sicherung: $backup"

New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
$settings.CustomWslDistroDir = $TargetDir
# Ohne BOM schreiben: `Set-Content -Encoding UTF8` setzt in Windows
# PowerShell 5.1 eine BOM davor, an der Gos JSON-Parser mit
# "invalid character" scheitert - Docker Desktop startet dann gar nicht mehr.
$json = $settings | ConvertTo-Json -Depth 20
[System.IO.File]::WriteAllText(
    $settingsPath, $json, (New-Object System.Text.UTF8Encoding($false))
)
Write-Host "Neu: $TargetDir" -ForegroundColor Green

$oldDisk = if ($old) { Join-Path $old "disk\docker_data.vhdx" }
           else { Join-Path $env:LOCALAPPDATA "Docker\wsl\disk\docker_data.vhdx" }

Write-Host ""
Write-Host "Docker Desktop jetzt starten. Es legt unter $TargetDir eine leere" -ForegroundColor Cyan
Write-Host "Festplatte an; Images und Volumes sind dann leer." -ForegroundColor Cyan

if (Test-Path $oldDisk) {
    $gb = [math]::Round((Get-Item $oldDisk).Length / 1GB, 1)
    Write-Host ""
    Write-Host "Alte Festplatte, jetzt verwaist: $oldDisk ($gb GB)" -ForegroundColor Yellow
    Write-Host "Erst loeschen, wenn Docker am neuen Ort sauber laeuft:" -ForegroundColor Yellow
    Write-Host "  Remove-Item `"$oldDisk`" -Force" -ForegroundColor Yellow
}
