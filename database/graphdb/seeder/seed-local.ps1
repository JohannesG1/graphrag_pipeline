<#
.SYNOPSIS
Startet den HotpotQA-Seeder lokal gegen eine bestimmte Indexvariante.

.DESCRIPTION
Setzt Endpunkt, Core-Port und Fragenbereich in einem Aufruf. Ohne dieses
Skript greifen die Modul-Defaults - Basisendpunkt auf Port 8000 - und ein
Lauf landet in der Baseline-Instanz statt in der Variante.

Vor dem Start wird geprueft, dass unter der angegebenen Adresse wirklich ein
Core mit diesem Endpunkt laeuft.

.EXAMPLE
.\database\graphdb\seeder\seed-local.ps1
.EXAMPLE
.\database\graphdb\seeder\seed-local.ps1 -ApiPath /lightRag/index -ApiPort 8000 -DatasetCount 500
#>
param(
    [ValidateSet("/indexingTyped/index", "/indexingOntology/index", "/lightRag/index")]
    [string]$ApiPath = "/indexingTyped/index",
    [int]$ApiPort = 8001,
    [int]$DatasetStart = 0,
    [int]$DatasetCount = 500,
    [int]$MaxWorkers = 8
)

$ErrorActionPreference = "Stop"

$baseUrl = "http://127.0.0.1:$ApiPort"
$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    throw "Python der venv nicht gefunden: $python"
}

# Der Core meldet erst 'ready', wenn auch Neo4j erreichbar ist - damit faellt
# ein Lauf gegen einen laufenden Core mit toter Datenbank hier auf und nicht
# erst nach dem ersten Absatz.
Write-Host "Pruefe Core unter $baseUrl ..."
try {
    $ready = Invoke-RestMethod -Uri "$baseUrl/health/ready" -TimeoutSec 10
} catch {
    throw "Kein bereiter Core unter $baseUrl. Laeuft startup-typed.ps1 fuer diesen Port?"
}
if ($ready.status -ne "ready") {
    throw "Core unter $baseUrl meldet Status '$($ready.status)' statt 'ready'."
}

# Ein falscher Pfad wuerde sonst erst als 404 je Absatz auffallen, nach dem
# der Seeder bis zum Abbruchlimit weiterlaeuft.
$openapi = Invoke-RestMethod -Uri "$baseUrl/openapi.json" -TimeoutSec 10
if (-not $openapi.paths.PSObject.Properties.Name.Contains($ApiPath)) {
    throw "Der Core unter $baseUrl kennt $ApiPath nicht. Falscher Port oder alter Core-Stand?"
}

Write-Host ""
Write-Host "Endpunkt : $baseUrl$ApiPath" -ForegroundColor Green
Write-Host "Fragen   : $DatasetStart bis $($DatasetStart + $DatasetCount - 1) (HotpotQA validation)" -ForegroundColor Green
Write-Host "Worker   : $MaxWorkers" -ForegroundColor Green
Write-Host ""
Write-Host "Je Frage werden alle zehn Absaetze indexiert, Gold wie Distraktoren;"
Write-Host "wiederholte Titel ueberspringt der Core an der stabilen Dokument-ID."
Write-Host ""

$env:API_BASE_URL = $baseUrl
$env:API_PATH = $ApiPath
$env:DATASET_START = "$DatasetStart"
$env:DATASET_COUNT = "$DatasetCount"
$env:MAX_WORKERS = "$MaxWorkers"
$env:RAG_BACKEND = "light"

Push-Location $PSScriptRoot
try {
    & $python -m graphdbseeder.HotpotQqGraphDbSeeder
} finally {
    Pop-Location
}
