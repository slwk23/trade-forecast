# start-demo.ps1
# Starts the website in Docker and shares it with a temporary public link.
# Run from the project folder:   .\start-demo.ps1
# Stop everything with Ctrl+C (the container is removed automatically).

Set-Location $PSScriptRoot

# Make sure this window can find docker and cloudflared
$env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
            [System.Environment]::GetEnvironmentVariable("Path", "User")

# Remove an old demo container if one is still running
docker rm -f trade-forecast-demo *> $null

Write-Host "Starting the website in Docker..."
docker run -d --name trade-forecast-demo -p 8000:8000 `
    -v "${PWD}\models:/app/models" `
    -v "${PWD}\data:/app/data" `
    -v "${PWD}\reports:/app/reports" `
    trade-forecast | Out-Null

# Wait until the model is loaded (up to about 60 seconds)
$ready = $false
for ($i = 0; $i -lt 30; $i++) {
    try {
        $health = Invoke-RestMethod http://localhost:8000/health -TimeoutSec 2
        $ready = $true
        break
    } catch {
        Start-Sleep -Seconds 2
    }
}
if ($ready) {
    Write-Host "Website ready on http://localhost:8000  (model: $($health.model_run_id))"
} else {
    Write-Host "The website did not answer yet. Check with: docker logs trade-forecast-demo"
}

Write-Host ""
Write-Host "Creating the public link. Look for the line with https://....trycloudflare.com"
Write-Host "Keep this window open while people use the link. Press Ctrl+C to stop."
Write-Host ""

try {
    cloudflared tunnel --url http://localhost:8000
} finally {
    Write-Host "Stopping the website..."
    docker rm -f trade-forecast-demo *> $null
}
