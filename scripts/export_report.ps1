param(
    [string]$InputPath = "report/Final_Report.md",
    [string]$OutputPath = "report/Final_Report.pdf"
)

if (-not (Get-Command pandoc -ErrorAction SilentlyContinue)) {
    Write-Error "Pandoc is not installed. Install it from https://pandoc.org/installing.html, then rerun this script."
    exit 1
}

Write-Host "Exporting $InputPath -> $OutputPath"
pandoc $InputPath -o $OutputPath

if ($LASTEXITCODE -ne 0) {
    Write-Error "Pandoc export failed."
    exit $LASTEXITCODE
}

Write-Host "PDF exported successfully: $OutputPath"
