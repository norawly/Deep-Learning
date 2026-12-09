Set-Location C:\DLCS
$env:TMP="C:\DLCS\cache\tmp"; $env:TEMP=$env:TMP
python -m pipeline.download 2>&1 | Tee-Object -Append runs\download.log
