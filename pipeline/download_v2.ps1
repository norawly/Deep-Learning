Set-Location C:\DLCS
$env:TMP = "C:\DLCS\cache\tmp"; $env:TEMP = $env:TMP; $env:PYTHONIOENCODING = "utf-8"
& C:\DLCS\.venv\Scripts\python.exe -u -m pipeline.download_v2 *>> C:\DLCS\runs\download_v2.log
