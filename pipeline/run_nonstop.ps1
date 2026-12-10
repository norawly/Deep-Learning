# Unattended second round: smoke test first, then the random search; restarts after a crash (state is resumable).
Set-Location C:\DLCS
$env:TMP = "C:\DLCS\cache\tmp"; $env:TEMP = $env:TMP; $env:PYTHONIOENCODING = "utf-8"; $env:MPLCONFIGDIR = "C:\DLCS\cache\mpl"
$env:PATH = "C:\DLCS\tools\ffmpeg\bin;" + $env:PATH
$log = "C:\DLCS\runs\nonstop.log"
& C:\DLCS\.venv\Scripts\python.exe -u -m pipeline.nonstop --smoke *>> $log
if ($LASTEXITCODE -ne 0) { "SMOKE FAILED" >> $log; exit 1 }
foreach ($i in 1..30) {
    & C:\DLCS\.venv\Scripts\python.exe -u -m pipeline.nonstop --hours 24 *>> $log
    if ($LASTEXITCODE -eq 0) { break }
    Start-Sleep 60
}
