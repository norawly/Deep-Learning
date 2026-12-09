# Autonomous launcher: sets project-local caches (process scope only) and runs the queue. Log: runs\pipeline.log
Set-Location C:\DLCS
$env:PIP_CACHE_DIR = "C:\DLCS\cache\pip"; $env:HF_HOME = "C:\DLCS\cache\hf"; $env:TORCH_HOME = "C:\DLCS\cache\torch"
$env:TMP = "C:\DLCS\cache\tmp"; $env:TEMP = $env:TMP; $env:MPLCONFIGDIR = "C:\DLCS\cache\mpl"; $env:PYTHONIOENCODING = "utf-8"
$env:PATH = "C:\DLCS\tools\ffmpeg\bin;" + $env:PATH
& C:\DLCS\.venv\Scripts\python.exe -m pipeline.run_all *>> C:\DLCS\runs\pipeline.log
