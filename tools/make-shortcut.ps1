# Puts a "Silent Dictation" icon on the desktop that opens the home window (hub.py).
$root = Split-Path -Parent $PSScriptRoot
$desktop = [Environment]::GetFolderPath('Desktop')
$link = Join-Path $desktop 'Silent Dictation.lnk'
$shell = New-Object -ComObject WScript.Shell
$s = $shell.CreateShortcut($link)
$s.TargetPath = Join-Path $root '.venv\Scripts\pythonw.exe'
$s.Arguments = '"' + (Join-Path $root 'hub.py') + '"'
$s.WorkingDirectory = $root
$s.IconLocation = (Join-Path $root 'assets\icon.ico') + ',0'
$s.Description = 'Silent Dictation: mouth it, it types'
$s.Save()
Write-Output "Shortcut created: $link"
