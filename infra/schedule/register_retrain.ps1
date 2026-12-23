<#
Registers a weekly Windows task that runs one retraining cycle (python -m mfe.mlops.retrain).
Sundays at 03:00, low priority, two CPU threads. Nothing is scheduled until you run this script.

  powershell -ExecutionPolicy Bypass -File infra\schedule\register_retrain.ps1            # register
  powershell -ExecutionPolicy Bypass -File infra\schedule\register_retrain.ps1 -WhatIf    # show only
  Unregister-ScheduledTask -TaskName mfe-retrain                                          # remove
#>
[CmdletBinding(SupportsShouldProcess)]
param([string]$TaskName = 'mfe-retrain', [string]$At = '03:00')

$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { throw "no virtual environment at $python" }
$run = "/c set PYTHONPATH=src&& `"$python`" -m mfe.mlops.retrain --threads 2 >> .tmp\retrain.log 2>&1"
$action = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument $run -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Sunday -At $At
$settings = New-ScheduledTaskSettingsSet -Priority 8 -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 2)
if ($PSCmdlet.ShouldProcess("$TaskName, Sundays at $At", 'Register scheduled task')) {
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Force
}
