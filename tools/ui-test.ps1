# Runs a Cadmium UI script (see crates/app/src/automation.rs) on the secondary monitor, or, with
# one monitor, outside the visible desktop.
# Build first: cargo build -p cadmium-app --release
#
# The window opens there without being activated (the run is stopped if it ever is), all input comes from the script inside the
# app, and screenshots are the app's own frames: nothing touches the real mouse, keyboard,
# focus or screen, so other applications keep working undisturbed.
#
#   pwsh tools/ui-test.ps1 -Script steps.txt [-Target fixture:cube | ""] [-Width 1600] [-Height 900]
#                          [-AppArgs @("--recovery-dir", "C:\some\dir")]
param(
    [Parameter(Mandatory)] [string]$Script,
    [string]$Target = "fixture:cube",
    [string]$Exe = "$PSScriptRoot\..\target\release\cadmium.exe",
    [int]$Width = 1600,
    [int]$Height = 900,
    [int]$TimeoutSec = 180,
    [string[]]$AppArgs = @()
)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Windows.Forms
Add-Type @"
using System; using System.Runtime.InteropServices;
public static class DpiAware {
    [DllImport("user32.dll")] public static extern bool SetProcessDpiAwarenessContext(IntPtr v);
    [DllImport("user32.dll")] static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr w, out uint pid);
    // The process whose window has the user's keyboard.
    public static uint ForegroundProcess() { uint pid; GetWindowThreadProcessId(GetForegroundWindow(), out pid); return pid; }
}
"@
# Per-monitor DPI awareness: screen bounds in physical pixels.
[DpiAware]::SetProcessDpiAwarenessContext([IntPtr](-4)) | Out-Null
$second = [System.Windows.Forms.Screen]::AllScreens | Where-Object { -not $_.Primary } | Select-Object -First 1
if ($second) {
    $area = $second.WorkingArea
    $w = [Math]::Min($Width, $area.Width - 80)
    $h = [Math]::Min($Height, $area.Height - 80)
    $place = $second.DeviceName
    $rect = "{0},{1},{2},{3}" -f ($area.X + 40), ($area.Y + 40), $w, $h
} else {
    # Well to the right of everything that is shown.
    $place = "no screen (one monitor)"
    $rect = "{0},{1},{2},{3}" -f ([System.Windows.Forms.SystemInformation]::VirtualScreen.Right + 400), 40, $Width, $Height
}
$p = Start-Process -FilePath (Resolve-Path $Exe) -ArgumentList (@("--ui-script", "`"$((Resolve-Path $Script).Path)`"", "--window-rect", $rect) + ($AppArgs | ForEach-Object { "`"$_`"" }) + @($Target | Where-Object { $_ })) -PassThru
$until = (Get-Date).AddSeconds($TimeoutSec)
while (-not $p.WaitForExit(100)) {
    if ([DpiAware]::ForegroundProcess() -eq $p.Id) {
        Stop-Process -Id $p.Id -Force
        throw "The scripted window took the focus: stopped."
    }
    if ((Get-Date) -gt $until) {
        Stop-Process -Id $p.Id -Force
        throw "UI script timed out after $TimeoutSec s"
    }
}
"exit code $($p.ExitCode) on $place at $rect"
