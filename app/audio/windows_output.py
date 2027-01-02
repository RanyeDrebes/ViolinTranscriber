"""Native Windows playback for WSL, bypassing the WSLg Pulse/RDP transport."""

import base64
from pathlib import Path
import select
import time
import subprocess
import threading
from typing import Callable

# Fixed program. The local filename is data sent over stdin, never script text.
# WPF needs the STA dispatcher for MediaOpened, MediaFailed and MediaEnded.
_PLAYER = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName WindowsBase
Add-Type -AssemblyName PresentationCore
$reader = [IO.StreamReader]::new([Console]::OpenStandardInput(), [Text.Encoding]::ASCII)
$path = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($reader.ReadLine()))
$player = [Windows.Media.MediaPlayer]::new()
$frame = [Windows.Threading.DispatcherFrame]::new()
$timer = [Windows.Threading.DispatcherTimer]::new()
$timer.Interval = [TimeSpan]::FromMilliseconds(20)
$script:code = 0
$script:pending = $reader.ReadLineAsync()
$player.add_MediaFailed({ $script:code = 2; $frame.Continue = $false })
$player.add_MediaEnded({ $frame.Continue = $false })
$player.add_MediaOpened({ [Console]::WriteLine('READY') })
$timer.add_Tick({
    if ($script:pending.IsCompleted) {
        $message = $script:pending.Result
        if ($null -eq $message -or $message -eq 'STOP') {
            $frame.Continue = $false
            return
        }
        if ($message -eq 'PLAY') {
            $player.Play()
        } else {
            $player.Volume = [int]$message / 10000.0
        }
        $script:pending = $reader.ReadLineAsync()
    }
})
$copy = $null
try {
    $source = [Uri]::new($path)
    if ($source.IsUnc) {
        # WSL /tmp is a UNC share. Buffer on the Windows disk before playback.
        $copy = [IO.Path]::Combine([IO.Path]::GetTempPath(), [IO.Path]::GetRandomFileName() + '.wav')
        [IO.File]::Copy($path, $copy)
        $source = [Uri]::new($copy)
    }
    $player.Open($source)
    $timer.Start()
    [Windows.Threading.Dispatcher]::PushFrame($frame)
} finally {
    $timer.Stop()
    $player.Close()
    if ($copy) {
        try { [IO.File]::Delete($copy) } catch [IO.IOException] {
            Start-Sleep -Milliseconds 100
            [IO.File]::Delete($copy)
        }
    }
}
exit $script:code
"""


def _send(process: subprocess.Popen, value: bytes) -> None:
    process.stdin.write(value + b"\n")
    process.stdin.flush()


def play_windows(
    path: Path,
    gain: Callable[[], float],
    cancelled: threading.Event,
    ready: Callable[[], None],
    release: threading.Event,
) -> None:
    """Open the prepared WAV on the host, then synchronize with the Qt clock."""
    native_path = subprocess.run(
        ["wslpath", "-w", str(path.resolve())], check=True, capture_output=True, timeout=5,
    ).stdout.rstrip(b"\r\n")
    if cancelled.is_set():
        return
    if not native_path:
        raise RuntimeError("Der Windows-Pfad für die Wiedergabe fehlt.")
    command = [
        "powershell.exe", "-NoProfile", "-NonInteractive", "-STA", "-WindowStyle", "Hidden",
        "-Command", _PLAYER,
    ]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    ) as process:
        try:
            _send(process, base64.b64encode(native_path))
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                if cancelled.is_set():
                    return
                if select.select([process.stdout], [], [], 0.05)[0]:
                    if process.stdout.readline().strip() != b"READY":
                        raise RuntimeError("Windows konnte die WAV-Datei nicht öffnen.")
                    break
            else:
                raise RuntimeError("Zeitüberschreitung beim Öffnen der Windows-Audioausgabe.")
            level = round(gain() * 10000)
            _send(process, str(level).encode("ascii"))
            ready()
            while not release.wait(0.1):
                if cancelled.is_set():
                    return
                if process.poll() is not None:
                    raise RuntimeError("Windows beendete die Vorbereitung vor dem Start.")
            if cancelled.is_set():
                return
            _send(process, b"PLAY")
            while process.poll() is None and not cancelled.wait(0.04):
                next_level = round(gain() * 10000)
                if next_level != level:
                    _send(process, str(next_level).encode("ascii"))
                    level = next_level
            if not cancelled.is_set() and process.returncode:
                raise RuntimeError(f"Windows-Audioausgabe beendet mit Fehler {process.returncode}.")
        finally:
            # EOF also stops the Windows process if its WSL parent disappears.
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
