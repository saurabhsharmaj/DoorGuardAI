import base64
import logging
import os
import queue
import shutil
import subprocess
import threading


_logger = logging.getLogger(__name__)
_messages = queue.Queue()
_worker_lock = threading.Lock()
_worker_started = False
_worker_available = True


def announce(message: str):
    global _worker_started

    message = message.strip()
    if not message:
        return

    with _worker_lock:
        if not _worker_available:
            return
        _messages.put(message)
        if _worker_started:
            return
        _worker_started = True
        threading.Thread(
            target=_run_announcements,
            name="attendance-voice-announcer",
            daemon=True,
        ).start()


def _run_announcements():
    global _worker_available

    while True:
        message = _messages.get()
        try:
            if os.name == "nt":
                _speak_with_windows(message)
            else:
                _speak_with_espeak(message)
        except Exception:
            _logger.exception(
                "Host voice announcement failed; host announcements are disabled."
            )
            with _worker_lock:
                _worker_available = False
            return


def _speak_with_windows(message: str):
    encoded_message = base64.b64encode(message.encode("utf-8")).decode("ascii")
    script = (
        "$text = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('"
        + encoded_message
        + "')); Add-Type -AssemblyName System.Speech; "
        + "$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        + "$speaker.Speak($text); $speaker.Dispose()"
    )
    encoded_script = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-EncodedCommand",
            encoded_script,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )


def _speak_with_espeak(message: str):
    executable = shutil.which("espeak")
    if not executable:
        raise RuntimeError("The espeak host speech engine is not installed.")
    subprocess.run(
        [executable, "-s", "175", message],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )
