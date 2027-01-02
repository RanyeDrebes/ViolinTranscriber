"""Validate a single video link and prepare local import commands without a shell."""

from __future__ import annotations

from pathlib import Path
import re
from shutil import which
import sys
from urllib.parse import parse_qs, urlsplit

import soundfile as sf


def youtube_url(value: str) -> str:
    """Discard tracking, timestamps and playlist parameters before contacting YouTube."""
    raw = value.strip()
    if not raw or len(raw) > 2048 or any(c.isspace() or ord(c) < 32 for c in raw):
        raise ValueError("Füge einen einzelnen YouTube-Videolink ein.")
    try:
        parts = urlsplit(raw if "://" in raw else "https://" + raw)
    except ValueError as exc:
        raise ValueError("Ungültiger Videolink.") from exc
    host = parts.netloc.lower()
    if parts.scheme not in ("http", "https") or host not in (
        "youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be",
    ):
        raise ValueError("Nur Links zu youtube.com oder youtu.be werden unterstützt.")
    path = parts.path.rstrip("/")
    key = ""
    if host == "youtu.be":
        key = path.removeprefix("/")
    elif path == "/watch":
        ids = parse_qs(parts.query, keep_blank_values=True).get("v", [])
        if len(ids) == 1:
            key = ids[0]
    elif path.startswith(("/shorts/", "/embed/")):
        key = path.split("/", 2)[-1]
    if not re.fullmatch(r"[a-zA-Z0-9_-]{11}", key):
        raise ValueError("Bitte einen Videolink verwenden. Kanäle und Playlists werden nicht unterstützt.")
    return "https://www.youtube.com/watch?v=" + key


def downloader(tools_dir: Path) -> list[str]:
    """Prefer the app's optional private installation, then an existing CLI."""
    if (tools_dir / "yt_dlp" / "__main__.py").is_file() and (tools_dir / "yt_dlp_ejs").is_dir():
        return [sys.executable, "-P", "-m", "yt_dlp"]
    executable = which("yt-dlp")
    return [executable] if executable else []


def setup_command(tools_dir: Path) -> list[str]:
    uv = which("uv")
    if not uv:
        local = Path.home() / ".local/bin/uv"
        if not local.is_file():
            raise ValueError("uv fehlt. Installiere yt-dlp[default] in der App-Umgebung und starte die App neu.")
        uv = str(local)
    return [
        uv, "pip", "install", "--python", sys.executable, "--target", str(tools_dir),
        "--upgrade", "--only-binary", ":all:", "yt-dlp[default]>=2026.3.17",
    ]


def _js_runtime() -> str:
    deno = which("deno")
    if deno:
        return "deno:" + deno
    # The Windows launcher uses a non-interactive shell, which skips nvm's profile.
    candidates = Path.home().glob(".nvm/versions/node/v*/bin/node")
    versions = []
    for path in candidates:
        version = path.parents[1].name.removeprefix("v")
        if re.fullmatch(r"\d+\.\d+\.\d+", version) and path.is_file():
            versions.append((tuple(map(int, version.split("."))), path))
    if versions and max(versions)[0][0] >= 22:
        return "node:" + str(max(versions)[1])
    node = which("node")
    if node:
        return "node:" + node
    raise ValueError("Für YouTube wird Deno ≥ 2.3 oder Node.js ≥ 22 benötigt.")


def download_command(url: str, tools_dir: Path) -> list[str]:
    command = downloader(tools_dir)
    if not command:
        raise ValueError("yt-dlp fehlt. Installiere zuerst das YouTube-Werkzeug.")
    return [
        *command, "--ignore-config", "--no-plugin-dirs", "--no-remote-components",
        "--js-runtimes", _js_runtime(), "--no-playlist", "--match-filters", "!is_live",
        "--format", "bestaudio", "--max-filesize", "1G", "--abort-on-unavailable-fragments",
        "--socket-timeout", "20", "--retries", "2", "--fragment-retries", "2",
        "--newline", "--no-colors", "--progress", "--progress-template",
        "download:VT:%(progress._percent_str)s", "--output", "source.%(ext)s",
        "--", youtube_url(url),
    ]


def wav_command(source: Path, target: Path) -> list[str]:
    ffmpeg = which("ffmpeg")
    if not ffmpeg:
        raise ValueError("FFmpeg fehlt. Installiere unter Debian mit: sudo apt install ffmpeg")
    return [
        ffmpeg, "-nostdin", "-v", "error", "-xerror", "-n", "-protocol_whitelist", "file",
        "-i", str(source), "-map", "0:a:0", "-vn", "-map_metadata", "-1",
        "-c:a", "pcm_f32le", "-rf64", "auto", "-f", "wav", str(target),
    ]


def publish_wav(staged: Path, destination: Path) -> None:
    """Publish only a complete, readable WAV. A race with another save must never overwrite it."""
    info = sf.info(staged)
    if info.frames <= 0 or info.subtype != "FLOAT" or info.format not in {"WAV", "WAVEX", "RF64"}:
        raise ValueError("FFmpeg hat keine lesbare 32-Bit-Float-WAV erzeugt.")
    # Both files are on the same volume. Cleanup removes only the staging link.
    try:
        destination.hardlink_to(staged)
    except FileExistsError as exc:
        raise ValueError("Das Ziel existiert bereits. Wähle einen neuen Dateinamen.") from exc
