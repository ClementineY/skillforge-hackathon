"""ElevenLabs narration client for SkillForge run/status audio.

The client is intentionally small and uses only the standard library.  It is
an optional integration; the deterministic SkillForge core has no audio or
network dependency.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Tuple

DEFAULT_API_URL = "https://api.elevenlabs.io"
DEFAULT_VOICE_ID = "JBFqnCBsd6RMkjVDRZzb"  # George, from ElevenLabs' public docs.
DEFAULT_MODEL_ID = "eleven_multilingual_v2"
DEFAULT_OUTPUT_FORMAT = "mp3_44100_128"

Transport = Callable[[str, str, Mapping[str, str], bytes, float], Tuple[int, Mapping[str, str], bytes]]


class ElevenLabsAPIError(RuntimeError):
    """A non-success response from the ElevenLabs API."""

    def __init__(self, status: int, body: bytes) -> None:
        self.status = int(status)
        try:
            detail = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            detail = body.decode("utf-8", errors="replace")[:1000]
        self.detail = detail
        super().__init__("ElevenLabs API failed with {}: {}".format(status, detail))


def _default_transport(
    method: str, url: str, headers: Mapping[str, str], body: bytes, timeout: float
) -> Tuple[int, Mapping[str, str], bytes]:
    request = urllib.request.Request(url, data=body, headers=dict(headers), method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


class ElevenLabsClient:
    """Minimal text-to-speech client."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_API_URL,
        transport: Optional[Transport] = None,
        timeout: float = 60.0,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("ELEVENLABS_API_KEY", "")
        if not key:
            raise ValueError("ELEVENLABS_API_KEY is required for live ElevenLabs calls")
        self.api_key = key
        self.base_url = base_url.rstrip("/")
        self.transport = transport or _default_transport
        self.timeout = float(timeout)

    def text_to_speech(
        self,
        text: str,
        voice_id: str = DEFAULT_VOICE_ID,
        model_id: str = DEFAULT_MODEL_ID,
        output_format: str = DEFAULT_OUTPUT_FORMAT,
    ) -> bytes:
        if not text.strip():
            raise ValueError("text must be non-empty")
        if not voice_id.strip():
            raise ValueError("voice_id must be non-empty")
        payload = json.dumps(
            {"text": text, "model_id": model_id},
            separators=(",", ":"),
        ).encode("utf-8")
        url = "{}/v1/text-to-speech/{}?{}".format(
            self.base_url,
            urllib.parse.quote(voice_id, safe=""),
            urllib.parse.urlencode({"output_format": output_format}),
        )
        status, _, body = self.transport(
            "POST",
            url,
            {
                "xi-api-key": self.api_key,
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
            },
            payload,
            self.timeout,
        )
        if status != 200:
            raise ElevenLabsAPIError(status, body)
        if not body:
            raise ValueError("ElevenLabs returned empty audio")
        return body

    def write_speech(
        self,
        text: str,
        output: Path,
        voice_id: str = DEFAULT_VOICE_ID,
        model_id: str = DEFAULT_MODEL_ID,
        output_format: str = DEFAULT_OUTPUT_FORMAT,
    ) -> Path:
        audio = self.text_to_speech(
            text,
            voice_id=voice_id,
            model_id=model_id,
            output_format=output_format,
        )
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(audio)
        return target


def narration_text(summary: Mapping[str, Any]) -> str:
    """Build a concise spoken summary from SkillForge demo/evaluation metadata."""

    verified = summary.get("verified_skills")
    candidates = summary.get("candidates")
    rate = summary.get("verified_success_rate")
    parts = ["SkillForge run complete."]
    if candidates is not None:
        parts.append("Induced {} candidate skills.".format(candidates))
    if verified is not None:
        parts.append("Published {} verified skills.".format(verified))
    if rate is not None:
        parts.append("Verified retrieval succeeded at {:.0f} percent.".format(float(rate) * 100.0))
    parts.append("Inspect the written report for detailed evidence.")
    return " ".join(parts)


__all__ = [
    "DEFAULT_API_URL",
    "DEFAULT_MODEL_ID",
    "DEFAULT_OUTPUT_FORMAT",
    "DEFAULT_VOICE_ID",
    "ElevenLabsAPIError",
    "ElevenLabsClient",
    "narration_text",
]
