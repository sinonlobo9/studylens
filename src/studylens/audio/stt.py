from __future__ import annotations

from ..config import settings


def stt_transcribe_audio_file(filepath: str) -> str:
    """Transcribe audio. Uses OpenAI Whisper API if OPENAI_API_KEY is set.
    Local whisper is optional and not enabled by default.
    """
    if settings.openai_api_key:
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key)
        with open(filepath, "rb") as f:
            tr = client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                response_format="text",
            )
        return str(tr)

    if settings.use_local_whisper:
        # Optional local transcribe (requires: pip install faster-whisper and ffmpeg installed)
        from faster_whisper import WhisperModel

        model = WhisperModel("base", device="cpu", compute_type="int8")
        segments, _info = model.transcribe(filepath)
        return " ".join(seg.text for seg in segments).strip()

    raise RuntimeError("No STT provider configured. Set OPENAI_API_KEY or USE_LOCAL_WHISPER=true.")
