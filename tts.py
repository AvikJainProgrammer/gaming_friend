"""Text-to-speech via edge-tts for Gaming Friend."""

import asyncio
import os
import tempfile

import edge_tts
import playsound


async def _speak_async(text: str, voice: str) -> None:
    communicate = edge_tts.Communicate(text, voice)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        tmp_path = f.name
    try:
        await communicate.save(tmp_path)
        playsound.playsound(tmp_path)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def speak(text: str, voice: str = "en-US-GuyNeural") -> None:
    """Convert text to speech and play it (blocks until done)."""
    if not text.strip():
        return
    asyncio.run(_speak_async(text, voice))
