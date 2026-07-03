"""Speech-to-text backends for Gaming Friend.

Two modes:
  local  — voicekit LanguageTranslator (faster-whisper, runs on your GPU/CPU)
  google — Google's free speech recognition API via SpeechRecognition
            (requires internet; voicekit VoiceRecorder still handles mic capture)
"""

import numpy as np


def transcribe_local(audio: np.ndarray, translator) -> str:
    """Transcribe with the local Whisper model loaded into `translator`."""
    result = translator.convert(audio)
    return result.text


def transcribe_google(audio: np.ndarray, sample_rate: int = 16000) -> str:
    """Transcribe by sending audio to Google's free STT API."""
    try:
        import speech_recognition as sr
    except ImportError:
        raise ImportError(
            "SpeechRecognition is not installed.\n"
            "Run: .venv\\Scripts\\pip install SpeechRecognition"
        )

    # Convert float32 PCM → int16 bytes that SpeechRecognition expects
    audio_int16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    audio_data = sr.AudioData(audio_int16.tobytes(), sample_rate, 2)

    recognizer = sr.Recognizer()
    try:
        return recognizer.recognize_google(audio_data)
    except sr.UnknownValueError:
        return ""
    except sr.RequestError as e:
        print(f"[Google STT error: {e}]")
        return ""
