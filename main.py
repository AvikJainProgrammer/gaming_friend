"""Gaming Friend — voice-powered gaming companion via local Ollama LLM.

Usage (from speech_to_text directory):
    python gaming_friend/main.py
    python gaming_friend/main.py --stt google --model llama3.1
    python gaming_friend/main.py --voice en-US-AriaNeural --whisper-model small

Controls:
    Ctrl+C  -> quit
"""

import argparse
import sys

from voicekit import LanguageTranslator, VoiceRecorder

from llm import chat
from stt import transcribe_google, transcribe_local
from tts import speak

SYSTEM_PROMPT = (
    "You are GF, a chill and energetic gaming buddy. "
    "Your friend is actively playing a game right now, so keep every reply SHORT — "
    "1 to 3 sentences max. No bullet points, no markdown, just natural casual speech. "
    "Be funny and supportive. React to what they say: hype them up when they're frustrated, "
    "celebrate with them when they're winning, and chat like a real friend would mid-game."
)

# Keep at most this many back-and-forth turns in context
MAX_TURNS = 10


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gaming Friend — voice-powered gaming companion")
    p.add_argument(
        "--stt", choices=["local", "google"], default="local",
        help=(
            "Speech-to-text backend. "
            "'local' uses voicekit + Whisper (no internet needed). "
            "'google' sends audio to Google's free API (needs internet). "
            "Default: local"
        ),
    )
    p.add_argument(
        "--model", default="llama3.2:1b",
        help="Ollama model to use (default: llama3.2:1b). Any model from `ollama list` works.",
    )
    p.add_argument(
        "--voice", default="en-US-GuyNeural",
        help=(
            "Edge TTS voice (default: en-US-GuyNeural). "
            "Run 'edge-tts --list-voices' for all options."
        ),
    )
    p.add_argument(
        "--whisper-model", default="large-v3", dest="whisper_model",
        help=(
            "Whisper model for local STT (default: large-v3). "
            "Use 'small' or 'base' for faster/lighter transcription."
        ),
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print("=== Gaming Friend ===")
    print(f"  STT  : {args.stt}")
    print(f"  LLM  : {args.model}  (Ollama @ localhost:11434)")
    print(f"  Voice: {args.voice}")
    print()

    print("Loading voice activity detection...")
    recorder = VoiceRecorder()

    translator = None
    if args.stt == "local":
        print(f"Loading Whisper '{args.whisper_model}'... (first run downloads the model)")
        translator = LanguageTranslator(lang="english", model=args.whisper_model)

    history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    print("\nReady! Start talking. Ctrl+C to quit.\n")
    print("-" * 42)

    try:
        for audio in recorder.listen():
            # --- Speech to text ---
            if args.stt == "local":
                text = transcribe_local(audio, translator)
            else:
                text = transcribe_google(audio)

            if not text.strip():
                continue

            print(f"You : {text}")

            # --- LLM ---
            history.append({"role": "user", "content": text})
            try:
                response = chat(history, model=args.model)
            except Exception as e:
                print(f"[LLM error: {e}]")
                print("Tip: make sure Ollama is running (`ollama serve`) and the model is pulled.")
                history.pop()
                continue

            history.append({"role": "assistant", "content": response})

            # Trim history to stay within MAX_TURNS (keep system prompt at index 0)
            max_msgs = 1 + MAX_TURNS * 2
            if len(history) > max_msgs:
                history = [history[0]] + history[-MAX_TURNS * 2:]

            print(f"GF  : {response}\n")

            # --- TTS ---
            try:
                speak(response, voice=args.voice)
            except Exception as e:
                print(f"[TTS error: {e}]")

    except KeyboardInterrupt:
        print("\n\nGG! See you in the next game!")
        sys.exit(0)


if __name__ == "__main__":
    main()
