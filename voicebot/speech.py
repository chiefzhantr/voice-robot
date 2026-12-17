"""Voice input (microphone + Whisper) and voice output (pyttsx3).

Both are optional: if a library or the microphone is missing, the demo falls
back to typed commands and printed replies.
"""

from __future__ import annotations

import platform
import queue
import shutil
import subprocess
import sys

SAMPLE_RATE = 16_000  # Whisper expects 16 kHz mono audio


# ---------------------------------------------------------------- recording
def record(seconds: float | None = None, sample_rate: int = SAMPLE_RATE):
    """Record from the default microphone.

    seconds=None: record until the user presses Enter (max 15 s).
    Returns a float32 numpy array in [-1, 1].
    """
    import numpy as np
    import sounddevice as sd

    if seconds is not None:
        audio = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="float32")
        sd.wait()
        return audio[:, 0]

    chunks: queue.Queue = queue.Queue()

    def callback(indata, frames, t, status):  # runs in the audio thread
        chunks.put(indata.copy())

    with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", callback=callback):
        input("  Recording... press Enter to stop. ")
    data = []
    while not chunks.empty():
        data.append(chunks.get())
    if not data:
        return np.zeros(0, dtype="float32")
    audio = np.concatenate(data)[:, 0]
    return audio[: 15 * sample_rate]


def save_wav(path, audio, sample_rate: int = SAMPLE_RATE) -> None:
    import soundfile as sf

    sf.write(str(path), audio, sample_rate)


def load_wav(path):
    """Load a WAV file as 16 kHz mono float32 (resampling if needed)."""
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        n = int(len(audio) * SAMPLE_RATE / sr)
        audio = np.interp(np.linspace(0, len(audio), n, endpoint=False), np.arange(len(audio)), audio)
    return audio.astype("float32")


# ---------------------------------------------------------- speech-to-text
class WhisperSTT:
    """Speech-to-text with OpenAI Whisper (runs locally, no API key)."""

    def __init__(self, model_size: str = "base", language: str | None = "en"):
        import whisper

        self.model = whisper.load_model(model_size)
        self.language = language  # None = auto-detect (useful for ru / kk tests)

    def transcribe(self, audio) -> str:
        # Passing a numpy array means Whisper does not need ffmpeg.
        result = self.model.transcribe(
            audio, language=self.language, fp16=False,
            # A short prompt with our vocabulary noticeably reduces errors like
            # "read bowl" instead of "red ball".
            initial_prompt=("Robot commands: go to, pick up, open, put down the red green blue purple "
                            "yellow grey ball, box, key, door, goal. Hint. Next level."),
        )
        return result["text"].strip()


# ------------------------------------------------------------ text-to-speech
class Speaker:
    """Offline voice replies. On macOS uses the built-in `say` command (pyttsx3 on
    macOS often goes silent after the first reply); elsewhere uses pyttsx3."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.engine = None
        if not enabled:
            return
        if platform.system() == "Darwin" and shutil.which("say"):
            return  # `say` is used directly in say()
        try:
            import pyttsx3

            self.engine = pyttsx3.init()
            self.engine.setProperty("rate", 175)
        except Exception as e:  # pyttsx3 missing or no speech driver
            print(f"[tts] pyttsx3 unavailable ({e}); using fallback", file=sys.stderr)

    def say(self, text: str) -> None:
        print(f"Robot: {text}")
        if not self.enabled:
            return
        if self.engine is not None:
            try:
                self.engine.say(text)
                self.engine.runAndWait()
                return
            except Exception as e:
                print(f"[tts] pyttsx3 failed ({e})", file=sys.stderr)
        if platform.system() == "Darwin" and shutil.which("say"):
            subprocess.run(["say", text], check=False)
