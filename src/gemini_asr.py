"""
Phase 2: Pretrained Speech Recognition with Google Gemini Interactions API.

Progression of this file:
  Step 1 -> Safely read GEMINI_API_KEY from environment or local .env file.
  Step 2 -> Detect audio format (.wav, .mp3, .m4a, .ogg, .flac) -> MIME type.
  Step 3 -> Send Base64 audio to the Gemini Interactions API (/v1beta/interactions).
  Step 4 -> Extract the spoken word and test from the command line.
"""

import base64
import os
from pathlib import Path
import sys
import requests

# Verified active Flash model on your key (you can also try "gemini-3.8-flash")
GEMINI_MODEL = "gemini-3.5-flash"
INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"

# Official Gemini Audio MIME types (including Windows Sound Recorder .m4a)
MIME_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".m4a": "audio/m4a",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}


# --- STEP 1: Load API key safely (never hardcode keys in code) ---
def load_api_key() -> str:
    """Read GEMINI_API_KEY from environment variables or a local .env file."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key

    env_file = Path(__file__).resolve().parent.parent / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                name, value = line.split("=", 1)
                if name.strip() == "GEMINI_API_KEY":
                    return value.strip().strip('"').strip("'")

    raise RuntimeError(
        "GEMINI_API_KEY not found. Create a .env file in linguaAI with GEMINI_API_KEY=your_key"
    )


# --- STEP 2: Pick MIME type from file extension ---
def get_mime_type(file_path: Path) -> str:
    """Return the official Gemini audio MIME type for a recording."""
    ext = file_path.suffix.lower()
    if ext not in MIME_TYPES:
        raise ValueError(f"Unsupported audio format '{ext}'. Use one of: {list(MIME_TYPES)}")
    return MIME_TYPES[ext]


def _extract_text_from_interaction(data: dict) -> str:
    """Pull text cleanly from an Interactions API response."""
    if isinstance(data.get("output_text"), str):
        return data["output_text"].strip()

    texts: list[str] = []

    # Format A: top-level "outputs" array
    for item in data.get("outputs", []):
        if isinstance(item, dict) and item.get("type") == "text":
            texts.append(item.get("text", ""))

    # Format B: "steps" array with "model_output" content blocks
    if not texts:
        for step in data.get("steps", []):
            if isinstance(step, dict) and step.get("type") == "model_output":
                for block in step.get("content", []):
                    if isinstance(block, dict) and block.get("type") == "text":
                        texts.append(block.get("text", ""))

    return " ".join(t.strip() for t in texts if t and t.strip()).strip()


# --- STEP 3: Send audio bytes to Gemini Interactions API ---
def transcribe_audio(
    audio_bytes: bytes,
    mime_type: str = "audio/wav",
    language_name: str = "English",
) -> str:
    """
    Send raw audio bytes to Gemini via /v1beta/interactions and return what was heard.
    Instructs Gemini NOT to auto-correct mispronunciations (e.g., 'bad' vs 'bed').
    """
    api_key = load_api_key()
    audio_b64 = base64.b64encode(audio_bytes).decode("ascii")

    prompt = (
        f"Listen carefully to this {language_name} audio clip. "
        "Write ONLY the exact word or short phrase you actually hear spoken. "
        "Do NOT auto-correct pronunciation mistakes (for example, if the speaker says "
        "'bad' instead of 'bed', write 'bad'). "
        "Do NOT add punctuation or extra words. If no speech is audible, return empty text."
    )

    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "model": GEMINI_MODEL,
        "store": False,  # Privacy-first: don't store learner voice clips server-side
        "input": [
            {"type": "text", "text": prompt},
            {
                "type": "audio",
                "mime_type": mime_type,
                "data": audio_b64,
            },
        ],
    }

    response = requests.post(INTERACTIONS_URL, headers=headers, json=payload, timeout=30)
    if response.status_code != 200:
        raise RuntimeError(f"Gemini API error ({response.status_code}): {response.text}")

    return _extract_text_from_interaction(response.json())


# --- STEP 4: Command-line test runner ---
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/gemini_asr.py <path_to_audio_file>")
        sys.exit(1)

    audio_path = Path(sys.argv[1])
    if not audio_path.exists():
        print(f"File not found: {audio_path}")
        sys.exit(1)

    mime = get_mime_type(audio_path)
    heard = transcribe_audio(audio_path.read_bytes(), mime_type=mime, language_name="English")
    print(f"Model      : {GEMINI_MODEL}")
    print(f"Audio file : {audio_path.name}")
    print(f"Gemini heard: '{heard}'")