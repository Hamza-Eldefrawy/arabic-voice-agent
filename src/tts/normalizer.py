# src/tts/normalizer.py
import re

def normalize_arabic_text(text: str) -> str:
    """Cleans LLM text so TTS pronounces symbols and punctuation naturally."""
    # 1. Remove any stray markdown formatting (*, #, _, `)
    text = re.sub(r"[*#_`~]", "", text)

    # 2. Replace common symbols with spoken Arabic equivalents
    replacements = {
        "%": " في المية ",
        "$": " دولار ",
        "&": " و ",
        "@": " آت ",
        "/": " على ",
    }
    for symbol, spoken in replacements.items():
        text = text.replace(symbol, spoken)

    # 3. Collapse extra spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text