import re

def clean_text(text):
    """
    Basic Somali text cleaning.
    - Lowercase
    - Remove punctuation/numbers
    """
    text = text.lower()
    text = re.sub(r"[^a-zA-ZÀ-ÿ\u0600-\u06FF\s]", "", text)  # keep Somali + Arabic chars
    return text.strip()
