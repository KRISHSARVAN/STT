import re
from jiwer import wer

# Simple text normalization for English
chars_to_ignore = "'\"`"


def normalize_text(text):
# lowercase, remove characters to ignore, collapse spaces
    text = text.lower()
    for ch in chars_to_ignore:
        text = text.replace(ch, "")
# remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text

def compute_wer(refs, preds):
# refs and preds are lists of strings
    return wer(refs, preds)