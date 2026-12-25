"""Common text normalization for the language models; preserve verse structure."""
import re
import unicodedata

HEADER = re.compile(
    r"^\s*\[\s*(?:intro(?:duction)?|outro|couplet|verse|refrain|chorus|hook|"
    r"pré[- ]?refrain|pre[- ]?chorus|post[- ]?chorus|pont|bridge|interlude|break|skit)"
    r"(?=\W|$)[^\]\r\n]*\]\s*$", re.IGNORECASE
)

def clean_lyrics(text: str) -> str:
    """Remove recognized standalone section labels, not inline words or ad-libs."""
    text = unicodedata.normalize("NFC", text.removeprefix("\ufeff"))
    lines = text.splitlines()
    out = []
    for line in lines:
        if HEADER.fullmatch(line):
            continue
        line = line.rstrip()
        if line or (out and out[-1]):
            out.append(line)
    return "\n".join(out).strip("\n")
