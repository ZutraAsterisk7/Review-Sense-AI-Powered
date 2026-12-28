"""Noise cleaning and structural text normalization for English and Bahasa Melayu reviews."""

from __future__ import annotations

import html
import re
import unicodedata

# Regex patterns compiled once at import time for fast batch processing
_RT_PREFIX_RE = re.compile(r"^\s*RT\s+@\w+:?\s*", flags=re.IGNORECASE)
_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", flags=re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]+)")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"\s+")

# Malay numeral-2 reduplication pattern (e.g., 'sama2' -> 'sama-sama', 'sedap2' -> 'sedap-sedap')
# Applied AFTER @mentions and URLs are removed so handles like '@user2' are never touched.
_MALAY_REDUP2_RE = re.compile(r"\b([A-Za-z]{3,15})2\b")

# Common English/technical tokens ending in '2' that must NOT be expanded as Malay reduplications
_NON_REDUP_STEMS = frozenset(
    {
        "co",
        "mp",
        "ps",
        "v",
        "part",
        "day",
        "tier",
        "type",
        "phase",
        "stage",
        "step",
        "level",
        "version",
        "covid",
        "sars",
    }
)

# Smart elongation patterns:
# - Keep English double 'ee' and 'oo' (e.g. 'foood' -> 'food', 'goood' -> 'good', 'sweeeet' -> 'sweet')
# - Keep double 'l', 's', 'f', 'z' (e.g. 'wellll' -> 'well')
# - Collapse 3+ repeats of other letters to 1 (e.g. 'sedapppp' -> 'sedap', 'lambattt' -> 'lambat')
_ELONGATED_EO_RE = re.compile(r"([eEoO])\1{2,}")
_ELONGATED_DOUBLE_CONS_RE = re.compile(r"([lLsSfFzZ])\1{2,}")
_ELONGATED_SINGLE_RE = re.compile(r"([a-df-km-np-rt-yA-DF-KM-NP-RT-Y])\1{2,}")

# Repeated punctuation (e.g. '!!!!' -> '!', '???' -> '?', '....' -> '.')
_REPEATED_PUNCT_RE = re.compile(r"([!?.])\1+")

# Unambiguous Malaysian SMS / consonant-dropped shorthand expanded for Transformer inputs
# so subword tokenizers (DistilmBERT / mBERT) recognize 'x sdp' as 'tidak sedap'.
_TRANSFORMER_MALAY_SMS_MAP: dict[str, str] = {
    "takde": "tidak ada",
    "xde": "tidak ada",
    "tkde": "tidak ada",
    "takda": "tidak ada",
    "xda": "tidak ada",
    "xleh": "tidak boleh",
    "takleh": "tidak boleh",
    "xnak": "tidak mahu",
    "taknak": "tidak mahu",
    "xnk": "tidak mahu",
    "bkn": "bukan",
    "blm": "belum",
    "jgn": "jangan",
    "yg": "yang",
    "dgn": "dengan",
    "utk": "untuk",
    "sbb": "sebab",
    "krn": "kerana",
    "tp": "tetapi",
    "tpi": "tetapi",
    "klu": "kalau",
    "mcm": "macam",
    "dlm": "dalam",
    "drpd": "daripada",
    "kpd": "kepada",
    "kt": "dekat",
    "dh": "sudah",
    "blh": "boleh",
    "nk": "mahu",
    "mmg": "memang",
    "sgt": "sangat",
    "byk": "banyak",
    "bnyk": "banyak",
    "skrg": "sekarang",
    "knp": "kenapa",
    "mkn": "makan",
    "mknn": "makanan",
    "mknan": "makanan",
    "sdp": "sedap",
    "hrga": "harga",
    "mhl": "mahal",
    "mrh": "murah",
    "lmbt": "lambat",
    "cpt": "cepat",
    "tmpt": "tempat",
    "tmpat": "tempat",
    "kdai": "kedai",
    "trbaik": "terbaik",
    "svs": "servis",
    "bishe": "biasa",
    "bise": "biasa",
    "biase": "biasa",
    "dorg": "mereka",
    "drg": "mereka",
    "diorg": "mereka",
    "dorang": "mereka",
    "diorang": "mereka",
    "padu": "hebat",
    "mantap": "hebat",
    "mantul": "hebat",
    "boek": "terbaik",
    "tiptop": "terbaik",
    "ngam": "sesuai",
    "ciput": "sedikit",
    "kayangan": "mahal",
    "hambar": "tawar",
    "lemau": "tidak rangup",
    "camni": "macam ini",
    "cmni": "macam ini",
    "camtu": "macam itu",
    "cmtu": "macam itu",
    "pastu": "lepas itu",
    "pstu": "lepas itu",
    "dtg": "datang",
    "smpai": "sampai",
    "tggu": "tunggu",
    "byr": "bayar",
}

_MALAY_CONTEXT_CUES_RE = re.compile(
    r"\b(?:yang|yg|dan|tidak|tak|xde|takde|sedap|sdp|makan|mkn|mknn|mknan|makanan|"
    r"kedai|kdai|harga|hrga|mahal|mhl|murah|mrh|servis|svs|lambat|lmbt|meja|"
    r"kotor|bersih|tapi|tp|tetapi|sangat|sgt|memang|mmg|dekat|kt|ini|ni|itu|tu|"
    r"langsung|berbaloi|layanan|pekerja|aku|saya|rasa|bishe|bise|biasa|dorg|dorang|"
    r"padu|mantap|ngam|ciput|kayangan|hambar|lemau|je|jer|lah)\b",
    flags=re.IGNORECASE,
)
_WORD_TOKEN_RE = re.compile(r"\b[A-Za-z]+\b")


def _expand_malay_sms_for_transformer(text: str) -> str:
    """Expand consonant-dropped Malay SMS abbreviations when Malay context is present."""
    if len(_MALAY_CONTEXT_CUES_RE.findall(text)) < 2:
        return text

    def _replace_tok(match: re.Match[str]) -> str:
        word = match.group(0)
        low = word.lower()
        if low == "x":
            mapped = "tidak"
        else:
            mapped = _TRANSFORMER_MALAY_SMS_MAP.get(low)
            if mapped is None:
                return word
        if word[0].isupper():
            return mapped.capitalize()
        return mapped

    return _WORD_TOKEN_RE.sub(_replace_tok, text)


def _expand_malay_redup_match(match: re.Match[str]) -> str:
    stem = match.group(1)
    if stem.lower() in _NON_REDUP_STEMS:
        return match.group(0)
    return f"{stem}-{stem}"


def normalize_elongation(text: str) -> str:
    """Reduce expressive character elongation (3+ repeats) without breaking English/Malay words."""
    text = _ELONGATED_EO_RE.sub(r"\1\1", text)
    text = _ELONGATED_DOUBLE_CONS_RE.sub(r"\1\1", text)
    text = _ELONGATED_SINGLE_RE.sub(r"\1", text)
    return text


def clean_review_base(text: str) -> str:
    """Clean raw noise while preserving natural casing, phrasing, and punctuation.

    Suitable directly as `clean_text_transformer` for Multilingual Transformers
    (e.g., mBERT / XLM-RoBERTa) and as the first stage before TF-IDF normalization.
    """
    if not text:
        return ""

    # 1. Decode HTML entities (&amp; -> &, &#39; -> ') and normalize Unicode (NFKC)
    cleaned = html.unescape(str(text))
    cleaned = unicodedata.normalize("NFKC", cleaned)

    # Standardize curly quotes/apostrophes to ASCII
    cleaned = (
        cleaned.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )

    # 2. Strip RT prefixes, URLs, and @mentions
    cleaned = _RT_PREFIX_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _MENTION_RE.sub(" ", cleaned)

    # 3. Unwrap hashtags (#KerajaanGagal -> KerajaanGagal, #sedap -> sedap)
    cleaned = _HASHTAG_RE.sub(r"\1", cleaned)

    # 4. Remove invisible control characters
    cleaned = _CONTROL_CHARS_RE.sub(" ", cleaned)

    # 5. Expand Malaysian numeral-2 reduplications (sama2 -> sama-sama, sedap2 -> sedap-sedap)
    cleaned = _MALAY_REDUP2_RE.sub(_expand_malay_redup_match, cleaned)

    # 6. Normalize expressive character elongation, Malay SMS shorthand & punctuation
    cleaned = normalize_elongation(cleaned)
    cleaned = _expand_malay_sms_for_transformer(cleaned)
    cleaned = _REPEATED_PUNCT_RE.sub(r"\1", cleaned)

    # 7. Collapse whitespace
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned
