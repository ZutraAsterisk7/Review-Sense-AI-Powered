"""Bilingual lexical normalization for Classical ML (TF-IDF) and Transformer pipelines.

Handles:
1. English negation-preserving contraction expansion ('wasn't' -> 'was not').
2. Malaysian informal slang, SMS abbreviations, and Malay negation contractions
   ('xde' -> 'tidak ada', 'tak' -> 'tidak', 'yg' -> 'yang', 'sdp' -> 'sedap').
3. Sentiment-safe stopword filtering (optional) that strictly preserves negations,
   intensifiers, and contrastive conjunctions in both English and Bahasa Melayu.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.preprocessing.cleaner import clean_review_base

# English contractions — explicitly preserves 'not' for TF-IDF sentiment bigrams
ENGLISH_CONTRACTIONS: dict[str, str] = {
    "aren't": "are not",
    "can't": "cannot",
    "couldn't": "could not",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hasn't": "has not",
    "haven't": "have not",
    "isn't": "is not",
    "mightn't": "might not",
    "mustn't": "must not",
    "needn't": "need not",
    "shan't": "shall not",
    "shouldn't": "should not",
    "wasn't": "was not",
    "weren't": "were not",
    "won't": "will not",
    "wouldn't": "would not",
    "i'm": "i am",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "they're": "they are",
    "we're": "we are",
    "you're": "you are",
    "i've": "i have",
    "they've": "they have",
    "we've": "we have",
    "i'd": "i would",
    "i'll": "i will",
    "we'll": "we will",
}

# Malaysian informal slang, SMS shorthand, and colloquial Bahasa Melayu normalizations.
# Carefully curated so ambiguous English words (e.g. 'in', 'on', 'no', 'so', 'to') are untouched.
MALAY_SLANG_MAP: dict[str, str] = {
    # Negations (critical for sentiment polarity!)
    "tak": "tidak",
    "x": "tidak",
    "tk": "tidak",
    "takde": "tidak ada",
    "xde": "tidak ada",
    "tkde": "tidak ada",
    "takda": "tidak ada",
    "xda": "tidak ada",
    "tiada": "tidak ada",
    "takkan": "tidak akan",
    "xkan": "tidak akan",
    "takleh": "tidak boleh",
    "xleh": "tidak boleh",
    "taknak": "tidak mahu",
    "xnak": "tidak mahu",
    "xnk": "tidak mahu",
    "bkn": "bukan",
    "blm": "belum",
    "blom": "belum",
    "jgn": "jangan",
    # High-frequency Malay function words & connectors
    "yg": "yang",
    "dgn": "dengan",
    "utk": "untuk",
    "sbb": "sebab",
    "krn": "kerana",
    "tp": "tetapi",
    "tpi": "tetapi",
    "tapi": "tetapi",
    "klu": "kalau",
    "klo": "kalau",
    "klau": "kalau",
    "mcm": "macam",
    "dlm": "dalam",
    "drpd": "daripada",
    "kpd": "kepada",
    "pd": "pada",
    "kt": "dekat",
    "kat": "dekat",
    "ni": "ini",
    "nie": "ini",
    "tu": "itu",
    "tue": "itu",
    "dh": "sudah",
    "dah": "sudah",
    "sdh": "sudah",
    "blh": "boleh",
    "bleh": "boleh",
    "nk": "mahu",
    "nak": "mahu",
    "mmg": "memang",
    "sgt": "sangat",
    "bgt": "sangat",
    "lg": "lagi",
    "lgi": "lagi",
    "org": "orang",
    "byk": "banyak",
    "bnyk": "banyak",
    "skrg": "sekarang",
    "knp": "kenapa",
    "nape": "kenapa",
    "camne": "macam mana",
    "mcmne": "macam mana",
    "je": "sahaja",
    "jer": "sahaja",
    "ja": "sahaja",
    "aje": "sahaja",
    "jugak": "juga",
    "jgk": "juga",
    "jg": "juga",
    "pulak": "pula",
    "plk": "pula",
    "dorang": "mereka",
    "diorang": "mereka",
    "dorg": "mereka",
    "drg": "mereka",
    "diorg": "mereka",
    "kitorg": "kami",
    "kitorang": "kami",
    "ktorg": "kami",
    "korang": "kamu",
    "korg": "kamu",
    "sy": "saya",
    "aq": "aku",
    "cite": "cerita",
    "bishe": "biasa",
    "bise": "biasa",
    "biase": "biasa",
    "camni": "macam ini",
    "cmni": "macam ini",
    "mcmni": "macam ini",
    "camtu": "macam itu",
    "cmtu": "macam itu",
    "mcmtu": "macam itu",
    "pastu": "lepas itu",
    "pstu": "lepas itu",
    "sume": "semua",
    "smua": "semua",
    "slalu": "selalu",
    "sllu": "selalu",
    "kene": "kena",
    "dtg": "datang",
    "smpai": "sampai",
    "smpi": "sampai",
    "tggu": "tunggu",
    "tgu": "tunggu",
    "ambik": "ambil",
    "amik": "ambil",
    "bawak": "bawa",
    "bwk": "bawa",
    "byr": "bayar",
    # Dining, service & review domain shorthand
    "mkn": "makan",
    "mknn": "makanan",
    "mknan": "makanan",
    "sdp": "sedap",
    "padu": "hebat",
    "mantap": "hebat",
    "mantul": "hebat",
    "boek": "terbaik",
    "baek": "terbaik",
    "tiptop": "terbaik",
    "surr": "sedap",
    "ngam": "sesuai",
    "kaw": "pekat",
    "ciput": "sedikit",
    "kayangan": "mahal",
    "hambar": "tawar",
    "lemau": "tidak rangup",
    "hanyir": "busuk",
    "brg": "barang",
    "hrga": "harga",
    "mhl": "mahal",
    "mrh": "murah",
    "lmbt": "lambat",
    "cpt": "cepat",
    "bsr": "besar",
    "kck": "kecil",
    "kecik": "kecil",
    "tmpt": "tempat",
    "tmpat": "tempat",
    "kdai": "kedai",
    "plg": "paling",
    "trbaik": "terbaik",
    "svs": "servis",
    "tq": "terima kasih",
    "tqvm": "terima kasih",
    "thx": "thanks",
    "tx": "thanks",
    "fav": "favorite",
    "bday": "birthday",
    "esp": "especially",
    "pls": "please",
    "plz": "please",
    "u": "you",
    "ur": "your",
    "cuz": "because",
    "coz": "because",
}

# Sentiment-safe stopwords: excludes negations ('not', 'no', 'never', 'tidak', 'bukan',
# 'belum', 'jangan'), intensifiers ('very', 'too', 'sangat', 'terlalu', 'paling', 'kurang'),
# and contrast markers ('but', 'however', 'tetapi') so polarity cues are NEVER lost.
SENTIMENT_SAFE_STOPWORDS: frozenset[str] = frozenset(
    {
        # English neutral function words
        "a", "an", "the", "am", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "of", "at", "by", "for", "with",
        "about", "into", "through", "during", "before", "after", "to", "from", "in",
        "on", "it", "its", "this", "that", "these", "those", "i", "me", "my", "we",
        "our", "you", "your", "he", "him", "his", "she", "her", "they", "them", "their",
        "and", "or", "as", "if", "so", "than",
        # Bahasa Melayu neutral function words
        "yang", "dan", "di", "ke", "dari", "daripada", "kepada", "pada", "untuk",
        "dengan", "dalam", "ini", "itu", "adalah", "ialah", "akan", "telah", "oleh",
        "atau", "jika", "kalau", "kerana", "sebab", "sebagai", "seperti", "bagi",
        "saya", "aku", "kami", "kita", "anda", "awak", "dia", "ia", "mereka",
    }
)

_CONTRACTIONS_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(k) for k in ENGLISH_CONTRACTIONS) + r")\b",
    flags=re.IGNORECASE,
)
_NON_WORD_TFIDF_RE = re.compile(r"[^a-z0-9\s-]")
_HYPHEN_CLEAN_RE = re.compile(r"(?:^-+|-+$|\s+-+|-\s+)")
_MULTI_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class PreprocessedReview:
    """Dual preprocessed representations for Transformer and Classical ML models."""

    clean_text_transformer: str
    clean_text_tfidf: str
    token_count: int


def expand_english_contractions(text: str) -> str:
    """Expand English contractions in lowercase/mixed-case text while preserving negations."""
    return _CONTRACTIONS_RE.sub(
        lambda m: ENGLISH_CONTRACTIONS[m.group(0).lower()],
        text,
    )


def normalize_for_tfidf(
    base_clean_text: str,
    remove_stopwords: bool = False,
) -> str:
    """Produce normalized lowercase token text optimized for TF-IDF vectorization."""
    if not base_clean_text:
        return ""

    text = base_clean_text.lower()
    text = expand_english_contractions(text)

    # Strip punctuation except intra-word hyphens (preserving Malay reduplications like 'sedap-sedap')
    text = _NON_WORD_TFIDF_RE.sub(" ", text)
    text = _HYPHEN_CLEAN_RE.sub(" ", text)

    raw_tokens = text.split()
    normalized_tokens: list[str] = []
    for tok in raw_tokens:
        mapped = MALAY_SLANG_MAP.get(tok, tok)
        for sub_tok in mapped.split():
            if remove_stopwords and sub_tok in SENTIMENT_SAFE_STOPWORDS:
                continue
            normalized_tokens.append(sub_tok)

    return _MULTI_SPACE_RE.sub(" ", " ".join(normalized_tokens)).strip()


def preprocess_review(
    raw_text: str,
    remove_stopwords_tfidf: bool = False,
) -> PreprocessedReview:
    """Run full Stage 2 preprocessing producing both Transformer and TF-IDF texts."""
    transformer_text = clean_review_base(raw_text)
    tfidf_text = normalize_for_tfidf(
        transformer_text, remove_stopwords=remove_stopwords_tfidf
    )
    # Fallback if a review consisted solely of emojis/symbols or a single stripped URL
    if not transformer_text:
        transformer_text = str(raw_text).strip()
    if not tfidf_text:
        tfidf_text = transformer_text.lower()

    token_count = len(tfidf_text.split()) if tfidf_text else 0
    return PreprocessedReview(
        clean_text_transformer=transformer_text,
        clean_text_tfidf=tfidf_text,
        token_count=token_count,
    )
