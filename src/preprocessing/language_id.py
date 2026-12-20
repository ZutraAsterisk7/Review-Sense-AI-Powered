"""Deterministic, interpretable Language Identification for English, Bahasa Melayu, and Mixed text.

Designed specifically for Malaysian restaurant & consumer reviews where off-the-shelf
n-gram detectors (e.g. langdetect) frequently confuse short Bahasa Melayu reviews with
Indonesian/Tagalog and cannot detect English-Malay code-switching ('mixed' / Manglish).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.preprocessing.cleaner import clean_review_base

# Disjoint high-precision English lexical markers (excludes shared borrowings like 'restoran'/'menu'/'order')
_EN_VOCAB: frozenset[str] = frozenset(
    {
        "the", "and", "was", "were", "is", "are", "have", "had", "has", "been",
        "this", "that", "these", "those", "with", "from", "they", "their", "them",
        "we", "our", "you", "your", "my", "very", "really", "so", "too", "quite",
        "but", "however", "although", "because", "if", "when", "while", "after",
        "before", "about", "into", "over", "only", "just", "also", "even", "still",
        "never", "always", "again", "here", "there", "where", "which", "what", "who",
        "not", "no", "don't", "didn't", "wasn't", "weren't", "isn't", "aren't", "can't",
        "food", "delicious", "tasty", "flavor", "flavour", "dish", "dishes", "meal",
        "chicken", "beef", "pork", "fish", "rice", "noodles", "soup", "sauce", "fresh",
        "service", "waiter", "waitress", "staff", "friendly", "rude", "attentive",
        "price", "expensive", "cheap", "worth", "value", "affordable", "overpriced",
        "place", "ambiance", "ambience", "atmosphere", "clean", "dirty", "cozy",
        "good", "great", "amazing", "awesome", "excellent", "best", "nice", "love",
        "loved", "bad", "worst", "terrible", "horrible", "disappointing", "slow",
        "fast", "wait", "waited", "waiting", "ordered", "came", "went", "recommend",
    }
)

# Disjoint high-precision Bahasa Melayu & colloquial Malaysian markers
_MS_VOCAB: frozenset[str] = frozenset(
    {
        "yang", "yg", "dan", "di", "ke", "dari", "daripada", "drpd", "kepada", "kpd",
        "pada", "untuk", "utk", "dengan", "dgn", "dalam", "dlm", "ini", "ni", "itu", "tu",
        "adalah", "ialah", "akan", "telah", "sudah", "dah", "dh", "belum", "blm",
        "tidak", "tak", "x", "takde", "xde", "tiada", "bukan", "bkn", "jangan", "jgn",
        "boleh", "blh", "mahu", "nak", "nk", "dapat", "perlu", "kena", "ada", "jadi",
        "tetapi", "tapi", "tp", "kalau", "klu", "kerana", "krn", "sebab", "sbb",
        "macam", "mcm", "lebih", "sangat", "sgt", "paling", "plg", "memang", "mmg",
        "lagi", "lg", "pun", "juga", "jugak", "sahaja", "saja", "je", "jer", "lah",
        "saya", "sy", "aku", "kami", "kita", "mereka", "dorang", "dorg", "diorang", "dia", "orang", "org",
        "semua", "sume", "banyak", "byk", "sama", "lain", "apa", "siapa", "mana", "kenapa", "knp",
        "makan", "mkn", "mknn", "mknan", "makanan", "nasi", "ayam", "ikan", "lauk", "kuah", "sambal",
        "minuman", "air", "kopi", "sedap", "sdp", "lazat", "pedas", "masin", "manis", "tawar", "hambar", "lemau",
        "kedai", "kdai", "warung", "gerai", "tempat", "tmpt", "meja", "bersih", "kotor", "selesa",
        "harga", "hrga", "mahal", "mhl", "murah", "mrh", "berbaloi", "berpatutan", "bayar", "duit", "kayangan", "ciput",
        "servis", "svs", "layanan", "pekerja", "pelayan", "mesra", "sombong", "lambat", "lmbt", "cepat", "cpt",
        "terbaik", "trbaik", "padu", "mantap", "ngam", "biasa", "bishe", "bise", "teruk", "kecewa", "puas", "hati", "cuba", "beli", "jual", "buat",
    }
)

_TOKEN_RE = re.compile(r"[a-zA-Z']+")
# Productive Malay morphological affixes (e.g. 'mengecewakan', 'perkhidmatan', 'berpatutan', 'makanannya')
_MS_AFFIX_RE = re.compile(
    r"^(?:meng|meny|mem|men|ber|ter|per|ke)[a-z]{4,}(?:kan|an|i|nya|lah)?$"
    r"|^[a-z]{4,}(?:kannya|annya|nya|lah)$"
)
# Productive English suffixes (e.g. 'disappointing', 'friendly', 'affordable', 'deliciously')
_EN_SUFFIX_RE = re.compile(r"^[a-z]{4,}(?:ing|tion|ment|ness|able|ible|ous|ful|less|ed)$")


@dataclass(frozen=True)
class LanguageResult:
    """Interpretable language identification output with bilingual signal ratios."""

    language: str  # 'en', 'ms', or 'mixed'
    en_score: float
    ms_score: float
    confidence: float


def identify_language(text: str, fallback: str = "en") -> LanguageResult:
    """Classify a review as English ('en'), Bahasa Melayu ('ms'), or Mixed ('mixed')."""
    cleaned = clean_review_base(text).lower()
    tokens = _TOKEN_RE.findall(cleaned)
    if not tokens:
        return LanguageResult(language=fallback, en_score=0.0, ms_score=0.0, confidence=0.5)

    en_points = 0.0
    ms_points = 0.0

    for tok in tokens:
        if tok in _EN_VOCAB:
            en_points += 1.0
        elif tok in _MS_VOCAB:
            ms_points += 1.0
        elif "-" in tok:
            # Reduplicated forms handled separately if split, check affixes otherwise
            pass
        else:
            if _MS_AFFIX_RE.match(tok):
                ms_points += 0.6
            elif _EN_SUFFIX_RE.match(tok):
                en_points += 0.6

    # Malay hyphenated reduplications (e.g., 'sedap-sedap', 'betul-betul', 'kadang-kadang')
    redup_hits = len(re.findall(r"\b([a-z]{3,})-\1\b", cleaned))
    ms_points += 1.2 * redup_hits

    total_signal = en_points + ms_points
    if total_signal == 0.0:
        return LanguageResult(language=fallback, en_score=0.0, ms_score=0.0, confidence=0.5)

    en_ratio = en_points / total_signal
    ms_ratio = ms_points / total_signal

    # Code-switched ('mixed' / Manglish): both languages contribute >= 2.0 points
    # and the minority language accounts for at least 22% of total lexical signal
    if en_points >= 2.0 and ms_points >= 2.0 and min(en_ratio, ms_ratio) >= 0.22:
        # Confidence scales with how balanced the two signals are
        balance = min(en_ratio, ms_ratio) / 0.5
        confidence = round(min(0.99, 0.65 + 0.30 * balance), 3)
        return LanguageResult(
            language="mixed",
            en_score=round(en_points, 2),
            ms_score=round(ms_points, 2),
            confidence=confidence,
        )

    if ms_points > en_points:
        return LanguageResult(
            language="ms",
            en_score=round(en_points, 2),
            ms_score=round(ms_points, 2),
            confidence=round(ms_ratio, 3),
        )
    if en_points > ms_points:
        return LanguageResult(
            language="en",
            en_score=round(en_points, 2),
            ms_score=round(ms_points, 2),
            confidence=round(en_ratio, 3),
        )

    return LanguageResult(
        language=fallback,
        en_score=round(en_points, 2),
        ms_score=round(ms_points, 2),
        confidence=0.5,
    )


def detect_language(text: str, fallback: str = "en") -> str:
    """Convenience wrapper returning just the language code ('en', 'ms', or 'mixed')."""
    return identify_language(text, fallback=fallback).language
