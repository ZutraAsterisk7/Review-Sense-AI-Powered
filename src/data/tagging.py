"""Bilingual aspect and language tagging utilities for Stage 1 dataset unification.

Provides:
1. Mapping of human-annotated SemEval restaurant aspect terms into canonical categories.
2. Transparent bilingual (English + Bahasa Melayu) keyword matching for weak aspect tagging.
3. Detection of restaurant-domain relevance and English/Malay code-switching ('mixed').
"""

from __future__ import annotations

import re
from typing import Iterable

# Bilingual restaurant aspect lexicons (English + Bahasa Melayu / colloquial Malay)
ASPECT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "aspect_food": (
        # English
        "food", "dish", "dishes", "meal", "meals", "menu", "taste", "tasted", "tasty",
        "delicious", "yummy", "flavor", "flavour", "fresh", "stale", "portion", "portions",
        "drink", "drinks", "beverage", "coffee", "tea", "juice", "chicken", "beef", "pork",
        "fish", "seafood", "prawn", "soup", "rice", "noodle", "noodles", "pasta", "pizza",
        "burger", "sushi", "steak", "salad", "dessert", "cake", "sauce", "gravy", "spicy",
        "bland", "salty", "sweet", "crispy", "overcooked", "undercooked", "appetizer",
        "breakfast", "lunch", "dinner",
        # Bahasa Melayu
        "makanan", "makan", "hidangan", "lauk", "nasi", "ayam", "ikan", "daging", "udang",
        "sotong", "mee", "mi", "bihun", "kuey", "sup", "kuah", "sambal", "sos", "roti",
        "minuman", "minum", "air", "kopi", "teh", "sirap", "jus", "sedap", "lazat",
        "enak", "masin", "manis", "tawar", "pedas", "pahit", "masam", "basi", "rangup",
        "lembut", "liat", "mentah", "hangit", "sejuk", "panas", "porsi", "rasa", "sarapan",
    ),
    "aspect_service": (
        # English
        "service", "staff", "waiter", "waitress", "server", "servers", "cashier",
        "manager", "host", "hostess", "chef", "friendly", "rude", "polite", "impolite",
        "attentive", "helpful", "unhelpful", "slow", "fast", "quick", "prompt", "wait",
        "waited", "waiting", "reservation", "delivery", "order", "ordered", "hospitality",
        # Bahasa Melayu
        "servis", "perkhidmatan", "layanan", "pekerja", "staf", "pelayan", "juruwang",
        "tauke", "bos", "mesra", "peramah", "sombong", "biadap", "biadab", "kasar",
        "sopan", "lambat", "lewat", "lembap", "cepat", "pantas", "laju", "tunggu",
        "menunggu", "pesanan", "penghantaran", "hantar", "tempahan",
    ),
    "aspect_price": (
        # English
        "price", "prices", "priced", "pricey", "expensive", "overpriced", "cheap",
        "inexpensive", "affordable", "worth", "value", "cost", "costs", "bill",
        "check", "reasonable", "budget", "money", "charge", "charged", "discount",
        # Bahasa Melayu
        "harga", "mahal", "murah", "berbaloi", "berpatutan", "bajet", "kos", "bil",
        "duit", "wang", "bayar", "bayaran", "caj", "diskaun", "promosi", "tip",
    ),
    "aspect_price": (
        # English
        "price", "prices", "priced", "pricey", "expensive", "overpriced", "cheap",
        "inexpensive", "affordable", "worth", "value", "cost", "costs", "bill",
        "check", "reasonable", "budget", "money", "charge", "charged", "discount",
        "tip",
        # Bahasa Melayu
        "harga", "mahal", "murah", "berbaloi", "berpatutan", "bajet", "kos", "bil",
        "duit", "wang", "bayar", "bayaran", "caj", "diskaun", "promosi",
    ),
    "aspect_ambiance": (
        # English
        "ambiance", "ambience", "atmosphere", "environment", "vibe", "decor", "interior",
        "design", "music", "lighting", "clean", "cleanliness", "dirty", "filthy", "hygiene",
        "cozy", "comfortable", "uncomfortable", "noisy", "loud", "quiet", "crowded",
        "spacious", "cramped", "seat", "seating", "table", "tables", "chair", "booth",
        "patio", "aircon", "parking", "toilet", "restroom", "location", "view",
        # Bahasa Melayu
        "suasana", "persekitaran", "tempat", "kedai", "restoran", "warung", "mamak",
        "kafe", "gerai", "bersih", "kebersihan", "kotor", "selesa", "bising", "senyap",
        "tenang", "sesak", "sempit", "luas", "meja", "kerusi", "ruang", "dekorasi",
        "hiasan", "lampu", "muzik", "aircond", "parkir", "tandas", "lokasi", "pemandangan",
    ),
}

_ASPECT_PATTERNS: dict[str, re.Pattern[str]] = {
    aspect: re.compile(
        r"\b(?:" + "|".join(re.escape(word) for word in words) + r")\b",
        flags=re.IGNORECASE,
    )
    for aspect, words in ASPECT_KEYWORDS.items()
}

# Distinct high-frequency lexical markers for English vs Bahasa Melayu detection
_EN_MARKERS_RE = re.compile(
    r"\b(?:the|and|was|were|very|with|this|that|they|have|had|good|great|food|service|"
    r"place|really|but|not|for|are|from|delicious|ordered|staff|price|nice|best|worst)\b",
    flags=re.IGNORECASE,
)

_MS_MARKERS_RE = re.compile(
    r"\b(?:yang|dan|tak|tidak|sangat|sedap|makan|makanan|kedai|restoran|dengan|untuk|"
    r"tapi|tetapi|boleh|ada|ini|itu|kami|saya|mereka|harga|mahal|murah|servis|layanan|"
    r"lambat|cepat|bersih|kotor|selesa|memang|lagi|pun|dah|sudah|kalau|sebab|je|jer|lah)\b",
    flags=re.IGNORECASE,
)

# English restaurant-domain filter so Yelp reviews are genuinely dining/restaurant focused
_EN_RESTAURANT_FILTER_RE = re.compile(
    r"\b(?:restaurant|cafe|diner|bistro|buffet|menu|waiter|waitress|dish|dishes|"
    r"delicious|tasty|appetizer|entree|dessert|lunch|dinner|breakfast|sushi|pizza|"
    r"burger|noodles|soup|steak|chicken|seafood|chef|bartender|dining)\b",
    flags=re.IGNORECASE,
)


def is_english_restaurant_review(text: str) -> bool:
    """Return True if an English review clearly discusses dining, food, or restaurants."""
    return len(_EN_RESTAURANT_FILTER_RE.findall(text)) >= 2


def has_dining_or_service_context(text: str) -> bool:
    """Return True if text mentions at least one restaurant/service/price/place keyword."""
    return any(pattern.search(text) is not None for pattern in _ASPECT_PATTERNS.values())


def detect_aspects_lexicon(text: str) -> dict[str, int]:
    """Tag aspect presence (0/1) using the bilingual restaurant aspect lexicon."""
    return {
        aspect: int(pattern.search(text) is not None)
        for aspect, pattern in _ASPECT_PATTERNS.items()
    }

def find_aspect_matches(text: str) -> dict[str, list[dict[str, int | str]]]:
    """Find all bilingual aspect keyword matches and their character positions."""
    matches: dict[str, list[dict[str, int | str]]] = {}

    for aspect, pattern in _ASPECT_PATTERNS.items():
        matches[aspect] = [
            {
                "text": match.group(0),
                "start": match.start(),
                "end": match.end(),
            }
            for match in pattern.finditer(text)
        ]

    return matches




def map_semeval_aspect_terms(terms: Iterable[str]) -> dict[str, int]:
    """Map SemEval annotated aspect terms to the four canonical categories."""

    # Exact phrase mappings take priority over individual keyword matches.
    phrase_overrides = {
        "beverage manager": {"aspect_service"},
        "table service": {"aspect_service"},
        "dinner location": {"aspect_ambiance"},
        "fast food": {"aspect_food"},
        "indian fast food": {"aspect_food"},
        "menu prices": {"aspect_price"},
        "sushi chef": {"aspect_service"},
        "half price sushi deal": {"aspect_food", "aspect_price"},
    }

    additional_keywords = {
        "aspect_food": {
            "wine", "wine list", "bagel", "bagels", "appetizers",
            "specials", "cheese", "ingredients", "cuisine", "dim sum",
            "bread", "entree", "entrees", "beer", "brunch", "salads",
            "crust", "dumplings", "rolls", "toppings", "sake",
            "main course", "water", "glass of wine", "tuna",
            "wine selection", "foods", "pastas", "sandwiches",
            "flavors", "vegetables", "eats", "sides", "fries",
            "salmon", "beers", "kitchen", "plate", "scallops",
            "meat", "fried dumplings", "hot dogs", "serving",
            "sauces", "oil", "pad thai", "oysters", "garlic",
            "sashimi", "bottle of wine", "soups", "mussels",
            "courses", "pickles", "lobster sandwich", "seasoning",
            "naan", "pizzas", "tiramisu", "caviar", "thai", "quantity",
            "desserts", "wines", "calamari", "bacon",
            "dinners", "roll", "cream cheese", "butter",
            "baby pizzas", "spring rolls", "lettuce",
            "gnocchi", "eggplant parmesan", "summer rolls", 
            "pepper", "plates", "glasses of wine", "lamb",
            "shredded cheese", "dosa", "bistro fare",
            "cream cheeses", "sake martini", "spreads",
            "eggplant", "lox", "pastrami", "garlic naan",
            "sangria", "champagne", "goat cheese",
            "creme brulee", "sugar", "tastes", "cheesecake",
            "martini", "squid", "thai cuisine", "buffet",
            "dumpling", "spice", "pie", "indian",
            "chocolate sampler", "meats", "bruschetta",
            "panini", "filet", "course", "congee",
            "pita", "slice", "lobster bisque",
            "wines by the glass", "cheese fondue",
            "sandwich",
        },
        "aspect_service": {
            "reservations", "waiters", "waitresses", "waitstaff",
            "bartender", "owner", "owners", "management",
            "employees", "busboy", "seated", "chefs", "crew",
        },
        "aspect_ambiance": {
            "space", "setting", "room", "seats", "ceiling",
            "noise", "dining experience", "bar", "dining",
            "surroundings", "back garden", "live jazz",
            "door", "crowd", "noise level", "entertainment",
            "bar scene", "atmoshere", "bathroom",
        },
    }

    mapped = detect_aspects_lexicon("")

    for term in terms:
        normalized = str(term).strip().lower()

        if not normalized:
            continue

        # Apply exact phrase override first.
        if normalized in phrase_overrides:
            for category in phrase_overrides[normalized]:
                mapped[category] = 1
            continue

        # Fall back to the original lexicon.
        original_mapping = detect_aspects_lexicon(normalized)

        for category in mapped:
            if original_mapping.get(category, 0):
                mapped[category] = 1

        # Check additional curated keywords.
        for category, keywords in additional_keywords.items():
            if normalized in keywords:
                mapped[category] = 1

    return mapped



def classify_language_code(text: str, default_lang: str) -> str:
    """Classify review language into 'en', 'ms', or 'mixed' (code-switched EN + BM)."""
    en_hits = len(set(m.lower() for m in _EN_MARKERS_RE.findall(text)))
    ms_hits = len(set(m.lower() for m in _MS_MARKERS_RE.findall(text)))

    if en_hits >= 2 and ms_hits >= 2:
        return "mixed"
    if default_lang == "ms" and en_hits >= 3 and ms_hits == 0:
        return "en"
    if default_lang == "en" and ms_hits >= 3 and en_hits == 0:
        return "ms"
    return default_lang
