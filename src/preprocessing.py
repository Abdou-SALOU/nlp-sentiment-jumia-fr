"""Nettoyage et préparation des avis Jumia en français."""
from __future__ import annotations

import re
import unicodedata

import pandas as pd


# ── Regex compilées ─────────────────────────────────────────────────
URL_RE     = re.compile(r'https?://\S+|www\.\S+')
HTML_RE    = re.compile(r'<[^>]+>')
EMOJI_RE   = re.compile(
    '['                              # emoji ranges
    '\U0001F600-\U0001F64F'          # emoticons
    '\U0001F300-\U0001F5FF'          # symbols & pictographs
    '\U0001F680-\U0001F6FF'          # transport & map
    '\U0001F1E0-\U0001F1FF'          # flags
    '\U00002500-\U00002BEF'          # chinese char
    '\U00002702-\U000027B0'
    '\U000024C2-\U0001F251'
    '\U0001f926-\U0001f937'
    '\U00010000-\U0010ffff'
    '♀-♂'
    '☀-⭕'
    ']+',
    flags=re.UNICODE,
)
MULTISPACE_RE = re.compile(r'\s+')
REPEAT_CHAR_RE = re.compile(r'(.)\1{2,}')   # ex: "génialllll" -> "génialll"


def strip_accents(text: str) -> str:
    """Retire les accents (utile uniquement pour modèles One-Hot)."""
    nfkd = unicodedata.normalize('NFKD', text)
    return ''.join(c for c in nfkd if not unicodedata.combining(c))


def clean_text(text: str, lowercase: bool = True, remove_accents: bool = False) -> str:
    """Pipeline de nettoyage pour avis français.

    Étapes :
    1. Suppression HTML, URLs, emojis
    2. Normalisation espaces et caractères répétés
    3. Lowercase (optionnel)
    4. Suppression accents (optionnel, déconseillé pour CamemBERT)
    """
    if not isinstance(text, str):
        return ''
    text = HTML_RE.sub(' ', text)
    text = URL_RE.sub(' ', text)
    text = EMOJI_RE.sub(' ', text)
    text = REPEAT_CHAR_RE.sub(r'\1\1', text)
    text = MULTISPACE_RE.sub(' ', text).strip()
    if lowercase:
        text = text.lower()
    if remove_accents:
        text = strip_accents(text)
    return text


def prepare_dataset(
    df: pd.DataFrame,
    text_col: str = 'text',
    rating_col: str = 'rating',
    min_length: int = 3,
) -> pd.DataFrame:
    """Prépare un DataFrame de reviews brutes.

    - Nettoie le texte
    - Filtre les avis trop courts
    - Crée la colonne `sentiment` à partir du rating
    - Crée la colonne `class` (0=négatif, 1=neutre, 2=positif)
    """
    df = df.copy()
    df[text_col] = df[text_col].fillna('').astype(str).map(clean_text)
    df['n_words'] = df[text_col].str.split().str.len()
    df = df[df['n_words'] >= min_length].reset_index(drop=True)

    def label(rating: int) -> str:
        if rating <= 2:
            return 'negative'
        if rating == 3:
            return 'neutral'
        return 'positive'

    df['sentiment'] = df[rating_col].astype(int).map(label)
    cat_id = {'negative': 0, 'neutral': 1, 'positive': 2}
    df['class'] = df['sentiment'].map(cat_id)
    return df
