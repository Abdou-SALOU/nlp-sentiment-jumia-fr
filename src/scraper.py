"""Scraping des avis produits Jumia.ma en français.

Usage rapide :
    from src.scraper import JumiaScraper
    s = JumiaScraper(lang='fr')
    df = s.scrape_category('telephones-mobiles', max_pages=10)
    df.to_csv('data/raw/jumia_reviews.csv', index=False)
"""
from __future__ import annotations

import time
import random
from dataclasses import dataclass, asdict
from typing import Iterator

import pandas as pd
import requests
from bs4 import BeautifulSoup
from tqdm.auto import tqdm


BASE_URL = 'https://www.jumia.ma'

HEADERS = {
    'User-Agent': (
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
        'AppleWebKit/537.36 (KHTML, like Gecko) '
        'Chrome/120.0.0.0 Safari/537.36'
    ),
    'Accept-Language': 'fr-FR,fr;q=0.9,en;q=0.8',
}


@dataclass
class Review:
    product_id: str
    product_name: str
    rating: int          # 1..5
    title: str
    text: str
    date: str
    category: str


class JumiaScraper:
    """Scraper minimaliste pour les avis Jumia.ma.

    Notes :
    - Respecte un délai aléatoire entre requêtes pour éviter le blocage.
    - Récupère les avis de la version française du site.
    - La structure HTML de Jumia change régulièrement ; les sélecteurs
      ci-dessous doivent être adaptés si le scraping casse.
    """

    def __init__(self, lang: str = 'fr', delay_range: tuple = (1.0, 2.5)):
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.lang = lang
        self.delay_range = delay_range

    def _sleep(self) -> None:
        time.sleep(random.uniform(*self.delay_range))

    def _get(self, url: str) -> BeautifulSoup | None:
        try:
            r = self.session.get(url, timeout=15)
            r.raise_for_status()
            return BeautifulSoup(r.text, 'lxml')
        except requests.RequestException as e:
            print(f'[WARN] {url} -> {e}')
            return None
        finally:
            self._sleep()

    def list_products(self, category_slug: str, max_pages: int = 5) -> list[dict]:
        """Renvoie les URLs et noms des produits d'une catégorie."""
        products = []
        for page in range(1, max_pages + 1):
            url = f'{BASE_URL}/{category_slug}/?page={page}'
            soup = self._get(url)
            if soup is None:
                continue
            for art in soup.select('article.prd a.core'):
                href = art.get('href', '')
                name = art.select_one('.name')
                if href and name:
                    products.append({
                        'url': BASE_URL + href if href.startswith('/') else href,
                        'name': name.get_text(strip=True),
                    })
        return products

    def get_product_reviews(
        self, product_url: str, product_name: str, category: str
    ) -> Iterator[Review]:
        """Récupère tous les avis d'un produit donné."""
        soup = self._get(product_url)
        if soup is None:
            return

        product_id = product_url.rstrip('/').split('/')[-1].split('.')[0]

        # Sur Jumia la page d'avis est généralement /catalog/productratingsreviews/sku/...
        # mais on peut aussi extraire les avis directement de la page produit.
        for review_block in soup.select('article.-pvs.-hr.-bb.-pas'):
            try:
                rating_el = review_block.select_one('.stars._s')
                rating = int(rating_el.get_text(strip=True).split('/')[0]) if rating_el else None

                title_el = review_block.select_one('h3')
                text_el = review_block.select_one('p')
                date_el = review_block.select_one('.-prxs')

                if rating is None or text_el is None:
                    continue

                yield Review(
                    product_id=product_id,
                    product_name=product_name,
                    rating=rating,
                    title=title_el.get_text(strip=True) if title_el else '',
                    text=text_el.get_text(strip=True),
                    date=date_el.get_text(strip=True) if date_el else '',
                    category=category,
                )
            except (AttributeError, ValueError):
                continue

    def scrape_category(
        self, category_slug: str, max_pages: int = 5
    ) -> pd.DataFrame:
        """Scrape complet : produits d'une catégorie + leurs avis."""
        products = self.list_products(category_slug, max_pages=max_pages)
        print(f'{len(products)} produits trouvés dans {category_slug}')

        reviews: list[Review] = []
        for p in tqdm(products, desc='Produits'):
            reviews.extend(
                self.get_product_reviews(p['url'], p['name'], category_slug)
            )

        df = pd.DataFrame([asdict(r) for r in reviews])
        return df


def rating_to_sentiment(rating: int) -> str:
    """Convertit une note 1-5 en label sentiment."""
    if rating <= 2:
        return 'negative'
    if rating == 3:
        return 'neutral'
    return 'positive'
