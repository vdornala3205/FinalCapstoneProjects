"""
data_pipeline/scrape_and_load.py

End-to-end pipeline for the Data Pipeline capstone module:

    scrape (books.toscrape.com) -> clean/type-convert -> GBP->INR -> SQLite

Run:
    python scrape_and_load.py

Produces:
    books.db   -- SQLite database with two tables: categories, books
"""

from __future__ import annotations

import re
import time
import sqlite3
from dataclasses import dataclass
from statistics import median
from urllib.parse import urljoin
from typing import Optional

import requests
from bs4 import BeautifulSoup

BASE_URL = "http://books.toscrape.com/"
HEADERS = {"User-Agent": "capstone-data-pipeline/1.0 (educational scraping exercise)"}
REQUEST_DELAY_SECONDS = 0.3            # polite delay between requests
MIN_BOOKS = 60
MIN_CATEGORIES = 3
DB_PATH = "books.db"

GBP_TO_INR = 105.50

RATING_WORDS = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}


@dataclass
class RawBook:
    """A single scraped row, still in raw/string form exactly as read from the page."""
    title: str
    price_text: str
    rating_text: str
    availability_text: str
    category: str

def get_soup(url: str) -> BeautifulSoup:
    resp = requests.get(url, headers=HEADERS, timeout=10)
    resp.raise_for_status()
    time.sleep(REQUEST_DELAY_SECONDS)
    return BeautifulSoup(resp.text, "html.parser")


def discover_categories(base_url: str = BASE_URL) -> list[tuple[str, str]]:
    """Return [(category_name, category_url), ...] read live from the sidebar nav.

    We discover these from the page rather than hardcoding the category
    URLs/IDs (e.g. 'travel_2'). Those numeric IDs are assigned arbitrarily
    by the site and are easy to misremember or for the site to reshuffle;
    reading them from the nav each run makes the scraper self-updating.
    """
    soup = get_soup(base_url)
    nav_links = soup.select("div.side_categories ul.nav-list ul li a")
    return [(a.get_text(strip=True), urljoin(base_url, a["href"])) for a in nav_links]


def scrape_category(category_name: str, category_url: str) -> list[RawBook]:
    """Scrape every book in one category, following pagination until there's no 'next'."""
    books: list[RawBook] = []
    url: Optional[str] = category_url
    while url:
        soup = get_soup(url)
        for pod in soup.select("article.product_pod"):
            title = pod.h3.a["title"]  # full title lives in the title attr (visible text is CSS-truncated)
            price_text = pod.select_one("p.price_color").get_text(strip=True)
            rating_text = pod.select_one("p.star-rating")["class"][1]  # class="star-rating Three"
            availability_text = pod.select_one("p.instock.availability").get_text(strip=True)
            books.append(RawBook(title, price_text, rating_text, availability_text, category_name))

        next_link = soup.select_one("li.next a")
        url = urljoin(url, next_link["href"]) if next_link else None
    return books


def scrape_books(min_books: int = MIN_BOOKS, min_categories: int = MIN_CATEGORIES) -> list[RawBook]:
    """Scrape category by category (in sidebar order) until both minimums are satisfied."""
    categories = discover_categories()
    all_books: list[RawBook] = []
    used = 0

    for name, url in categories:
        cat_books = scrape_category(name, url)
        all_books.extend(cat_books)
        used += 1
        print(f"  scraped {len(cat_books):>3} books from '{name}' (running total: {len(all_books)})")
        if used >= min_categories and len(all_books) >= min_books:
            break

    if len(all_books) < min_books or used < min_categories:
        raise RuntimeError(
            f"Only got {len(all_books)} books across {used} categories; "
            f"site may have changed structure."
        )
    return all_books


def clean_price(price_text: str) -> Optional[float]:
    """'£51.77' -> 51.77. Returns None if no number can be found."""
    match = re.search(r"\d+\.?\d*", price_text.replace(",", ""))
    return float(match.group()) if match else None


def rating_to_int(rating_text: str) -> Optional[int]:
    return RATING_WORDS.get(rating_text.strip().title())


def parse_in_stock(availability_text: str) -> bool:
    return "in stock" in availability_text.strip().lower()


def clean_books(raw_books: list[RawBook]) -> list[dict]:
    cleaned = []
    seen_ratings: list[int] = []
    dropped = 0
    imputed = 0

    for b in raw_books:
        price = clean_price(b.price_text)
        if price is None:
            dropped += 1
            continue

        rating = rating_to_int(b.rating_text)
        if rating is None:
            rating = int(round(median(seen_ratings))) if seen_ratings else 3
            imputed += 1
        else:
            seen_ratings.append(rating)

        cleaned.append(
            {
                "title": b.title,
                "price_gbp": price,
                "price_inr": round(price * GBP_TO_INR, 2),
                "rating": rating,
                "in_stock": parse_in_stock(b.availability_text),
                "category": b.category,
            }
        )

    print(
        f"Cleaned {len(cleaned)} rows "
        f"(dropped {dropped} for unparsable price, median-imputed rating on {imputed} rows)"
    )
    return cleaned

SCHEMA_SQL = """
DROP TABLE IF EXISTS books;
DROP TABLE IF EXISTS categories;

CREATE TABLE categories (
    category_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    category_name TEXT UNIQUE NOT NULL
);

CREATE TABLE books (
    book_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT NOT NULL,
    price_gbp   REAL NOT NULL,
    price_inr   REAL NOT NULL,
    rating      INTEGER NOT NULL,
    in_stock    INTEGER NOT NULL,
    category_id INTEGER NOT NULL REFERENCES categories(category_id)
);
"""


def build_database(cleaned_books: list[dict], db_path: str = DB_PATH) -> None:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(SCHEMA_SQL)

    category_ids: dict[str, int] = {}
    for name in sorted({b["category"] for b in cleaned_books}):
        cur.execute("INSERT INTO categories (category_name) VALUES (?)", (name,))
        category_ids[name] = cur.lastrowid

    cur.executemany(
        """INSERT INTO books (title, price_gbp, price_inr, rating, in_stock, category_id)
           VALUES (?, ?, ?, ?, ?, ?)""",
        [
            (
                b["title"],
                b["price_gbp"],
                b["price_inr"],
                b["rating"],
                int(b["in_stock"]),
                category_ids[b["category"]],
            )
            for b in cleaned_books
        ],
    )
    conn.commit()
    conn.close()
    print(f"Loaded {len(cleaned_books)} books across {len(category_ids)} categories into {db_path}")


def main() -> None:
    print(f"Discovering categories and scraping {BASE_URL} ...")
    raw = scrape_books()
    cleaned = clean_books(raw)
    build_database(cleaned)


if __name__ == "__main__":
    main()
