"""
data_pipeline/queries.py
Runs the required SQL queries against books.db and demonstrates that
pd.read_sql(...) and an in-memory pd.merge(...) produce equivalent output
for the JOIN query (no second SQL call for the merge version).
Run (after scrape_and_load.py has created books.db):
    python queries.py
"""
import io
import sqlite3
from contextlib import redirect_stdout
import pandas as pd
DB_PATH = "books.db"
OUTPUT_PATH = "query_output.txt"
# Six queries -- covers SELECT/WHERE, ORDER BY, LIMIT, DISTINCT, IN,
# BETWEEN, and a JOIN (the assignment asks for >= 5 including a JOIN).
QUERIES = {
    "1_five_star (SELECT + WHERE)": """
        SELECT title, price_gbp, rating
        FROM books
        WHERE rating = 5;
    """,
    "2_priciest_10 (ORDER BY + LIMIT)": """
        SELECT title, price_inr
        FROM books
        ORDER BY price_inr DESC
        LIMIT 10;
    """,
    "3_ratings_present (DISTINCT)": """
        SELECT DISTINCT rating
        FROM books
        ORDER BY rating;
    """,
    "4_midrange_price (BETWEEN)": """
        SELECT title, price_gbp
        FROM books
        WHERE price_gbp BETWEEN 20 AND 30
        ORDER BY price_gbp;
    """,
    "5_extreme_ratings (IN)": """
        SELECT title, rating
        FROM books
        WHERE rating IN (1, 5)
        ORDER BY rating;
    """,
    "6_best_book_per_category (JOIN + window fn)": """
        SELECT category_name, title, rating, price_inr
        FROM (
            SELECT c.category_name, b.title, b.rating, b.price_gbp, b.price_inr,
                   ROW_NUMBER() OVER (
                       PARTITION BY b.category_id
                       ORDER BY b.rating DESC, b.price_gbp ASC
                   ) AS rnk
            FROM books b
            JOIN categories c ON b.category_id = c.category_id
        )
        WHERE rnk = 1
        ORDER BY category_name;
    """,
}

def run_and_print(conn: sqlite3.Connection, name: str, sql: str) -> pd.DataFrame:
    print(f"\n--- Query {name} ---\n{sql.strip()}\n")
    df = pd.read_sql(sql, conn)
    print(df.to_string(index=False))
    return df

def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    output_buffer = io.StringIO()
    with redirect_stdout(output_buffer):
        results = {name: run_and_print(conn, name, sql) for name, sql in QUERIES.items()}
        books_df = pd.read_sql("SELECT * FROM books", conn)
        categories_df = pd.read_sql("SELECT * FROM categories", conn)
        merged = books_df.merge(categories_df, on="category_id")
        is_top_rating = merged.groupby("category_id")["rating"].transform("max") == merged["rating"]
        top_per_category = (
            merged[is_top_rating]
            .sort_values(["category_name", "price_gbp"])   # same tiebreak as ORDER BY rating DESC, price_gbp ASC
            .drop_duplicates("category_id", keep="first")
            .loc[:, ["category_name", "title", "rating", "price_inr"]]
            .sort_values("category_name")
            .reset_index(drop=True)
        )
        sql_version = results["6_best_book_per_category (JOIN + window fn)"].reset_index(drop=True)
        print("\n--- pd.read_sql (SQL JOIN) vs pd.merge (pandas-only), query 6 ---")
        print("\nSQL / read_sql version:\n", sql_version.to_string(index=False))
        print("\npandas merge version:\n", top_per_category.to_string(index=False))
        print("\nEquivalent:", sql_version.equals(top_per_category))
    final_output = output_buffer.getvalue()
    print(final_output, end="")
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(final_output)
    conn.close()
if __name__ == "__main__":
    main()