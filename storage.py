from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


class Storage:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            # noinspection SqlNoDataSourceInspection
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS query_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id INTEGER NOT NULL,
                    vin TEXT NOT NULL,
                    shown_score REAL NOT NULL,
                    user_rating REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(query_id) REFERENCES query_history(id)
                );

                CREATE TABLE IF NOT EXISTS reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    vin TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    rating INTEGER NOT NULL,
                    review_text TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def log_query(self, user_id: str, query_text: str) -> int:
        with self._connect() as conn:
            # noinspection SqlNoDataSourceInspection
            cur = conn.execute(
                "INSERT INTO query_history(user_id, query_text) VALUES(?, ?)",
                (user_id, query_text),
            )
            return int(cur.lastrowid)

    def log_interaction(self, query_id: int, vin: str, shown_score: float, user_rating: float | None = None) -> None:
        with self._connect() as conn:
            # noinspection SqlNoDataSourceInspection
            conn.execute(
                "INSERT INTO interactions(query_id, vin, shown_score, user_rating) VALUES(?, ?, ?, ?)",
                (query_id, vin, shown_score, user_rating),
            )

    def add_review(self, vin: str, user_id: str, rating: int, review_text: str) -> None:
        with self._connect() as conn:
            # noinspection SqlNoDataSourceInspection
            conn.execute(
                "INSERT INTO reviews(vin, user_id, rating, review_text) VALUES(?, ?, ?, ?)",
                (vin, user_id, rating, review_text),
            )

    def reviews_stats(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            # noinspection SqlNoDataSourceInspection
            cur = conn.execute(
                """
                SELECT
                    vin,
                    COUNT(*) AS reviews_count,
                    ROUND(AVG(rating), 2) AS avg_rating,
                    GROUP_CONCAT(
                        '[' || rating || '/5] ' || COALESCE(NULLIF(review_text, ''), '(без текста)'),
                        ' || '
                    ) AS review_texts
                FROM reviews
                GROUP BY vin
                ORDER BY avg_rating DESC, reviews_count DESC
                """
            )
            return [dict(row) for row in cur.fetchall()]

    def user_queries(self, user_id: str) -> list[str]:
        with self._connect() as conn:
            # noinspection SqlNoDataSourceInspection
            cur = conn.execute(
                "SELECT query_text FROM query_history WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            )
            return [row["query_text"] for row in cur.fetchall()]

    def training_rows(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            # noinspection SqlNoDataSourceInspection
            cur = conn.execute(
                """
                SELECT q.query_text, i.vin, i.shown_score, i.user_rating
                FROM interactions i
                JOIN query_history q ON q.id = i.query_id
                """
            )
            return [dict(row) for row in cur.fetchall()]

    def query_stats(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._connect() as conn:
            # noinspection SqlNoDataSourceInspection
            cur = conn.execute(
                """
                SELECT
                    q.query_text,
                    COUNT(DISTINCT q.id) AS runs_count,
                    ROUND(AVG(i.shown_score), 2) AS avg_shown_score,
                    MAX(q.created_at) AS last_used_at
                FROM query_history q
                LEFT JOIN interactions i ON i.query_id = q.id
                GROUP BY q.query_text
                ORDER BY runs_count DESC, avg_shown_score DESC
                LIMIT ?
                """,
                (limit,),
            )
            return [dict(row) for row in cur.fetchall()]
