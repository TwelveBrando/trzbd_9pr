from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


KEYWORDS = {
    "дешев": {"price": -30},
    "бюджет": {"price": -28},
    "недорог": {"price": -28},
    "дорог": {"price": 25},
    "премиум": {"price": 22},
    "нов": {"year": 32},
    "свеж": {"year": 28},
    "стар": {"year": -22},
    "малый пробег": {"mileage": -34},
    "небольшой пробег": {"mileage": -30},
    "большой пробег": {"mileage": 28},
    "экономич": {"price": -20, "mileage": -20},
    "надеж": {"year": 18, "mileage": -16},
    "city": {"price": -10, "mileage": -14},
    "family": {"year": 10, "mileage": -10},
}

BRAND_BOOST = 50
MODEL_BOOST = 35
COLOR_BOOST = 15

RANGE_ALIASES = {
    "price": ("price", "цена", "стоимость"),
    "year": ("year", "год"),
    "mileage": ("mileage", "пробег", "километраж"),
}

COLOR_ALIASES = {
    "black": ("black", "черный", "черная", "черное", "чёрный", "чёрная", "чёрное"),
    "white": ("white", "белый", "белая", "белое"),
    "red": ("red", "красный", "красная", "красное"),
    "blue": ("blue", "синий", "синяя", "синее", "голубой"),
    "silver": ("silver", "серебристый", "серебристая", "серебро"),
    "gray": ("gray", "grey", "серый", "серая", "серое"),
    "green": ("green", "зеленый", "зеленая", "зелёный", "зелёная"),
    "yellow": ("yellow", "желтый", "желтая", "жёлтый", "жёлтая"),
    "brown": ("brown", "коричневый", "коричневая"),
    "orange": ("orange", "оранжевый", "оранжевая"),
}


@dataclass
class CarRecommender:
    df: pd.DataFrame

    @staticmethod
    def _contains_phrase(text: str, phrase: str, min_len: int = 2) -> bool:
        p = phrase.strip().lower()
        if len(p) < min_len:
            return False
        pattern = rf"(?<![\w]){re.escape(p)}(?![\w])"
        return re.search(pattern, text) is not None

    @staticmethod
    def _normalize(series: pd.Series) -> pd.Series:
        min_v, max_v = series.min(), series.max()
        if max_v == min_v:
            return pd.Series([0.0] * len(series), index=series.index)
        return (series - min_v) / (max_v - min_v)

    def parse_natural_ranges(self, text: str) -> dict[str, tuple[float, float]]:
        # Поддержка фраз вида:
        # "цена от 5000 до 15000", "от 2016 до 2020 год"
        text_l = text.lower().strip()
        parsed: dict[str, tuple[float, float]] = {}

        for field, aliases in RANGE_ALIASES.items():
            for alias in aliases:
                p1 = rf"{alias}[^\d]{{0,40}}?от\s*([0-9]+(?:[.,][0-9]+)?)\s*до\s*([0-9]+(?:[.,][0-9]+)?)"
                m1 = re.search(p1, text_l)
                if m1:
                    low = float(m1.group(1).replace(",", "."))
                    high = float(m1.group(2).replace(",", "."))
                    parsed[field] = (min(low, high), max(low, high))
                    break

                p2 = rf"от\s*([0-9]+(?:[.,][0-9]+)?)\s*до\s*([0-9]+(?:[.,][0-9]+)?)[^\w]{{0,10}}{alias}"
                m2 = re.search(p2, text_l)
                if m2:
                    low = float(m2.group(1).replace(",", "."))
                    high = float(m2.group(2).replace(",", "."))
                    parsed[field] = (min(low, high), max(low, high))
                    break

        return parsed

    @staticmethod
    def _weight_to_score(norm_series: pd.Series, weight: float) -> pd.Series:
        if weight >= 0:
            return norm_series * abs(weight)
        return (1 - norm_series) * abs(weight)

    def _extract_matches(self, query: str) -> dict[str, Any]:
        query_l = query.lower().strip()
        return {
            "query": query_l,
            "ranges": self.parse_natural_ranges(query_l),
            "keywords": [k for k in KEYWORDS if k in query_l],
            "brands": [b for b in self.df["brand"].unique() if self._contains_phrase(query_l, b, min_len=2)],
            "models": [m for m in self.df["model"].unique() if self._contains_phrase(query_l, m, min_len=3)],
            "colors": self._extract_requested_colors(query_l),
        }

    def _extract_requested_colors(self, query_l: str) -> set[str]:
        requested: set[str] = set()
        for canonical, aliases in COLOR_ALIASES.items():
            if any(self._contains_phrase(query_l, alias, min_len=3) for alias in aliases):
                requested.add(canonical)
        return requested

    def score(self, query: str) -> pd.DataFrame:
        matches = self._extract_matches(query)
        query_l = query.lower().strip()
        scored = self.df.copy()

        for col, bounds in matches["ranges"].items():
            low, high = bounds
            scored = scored[(scored[col] >= low) & (scored[col] <= high)]
        if scored.empty:
            scored = self.df.head(0).copy()
            scored["score"] = 0.0
            scored["compatibility"] = 0.0
            return scored

        scored["score"] = 0.0
        features = pd.DataFrame(index=scored.index)
        features["price_norm"] = self._normalize(scored["price"])
        features["mileage_norm"] = self._normalize(scored["mileage"])
        features["year_norm"] = self._normalize(scored["year"])

        for brand in matches["brands"]:
            scored.loc[scored["brand"] == brand, "score"] += BRAND_BOOST

        for model in matches["models"]:
            scored.loc[scored["model"] == model, "score"] += MODEL_BOOST

        requested_colors = matches["colors"]
        for color in scored["color"].unique():
            if color and (self._contains_phrase(query_l, color, min_len=3) or color in requested_colors):
                scored.loc[scored["color"] == color, "score"] += COLOR_BOOST

        for key in matches["keywords"]:
            weights = KEYWORDS[key]
            for feature_name, weight in weights.items():
                norm_name = f"{feature_name}_norm"
                if norm_name in features.columns:
                    scored["score"] += self._weight_to_score(features[norm_name], weight)

        max_score = scored["score"].max()
        if max_score <= 0:
            scored["compatibility"] = 0.0
        else:
            scored["compatibility"] = (scored["score"] / max_score) * 100
        return scored.sort_values("score", ascending=False)

    def explain_query(self, query: str) -> list[str]:
        matches = self._extract_matches(query)
        explanations: list[str] = []

        for kw in matches["keywords"]:
            weights = KEYWORDS[kw]
            short = ", ".join(f"{k}:{v:+}" for k, v in weights.items())
            explanations.append(f"Ключевое слово '{kw}' -> веса ({short})")

        if matches["brands"]:
            explanations.append(f"Совпадение бренда (+{BRAND_BOOST}): {', '.join(matches['brands'][:3])}")

        if matches["models"]:
            explanations.append(f"Совпадение модели (+{MODEL_BOOST}): {', '.join(matches['models'][:3])}")

        ranges = matches["ranges"]
        if ranges:
            parts = [f"{k} от {v[0]} до {v[1]}" for k, v in ranges.items()]
            explanations.append("Диапазонный фильтр: " + "; ".join(parts))

        if matches["colors"]:
            explanations.append(f"Совпадение цвета (+{COLOR_BOOST}): {', '.join(sorted(matches['colors']))}")

        if not explanations:
            explanations.append("Явные ключевые слова не найдены: используется базовый рейтинг по данным.")
        return explanations

    def recommend(self, query: str, top_n: int = 5) -> pd.DataFrame:
        return self.score(query).head(top_n)

    def weakest(self, top_n: int = 5) -> pd.DataFrame:
        avg_price = self.df["price"].mean()
        avg_mileage = self.df["mileage"].mean()
        weakest_df = self.df.copy()
        weakest_df["weak_score"] = (
            (self._normalize(weakest_df["mileage"]) * 60)
            + ((1 - self._normalize(weakest_df["price"])) * 20)
            + ((1 - self._normalize(weakest_df["year"])) * 20)
        )
        weakest_df["why"] = (
            "Большой пробег относительно среднего, низкая цена и более старый год."
        )
        return weakest_df.sort_values("weak_score", ascending=False).head(top_n)

    def search_by_name(self, name: str, limit: int = 10) -> pd.DataFrame:
        text = name.lower().strip()
        mask = self.df["car_name"].str.contains(text, na=False)
        return self.df[mask].head(limit)

    def search_by_range(self, query_text: str | None = None, **ranges: tuple[float, float]) -> pd.DataFrame:
        result = self.df.copy()
        if query_text:
            ranges.update(self.parse_natural_ranges(query_text))
        for col, bounds in ranges.items():
            if col not in result.columns:
                continue
            low, high = bounds
            result = result[(result[col] >= low) & (result[col] <= high)]
        return result.sort_values(["price", "mileage"], ascending=[True, True])

    def recommend_for_user(self, user_queries: list[str], top_n: int = 5) -> pd.DataFrame:
        if not user_queries:
            return self.df.sort_values("price", ascending=True).head(top_n)

        corpus = self.df["car_name"].fillna("").tolist()
        vectorizer = TfidfVectorizer()
        car_matrix = vectorizer.fit_transform(corpus)
        user_vector = vectorizer.transform([" ".join(user_queries)])
        sims = cosine_similarity(user_vector, car_matrix).flatten()
        result = self.df.copy()
        result["personal_score"] = sims * 100
        return result.sort_values("personal_score", ascending=False).head(top_n)

    @staticmethod
    def format_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
        excluded = {"score"}
        visible_cols = [c for c in df.columns if c not in excluded]
        rows = df[visible_cols].to_dict(orient="records")
        if "compatibility" in df.columns:
            for i, row in enumerate(rows):
                row["compatibility"] = round(float(df.iloc[i]["compatibility"]), 2)
        if "weak_score" in df.columns:
            for i, row in enumerate(rows):
                row["weak_score"] = round(float(df.iloc[i]["weak_score"]), 2)
                row["why"] = df.iloc[i].get("why")
        if "personal_score" in df.columns:
            for i, row in enumerate(rows):
                row["personal_score"] = round(float(df.iloc[i]["personal_score"]), 2)
        return rows
