from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


@dataclass
class LearningModel:
    model: Optional[Pipeline] = None

    def train(self, cars_df: pd.DataFrame, interactions: list[dict]) -> bool:
        if len(interactions) < 20:
            return False

        inter_df = pd.DataFrame(interactions)
        if inter_df.empty:
            return False

        merged = inter_df.merge(cars_df, on="vin", how="inner")
        if merged.empty:
            return False

        merged["target"] = merged["user_rating"].fillna(merged["shown_score"] / 20.0)
        feature_cols_num = [c for c in ("price", "mileage", "year") if c in merged.columns]
        feature_cols_cat = [c for c in ("brand", "model", "color", "state") if c in merged.columns]

        if not feature_cols_num and not feature_cols_cat:
            return False

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", "passthrough", feature_cols_num),
                ("cat", OneHotEncoder(handle_unknown="ignore"), feature_cols_cat),
            ]
        )

        self.model = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", RandomForestRegressor(n_estimators=120, random_state=42)),
            ]
        )

        self.model.fit(merged[feature_cols_num + feature_cols_cat], merged["target"])
        return True

    def predict_scores(self, cars_df: pd.DataFrame) -> Optional[pd.Series]:
        if self.model is None:
            return None
        df = cars_df.copy()
        feature_cols = [c for c in ("price", "mileage", "year", "brand", "model", "color", "state") if c in df.columns]
        pred = self.model.predict(df[feature_cols])
        return pd.Series(pred, index=df.index)
