from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd


@dataclass
class DataManager:
    dataset_path: Path
    _data: Optional[pd.DataFrame] = None

    def load(self) -> pd.DataFrame:
        if self._data is not None:
            return self._data

        df = pd.read_csv(self.dataset_path)
        df.columns = [col.strip().lower() for col in df.columns]
        unnamed_cols = [col for col in df.columns if col.startswith("unnamed")]
        if unnamed_cols:
            df = df.drop(columns=unnamed_cols)
        if "vin" in df.columns:
            df["vin"] = df["vin"].astype(str).str.strip().str.lower()

        for col in ("price", "mileage", "year"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=["brand", "model", "price", "mileage", "year"]).copy()
        df["brand"] = df["brand"].astype(str).str.strip().str.lower()
        df["model"] = df["model"].astype(str).str.strip().str.lower()
        df["color"] = df.get("color", "").astype(str).str.strip().str.lower()
        df["state"] = df.get("state", "").astype(str).str.strip().str.lower()
        df["country"] = df.get("country", "").astype(str).str.strip().str.lower()
        df["car_name"] = df["brand"] + " " + df["model"]
        self._data = df
        return self._data
