"""Profiler — turns a DataFrame into per-column profiles.

This is the human-analyst's first step: understand the shape of the data before
judging it. Profiles feed both the built-in checks and the AI interpretation.
"""
from __future__ import annotations

import pandas as pd

from .results import ColumnProfile

# Tokens treated as missing in addition to real NaN/None.
BLANKish = {"", " ", "null", "none", "na", "n/a", "nan", "nil", "-", "--"}


def _is_missing(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip().str.lower()
    return series.isna() | s.isin(BLANKish)


def profile_dataframe(df: pd.DataFrame, sample_cap: int = 5) -> list[ColumnProfile]:
    profiles: list[ColumnProfile] = []
    total = len(df)
    for col in df.columns:
        s = df[col]
        missing = int(_is_missing(s).sum())
        distinct = int(s.dropna().nunique())
        dtype = str(s.dtype)

        numeric_stats = None
        num = pd.to_numeric(s, errors="coerce")
        if num.notna().sum() > total * 0.6 and total > 0:
            numeric_stats = {
                "min": float(num.min()), "max": float(num.max()),
                "mean": float(num.mean()), "std": float(num.std(ddof=0) or 0),
                "q1": float(num.quantile(0.25)), "q3": float(num.quantile(0.75)),
            }

        samples = (
            s.dropna().astype(str).value_counts().head(sample_cap).index.tolist()
        )
        profiles.append(ColumnProfile(
            name=str(col), dtype=dtype, total=total, nulls=missing,
            distinct=distinct, sample_values=samples, numeric_stats=numeric_stats,
        ))
    return profiles
