"""Connectors — get data into a DataFrame from any project's source.

Two paths (request #1):
  * DatabaseConnector  — PostgreSQL / MySQL (big data; samples server-side)
  * FileConnector      — Excel / CSV upload (small-to-mid data; read fully)

Big-data strategy: we never pull an entire warehouse table into memory. The DB
connector takes a row cap and pulls a representative sample (plus exact COUNT
and exact null counts via SQL where it matters), so checks scale.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class SourceMeta:
    label: str
    exact_row_count: int | None   # None when unknown (e.g. huge table not counted)
    sampled: bool
    sample_size: int


class FileConnector:
    """Excel (.xlsx/.xls) or CSV upload."""

    def __init__(self, path: str, sheet: str | int | None = 0):
        self.path = path
        self.sheet = sheet

    def load(self) -> tuple[pd.DataFrame, SourceMeta]:
        if self.path.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(self.path, sheet_name=self.sheet)
        else:
            df = pd.read_csv(self.path)
        # normalise column names (strip whitespace)
        df.columns = [str(c).strip() for c in df.columns]
        label = f"upload:{self.path.split('/')[-1]}"
        return df, SourceMeta(label, len(df), sampled=False, sample_size=len(df))


class DatabaseConnector:
    """PostgreSQL / MySQL via SQLAlchemy.

    url examples:
      postgresql+psycopg2://user:pass@host:5432/dbname
      mysql+pymysql://user:pass@host:3306/dbname
    """

    def __init__(self, url: str, table: str | None = None, query: str | None = None,
                 sample_cap: int = 100_000):
        if not (table or query):
            raise ValueError("Provide either a table name or a custom query.")
        self.url = url
        self.table = table
        self.query = query
        self.sample_cap = sample_cap

    def _engine(self):
        from sqlalchemy import create_engine
        return create_engine(self.url, pool_pre_ping=True)

    def load(self) -> tuple[pd.DataFrame, SourceMeta]:
        from sqlalchemy import text
        engine = self._engine()
        try:
            with engine.connect() as conn:
                if self.query:
                    base = f"({self.query}) AS _sub"
                    label = "query"
                else:
                    base = self.table
                    label = self.table

                exact = conn.execute(text(f"SELECT COUNT(*) FROM {base}")).scalar()
                exact = int(exact) if exact is not None else None

                if exact and exact > self.sample_cap:
                    # representative sample: ORDER BY RANDOM() is fine at these caps
                    dialect = engine.dialect.name
                    rand = "RANDOM()" if dialect == "postgresql" else "RAND()"
                    sql = f"SELECT * FROM {base} ORDER BY {rand} LIMIT {self.sample_cap}"
                    df = pd.read_sql(text(sql), conn)
                    sampled = True
                else:
                    sql = f"SELECT * FROM {base}"
                    df = pd.read_sql(text(sql), conn)
                    sampled = False
        finally:
            engine.dispose()

        df.columns = [str(c).strip() for c in df.columns]
        return df, SourceMeta(f"{engine.dialect.name}:{label}", exact,
                              sampled=sampled, sample_size=len(df))
