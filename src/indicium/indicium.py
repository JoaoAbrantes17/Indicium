from __future__ import annotations

import logging
import time
from typing import Literal, Dict, Any, Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from datum import Datum

logger = logging.getLogger("indicium")
logger.setLevel(logging.INFO)

class EDA:
    """
    EDA container for raw market data -> cleaned panel + utilities.

    Supports:
      - strict type checks (must be DataFrame)
      - coercion to numeric (per column)
      - index -> DatetimeIndex (+ optional tz localize/convert)
      - sort index asc/desc
      - convention:
          * "calendar": keep Mon-Sun (no filtering)
          * "business": keep Mon-Fri (drop weekends)
      - dropna:
          * how="any"/"all" OR thresh=int (mutually exclusive)

    Works with:
      - MultiIndex columns like (ticker, field)  -> .field("close_adj") returns columns=tickers
      - flat columns with a field name           -> .field("close_adj") returns that column

    Example:
        eda = EDA(df, sort="desc", timezone="UTC", convention="business", dropna="any")
        rets = eda.returns(field="close_adj", kind="log")
        stats = eda.stats(rets)
        stats_dict = eda.stats_dict(rets)
    """

    def __init__(
        self,
        data: pd.DataFrame,
        *,
        numeric_errors: Literal["raise", "coerce", "ignore"] = "coerce",
        sort: Literal["asc", "desc"] = "asc",
        timezone: Literal["UTC", "GMT"] = "UTC",
        convention: Literal["calendar", "business"] = "calendar",
        dropna: Optional[Literal["any", "all"]] = "any",
        dropna_thresh: Optional[int] = None,
        dropna_axis: Literal[0, 1] = 0,
    ):
        self.numeric_errors = numeric_errors
        self.sort = sort
        self.timezone = timezone
        self.convention = convention
        self.dropna = dropna
        self.dropna_thresh = dropna_thresh
        self.dropna_axis = dropna_axis

        self.raw = self._validate_df(data)
        self.data = self._prepare(self.raw)

    # -----------------------------
    # core prep pipeline
    # -----------------------------
    @staticmethod
    def _validate_df(df: Any) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("EDA expects a pandas DataFrame as input.")
        if df.empty:
            raise ValueError("Input DataFrame is empty.")
        return df

    def _to_numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        # Convert each column safely (works with MultiIndex columns too)
        for c in d.columns:
            d[c] = pd.to_numeric(d[c], errors=self.numeric_errors)
        return d

    def _to_datetime_index(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        idx = d.index

        if not isinstance(idx, pd.DatetimeIndex):
            idx = pd.to_datetime(idx, errors="raise")

        # timezone handling
        if self.timezone is not None:
            if idx.tz is None:
                idx = idx.tz_localize(self.timezone)
            else:
                idx = idx.tz_convert(self.timezone)

        d.index = idx
        return d

    def _apply_convention(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.convention == "calendar":
            return df
        if self.convention == "business":
            # keep Mon-Fri only
            if not isinstance(df.index, pd.DatetimeIndex):
                raise TypeError("Index must be DatetimeIndex before applying convention.")
            return df[df.index.dayofweek < 5]
        raise ValueError("convention must be 'calendar' or 'business'")

    def _apply_sort(self, df: pd.DataFrame) -> pd.DataFrame:
        ascending = True if self.sort == "asc" else False
        return df.sort_index(ascending=ascending)

    def _apply_dropna(self, df: pd.DataFrame) -> pd.DataFrame:
        # thresh wins; mutually exclusive with how
        if self.dropna_thresh is not None:
            return df.dropna(axis=self.dropna_axis, thresh=self.dropna_thresh)

        # None means "don't drop"
        if self.dropna is None:
            return df

        return df.dropna(axis=self.dropna_axis, how=self.dropna)

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d = self._to_numeric(d)
        d = self._to_datetime_index(d)
        d = self._apply_convention(d)
        d = self._apply_sort(d)
        d = self._apply_dropna(d)
        return d

    # -----------------------------
    # field / returns helpers
    # -----------------------------
    def field(self, name: str, *, level: int = -1) -> pd.DataFrame:
        """
        Extract a field from raw market data.

        - If columns are MultiIndex, `level` selects which level holds the field name.
          Typical (ticker, field) => level=-1 or level=1.
        - If columns are flat, expects `name` to exist as a column.
        """
        d = self.data

        if isinstance(d.columns, pd.MultiIndex):
            lv = d.columns.get_level_values(level)
            if name not in set(lv):
                raise KeyError(f"Field '{name}' not found in MultiIndex columns (level={level}).")
            out = d.xs(name, axis=1, level=level)
            # out columns become tickers (nice)
            return out

        # flat columns
        if name not in d.columns:
            raise KeyError(f"Column '{name}' not found.")
        return d[[name]]

    def returns(
        self,
        *,
        field: str = "close_adj",
        kind: Literal["simple", "log", "excess", "vol matched"] = "log",
        dropna: Optional[Literal["any", "all"]] = "any",
        ref_rate: float = 0.0,
        vol_target_ann: float = 10.0,
        lev_cap: float = 5.0,
        vol_lookback_days: int = 21,
        field_level: int = -1,
    ) -> pd.DataFrame:
        px = self.field(field, level=field_level)

        if kind == "simple":
            r = px.pct_change()
        elif kind == "log":
            r = np.log(px).diff()
        elif kind == "excess":
            r = (px.pct_change()) - ((1.0 + ref_rate / 100) ** (1 / 252) - 1.0)
        elif kind == "vol matched":
            r = px.pct_change()
            # compute volatility
            ann_vol = r.rolling(vol_lookback_days).std().shift(1) * np.sqrt(252)
            # scale to target annualized volatility
            scale = (vol_target_ann / 100) / ann_vol
            max_lev = scale.clip(upper=lev_cap) 
            r = r * max_lev
        else:
            raise ValueError("kind must be 'simple', 'log', 'excess', or 'vol matched'")

        if dropna is None:
            return r
        return r.dropna(how=dropna)

    # -----------------------------
    # stats
    # -----------------------------
    def stats(
        self,
        x: pd.DataFrame | pd.Series,
        *,
        ann_factor: Optional[int] = 252,
        percentiles: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95),
        ddof: int = 1,
    ) -> pd.DataFrame:
        if isinstance(x, pd.Series):
            x = x.to_frame()

        # coerce numeric but DON'T touch datetime index here (returns may be index-aligned already)
        r = x.copy()
        for c in r.columns:
            r[c] = pd.to_numeric(r[c], errors=self.numeric_errors)

        out = pd.DataFrame(index=r.columns)
        out["count"] = r.count()
        out["mean"] = r.mean() * 100 * ann_factor if ann_factor is not None else r.mean()
        out["std"] = r.std(ddof=ddof) * 100 * np.sqrt(ann_factor) if ann_factor is not None else r.std(ddof=ddof)
        out["min"] = r.min() * 100
        out["max"] = r.max() * 100
        out["median"] = r.median() * 100
        out["skew"] = r.skew()
        out["kurt"] = r.kurt()

        q = r.quantile(list(percentiles)) * 100
        q.index = [f"q{int(p * 100):02d}" for p in q.index]
        out = out.join(q.T)

        return out.T

    def stats_dict(self, x: pd.DataFrame | pd.Series, **kwargs: Any) -> dict[str, dict[str, float]]:
        d = self.stats(x, **kwargs)
        d = d.T
        return d.to_dict(orient="index")

    # nice notebook display
    def __repr__(self) -> str:
        d = self.data
        idx = d.index
        start = idx.min()
        end = idx.max()
        col_info = (
            f"MultiIndex cols(levels={d.columns.nlevels})" if isinstance(d.columns, pd.MultiIndex)
            else f"cols={len(d.columns)}"
        )
        return (
            f"EDA(shape={d.shape}, {col_info}, "
            f"range=[{start} → {end}], "
            f"sort={self.sort}, tz={self.timezone}, convention={self.convention}, "
            f"dropna={self.dropna}, thresh={self.dropna_thresh})"
        )