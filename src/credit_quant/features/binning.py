"""Optimal monotonic Weight-of-Evidence binning.

Numeric cuts come from optbinning's constraint-programming solver when
``method='optbinning'``. A pool-adjacent merge is the fallback, and it is also
the post-processor that enforces the scorecard invariants: regular bins keep at
least ``min_share`` of in-time observations, no regular bin has a zero event or
zero non-event count, and adjacent regular bins follow a monotone event rate.

WoE uses the non-event over event definition::

    WoE_i = ln( (n_NE,i / n_NE) / (n_E,i / n_E) )
    IV = sum (p_i - q_i) ln(p_i / q_i)

Missing values and sentinel codes stay in their own bins and are not asked to
meet the regular-bin share floor.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def _woe_iv(non_events: float, events: float, non_events_total: float, events_total: float) -> tuple[float, float]:
    if non_events <= 0 or events <= 0:
        non_events += 0.5
        events += 0.5
        non_events_total += 0.5
        events_total += 0.5
        smoothed = True
    else:
        smoothed = False
    p_share = non_events / non_events_total
    q_share = events / events_total
    woe = float(np.log(p_share / q_share))
    iv_piece = float((p_share - q_share) * np.log(p_share / q_share))
    if smoothed:
        # Smoothed specials stay in the IV table but are marked by a negative piece sentinel
        # only through the caller. The numeric contribution is still the smoothed divergence.
        return woe, iv_piece
    return woe, iv_piece


@dataclass
class BinTable:
    feature: str
    method: str
    trend: str
    iv: float
    monotonic: bool
    splits: list[float] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)
    woe_by_interval: list[float] = field(default_factory=list)
    missing_woe: float = 0.0
    special_woe: dict[float, float] = field(default_factory=dict)
    levels: list[str] | None = None

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


class OptimalBinningModel:
    def __init__(self, min_share: float = 0.05, max_n_bins: int = 6, method: str = "optbinning"):
        if method not in {"optbinning", "merge"}:
            raise ValueError("method must be 'optbinning' or 'merge'")
        self.min_share = float(min_share)
        self.max_n_bins = int(max_n_bins)
        self.method = method
        self.tables: dict[str, BinTable] = {}

    def fit(
        self,
        frame: pd.DataFrame,
        y: pd.Series | np.ndarray,
        special_codes: dict[str, list[float]] | None = None,
        monotone: dict[str, int] | None = None,
        ordered_levels: dict[str, list[str]] | None = None,
    ) -> OptimalBinningModel:
        target = np.asarray(y).astype(int)
        if target.sum() == 0 or target.sum() == len(target):
            raise ValueError("binning requires both events and non-events in the in-time sample")
        special_codes = special_codes or {}
        monotone = monotone or {}
        ordered_levels = ordered_levels or {}
        self.tables = {}
        for column in frame.columns:
            levels = ordered_levels.get(column)
            series = frame[column]
            if levels is not None:
                coded = series.map({level: index for index, level in enumerate(levels)}).astype(float)
                table = self._fit_numeric(
                    column,
                    coded.to_numpy(dtype=float),
                    target,
                    special_codes=[],
                    direction=int(monotone.get(column, 1)),
                )
                table.levels = list(levels)
            elif pd.api.types.is_numeric_dtype(series):
                table = self._fit_numeric(
                    column,
                    series.to_numpy(dtype=float),
                    target,
                    special_codes=[float(code) for code in special_codes.get(column, [])],
                    direction=int(monotone.get(column, 0)),
                )
            else:
                table = self._fit_unordered_categorical(column, series.astype(str).to_numpy(), target)
            self.tables[column] = table
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        encoded = {}
        for column, table in self.tables.items():
            if column not in frame.columns:
                raise KeyError(column)
            encoded[f"{column}_woe"] = self._transform_column(frame[column], table)
        return pd.DataFrame(encoded, index=frame.index)

    def iv_summary(self) -> pd.DataFrame:
        rows = [
            {
                "feature": name,
                "iv": table.iv,
                "monotonic": table.monotonic,
                "method": table.method,
                "n_regular_bins": sum(1 for row in table.rows if row["kind"] == "regular"),
            }
            for name, table in self.tables.items()
        ]
        return pd.DataFrame(rows).sort_values("iv", ascending=False)

    def _fit_numeric(
        self,
        name: str,
        values: np.ndarray,
        target: np.ndarray,
        special_codes: list[float],
        direction: int,
    ) -> BinTable:
        special_set = set(special_codes)
        is_special = np.isin(values, list(special_set)) if special_set else np.zeros(len(values), dtype=bool)
        is_missing = np.isnan(values)
        regular = ~is_special & ~is_missing
        if regular.sum() < 10:
            raise ValueError(f"{name} does not have enough non-missing in-time rows to bin")
        x_reg = values[regular]
        y_reg = target[regular]
        trend = _event_trend(x_reg, y_reg, direction)
        splits = self._initial_splits(name, values, target, special_codes, trend)
        splits = _enforce_regular_invariants(
            x_reg, y_reg, splits, self.min_share, self.max_n_bins, trend
        )
        return _assemble_numeric_table(
            name, values, target, splits, special_codes, trend, self.method if splits is not None else "merge"
        )

    def _initial_splits(
        self,
        name: str,
        values: np.ndarray,
        target: np.ndarray,
        special_codes: list[float],
        trend: str,
    ) -> np.ndarray:
        if self.method == "optbinning":
            try:
                return _optbinning_splits(
                    values, target, special_codes, trend, self.min_share, self.max_n_bins
                )
            except Exception:
                # The merge post-processor still has to meet the same invariants.
                return _quantile_splits(values, special_codes, self.max_n_bins * 3)
        return _quantile_splits(values, special_codes, self.max_n_bins * 3)

    def _fit_unordered_categorical(self, name: str, values: np.ndarray, target: np.ndarray) -> BinTable:
        levels, counts = np.unique(values, return_counts=True)
        keep = counts / len(values) >= self.min_share
        mapping_rows = []
        woe_map: dict[str, float] = {}
        non_event_total = float(np.sum(target == 0))
        event_total = float(np.sum(target == 1))
        other_mask = np.zeros(len(values), dtype=bool)
        for level, retained in zip(levels, keep, strict=True):
            mask = values == level
            if not retained:
                other_mask |= mask
                continue
            woe, iv_piece = _woe_iv(
                float(np.sum(target[mask] == 0)),
                float(np.sum(target[mask] == 1)),
                non_event_total,
                event_total,
            )
            woe_map[str(level)] = woe
            mapping_rows.append(
                {
                    "bin": str(level),
                    "kind": "regular",
                    "count": int(mask.sum()),
                    "non_events": int(np.sum(target[mask] == 0)),
                    "events": int(np.sum(target[mask] == 1)),
                    "woe": woe,
                    "iv_component": iv_piece,
                }
            )
        missing_woe = 0.0
        if other_mask.any():
            missing_woe, iv_piece = _woe_iv(
                float(np.sum(target[other_mask] == 0)),
                float(np.sum(target[other_mask] == 1)),
                non_event_total,
                event_total,
            )
            mapping_rows.append(
                {
                    "bin": "__OTHER__",
                    "kind": "other",
                    "count": int(other_mask.sum()),
                    "non_events": int(np.sum(target[other_mask] == 0)),
                    "events": int(np.sum(target[other_mask] == 1)),
                    "woe": missing_woe,
                    "iv_component": iv_piece,
                }
            )
        iv = float(sum(row["iv_component"] for row in mapping_rows))
        table = BinTable(
            feature=name,
            method="categorical-merge",
            trend="unordered",
            iv=iv,
            monotonic=True,
            rows=mapping_rows,
            missing_woe=missing_woe,
            levels=list(woe_map.keys()),
        )
        table.special_woe = {hash(level) % 10_000: woe for level, woe in woe_map.items()}
        table.rows.append({"bin": "_level_map", "kind": "meta", "levels": woe_map})
        return table

    def _transform_column(self, series: pd.Series, table: BinTable) -> np.ndarray:
        level_row = next((row for row in table.rows if row.get("kind") == "meta"), None)
        if level_row is not None and table.trend == "unordered":
            mapping = level_row["levels"]
            return np.clip(series.astype(str).map(mapping).fillna(table.missing_woe).to_numpy(dtype=float), -10.0, 10.0)
        if table.levels is not None:
            coded = series.map({level: index for index, level in enumerate(table.levels)}).to_numpy(dtype=float)
            return _apply_numeric_woe(coded, table)
        return _apply_numeric_woe(series.to_numpy(dtype=float), table)


def _event_trend(x: np.ndarray, y: np.ndarray, direction: int) -> str:
    if direction > 0:
        return "ascending"
    if direction < 0:
        return "descending"
    if len(np.unique(x)) < 2:
        return "ascending"
    correlation = np.corrcoef(x, y)[0, 1]
    if not np.isfinite(correlation) or correlation >= 0:
        return "ascending"
    return "descending"


def _quantile_splits(values: np.ndarray, special_codes: list[float], n_bins: int) -> np.ndarray:
    special = np.isin(values, special_codes) if special_codes else np.zeros(len(values), dtype=bool)
    regular = values[~special & ~np.isnan(values)]
    if len(regular) == 0:
        return np.array([])
    edges = np.unique(np.quantile(regular, np.linspace(0, 1, max(n_bins, 2) + 1)))
    if len(edges) <= 2:
        return np.array([])
    return edges[1:-1].astype(float)


def _optbinning_splits(
    values: np.ndarray,
    target: np.ndarray,
    special_codes: list[float],
    trend: str,
    min_share: float,
    max_n_bins: int,
) -> np.ndarray:
    from optbinning import OptimalBinning

    solver = OptimalBinning(
        name="feature",
        dtype="numerical",
        solver="cp",
        monotonic_trend=trend,
        min_bin_size=min_share,
        max_n_bins=max_n_bins,
        special_codes=special_codes or None,
        time_limit=30,
    )
    solver.fit(values, target)
    if solver.splits is None or len(np.atleast_1d(solver.splits)) == 0:
        return np.array([])
    return np.asarray(solver.splits, dtype=float)


def _bin_ids(x: np.ndarray, splits: np.ndarray) -> np.ndarray:
    if len(splits) == 0:
        return np.zeros(len(x), dtype=int)
    return np.digitize(x, splits, right=False)


def _enforce_regular_invariants(
    x: np.ndarray,
    y: np.ndarray,
    splits: np.ndarray,
    min_share: float,
    max_n_bins: int,
    trend: str,
) -> np.ndarray:
    splits = np.array([cut for cut in np.asarray(splits, dtype=float) if np.isfinite(cut)], dtype=float)
    if len(x):
        splits = splits[(splits > np.min(x)) & (splits < np.max(x))]
    splits = np.unique(splits)
    n_regular = len(x)
    for _ in range(64):
        if len(splits) == 0:
            break
        ids = _bin_ids(x, splits)
        stats = [_counts(y[ids == bin_id]) for bin_id in range(len(splits) + 1)]
        merged = False
        for index, (events, non_events) in enumerate(stats):
            count = events + non_events
            too_small = count / n_regular < min_share
            empty_class = events == 0 or non_events == 0 or count == 0
            if too_small or empty_class:
                drop = index if index < len(splits) else len(splits) - 1
                splits = np.delete(splits, drop)
                merged = True
                break
        if merged:
            continue
        rates = [events / (events + non_events) for events, non_events in stats]
        violated = False
        for index in range(len(rates) - 1):
            wrong_way = (trend == "ascending" and rates[index] > rates[index + 1] + 1e-12) or (
                trend == "descending" and rates[index] + 1e-12 < rates[index + 1]
            )
            if wrong_way:
                splits = np.delete(splits, index)
                violated = True
                break
        if violated:
            continue
        if len(stats) > max_n_bins and len(splits):
            counts = [events + non_events for events, non_events in stats]
            pair = int(np.argmin([counts[i] + counts[i + 1] for i in range(len(counts) - 1)]))
            splits = np.delete(splits, pair)
            continue
        break
    return splits


def _counts(y_bin: np.ndarray) -> tuple[int, int]:
    events = int(np.sum(y_bin == 1))
    non_events = int(np.sum(y_bin == 0))
    return events, non_events


def _assemble_numeric_table(
    name: str,
    values: np.ndarray,
    target: np.ndarray,
    splits: np.ndarray,
    special_codes: list[float],
    trend: str,
    method: str,
) -> BinTable:
    special = np.isin(values, special_codes) if special_codes else np.zeros(len(values), dtype=bool)
    missing = np.isnan(values)
    regular = ~special & ~missing
    ids = _bin_ids(values[regular], splits)
    non_event_total = float(np.sum(target == 0))
    event_total = float(np.sum(target == 1))
    rows: list[dict] = []
    woe_by_interval: list[float] = []
    for bin_id in range(len(splits) + 1):
        mask = ids == bin_id
        y_bin = target[regular][mask]
        events, non_events = _counts(y_bin)
        woe, iv_piece = _woe_iv(non_events, events, non_event_total, event_total)
        left = float("-inf") if bin_id == 0 else float(splits[bin_id - 1])
        right = float("inf") if bin_id == len(splits) else float(splits[bin_id])
        woe_by_interval.append(woe)
        rows.append(
            {
                "bin": f"({left}, {right}]",
                "kind": "regular",
                "count": int(mask.sum()),
                "non_events": non_events,
                "events": events,
                "event_rate": events / max(events + non_events, 1),
                "woe": woe,
                "iv_component": iv_piece,
            }
        )
    special_woe: dict[float, float] = {}
    for code in special_codes:
        mask = values == code
        if not np.any(mask):
            continue
        events, non_events = _counts(target[mask])
        woe, iv_piece = _woe_iv(non_events, events, non_event_total, event_total)
        special_woe[float(code)] = woe
        rows.append(
            {
                "bin": f"special:{code}",
                "kind": "special",
                "count": int(mask.sum()),
                "non_events": non_events,
                "events": events,
                "event_rate": events / max(events + non_events, 1),
                "woe": woe,
                "iv_component": iv_piece,
            }
        )
    missing_woe = 0.0
    if np.any(missing):
        events, non_events = _counts(target[missing])
        missing_woe, iv_piece = _woe_iv(non_events, events, non_event_total, event_total)
        rows.append(
            {
                "bin": "missing",
                "kind": "missing",
                "count": int(missing.sum()),
                "non_events": non_events,
                "events": events,
                "event_rate": events / max(events + non_events, 1),
                "woe": missing_woe,
                "iv_component": iv_piece,
            }
        )
    regular_rows = [row for row in rows if row["kind"] == "regular"]
    rates = [row["event_rate"] for row in regular_rows]
    if trend == "ascending":
        monotonic = all(rates[i] <= rates[i + 1] + 1e-8 for i in range(len(rates) - 1))
    else:
        monotonic = all(rates[i] + 1e-8 >= rates[i + 1] for i in range(len(rates) - 1))
    iv = float(sum(row["iv_component"] for row in rows if row["kind"] != "meta"))
    return BinTable(
        feature=name,
        method=method,
        trend=trend,
        iv=iv,
        monotonic=bool(monotonic),
        splits=[float(cut) for cut in splits],
        rows=rows,
        woe_by_interval=woe_by_interval,
        missing_woe=float(missing_woe),
        special_woe=special_woe,
    )


def _apply_numeric_woe(values: np.ndarray, table: BinTable) -> np.ndarray:
    encoded = np.full(len(values), table.missing_woe, dtype=float)
    remaining = np.ones(len(values), dtype=bool)
    missing = np.isnan(values)
    encoded[missing] = table.missing_woe
    remaining[missing] = False
    for code, woe in table.special_woe.items():
        mask = remaining & (values == code)
        encoded[mask] = woe
        remaining[mask] = False
    if remaining.any():
        ids = _bin_ids(values[remaining], np.asarray(table.splits, dtype=float))
        encoded[remaining] = [table.woe_by_interval[int(bin_id)] for bin_id in ids]
    return np.clip(encoded, -10.0, 10.0)
