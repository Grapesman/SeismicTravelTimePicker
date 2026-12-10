"""Pure presentation/precision helpers shared by GUI and regression tests.

Changing wiggle-fill colours does NOT change trace polarity or SEG-Y samples.
Picks edited by time remain tied to an original sample index.
"""
from __future__ import annotations

import math
import re

DEFAULT_PALETTE = {'positive': '#2563eb', 'negative': '#e53935'}
_COLOR_RE = re.compile(r'^#[0-9a-fA-F]{6}$')


def normalized_palette(value: dict | None) -> dict[str, str]:
    """Accept saved palette or return the documented red-negative/blue-positive defaults."""
    result = DEFAULT_PALETTE.copy()
    if isinstance(value, dict):
        for name in result:
            color = value.get(name)
            if isinstance(color, str) and _COLOR_RE.fullmatch(color):
                result[name] = color.lower()
    return result


def inverted_palette(palette: dict) -> dict[str, str]:
    colors = normalized_palette(palette)
    return {'positive': colors['negative'], 'negative': colors['positive']}


def sample_at_time(record, trace_index: int, time_ms: float) -> int:
    """Choose nearest original SEG-Y sample to an explicitly entered arrival time.

    This is precise time editing, not automatic extrema snapping. Out-of-bounds
    values are rejected rather than silently clamped to the first/last sample.
    """
    value = float(time_ms)
    if not math.isfinite(value):
        raise ValueError('Время должно быть конечным числом.')
    if not 0 <= trace_index < record.n_traces:
        raise ValueError('Неверный номер трассы.')
    start = record.time_ms(trace_index, 0)
    end = record.time_ms(trace_index, record.n_samples-1)
    if not start <= value <= end:
        raise ValueError(f'Время вне диапазона SEG-Y: {start:g}–{end:g} мс.')
    return max(0, min(record.n_samples-1, int(math.floor((value-start) * 1000 / record.dt_us + .5))))
