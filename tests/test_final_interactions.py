"""Regression tests for beta.2: presentation rules and sample-accurate editing.

These tests don't open Tk windows, so they run in Windows GitHub Actions too.
"""
from pathlib import Path
import json
from types import SimpleNamespace

import pytest

from seismic_picker.presentation import (
    DEFAULT_PALETTE, normalized_palette, inverted_palette, sample_at_time,
)
from seismic_picker.workspace import SessionLibrary


class Record:
    n_traces = 2
    n_samples = 9
    dt_us = 250

    def time_ms(self, trace, sample):
        return (8.5 if trace == 1 else 0.0) + sample * self.dt_us / 1000


def test_default_palette_is_negative_red_positive_blue():
    p = normalized_palette(None)
    assert p == {'positive': '#2563eb', 'negative': '#e53935'}
    assert DEFAULT_PALETTE == p


def test_inversion_preserves_original_palette_and_is_reversible():
    p = normalized_palette(None)
    reverse = inverted_palette(p)
    assert reverse == {'positive': '#e53935', 'negative': '#2563eb'}
    assert inverted_palette(reverse) == p
    assert p == DEFAULT_PALETTE


def test_custom_palette_and_invalid_saved_colors():
    a = normalized_palette({'positive': '#A1b2c3', 'negative': '#123'})
    assert a['positive'] == '#a1b2c3'
    assert a['negative'] == DEFAULT_PALETTE['negative']
    assert normalized_palette({'positive': None})['positive'] == '#2563eb'


def test_nearest_sample_respects_dt_and_trace_delay():
    rec = Record()
    assert sample_at_time(rec, 0, 0.0) == 0
    assert sample_at_time(rec, 0, 0.26) == 1
    assert sample_at_time(rec, 0, 0.75) == 3
    assert sample_at_time(rec, 1, 9.00) == 2
    # Halfway must pick a deterministic neighbouring SEG-Y sample.
    assert sample_at_time(rec, 1, 9.125) == 3


@pytest.mark.parametrize('bad', [-0.001, 2.001, float('nan'), float('inf')])
def test_time_outside_record_is_rejected(bad):
    with pytest.raises(ValueError):
        sample_at_time(Record(), 0, bad)


def test_time_invalid_trace_rejected():
    with pytest.raises(ValueError):
        sample_at_time(Record(), 9, 0.5)


def test_display_palette_survives_workspace_roundtrip(tmp_path):
    sg = tmp_path / 'shot.sgy'
    sg.write_bytes(b'fake: only path existence is validated for this unit test')
    lib = SessionLibrary()
    lib.add([sg])
    lib.display_palette = normalized_palette({'negative': '#123456', 'positive': '#abcDEF'})
    path = tmp_path / 'session.json'
    lib.save(path, sg.resolve())
    payload = json.loads(path.read_text(encoding='utf-8'))
    assert payload['schema_version'] == 3
    loaded, current = SessionLibrary.load(path)
    assert current == sg.resolve()
    assert loaded.display_palette == {'negative': '#123456', 'positive': '#abcdef'}


def test_loading_older_workspace_without_palette_uses_defaults(tmp_path):
    sg = tmp_path / 'shot.sgy'
    sg.write_bytes(b'fake')
    lib = SessionLibrary()
    lib.add([sg])
    path = tmp_path / 'old.json'
    lib.save(path, sg.resolve())
    payload = json.loads(path.read_text(encoding='utf-8'))
    payload.pop('display_palette')
    path.write_text(json.dumps(payload), encoding='utf-8')
    loaded, _ = SessionLibrary.load(path)
    assert loaded.display_palette == DEFAULT_PALETTE
