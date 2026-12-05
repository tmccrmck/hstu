"""Unit tests for history-length reporting (pure NumPy)."""
from __future__ import annotations

import numpy as np

from hstu_rec.history_stats import format_report, history_length_report


def test_history_length_report():
    # 3 users with 10, 60, 300 interactions (user codes repeated once per interaction)
    codes = np.concatenate([np.full(10, 0), np.full(60, 1), np.full(300, 2)])
    r = history_length_report(codes, caps=(50, 100, 200))
    assert r["num_users"] == 3 and r["num_interactions"] == 370 and r["length_max"] == 300
    # Test inputs are n-1 = 9, 59, 299 items
    assert r["test_truncated"] == {"50": 2 / 3, "100": 1 / 3, "200": 1 / 3}
    # Train inputs are n-3 = 7, 57, 297 items; dropped beyond L=50: 0 + 7 + 247
    total = 7 + 57 + 297
    assert abs(r["train_interactions_dropped"]["50"] - (7 + 247) / total) < 1e-12
    assert abs(r["train_interactions_dropped"]["200"] - 97 / total) < 1e-12
    assert "test users cut off" in format_report("toy", r)


def test_history_length_report_ignores_gaps_in_codes():
    codes = np.array([0, 0, 0, 5, 5, 5, 5])  # codes 1..4 unused
    r = history_length_report(codes, caps=(2,))
    assert r["num_users"] == 2
