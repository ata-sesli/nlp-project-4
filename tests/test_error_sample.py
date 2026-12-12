import csv
from pathlib import Path

from evaluation.error_sample import LABELS, parse_labels, pick


def test_pick_groups_and_flagged():
    # (line, chrF P1, chrF D1)
    scores = [(1, 20.0, 60.0), (2, 70.0, 30.0), (3, 10.0, 12.0), (4, 80.0, 80.0), (5, 50.0, 50.0)]
    chosen = pick(scores, n_pivot=1, n_direct=1, n_both=1, flagged={5})
    assert chosen[1] == ["pivot_worse"]      # D1 much better than P1
    assert chosen[2] == ["direct_worse"]     # P1 much better than D1
    assert chosen[3] == ["both_bad"]         # lowest mean chrF
    assert chosen[5] == ["flagged"]
    assert 4 not in chosen


def test_pick_skips_ties():
    chosen = pick([(1, 50.0, 50.0), (2, 40.0, 40.0)], 2, 2, 0, set())
    assert chosen == {}


def test_labels():
    assert parse_labels("negation; suffix ;") == ["negation", "suffix"]
    assert "siz/sen" in LABELS


def test_public_error_analysis_excludes_flores_columns():
    path = Path(__file__).resolve().parents[1] / "results" / "error_analysis.tsv"
    assert path.exists(), "results/error_analysis.tsv should exist after summarize"
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        assert reader.fieldnames is not None
        for forbidden in ("source_uz", "reference_tr"):
            assert forbidden not in reader.fieldnames
