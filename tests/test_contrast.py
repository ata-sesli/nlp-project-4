import re
from pathlib import Path

import pytest

from contrast import contrast as K

TESTS = K.load_tests()


def test_tests_file_shape():
    assert len(TESTS) == 20
    assert len({p.id for p in TESTS}) == len(TESTS)
    assert {p.phenomenon for p in TESTS} == set(K.PHENOMENA)
    for p in TESTS:
        assert p.src_a != p.src_b
        assert "ʻ" not in p.src_a + p.src_b and "’" not in p.src_a + p.src_b  # FLORES-200 apostrophe: ASCII '
        re.compile(p.check_a), re.compile(p.check_b)


@pytest.mark.parametrize("pair", TESTS, ids=[p.id for p in TESTS])
def test_expected_translations_pass(pair):
    # the expected Turkish must pass its own checks, and a system that drops the difference must fail
    assert K.passes(pair, pair.expected_a, pair.expected_b)
    assert not K.passes(pair, pair.expected_a, pair.expected_a)
    assert not K.passes(pair, pair.expected_b, pair.expected_b)


def test_passes_needs_both_sides():
    p = K.Pair("x", "negation", "a", "b", "", "", "gittim", "gitmedim")
    assert K.passes(p, "Okula gittim.", "Okula gitmedim.")
    assert not K.passes(p, "Okula gittim.", "Okula gittim.")
    assert not K.passes(p, "Okula gitmedim.", "Okula gitmedim.")
    assert not K.passes(p, "Okula gitmedim.", "Okula gittim.")


def test_source_lines_order():
    assert K.source_lines(TESTS)[:2] == [TESTS[0].src_a, TESTS[0].src_b]
    assert len(K.source_lines(TESTS)) == 40


def test_read_output_checks_line_count(tmp_path: Path):
    path = tmp_path / "S.txt"
    path.write_text("a\nb\n", encoding="utf-8")
    assert K.read_output(path, TESTS[:1]) == [("a", "b")]
    with pytest.raises(SystemExit):
        K.read_output(path, TESTS[:2])


def test_score_report():
    tests = TESTS[:2]
    good = [(p.expected_a, p.expected_b) for p in tests]
    bad = [(p.expected_a, p.expected_a) for p in tests]
    report = K.score(tests, {"D1": good, "P1": bad})
    assert "| D1 | 2 | 0 | 0 | 0 | 2 |" in report
    assert "| P1 | 0 | 0 | 0 | 0 | 0 |" in report
    assert "**P1**, `neg1`" in report and "**D1**" not in report.split("## Failed pairs")[1]
