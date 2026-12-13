from evaluation.common import FILE_RE, normalize_output
from evaluation.lang_check import classify


def test_file_names():
    assert FILE_RE.match("P1_uz-tr.txt")["system"] == "P1"
    assert FILE_RE.match("L1_pivot_tr-uz.txt")["system"] == "L1_pivot"
    assert FILE_RE.match("P1_uz-tr.en.txt") is None  # English step is not scored


def test_uzbek_apostrophes_are_normalized():
    assert normalize_output("O‘zbekiston  ma’no", "uz") == "O'zbekiston ma'no"


def test_classify():
    kw = dict(tgt="tr", min_prob=0.5)
    assert classify("Merhaba dünya", "Salom dunyo", "tur_Latn", 0.99, **kw) == "ok"
    assert classify("Salom dunyo.", "Salom dunyo", "uzn_Latn", 0.99, **kw) == "copy"
    assert classify("Hello world", "Salom dunyo", "eng_Latn", 0.95, **kw) == "wrong_lang"
    assert classify("Hello", "Salom", "eng_Latn", 0.30, **kw) == "ok"  # not confident enough
    assert classify("  ", "Salom", "", 0.0, **kw) == "empty"


def test_article_stats_sum_whole_articles():
    from sacrebleu.metrics import CHRF
    from evaluation.confidence import article_stats

    metric = CHRF()
    hyps, refs = ["bir iki", "üç dört", "beş"], ["bir iki", "üç beş", "beş"]
    stats = article_stats(metric, hyps, refs, ["a", "b", "a"])
    sent = metric._extract_corpus_statistics(hyps, [refs])
    assert stats.shape[0] == 2
    assert list(stats[0]) == [x + y for x, y in zip(sent[0], sent[2])]
    assert metric._compute_score_from_stats(stats.sum(0)).score == metric.corpus_score(hyps, [refs]).score


def test_resample_counts_draw_every_article_total():
    from evaluation.confidence import resample_counts

    counts = resample_counts(7, n_resamples=50, seed=1)
    assert counts.shape == (50, 7)
    assert (counts.sum(1) == 7).all()
    assert (resample_counts(7, n_resamples=50, seed=1) == counts).all()  # same seed, same resamples


def test_interval_of_identical_systems_is_zero():
    import numpy as np
    from sacrebleu.metrics import CHRF
    from evaluation.confidence import article_stats, interval, resample_counts, resampled_scores

    metric = CHRF()
    hyps, refs = ["bir iki", "üç dört", "beş altı"], ["bir iki", "üç beş", "beş"]
    stats = article_stats(metric, hyps, refs, ["a", "b", "c"])
    boot = resampled_scores(metric, stats, resample_counts(3, n_resamples=200))
    low, high = interval(boot)
    assert low <= metric.corpus_score(hyps, [refs]).score <= high
    assert interval(boot - boot) == (0.0, 0.0)
    assert np.isfinite(boot).all()
