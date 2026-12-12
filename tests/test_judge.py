"""Tests for the judge pipeline. No network, no keys: the mock judge stands in for the LLM.

Run from the folder that holds judge/ and tests/:   python -m pytest -q tests
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import fake_data  # noqa: E402
from judge import (agreement, extract_facts, freeze_items, human_sheet, make_pairs, probes,  # noqa: E402
                   run_judge, unseal_and_score)
from judge.common import latest_records, read_json, read_jsonl  # noqa: E402
from judge.prompts import build_prompt, swap_verdict  # noqa: E402
from judge.providers.base import JudgeRequest, find_json_object, parse_json_answer  # noqa: E402
from judge.stats import bootstrap_ci, cohen_kappa  # noqa: E402
from judge.verdicts import combine  # noqa: E402


@pytest.fixture()
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake_data.make_flores(tmp_path)
    fake_data.make_outputs(tmp_path)
    return tmp_path


def test_find_json_object_handles_fences_and_thinking():
    text = 'Let me think {not json} ... ```json\n{"winner": "b", "reason": "x {y}"}\n```'
    obj, verdict = parse_json_answer(text)
    assert verdict == "B" and obj["reason"] == "x {y}"
    assert find_json_object('{"a": 1} then {"facts": [], "relations": []}', "facts") == {"facts": [], "relations": []}
    assert parse_json_answer("no json here") == (None, None)


def test_combine_rules():
    r = lambda v, shown=None, **kw: {"verdict": v, "verdict_shown": shown or v, **kw}
    assert combine({1: r("A"), 2: r("A", "B"), 3: r("A")}) == ("A", [])
    assert combine({1: r("A"), 2: r("B", "A"), 3: r("A")}) == ("review", ["order_inconsistent", "position_bias_first"])
    assert combine({1: r("tie"), 2: r("tie"), 3: r("B")}) == ("review", ["reference_conflict"])
    assert combine({1: r("review"), 2: r("review"), 3: r("A")}) == ("review", ["judge_unsure"])
    final, flags = combine({1: r("B"), 2: r("B", "A"), 3: r("B", reference_consistent_with_source="no")})
    assert final == "B" and "reference_inconsistent" in flags
    assert combine({1: r("A")})[0] == "review"


def test_kappa_and_bootstrap():
    assert cohen_kappa(list("AABB"), list("AABB")) == 1.0
    # textbook example: po = 0.7, pe = 0.5 -> kappa 0.4
    x = ["A"] * 25 + ["A"] * 25 + ["B"] * 10 + ["B"] * 40
    y = ["A"] * 25 + ["B"] * 25 + ["A"] * 5 + ["B"] * 45
    assert abs(cohen_kappa(x[:50] + x[50:], y) - cohen_kappa(x, y)) < 1e-12
    lo, hi = bootstrap_ci(list(range(100)), lambda s: sum(s) / len(s), n_boot=300)
    assert lo < 49.5 < hi


def test_prompt_hides_names_and_swaps():
    system, user = build_prompt("uzn_Latn", "tur_Latn", "Manba.", "birinci", "ikinci", None,
                                {"facts": [{"id": "f1", "kind": "entity", "source_span": "Manba",
                                            "description": "source", "critical": True}], "relations": []})
    assert "Uzbek" in system and "Turkish" in system and "f1 [entity, critical]" in user
    for name in ("D1", "P1", "NLLB", "pivot", "direct"):
        assert name not in user
    assert swap_verdict("A") == "B" and swap_verdict("tie") == "tie"


def test_full_pipeline_with_mock_judge(project):
    freeze_items.main(["--n", "40", "--human-n", "20"])
    with pytest.raises(SystemExit):
        freeze_items.main(["--n", "40", "--human-n", "20"])          # frozen: no overwrite
    make_pairs.main(["--comparisons", "D1:P1,D2:D3", "--seed", "3"])
    pairs = list(read_jsonl("pairs/pairs.jsonl"))
    assert len(pairs) == 2 * 2 * 40
    text = Path("pairs/pairs.jsonl").read_text(encoding="utf-8")
    assert '"D1"' not in text and '"P1"' not in text                  # no system names in the public file
    for label in ("D1-vs-P1", "D2-vs-D3"):                            # balanced positions
        key = read_json(f"sealed/ab_key_{label}.json")["key"]
        firsts = sum(v["A"] == label.split("-vs-")[0] for v in key.values())
        assert firsts == len(key) // 2

    extract_facts.main(["--provider", "mock"])
    run_judge.main(["--facts", "facts/mock-1.jsonl", "--provider", "mock", "--mock-bias", "0.2", "--max-calls", "25"])
    with pytest.raises(SystemExit):                                   # incomplete -> refuses to unseal
        unseal_and_score.main(["--logs", "logs/mock-1", "--boot", "50"])
    run_judge.main(["--facts", "facts/mock-1.jsonl", "--provider", "mock", "--mock-bias", "0.2"])
    for r in (1, 2, 3):
        recs = latest_records(f"logs/mock-1/round{r}.jsonl")
        assert len(recs) == len(pairs)
    unseal_and_score.main(["--logs", "logs/mock-1", "--facts", "facts/mock-1.jsonl", "--boot", "50"])
    summary = read_json("results/mock-1/summary.json")["summary"]
    s = summary["D2~D3|uz-tr"]
    assert s["D2_wins"] > s["D3_wins"] and 0 < s["coverage"] <= 1

    # a changed key must be detected
    kpath = Path("sealed/ab_key_D1-vs-P1.json")
    k = read_json(kpath)
    first = next(iter(k["key"]))
    k["key"][first] = {"A": k["key"][first]["B"], "B": k["key"][first]["A"]}
    kpath.write_text(json.dumps(k))
    with pytest.raises(SystemExit):
        unseal_and_score.main(["--logs", "logs/mock-1", "--boot", "50"])


def test_probes_and_human_votes(project):
    freeze_items.main(["--n", "30", "--human-n", "16"])
    make_pairs.main(["--comparisons", "D1:P1", "--seed", "4"])
    run_judge.main(["--provider", "mock", "--rounds", "1,2,3"])      # inline-facts mode

    probes.main(["--per-type", "4"])
    with pytest.raises(SystemExit):
        probes.main(["--split", "devtest"])                          # never probes on the test split
    run_judge.main(["--pairs", "probes/probes.jsonl", "--provider", "mock"])
    unseal_and_score.main(["--logs", "logs/probes_mock-1", "--pairs", "probes/probes.jsonl",
                           "--probe-key", "probes/probe_key.json"])
    ps = read_json("results/probes_mock-1/probes_summary.json")["summary"]
    assert ps["identical|uz-tr"]["final_correct"] == 1.0
    assert ps["number|uz-tr"]["final_correct"] == 1.0

    human_sheet.main(["make", "--reviewer", "enes", "--seed", "1"])
    from openpyxl import load_workbook
    side = read_json("human/enes_D1-vs-P1.json")
    wb = load_workbook("human/enes_D1-vs-P1.xlsx")
    rng = random.Random(0)
    meta = {(r["sheet"], r["number"]): r for r in side["rows"]}
    truth = {}
    for ws in wb.worksheets[1:]:
        col = [c.value for c in ws[1]].index(human_sheet.VOTE_HEADER) + 1
        for row in range(2, ws.max_row + 1):
            m = meta[(ws.title, ws.cell(row=row, column=1).value)]
            v = rng.choice(["A", "B", "tie"])
            truth[m["pair_id"]] = v
            ws.cell(row=row, column=col, value=swap_verdict(v) if m["flipped"] else v)
    wb.save("human/enes_D1-vs-P1.xlsx")
    human_sheet.main(["read", "--sheet", "human/enes_D1-vs-P1.xlsx"])
    votes = {v["pair_id"]: v["vote"] for v in read_jsonl("human/enes_D1-vs-P1_votes.jsonl")}
    assert votes == truth                                              # flips undone correctly
    agreement.main(["--human", "enes=human/enes_D1-vs-P1_votes.jsonl", "--human",
                    "copy=human/enes_D1-vs-P1_votes.jsonl", "--judge", "mock=logs/mock-1", "--boot", "50"])
    res = read_json("results/agreement/D1-vs-P1/agreement.json")
    first = res["directions"]["uz-tr"]["pairs"][0]
    assert first["rater_1"] == "enes" and first["rater_2"] == "copy" and first["all_labels"]["kappa"] == 1.0


def test_openai_compat_falls_back_when_json_mode_or_system_prompt_is_refused(monkeypatch):
    openai = pytest.importorskip("openai")
    try:                                   # newer openai packages use httpx2, older ones httpx
        import httpx2 as httpx
    except ImportError:
        import httpx
    from judge.providers.openai_compat_judge import OpenAICompatJudge

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    judge = OpenAICompatJudge(preset="gemini", model="gemma-4-31b-it")
    calls = []

    class Msg:
        content = 'Here you go: {"candidate_A": {}, "candidate_B": {}, "winner": "tie", "reason": "same"}'

    class Choice:
        message, finish_reason = Msg(), "stop"

    class Resp:
        choices, model, id, usage = [Choice()], "gemma-4-31b-it", "r1", None

    def fake_create(**kw):
        calls.append(kw)
        req = httpx.Request("POST", "https://example.invalid")
        if "response_format" in kw:
            raise openai.BadRequestError("JSON mode is not enabled for models/gemma-4-31b-it",
                                         response=httpx.Response(400, request=req), body=None)
        if kw["messages"][0]["role"] == "system":
            raise openai.BadRequestError("Developer instruction is not enabled",
                                         response=httpx.Response(400, request=req), body=None)
        return Resp()

    monkeypatch.setattr(judge.client.chat.completions, "create", fake_create)
    res = judge.judge(JudgeRequest("p1", 1, "uzn_Latn", "tur_Latn", "Manba.", "a", "b"))
    assert res.verdict == "tie" and res.error is None
    assert len(calls) == 3 and judge.json_mode == "none" and judge.use_system is False
    assert "temperature" not in calls[-1]                              # provider default kept


def test_second_judge_on_human_items_only(project):
    """A judge with a small daily quota (Flash-Lite) runs only on the human items: facts, rounds and scores."""
    freeze_items.main(["--n", "30", "--human-n", "10"])
    make_pairs.main(["--comparisons", "D1:P1", "--out", "pairs/D1-P1", "--seed", "5"])
    pairs = "pairs/D1-P1/pairs.jsonl"
    extract_facts.main(["--pairs", pairs, "--only-human", "--provider", "mock", "--out", "facts/second.jsonl"])
    assert len(Path("facts/second.jsonl").read_text(encoding="utf-8").splitlines()) == 20   # 10 items x 2 directions
    run_judge.main(["--pairs", pairs, "--facts", "facts/second.jsonl", "--only-human", "--provider", "mock",
                    "--out", "logs/second"])
    unseal_and_score.main(["--logs", "logs/second", "--pairs", pairs, "--manifest", "pairs/D1-P1/pairs_manifest.json",
                           "--facts", "facts/second.jsonl", "--boot", "50", "--out", "results/second"])
    summary = json.loads(Path("results/second/summary.json").read_text(encoding="utf-8"))
    assert summary["comparisons"] == ["D1~P1"]
    rows = Path("results/second/decisions.tsv").read_text(encoding="utf-8").splitlines()
    assert len(rows) - 1 == 20   # only the human items were scored


def test_pairs_without_facts_wait(project):
    """A stopped facts run (daily quota) does not block the judge: pairs without facts wait for a later run."""
    freeze_items.main(["--n", "20", "--human-n", "10"])
    make_pairs.main(["--comparisons", "D1:P1", "--out", "pairs/D1-P1", "--seed", "6"])
    pairs = "pairs/D1-P1/pairs.jsonl"
    extract_facts.main(["--provider", "mock", "--out", "facts/part.jsonl", "--max-calls", "5"])   # stopped early
    run_judge.main(["--pairs", pairs, "--facts", "facts/part.jsonl", "--provider", "mock", "--out", "logs/part"])
    man = read_json("logs/part/manifest.json")
    assert man["status"] == "incomplete" and man["missing_answers"] > 0
    extract_facts.main(["--provider", "mock", "--out", "facts/part.jsonl"])                       # the next day
    run_judge.main(["--pairs", pairs, "--facts", "facts/part.jsonl", "--provider", "mock", "--out", "logs/part"])
    assert read_json("logs/part/manifest.json")["status"] == "complete"


def test_flores200_from_the_release_tar(tmp_path):
    """judge/flores.py reads the FLORES-200 release: id = line number, URL from the metadata file."""
    import io
    import tarfile
    from judge import flores

    tar_path = tmp_path / "flores200_dataset.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        def add(name, text):
            data = text.encode("utf-8")
            info = tarfile.TarInfo(f"./flores200_dataset/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for split, n in flores.SIZES.items():
            for lang in flores.LANGS:
                add(f"{split}/{lang}.{split}", "".join(f"{lang} {split} sentence {i}\n" for i in range(n)))
            meta = "URL\tdomain\ttopic\thas_image\thas_hyperlink\n" + "".join(
                f"https://en.wikinews.org/wiki/a{i // 3}\twikinews\tt\t0\t0\n" for i in range(n))
            if split == "dev":
                meta = meta.split("\n", 1)[1]          # the dev file without a header row works too
            add(f"metadata_{split}.tsv", meta)
    out = tmp_path / "flores"
    flores.main(["--out", str(out), "--tar", str(tar_path), "--any-sha"])
    for split, n in flores.SIZES.items():
        from judge.common import read_tsv
        rows = read_tsv(out / f"{split}.tsv")
        assert len(rows) == n and rows[5]["id"] == "5" and rows[5]["tur_Latn"] == f"tur_Latn {split} sentence 5"
        assert rows[5]["url"] == "https://en.wikinews.org/wiki/a1"
    record = read_json(out / "flores_record.json")
    assert record["dataset"] == "FLORES-200" and record["splits"]["devtest"]["articles"] == 338
    with pytest.raises(SystemExit):
        flores.main(["--out", str(out), "--tar", str(tar_path)])    # wrong SHA-256 without --any-sha


def test_critical_facts_accept_ids_written_as_objects():
    # Gemma lists fact ids as strings; Flash-Lite sometimes writes {"id": "f1", ...} (final run, 12 Dec)
    from judge.unseal_and_score import kept_all_critical
    crit = {"f1", "f2"}
    assert kept_all_critical({"changed": [{"id": "f1", "note": "x"}], "missing": [], "errors": []}, crit) is False
    assert kept_all_critical({"changed": [{"id": "f3"}], "missing": ["f9"], "errors": []}, crit) is True
    assert kept_all_critical({"changed": ["f2"], "missing": [], "errors": []}, crit) is False
    assert kept_all_critical({"changed": [], "missing": [], "errors": [{"severity": "critical"}]}, crit) is False
    assert kept_all_critical({"changed": [], "missing": [], "errors": ["free text"]}, crit) is True
    assert kept_all_critical("not an object", crit) is None
