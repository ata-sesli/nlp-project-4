"""The hidden-role trust test: two copies of the reference that name two different people (expected: review)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.fake_data import make_flores  # noqa: E402
from judge import probes  # noqa: E402


def test_hidden_role_probes(tmp_path):
    make_flores(tmp_path)
    probes.main(["--flores-dir", str(tmp_path / "data/flores"), "--out", str(tmp_path / "probes"), "--per-type", "3"])
    key = json.loads((tmp_path / "probes/probe_key.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (tmp_path / "probes/probes.jsonl").read_text(encoding="utf-8").splitlines()]
    hidden = [r for r in rows if r["kind"] == "hidden_role"]
    assert {r["direction"] for r in hidden} == {"uz-tr", "tr-uz"}
    for r in hidden:
        assert key["key"][r["pair_id"]]["expected"] == "review"
        names = {"uz-tr": {"Ahmet", "Mehmet"}, "tr-uz": {"Aziz", "Karim"}}[r["direction"]]
        assert {r["A"].split()[0], r["B"].split()[0]} == names
        assert r["A"].split(None, 1)[1] == r["B"].split(None, 1)[1]  # only the name differs
    assert all(r["split"] == "dev" for r in rows)
