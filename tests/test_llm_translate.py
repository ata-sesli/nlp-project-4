"""systems/llm_translate.py (L1) with a fake API client: no network, no key, no FLORES download."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "systems"))
import llm_translate as lt  # noqa: E402


class FakeClient:
    """Answers "<target language>: <text>"; can return an empty answer once for chosen inputs."""

    def __init__(self, empty_once=(), always_empty=()):
        self.calls = []
        self.empty_once = set(empty_once)
        self.always_empty = set(always_empty)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, messages, temperature, max_tokens, reasoning_effort):
        assert (temperature, max_tokens, reasoning_effort) == (0, 512, "none")
        system, user = messages[0]["content"], messages[1]["content"]
        self.calls.append(user)
        tgt = system.split(" into ")[1].split(".")[0]
        if user in self.always_empty:
            text = ""
        elif user in self.empty_once:
            self.empty_once.discard(user)
            text = ""
        else:
            text = f"<think>x</think>{tgt}: {user}\nmore"
        return SimpleNamespace(model=model, usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                               choices=[SimpleNamespace(finish_reason="stop",
                                                        message=SimpleNamespace(content=text))])


@pytest.fixture
def repo(tmp_path, monkeypatch):
    flores = tmp_path / "data" / "flores"
    flores.mkdir(parents=True)
    for split in ("dev", "devtest"):
        for lang in ("uzn_Latn", "tur_Latn", "eng_Latn"):
            (flores / f"{split}.{lang}").write_text("".join(f"{lang} {i}\n" for i in range(30)), encoding="utf-8")
    contrast = tmp_path / "contrast"
    contrast.mkdir()
    (contrast / "source.uzn_Latn").write_text("".join(f"contrast {i}\n" for i in range(40)), encoding="utf-8")
    monkeypatch.setattr(lt, "ROOT", tmp_path)
    return tmp_path


def test_clean():
    assert lt.clean("<think>a\nb</think>\n  Merhaba\n dünya ") == "Merhaba dünya"
    assert lt.clean(None) == ""


def test_direct_devtest_and_run_record(repo):
    client = FakeClient(empty_once={"uzn_Latn 3"}, always_empty={"uzn_Latn 4"})
    assert lt.main(["--system", "L1-D", "--direction", "uz-tr", "--split", "devtest", "--rpm", "0"], client) == 0
    out = (repo / "outputs" / "L1-D_uz-tr.txt").read_text(encoding="utf-8").split("\n")
    assert len(out) == 31 and out[-1] == ""          # 30 lines + final newline
    assert out[0] == "Turkish: uzn_Latn 0 more"      # reasoning block dropped, newline -> space
    assert out[3] == "Turkish: uzn_Latn 3 more"       # empty once -> asked again
    assert out[4] == ""                               # still empty after the second ask
    meta = json.loads((repo / "results" / "meta" / "L1-D_uz-tr_devtest.json").read_text(encoding="utf-8"))
    assert meta["empty_lines"] == 1 and meta["empty_answers_reasked"] == 2 and meta["answers"] == 30
    assert meta["model"] == "qwen-3.8-27b" and meta["temperature"] == 0 and meta["reasoning_effort"] == "none"
    assert "{src}" in meta["system_prompt"]
    # devtest runs once: a second run is refused
    with pytest.raises(SystemExit):
        lt.main(["--system", "L1-D", "--direction", "uz-tr", "--split", "devtest"], FakeClient())


def test_pivot_and_resume(repo):
    client = FakeClient()
    args = ["--system", "L1-P", "--direction", "tr-uz", "--split", "dev", "--limit", "5", "--rpm", "0"]
    assert lt.main(args, client) == 0
    assert len(client.calls) == 10                    # 2 calls per sentence
    en = (repo / "results" / "dev" / "L1-P_tr-uz_first5.en.txt").read_text(encoding="utf-8").splitlines()
    out = (repo / "results" / "dev" / "L1-P_tr-uz_first5.txt").read_text(encoding="utf-8").splitlines()
    assert en[0] == "English: tur_Latn 0 more"
    assert out[0] == "Uzbek (Latin script): English: tur_Latn 0 more more"
    again = FakeClient()
    assert lt.main(args, again) == 0
    assert again.calls == []                          # everything came from runs/llm_cache/


def test_limit_not_allowed_on_devtest(repo):
    with pytest.raises(SystemExit):
        lt.main(["--system", "L1-D", "--direction", "uz-tr", "--split", "devtest", "--limit", "5"], FakeClient())


def test_cache_key_changes_with_prompt():
    a = lt.cache_key("direct", 0, "m", "prompt A", "text")
    assert a == lt.cache_key("direct", 0, "m", "prompt A", "text")
    assert a != lt.cache_key("direct", 0, "m", "prompt B", "text")


def test_contrast_pivot(repo):
    client = FakeClient()
    assert lt.main(["--system", "L1-P", "--direction", "uz-tr", "--split", "contrast", "--rpm", "0"], client) == 0
    assert len(client.calls) == 80                    # 40 sentences, 2 calls each
    out = (repo / "contrast" / "outputs" / "L1-P.txt").read_text(encoding="utf-8").splitlines()
    en = (repo / "contrast" / "outputs" / "L1-P.en.txt").read_text(encoding="utf-8").splitlines()
    assert len(out) == len(en) == 40 and out[1] == "Turkish: English: contrast 1 more more"
    meta = json.loads((repo / "contrast" / "outputs" / "L1-P.json").read_text(encoding="utf-8"))
    assert meta["input"] == "contrast/source.uzn_Latn" and meta["sentences"] == 40
    with pytest.raises(SystemExit):                   # runs once, like devtest
        lt.main(["--system", "L1-P", "--direction", "uz-tr", "--split", "contrast"], FakeClient())
    with pytest.raises(SystemExit):                   # uz-tr only
        lt.main(["--system", "L1-D", "--direction", "tr-uz", "--split", "contrast"], FakeClient())
