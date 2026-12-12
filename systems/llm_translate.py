"""L1: an LLM as translator (Qwen 3.8 27B through the Cerebras API), direct and pivot.

    L1-D: source -> target                      (1 API call per sentence)
    L1-P: source -> English -> target           (2 API calls per sentence, English saved, not scored)

Both systems use the same model, prompt and settings, so the only difference
between them is the route (like D1 and P1 with NLLB).

Usage (from the repository root; the key comes only from the environment):

    set CEREBRAS_API_KEY=...            (Windows Command Prompt; Linux/macOS: export CEREBRAS_API_KEY=...)

    # pilot on the first 20 FLORES dev lines (read the output before devtest)
    python systems/llm_translate.py --system L1-D --direction uz-tr --split dev --limit 20
    python systems/llm_translate.py --system L1-P --direction uz-tr --split dev --limit 20

    # final run on devtest, once per system and direction
    python systems/llm_translate.py --system L1-D --direction uz-tr --split devtest

    # Ata's contrast test (contrast/source.uzn_Latn, 40 sentences, uz-tr only), same model and settings
    python systems/llm_translate.py --system L1-D --direction uz-tr --split contrast

If a run stops (network, Ctrl+C, credit used up), run the same command again:
every answer is saved in runs/llm_cache/ (gitignored, it holds test sentences)
and finished lines are not asked again.

Files written:
    devtest -> outputs/<S>_<direction>.txt  (+ outputs/<S>_<direction>.en.txt for L1-P)
    contrast -> contrast/outputs/<S>.txt (+ .en.txt for L1-P) and contrast/outputs/<S>.json (run record)
    dev     -> results/dev/<S>_<direction>[_first<N>].txt  (+ .en.txt for L1-P)
    devtest -> results/meta/<S>_<direction>_devtest.json  (model, prompt, settings, counts)
    dev     -> results/dev/<S>_<direction>[_first<N>].json  (same record; results/dev/ is not committed)
"""

import argparse
import datetime
import hashlib
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LANG = {"uz": "uzn_Latn", "tr": "tur_Latn", "en": "eng_Latn"}
LANG_NAME = {"uz": "Uzbek (Latin script)", "tr": "Turkish", "en": "English"}

DEFAULT_MODEL = "qwen-3.8-27b"
DEFAULT_BASE_URL = "https://api.cerebras.ai/v1"
DEFAULT_KEY_ENV = "CEREBRAS_API_KEY"
TEMPERATURE = 0           # closest to the no-sampling decoding of the NLLB systems
REASONING_EFFORT = "none"  # Qwen 3.8 reasons by default on Cerebras; "none" turns it off
MAX_TOKENS = 512
MAX_RETRIES = 5            # per call, on 429 / 5xx / timeouts / connection errors
RETRY_WAIT = 5.0           # seconds before the first retry; doubles each time (5, 10, 20, 40, 80)

SYSTEM_PROMPT = ("You are a professional translator. Translate the user's text from {src} into {tgt}. "
                 "Reply with the translation only, on one line, with no quotes, notes or explanations.")

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class FatalAPIError(Exception):
    """An error that retrying cannot fix (wrong key, no credit left, unknown model)."""


def clean(text: str) -> str:
    """One line per sentence: drop a reasoning block if one slips through, newlines become spaces."""
    text = THINK_RE.sub(" ", text or "")
    return " ".join(text.split())


def cache_key(step: str, i: int, model: str, system: str, text: str) -> str:
    """Same line + same model + same prompt + same input -> same key. A changed prompt asks again."""
    h = hashlib.sha256(f"{model}\n{system}\n{text}".encode("utf-8")).hexdigest()[:16]
    return f"{step}:{i}:{h}"


class RateLimiter:
    """At most `rpm` call starts per minute, shared by all worker threads."""

    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm if rpm > 0 else 0.0
        self.lock = threading.Lock()
        self.next_time = 0.0

    def wait(self) -> None:
        if not self.interval:
            return
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_time)
            self.next_time = start + self.interval
        if start > now:
            time.sleep(start - now)


class Translator:
    def __init__(self, client, model: str, rpm: float, stop: threading.Event):
        import openai
        self.openai = openai
        self.client = client
        self.model = model
        self.limiter = RateLimiter(rpm)
        self.stop = stop
        self.lock = threading.Lock()
        self.calls = 0
        self.retries = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.models_served: set[str] = set()

    def _call(self, system: str, text: str) -> tuple[str, str | None]:
        o = self.openai
        for attempt in range(MAX_RETRIES + 1):
            if self.stop.is_set():
                raise FatalAPIError("stopped")
            self.limiter.wait()
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": text}],
                    temperature=TEMPERATURE,
                    max_tokens=MAX_TOKENS,
                    reasoning_effort=REASONING_EFFORT,
                )
            except (o.RateLimitError, o.InternalServerError, o.APITimeoutError, o.APIConnectionError) as e:
                with self.lock:
                    self.calls += 1
                    self.retries += 1
                if attempt == MAX_RETRIES:
                    raise
                wait = min(120.0, RETRY_WAIT * 2 ** attempt) + random.uniform(0, RETRY_WAIT / 2)
                retry_after = getattr(getattr(e, "response", None), "headers", {}) or {}
                try:
                    wait = max(wait, float(retry_after.get("retry-after", 0)))
                except (TypeError, ValueError):
                    pass
                time.sleep(wait)
                continue
            except o.APIStatusError as e:  # 400 / 401 / 402 / 403 / 404 ...: retrying will not help
                raise FatalAPIError(f"HTTP {e.status_code}: {e}") from e
            with self.lock:
                self.calls += 1
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    self.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
                    self.completion_tokens += getattr(usage, "completion_tokens", 0) or 0
                if getattr(resp, "model", None):
                    self.models_served.add(resp.model)
            choice = resp.choices[0]
            return choice.message.content or "", getattr(choice, "finish_reason", None)
        raise AssertionError("unreachable")

    def translate_one(self, system: str, text: str) -> dict:
        """One sentence. An empty answer is asked once more; if still empty, it stays empty."""
        raw, finish = self._call(system, text)
        out = clean(raw)
        asked = 1
        if not out:
            raw, finish = self._call(system, text)
            out = clean(raw)
            asked = 2
        return {"text": out, "finish_reason": finish, "asked": asked}


def load_cache(path: Path) -> dict[str, dict]:
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                done[rec["key"]] = rec
            except (json.JSONDecodeError, KeyError):
                continue  # a line cut by a crash; that sentence is asked again
    return done


def run_step(step: str, texts: list[str], src: str, tgt: str, tr: Translator, cache: dict,
             cache_path: Path, workers: int) -> tuple[list[dict | None], int]:
    """Translate every line of `texts` (src -> tgt).

    Returns (records, reused): one record {text, finish_reason, asked} per line (None = not done yet)
    and the number of answers taken from the cache.
    """
    system = SYSTEM_PROMPT.format(src=LANG_NAME[src], tgt=LANG_NAME[tgt])
    result: list[dict | None] = [None] * len(texts)
    todo = []
    reused = 0
    for i, text in enumerate(texts):
        if not text.strip():          # nothing to translate (e.g. an empty English pivot line)
            result[i] = {"text": "", "finish_reason": None, "asked": 0}
            continue
        key = cache_key(step, i, tr.model, system, text)
        if key in cache:
            result[i] = cache[key]
            reused += 1
        else:
            todo.append((i, key, text))
    print(f"  {step} ({src} -> {tgt}): {len(texts) - len(todo)}/{len(texts)} already done, asking {len(todo)}")
    if not todo:
        return result, reused

    write_lock = threading.Lock()
    finished = 0
    t0 = last_print = time.time()
    with open(cache_path, "a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(tr.translate_one, system, text): (i, key) for i, key, text in todo}
        try:
            for fut in as_completed(futures):
                i, key = futures[fut]
                try:
                    ans = fut.result()
                except Exception as e:
                    # A fatal error (wrong key, no credit) or retries used up on one line: stop the
                    # whole run instead of hammering the API. A rerun asks the missing lines again.
                    if not tr.stop.is_set():
                        tr.stop.set()
                        why = str(e) if isinstance(e, FatalAPIError) else \
                            f"line {i} still failing after {MAX_RETRIES} retries ({type(e).__name__}: {e})"
                        print(f"\nSTOPPED: {why}")
                    continue
                result[i] = ans
                cache[key] = {"key": key, **ans}
                with write_lock:
                    fh.write(json.dumps({"key": key, "step": step, "i": i, **ans}, ensure_ascii=False) + "\n")
                    fh.flush()
                finished += 1
                now = time.time()
                if now - last_print >= 2 or finished == len(todo):
                    last_print = now
                    rate = finished / max(1e-9, now - t0) * 60
                    print(f"  {step}: {finished}/{len(todo)} new ({rate:.0f}/min)   ", end="\r", flush=True)
        except KeyboardInterrupt:
            tr.stop.set()
            print("\nCtrl+C: stopping. Finished lines are saved; run the same command again to continue.")
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    print()
    return result, reused


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_client(base_url: str, key_env: str):
    import os

    import openai
    key = os.environ.get(key_env)
    if not key:
        sys.exit(f"Set the {key_env} environment variable first (Command Prompt: set {key_env}=<your key>).")
    # max_retries=0: this script does its own retries, so they are counted in the run record.
    return openai.OpenAI(api_key=key, base_url=base_url, max_retries=0, timeout=120.0)


def main(argv: list[str] | None = None, client=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", choices=["L1-D", "L1-P"], required=True)
    p.add_argument("--direction", choices=["uz-tr", "tr-uz"], required=True)
    p.add_argument("--split", choices=["dev", "devtest", "contrast"], required=True,
                   help="contrast = Ata's contrast test (contrast/source.uzn_Latn, uz-tr only)")
    p.add_argument("--limit", type=int, default=0, help="first N lines only (dev pilot; not allowed on devtest)")
    p.add_argument("--workers", type=int, default=8, help="parallel requests")
    p.add_argument("--rpm", type=float, default=100, help="at most this many requests a minute")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--api-key-env", default=DEFAULT_KEY_ENV)
    p.add_argument("--force", action="store_true", help="overwrite an existing devtest output")
    args = p.parse_args(argv)

    import openai

    if args.limit and args.split != "dev":
        sys.exit("--limit is for dev pilots only; devtest and contrast always run every line.")
    if args.split == "contrast" and args.direction != "uz-tr":
        sys.exit("The contrast test is uz-tr only (contrast/README.md).")
    src_short, tgt_short = args.direction.split("-")
    name = f"{args.system}_{args.direction}"

    if args.split in ("devtest", "contrast"):
        out_path = (ROOT / "outputs" / f"{name}.txt" if args.split == "devtest"
                    else ROOT / "contrast" / "outputs" / f"{args.system}.txt")
        if out_path.exists() and not args.force:
            sys.exit(f"{out_path} exists. {args.split} runs once per system; use --force only for a real rerun.")
    else:
        suffix = f"_first{args.limit}" if args.limit else ""
        out_path = ROOT / "results" / "dev" / f"{name}{suffix}.txt"
    en_path = out_path.with_suffix(".en.txt")

    src_path = (ROOT / "contrast" / "source.uzn_Latn" if args.split == "contrast"
                else ROOT / "data" / "flores" / f"{args.split}.{LANG[src_short]}")
    if not src_path.exists():
        sys.exit(f"{src_path} not found. " + ("Run: git pull" if args.split == "contrast"
                                              else "Run: python data/get_raw.py"))
    sources = src_path.read_text(encoding="utf-8").split("\n")
    if sources and sources[-1] == "":
        sources.pop()
    if args.limit:
        sources = sources[:args.limit]
    calls_needed = len(sources) * (2 if args.system == "L1-P" else 1)
    print(f"{name} on {args.split}: {len(sources)} sentences, {calls_needed} calls at most "
          f"(model {args.model}, {args.workers} workers, {args.rpm:g}/min)")

    cache_dir = ROOT / "runs" / "llm_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{name}_{args.split}.jsonl"
    cache = load_cache(cache_path)

    if client is None:
        client = make_client(args.base_url, args.api_key_env)
    stop = threading.Event()
    tr = Translator(client, args.model, args.rpm, stop)

    t0 = time.time()
    en_recs: list = []
    if args.system == "L1-D":
        recs, reused = run_step("direct", sources, src_short, tgt_short, tr, cache, cache_path, args.workers)
    else:
        en_recs, reused1 = run_step("to_en", sources, src_short, "en", tr, cache, cache_path, args.workers)
        if any(r is None for r in en_recs) or stop.is_set():
            recs, reused2 = [None] * len(sources), 0
        else:
            english_in = [r["text"] for r in en_recs]
            recs, reused2 = run_step("from_en", english_in, "en", tgt_short, tr, cache, cache_path, args.workers)
        reused = reused1 + reused2
    seconds = time.time() - t0

    missing = sum(r is None for r in recs)
    if missing or stop.is_set():
        print(f"NOT FINISHED: {missing} of {len(sources)} lines have no answer yet. Nothing was written to "
              f"{out_path.relative_to(ROOT)}.\nFix the problem above, then run the same command again "
              f"(finished lines are kept in {cache_path.relative_to(ROOT)}).")
        return 1

    hyp = [r["text"] for r in recs]
    english = [r["text"] for r in en_recs] if en_recs else None
    all_recs = recs + en_recs
    assert len(hyp) == len(sources), "line count changed"
    write_lines(out_path, hyp)
    if english is not None:
        write_lines(en_path, english)
    print(f"wrote {out_path.relative_to(ROOT)}" + (f" and {en_path.name}" if english is not None else "")
          + f" ({seconds:.0f} s)")

    empty = sum(not h for h in hyp)
    reasked = sum(r.get("asked") == 2 for r in all_recs)
    truncated = sum(r.get("finish_reason") == "length" for r in all_recs)
    same = sum(h == s for h, s in zip(hyp, sources))
    meta = {
        "system": args.system, "direction": args.direction, "split": args.split,
        "model": args.model, "models_served": sorted(tr.models_served), "base_url": args.base_url,
        "route": "direct" if args.system == "L1-D" else "pivot via English",
        "system_prompt": SYSTEM_PROMPT, "language_names": LANG_NAME,
        "user_message": "the source sentence alone",
        "temperature": TEMPERATURE, "reasoning_effort": REASONING_EFFORT, "max_tokens": MAX_TOKENS,
        "workers": args.workers, "rpm": args.rpm, "max_retries": MAX_RETRIES,
        "openai": openai.__version__,
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sentences": len(sources), "limit": args.limit or None,
        "answers": len(all_recs), "empty_answers_reasked": reasked, "truncated_at_max_tokens": truncated,
        "empty_lines": empty,
        "empty_english_lines": sum(not e for e in english) if english is not None else None,
        "copies_of_source": same,
        # The counts below cover only the last run of the command (earlier answers came from the cache).
        "calls_this_run": tr.calls, "retries_this_run": tr.retries, "answers_reused_from_cache": reused,
        "prompt_tokens_this_run": tr.prompt_tokens, "completion_tokens_this_run": tr.completion_tokens,
        "seconds_this_run": round(seconds),
    }
    # devtest record goes to results/meta/ (committed); a contrast or dev record sits next to its output.
    meta_path = (ROOT / "results" / "meta" / f"{name}_devtest.json" if args.split == "devtest"
                 else out_path.with_suffix(".json"))
    if args.split == "contrast":
        meta["input"] = "contrast/source.uzn_Latn"
        meta["output"] = f"contrast/outputs/{args.system}.txt"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"run record: {meta_path.relative_to(ROOT)}")
    print(f"empty lines: {empty}, copies of the source: {same}, cut at max_tokens: {truncated}, "
          f"API calls this run: {tr.calls} (retries {tr.retries})")

    if args.split == "dev":
        try:
            import sacrebleu
        except ImportError:
            print("pip install sacrebleu to see dev scores")
            return 0
        ref_path = ROOT / "data" / "flores" / f"dev.{LANG[tgt_short]}"
        refs = ref_path.read_text(encoding="utf-8").split("\n")[:len(hyp)]
        print(f"dev BLEU {sacrebleu.corpus_bleu(hyp, [refs]).score:.2f}   "
              f"chrF {sacrebleu.corpus_chrf(hyp, [refs]).score:.2f}   (first {len(hyp)} lines)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
