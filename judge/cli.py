"""Command-line options shared by the scripts that call a judge model."""
from __future__ import annotations

import re

from .providers import default_rpm, make_judge

PROVIDERS = ["gemini", "groq", "cerebras", "mistral", "openrouter", "openai", "local", "anthropic", "jev", "mock"]


def add_provider_args(ap) -> None:
    g = ap.add_argument_group("judge model")
    g.add_argument("--provider", default="gemini", choices=PROVIDERS,
                   help="gemini = Google AI Studio free key (Gemma 4 and Gemini models); default gemini")
    g.add_argument("--model", default=None, help="model id; gemini default: gemma-4-31b-it")
    g.add_argument("--base-url", default=None, help="for an OpenAI-compatible server not in the presets")
    g.add_argument("--api-key-env", default=None, help="name of the environment variable that holds the key")
    g.add_argument("--temperature", type=float, default=None, help="default: not sent (provider default)")
    g.add_argument("--reasoning-effort", default=None)
    g.add_argument("--max-tokens", type=int, default=None)
    g.add_argument("--json-mode", choices=["object", "none"], default="object")
    g.add_argument("--no-system-prompt", action="store_true", help="merge the system prompt into the user message")
    g.add_argument("--effort", default="medium", help="anthropic only")
    g.add_argument("--no-fallback", action="store_true", help="anthropic only")
    g.add_argument("--jev-threshold", type=float, default=0.5, help="jev only: confidence below this -> review")
    g.add_argument("--mock-bias", type=float, default=0.0, help="mock only: share of answers forced to A")
    g.add_argument("--rpm", type=float, default=None, help="max requests per minute (default: safe free-tier value)")
    g.add_argument("--workers", type=int, default=1, help="parallel requests (keep 1 on free tiers)")
    g.add_argument("--max-calls", type=int, default=None, help="stop after this many API calls in this run")


def judge_from_args(args, oracle: dict | None = None):
    return make_judge(args.provider, args.model, base_url=args.base_url, api_key_env=args.api_key_env,
                      temperature=args.temperature, reasoning_effort=args.reasoning_effort,
                      max_tokens=args.max_tokens, json_mode=args.json_mode,
                      no_system_prompt=args.no_system_prompt, effort=args.effort, no_fallback=args.no_fallback,
                      jev_threshold=args.jev_threshold, bias=args.mock_bias, oracle=oracle)


def rpm_from_args(args, judge) -> float:
    return args.rpm if args.rpm is not None else default_rpm(args.provider, judge.model)


def safe_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)
