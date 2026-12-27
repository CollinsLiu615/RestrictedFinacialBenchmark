"""Tiny CLI: list configured models, or make one dry-run call.

Usage:
    python -m rfb.models list [--config configs/models.json]
    python -m rfb.models ping --name mock-momentum
    python -m rfb.models ping --name deepseek-v4.1-flash --prompt "say OK"

``ping`` against a real provider needs its API key in the environment; keys
are never accepted on the command line or written to disk.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .base import BudgetTracker, ModelError
from .registry import build_model, load_model_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rfb.models")
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list model aliases and credential readiness")
    ping = sub.add_parser("ping", help="make one completion call")
    ping.add_argument("--name", required=True)
    ping.add_argument("--prompt", default="Reply with the single word OK.")
    ping.add_argument("--max-tokens", type=int, default=64)
    ping.add_argument("--max-calls", type=int, default=3)
    args = parser.parse_args(argv)

    try:
        if args.cmd == "list":
            doc = load_model_config(args.config)
            rows = []
            for name, cfg in sorted(doc["models"].items()):
                provider = cfg.get("provider", "openai")
                env = cfg.get("api_key_env", "")
                ready = provider in ("mock", "fake") or bool(env and os.environ.get(env))
                rows.append(
                    {
                        "name": name,
                        "provider": provider,
                        "model_id": cfg.get("model_id"),
                        "api_key_env": env,
                        "ready": ready,
                        "default": name == doc.get("default_model"),
                    }
                )
            print(json.dumps({"config": args.config, "models": rows}, ensure_ascii=False, indent=2))
            return 0
        budget = BudgetTracker(max_calls=args.max_calls)
        model = build_model(args.name, config_path=args.config, budget=budget)
        reply = model.complete(
            [{"role": "user", "content": args.prompt}],
            max_tokens=args.max_tokens,
            temperature=0.0,
        )
        print(
            json.dumps(
                {"reply": reply.as_dict(), "budget": budget.snapshot()},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    except ModelError as exc:
        print(f"rfb.models: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
