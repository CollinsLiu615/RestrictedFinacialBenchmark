# -*- coding: utf-8 -*-
"""Load API credentials from a local key file into environment variables.

The benchmark never stores API keys in configs, manifests, logs or result
files.  For convenience the evaluation runner can read a simple key file
(``api-Key/Key.txt`` in this workspace) and export the tokens into the
process environment.  The parser is deliberately tiny and conservative:

* a line containing a token (``sk-...``) starts an entry; the human-readable
  label on that line names the model / account;
* the next non-empty line that contains an ``http(s)://`` URL is attached to
  that entry;
* the URL host (or, failing that, the label / alias) maps the entry to the
  ``api_key_env`` environment variable declared in ``configs/models.json``.

Nothing in this module ever prints, logs or returns a token value; only the
environment-variable names that were populated are returned.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

_TOKEN_RE = re.compile(r"(sk-[A-Za-z0-9_\-]{8,})")
_URL_RE = re.compile(r"https?://[^\s，,；;）)]+")

# Known provider hosts -> environment variable names.  Kept explicit so the
# loader works even when ``models.json`` is not passed.
HOST_ENV_HINTS = (
    ("ecnu.edu.cn", "ECNU_API_KEY"),
    ("deepseek.com", "DEEPSEEK_API_KEY"),
    ("subq.ai", "SUBQ_API_KEY"),
)


def parse_key_file(path: str | Path) -> List[Dict[str, Optional[str]]]:
    """Parse a key file into ``[{label, url, token}]`` (order preserved)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"key file not found: {p}")
    entries: List[Dict[str, Optional[str]]] = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        m = _TOKEN_RE.search(line)
        if m:
            label = line[:m.start()].strip(" ：:（）()[]【】-—")
            entries.append({"label": label or None, "url": None, "token": m.group(1)})
            continue
        if entries and entries[-1]["url"] is None:
            u = _URL_RE.search(line)
            if u:
                entries[-1]["url"] = u.group(0).rstrip("/")
    return entries


def _env_for_entry(entry: Mapping[str, Optional[str]],
                    models_cfg: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    url = (entry.get("url") or "").lower()
    if url:
        for host, env in HOST_ENV_HINTS:
            if host in url:
                return env
    label = (entry.get("label") or "").lower()
    if isinstance(models_cfg, Mapping):
        for alias, cfg in models_cfg.items():
            if not isinstance(cfg, Mapping) or not cfg.get("api_key_env"):
                continue
            base = str(cfg.get("base_url") or "").rstrip("/").lower()
            if base and url and base == url:
                return str(cfg["api_key_env"])
            for needle in (str(alias), str(cfg.get("model_id") or ""),
                            str(cfg.get("display_name") or "")):
                needle = needle.strip().lower()
                if needle and needle in label:
                    return str(cfg["api_key_env"])
    return None


def map_key_file(path: str | Path,
                 models_cfg: Optional[Mapping[str, Any]] = None) -> Dict[str, str]:
    """Return ``{env_var: token}`` without touching the environment or logging."""
    mapping: Dict[str, str] = {}
    for entry in parse_key_file(path):
        env = _env_for_entry(entry, models_cfg)
        if env and entry.get("token"):
            mapping.setdefault(env, str(entry["token"]))
    return mapping


def load_key_file_to_env(path: str | Path,
                          models_cfg: Optional[Mapping[str, Any]] = None,
                          *,
                          override: bool = False) -> List[str]:
    """Populate ``os.environ`` from a key file.

    Returns the sorted list of env-var **names** that were loaded (never the
    values).  Existing environment variables win unless ``override=True``.
    """
    mapping = map_key_file(path, models_cfg)
    loaded: List[str] = []
    for env, token in mapping.items():
        if override or not os.environ.get(env):
            os.environ[env] = token
            loaded.append(env)
    return sorted(loaded)


def key_env_names(path: str | Path,
                   models_cfg: Optional[Mapping[str, Any]] = None) -> List[str]:
    """Sorted env-var names that a key file would provide (no secrets)."""
    return sorted(map_key_file(path, models_cfg).keys())


def describe_key_file(path: str | Path,
                       models_cfg: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
    """Safe metadata for reports: label/url/env only, never the token."""
    out: List[Dict[str, Any]] = []
    for entry in parse_key_file(path):
        out.append({"label": entry.get("label"), "url": entry.get("url"),
                    "env": _env_for_entry(entry, models_cfg)})
    return out


__all__ = [
    "HOST_ENV_HINTS",
    "describe_key_file",
    "key_env_names",
    "load_key_file_to_env",
    "map_key_file",
    "parse_key_file",
]
