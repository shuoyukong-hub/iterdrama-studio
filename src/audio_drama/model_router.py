"""Multi-model client router — OpenAI-compatible clients by agent role.

Configuration (priority: high → low):
  1. OS environment variables:  {ROLE}_API_KEY, {ROLE}_BASE_URL, {ROLE}_MODEL
  2. Project-local .env file:   IterDrama/.env (same variable names)
  3. Code defaults (see _ROLE_DEFAULTS below)

Roles:
  writer    — story generation     (default: deepseek-v4-flash)
  evaluator — quality scoring       (gpt-6-sol, explicit compatible endpoint)

Usage:
    from audio_drama.model_router import get_client, get_model
    writer    = get_client("writer")
    evaluator = get_client("evaluator")
"""

from __future__ import annotations

import os
from pathlib import Path
from .defaults import ROLE_DEFAULTS as _ROLE_DEFAULTS

import httpx
from openai import OpenAI, APIStatusError


def is_permanent_api_error(exc: Exception) -> bool:
    """Retries cannot repair credentials, exhausted balance, or invalid configuration."""
    return isinstance(exc, APIStatusError) and exc.status_code in {400, 401, 402, 403, 404, 422}


_CLIENT_CACHE: dict[str, OpenAI] = {}
_MODEL_CACHE: dict[str, str] = {}

# ── 项目级 .env 加载（一次性）────────────────────────────────────────────
_PROJECT_DOTENV: dict[str, str] = {}


def _load_project_dotenv() -> dict[str, str]:
    """Parse IterDrama/.env into a dict.  Called once, cached globally."""
    if _PROJECT_DOTENV:
        return _PROJECT_DOTENV

    # Never inherit a different project's keys from arbitrary ancestor directories.
    src = Path(__file__).resolve().parent.parent
    if src.name != "src" or not (src.parent / "pyproject.toml").is_file():
        # Installed libraries must not treat site-packages or its parent as the user's project.
        return {}
    for env_file in (src.parent / ".env", src / ".env"):
        if env_file.is_file():
            with env_file.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    name, sep, value = line.strip().partition("=")
                    name = name.strip()
                    if sep and name.startswith(("WRITER_", "EVALUATOR_", "DEEPSEEK_")):
                        _PROJECT_DOTENV[name] = value.strip().strip('"').strip("'")
            break
    return _PROJECT_DOTENV


def _resolve(key: str, role: str, defaults: dict) -> str:
    """Resolve {ROLE}_{KEY} via: env var → project .env → code default."""
    env_var = f"{role.upper()}_{key.upper()}"

    # 1. OS environment
    val = os.environ.get(env_var, "").strip()
    if val:
        return val

    # 2. Project-local .env
    dotenv = _load_project_dotenv()
    val = dotenv.get(env_var, "").strip()
    if val:
        return val

    # 3. Code default
    return defaults.get(key, "")


# ── Public API ──────────────────────────────────────────────────────────
def local_endpoint(url: str) -> bool:
    """Allow plaintext only on literal loopback addresses, without URL credentials."""
    from urllib.parse import urlsplit

    error = "请填写 HTTPS 接口，或本机的 http://127.0.0.1:端口/v1 地址，勿在地址中嵌入密钥"
    try:
        parts = urlsplit(url)
        parsed = httpx.URL(url)
        port = parts.port
    except (ValueError, httpx.InvalidURL) as exc:
        raise ValueError(error) from exc
    if (
        not parts.hostname
        or parts.username is not None
        or parts.query
        or parts.fragment
        or "\\" in url
        or any(ch.isspace() or ord(ch) < 32 for ch in url)
        or port == 0
        or parsed.userinfo
    ):
        raise ValueError(error)
    local = parts.hostname in {"localhost", "127.0.0.1", "::1"} and parts.hostname == parsed.host
    if parts.scheme != "https" and not (local and parts.scheme == "http"):
        raise ValueError(error)
    return local


def _connection(role):
    defaults = _ROLE_DEFAULTS["writer" if role == "deepseek" else role]
    url = _resolve("base_url", role, defaults)
    if not url:
        raise ValueError(f"请为 {role} 显式配置 {role.upper()}_BASE_URL。命令行不使用工作台的 Codex 登录。")
    key = _resolve("api_key", role, {})
    if local_endpoint(url):
        # A local override must not pick up the remote key in a project file.
        if os.environ.get(role.upper() + "_BASE_URL", "").strip():
            key = os.environ.get(role.upper() + "_API_KEY", "").strip()
        key = key or "local-loopback"
    return key, url, _resolve("model", role, defaults)


def director_settings():
    """An explicit writer profile takes precedence over the legacy DeepSeek profile."""
    writer = _connection("writer")
    if writer[0] or not _resolve("api_key", "deepseek", {}):
        return writer
    return _connection("deepseek")


def client_options(url):
    if local_endpoint(url):
        return {"http_client": httpx.Client(trust_env=False, follow_redirects=False)}
    return {}


def get_client(role: str = "writer") -> OpenAI:
    """Return (cached) OpenAI client for *role*."""
    if role not in _ROLE_DEFAULTS:
        raise ValueError(f"Unknown role '{role}'. Use: writer / evaluator.")

    if role in _CLIENT_CACHE:
        return _CLIENT_CACHE[role]

    api_key, base_url, _ = _connection(role)

    if not api_key:
        raise RuntimeError(
            f"No API key for '{role}'. Set {role.upper()}_API_KEY in IterDrama/.env or as env var."
        )

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=httpx.Timeout(connect=30.0, read=300.0, write=300.0, pool=30.0),
        max_retries=0,
        **client_options(base_url),
    )
    _CLIENT_CACHE[role] = client
    return client


def get_model(role: str = "writer") -> str:
    """Return model name for *role*."""
    if role not in _ROLE_DEFAULTS:
        raise ValueError(f"Unknown role '{role}'.")

    if role in _MODEL_CACHE:
        return _MODEL_CACHE[role]

    defaults = _ROLE_DEFAULTS[role]
    model = _resolve("model", role, defaults)
    if not model:
        model = defaults["model"]
    _MODEL_CACHE[role] = model
    return model


def clear_cache() -> None:
    """Clear cached clients and .env (pick up config changes without restart)."""
    _CLIENT_CACHE.clear()
    _MODEL_CACHE.clear()
    _PROJECT_DOTENV.clear()
