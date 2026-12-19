"""Talking to a model, or not talking to one at all.

Three providers, one interface:

    offline  no model. Hypotheses come from retrieval over the corpus, ranked by
             keyword overlap with the evidence. Everything downstream is
             unchanged, so the whole investigation runs, and its conclusion is
             reproducible, with no API key and no network.
    openai   any OpenAI-compatible endpoint, which includes MIT's Parley, Groq,
             OpenRouter and a local Ollama.
    mock     scripted replies, for tests.

Offline mode is not a degraded fallback, it is the control condition. The
evaluation compares "with a model" against "without" to show what the model is
actually contributing, which is the kind of claim a demo can be challenged on.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass
class LLMReply:
    text: str
    provider: str
    tokens: int = 0
    error: str | None = None
    origin: str = "live"          # live | cache: where the text came from, for the report
    live_error: str | None = None  # why the live call failed, when a recording stood in for it

    def json(self) -> dict | list | None:
        """Parse the first JSON object or array in the reply."""
        match = re.search(r"(\{.*\}|\[.*\])", self.text, re.S)
        if not match:
            return None
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            return None


class Provider(Protocol):
    name: str

    def complete(self, prompt: str, *, system: str = "", max_tokens: int = 1200,
                 temperature: float = 0.2) -> LLMReply: ...


@dataclass
class OfflineProvider:
    """No model. Returns nothing and says so; callers fall back to retrieval."""

    name: str = "offline"

    def complete(self, prompt: str, *, system: str = "", max_tokens: int = 1200,
                 temperature: float = 0.2) -> LLMReply:
        return LLMReply("", self.name, error="offline")


@dataclass
class MockProvider:
    """Scripted replies, in order. Anything past the end returns empty."""

    replies: list[str] = field(default_factory=list)
    name: str = "mock"
    calls: list[str] = field(default_factory=list)

    def complete(self, prompt: str, *, system: str = "", max_tokens: int = 1200,
                 temperature: float = 0.2) -> LLMReply:
        self.calls.append(prompt)
        i = len(self.calls) - 1
        return LLMReply(self.replies[i] if i < len(self.replies) else "", self.name)


@dataclass
class OpenAICompatibleProvider:
    """Any endpoint that speaks /chat/completions."""

    base_url: str
    api_key: str
    model: str
    name: str = "openai-compatible"
    timeout: int = 90

    def complete(self, prompt: str, *, system: str = "", max_tokens: int = 1200,
                 temperature: float = 0.2) -> LLMReply:
        body = {
            "model": self.model,
            "messages": ([{"role": "system", "content": system}] if system else [])
                        + [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        req = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.load(resp)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            # A model that is down must not take the investigation with it.
            return LLMReply("", self.name, error=f"{type(exc).__name__}: {exc}")
        text = payload.get("choices", [{}])[0].get("message", {}).get("content", "")
        usage = payload.get("usage", {}).get("total_tokens", 0)
        return LLMReply(text or "", self.name, tokens=usage)


def _cache_key(system: str, prompt: str, max_tokens: int, temperature: float) -> str:
    import hashlib

    return hashlib.sha256(json.dumps([system, prompt, max_tokens, temperature]).encode()).hexdigest()[:32]


def _read_cached(folder: Path, key: str, name: str) -> LLMReply | None:
    path = folder / f"{key}.json"
    if not path.exists():
        return None
    stored = json.loads(path.read_text(encoding="utf-8"))
    return LLMReply(stored["text"], name, tokens=int(stored.get("tokens", 0)), origin="cache")


@dataclass
class CachingProvider:
    """Replays a stored reply when the same prompt comes again; stores new ones.

    FAULTLAB_LLM_CACHE=<folder> turns it on, and nothing else does: without it
    every call goes to the model. The key is the system prompt, the prompt and
    the sampling settings, so a demo case recorded once with a model replays
    exactly, offline. A prompt not in the cache goes to the wrapped provider
    (which, offline, returns an error, and the loop falls back).
    """

    inner: Provider
    folder: Path
    hits: int = 0

    @property
    def name(self) -> str:
        return f"cached:{self.inner.name}"

    def complete(self, prompt: str, *, system: str = "", max_tokens: int = 1200,
                 temperature: float = 0.2) -> LLMReply:
        key = _cache_key(system, prompt, max_tokens, temperature)
        stored = _read_cached(self.folder, key, self.name)
        if stored is not None:
            self.hits += 1
            return stored
        reply = self.inner.complete(prompt, system=system, max_tokens=max_tokens, temperature=temperature)
        if not reply.error and reply.text.strip():
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / f"{key}.json").write_text(
                json.dumps({"text": reply.text, "tokens": reply.tokens, "provider": self.inner.name}),
                encoding="utf-8")
        return reply


@dataclass
class ReplayOnFailureProvider:
    """Live first, with a hard time limit; a recorded reply only when the live call fails.

    The web page's Agent mode. Every call goes to the model. If it errors, comes
    back empty or takes longer than `timeout` seconds, the same prompt is looked
    up in the recordings (`demo_cache/`): a hit is returned marked
    origin="cache" with the reason the live call failed, a miss returns the
    error, and the loop hands over to the scripted investigator. It never writes
    to the recordings.
    """

    inner: Provider
    folder: Path
    timeout: float = 20.0
    hits: int = 0

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def model(self) -> str:
        return model_label(self.inner)

    def complete(self, prompt: str, *, system: str = "", max_tokens: int = 1200,
                 temperature: float = 0.2) -> LLMReply:
        import concurrent.futures as cf

        # urllib's timeout is per socket read, not per call: enforce the total here.
        pool = cf.ThreadPoolExecutor(max_workers=1)
        future = pool.submit(self.inner.complete, prompt, system=system, max_tokens=max_tokens,
                             temperature=temperature)
        try:
            reply = future.result(timeout=self.timeout)
        except cf.TimeoutError:
            reply = LLMReply("", self.name, error=f"timeout: no reply within {self.timeout:g} s")
        except Exception as exc:  # noqa: BLE001 - a failed call is a failed call, whatever raised
            reply = LLMReply("", self.name, error=f"{type(exc).__name__}: {exc}")
        finally:
            pool.shutdown(wait=False)
        if not reply.error and reply.text.strip():
            return reply
        why = reply.error or "empty reply"
        stored = _read_cached(self.folder, _cache_key(system, prompt, max_tokens, temperature), self.name)
        if stored is None:
            return reply
        self.hits += 1
        stored.live_error = why
        return stored


def case_cache(provider, case_name: str):
    """Point a recording provider at the case's own subfolder of its recordings.

    The agent's first prompt carries nothing about the case (it starts "nothing
    yet" and calls get_alarm), so every case shares that first key: in one
    folder, the last case recorded would answer every case's first call and the
    replay would drift onto that case's path. One subfolder per case keeps each
    case's recordings to itself. Does nothing to a provider without recordings.
    """
    if provider is not None and isinstance(getattr(provider, "folder", None), Path):
        provider.folder = provider.folder / case_name
    return provider


def case_name(plant: str, fault: str, run: int) -> str:
    return f"{plant}_{fault}_run{run}"


def model_label(provider) -> str:
    """The model's name for a report: LLM_MODEL for a live endpoint, else the provider's name."""
    inner = getattr(provider, "inner", None)
    if inner is not None:
        return model_label(inner)
    return str(getattr(provider, "model", "") or getattr(provider, "name", "") or "unknown")


SRC = Path(__file__).resolve().parents[2]
# .env sits at the top of the repository, beside .env.example; the code lives in src/.
ENV_FILE = SRC.parent / ".env"
ENV_KEYS = ("FAULTLAB_LLM", "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "FAULTLAB_LLM_CACHE")


def load_env_file(path: Path = ENV_FILE) -> None:
    """Fill the model settings from a .env file, if there is one.

    Only the keys in ENV_KEYS are read, a value already set in the shell wins,
    and nothing is printed: the file holds an API key. FAULTLAB_NO_DOTENV=1
    turns this off (the tests set it, so they never reach a real model).
    """
    if os.environ.get("FAULTLAB_NO_DOTENV") or not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().partition("=")
        key = key.removeprefix("export ").strip()
        if not sep or key not in ENV_KEYS or key in os.environ:
            continue
        value = value.split(" #", 1)[0].strip().strip('"').strip("'")
        if value:
            os.environ[key] = value


def make_provider(kind: str | None = None) -> Provider:
    """Build a provider from the environment (and .env, see `load_env_file`).

    FAULTLAB_LLM = offline | openai
    LLM_BASE_URL, LLM_API_KEY, LLM_MODEL for the openai lane.
    """
    load_env_file()
    provider = _base_provider(kind)
    cache = os.environ.get("FAULTLAB_LLM_CACHE", "").strip()
    if not cache:
        return provider
    # Relative to src/, where demo_cache/ lives, so it is found from any working folder.
    folder = Path(cache) if Path(cache).is_absolute() else SRC / cache
    return CachingProvider(provider, folder)


def _base_provider(kind: str | None) -> Provider:
    kind = (kind or os.environ.get("FAULTLAB_LLM") or "").strip().lower()
    base = os.environ.get("LLM_BASE_URL", "").strip()
    key = os.environ.get("LLM_API_KEY", "").strip()
    model = os.environ.get("LLM_MODEL", "").strip()

    if kind in {"offline", "none", ""} and not (base and key):
        return OfflineProvider()
    if kind in {"offline", "none"}:
        return OfflineProvider()
    if not (base and key and model):
        return OfflineProvider()
    return OpenAICompatibleProvider(base_url=base, api_key=key, model=model)
