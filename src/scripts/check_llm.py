"""Is a model connected? Says yes or no, and never prints a setting.

    python scripts/check_llm.py

Reads FAULTLAB_LLM, LLM_BASE_URL, LLM_API_KEY and LLM_MODEL from the shell or
from .env (see .env.example), sends one tiny request, and reports whether it
came back. The values themselves are never printed: .env holds an API key.
Exit code 0 when connected.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from faultlab.llm.provider import make_provider  # noqa: E402


def main() -> int:
    provider = make_provider()
    if getattr(provider, "inner", provider).name == "offline":
        missing = [k for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL") if not os.environ.get(k)]
        mode = os.environ.get("FAULTLAB_LLM", "").strip().lower() or "unset"
        print(f"not connected: FAULTLAB_LLM is {mode!r}"
              + (f"; missing {', '.join(missing)}" if missing else ""))
        return 1
    reply = provider.complete("Reply with the single word OK.", max_tokens=5, temperature=0.0)
    if reply.error or not reply.text.strip():
        # Only the kind of failure: the message itself can contain the endpoint.
        kind = (reply.error or "empty reply").split(":", 1)[0]
        print(f"configured, but the test request failed ({kind})")
        return 1
    print(f"connected: the model replied ({reply.tokens} tokens)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
