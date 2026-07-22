"""Package init - corporate-network friendliness.

1. Ensure requests to the LOCAL Ollama server (localhost / 127.0.0.1) bypass any
   corporate HTTP(S) proxy. Otherwise the proxy hijacks localhost traffic and the
   Ollama client fails with a ConnectionError.
2. Route Python's HTTPS through the operating-system trust store so model/dataset
   downloads (Hugging Face, etc.) succeed behind SSL-inspection proxies. The OS
   store already trusts the corporate root CA (that's why browsers work), so this
   avoids CERTIFICATE_VERIFY_FAILED without disabling verification.

Both are no-ops when not needed.
"""

import os as _os

# 1) Make localhost bypass the corporate proxy (for local Ollama).
_local_hosts = ["localhost", "127.0.0.1", "::1"]
for _var in ("NO_PROXY", "no_proxy"):
    _existing = _os.environ.get(_var, "")
    _entries = [e.strip() for e in _existing.split(",") if e.strip()]
    for _h in _local_hosts:
        if _h not in _entries:
            _entries.append(_h)
    _os.environ[_var] = ",".join(_entries)

# 1b) OLLAMA_HOST=0.0.0.0 (a server *bind* address) is not connectable by a
# client on Windows. Rewrite it to loopback so the Python client can connect.
_oh = _os.environ.get("OLLAMA_HOST", "")
_fixed = _oh.replace("0.0.0.0", "127.0.0.1").replace("[::]", "127.0.0.1")
if _fixed.strip() in ("::", ""):
    _fixed = "127.0.0.1"
if _fixed != _oh:
    _os.environ["OLLAMA_HOST"] = _fixed

# 2) Use the OS trust store for HTTPS (fixes corporate SSL for model downloads).
try:  # pragma: no cover - environment dependent
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass
