"""Gemini or Groq over plain REST. Works with either key; returns None if neither works."""
import os, functools, requests

def _load_env():
    if os.path.exists(".env"):
        for line in open(".env", encoding="utf-8"):
            k, sep, v = line.strip().partition("=")
            if sep and v and not k.startswith("#"):
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))
_load_env()

GEMINI = "https://generativelanguage.googleapis.com/v1beta"
GROQ = "https://api.groq.com/openai/v1"
last_error = ""

def providers():
    have = [p for p in ("gemini", "groq") if os.getenv(p.upper() + "_API_KEY")]
    pref = os.getenv("LLM_PROVIDER", "").lower()
    return sorted(have, key=lambda p: p != pref)

def _headers(p):
    key = os.environ[p.upper() + "_API_KEY"]
    return {"x-goog-api-key": key} if p == "gemini" else {"Authorization": f"Bearer {key}"}

@functools.lru_cache
def _models(p):
    """Ask the API which models exist, so a retired model name does not break the app."""
    r = requests.get((GEMINI if p == "gemini" else GROQ) + "/models", headers=_headers(p), timeout=20)
    r.raise_for_status()
    if p == "gemini":
        names = [m["name"].split("/")[-1] for m in r.json()["models"]
                 if "generateContent" in m.get("supportedGenerationMethods", [])]
        want = ["gemini-flash-lite-latest", "gemini-flash-latest"]
        rest = sorted((n for n in names if "flash" in n and not any(
            x in n for x in ("image", "tts", "audio", "live"))), reverse=True)
    else:
        names = [m["id"] for m in r.json()["data"]]
        want = ["llama-3.3-70b-versatile", "openai/gpt-oss-20b", "openai/gpt-oss-120b"]
        rest = [n for n in names if not any(x in n for x in ("whisper", "guard", "tts", "orpheus"))]
    found = [m for m in want if m in names] + [m for m in rest if m not in want]
    if os.getenv("LLM_MODEL") and os.getenv("LLM_MODEL") in names:
        found.insert(0, os.getenv("LLM_MODEL"))
    return tuple(found[:3])

def _call(p, model, prompt):
    if p == "gemini":
        r = requests.post(f"{GEMINI}/models/{model}:generateContent", headers=_headers(p), timeout=60,
                          json={"contents": [{"parts": [{"text": prompt}]}]})
        r.raise_for_status()
        return "".join(x.get("text", "") for x in r.json()["candidates"][0]["content"]["parts"])
    r = requests.post(GROQ + "/chat/completions", headers=_headers(p), timeout=60,
                      json={"model": model, "temperature": 0.2,
                            "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

@functools.lru_cache(maxsize=256)          # same question = no second API call
def _cached(prompt):
    errors = []
    for p in providers():                  # if one provider fails, try the other
        try:
            for model in _models(p):
                try:
                    text = _call(p, model, prompt).strip()
                    if text:
                        return text, f"{p}:{model}"
                except Exception as e:
                    errors.append(f"{p}:{model}: {type(e).__name__} {str(e)[:120]}")
        except Exception as e:
            errors.append(f"{p}: {type(e).__name__} {str(e)[:120]}")
    raise RuntimeError("; ".join(errors) or "no API key set")

def ask(prompt):
    """Return (text, model) or (None, None)."""
    global last_error
    try:
        last_error = ""
        return _cached(prompt)
    except RuntimeError as e:
        last_error = str(e)
        return None, None
