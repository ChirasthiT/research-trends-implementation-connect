"""
NEW CODE (not from the paper): sends the official prompts to a FREE LLM.

The official code used LangChain 0.1 (ChatOpenAI + LLMChain) with a paid OpenAI key. Here the
same two messages (system = official prompt, user = official template) go through the
`openai` client, which works with any OpenAI-compatible provider:

    --provider ollama      local, free, offline     (install Ollama, then: ollama pull qwen2.5:7b)
    --provider groq        free tier, fast          (GROQ_API_KEY)
    --provider gemini      free tier                (GEMINI_API_KEY)
    --provider cerebras    free tier                (CEREBRAS_API_KEY)
    --provider openrouter  free models              (OPENROUTER_API_KEY)
    --provider openai      paid                     (OPENAI_API_KEY)
    --provider mock        no LLM: random answers in the right format, to test the pipeline

Model names change over time: pass --model if a default is no longer offered.
Replies are cached on disk, so re-running the same experiment costs no new calls.
"""

import ast
import hashlib
import json
import os
import random
import re
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, "cache")

PROVIDERS = {  # base URL, environment variable with the key, default model
    "ollama":     ("http://localhost:11434/v1", None, "qwen2.5:7b"),
    "groq":       ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "gemini":     ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemini-2.5-flash"),
    "cerebras":   ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY", "llama-3.3-70b"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "meta-llama/llama-3.3-70b-instruct:free"),
    "openai":     (None, "OPENAI_API_KEY", "gpt-4o-mini"),
}


class ApiStop(Exception):
    """[NEW INFRASTRUCTURE] The experiment must stop safely (quota, rate limit, API error or the
    configured request limit). Completed work is saved by the caller and the run can be resumed."""


class LLM:
    def __init__(self, provider="mock", model=None, api_key=None, base_url=None, use_cache=True,
                 max_api_requests=None, max_retries=5, min_interval=0.0, quota_waits=3):
        self.provider, self.use_cache, self.log = provider, use_cache, []
        # [NEW INFRASTRUCTURE] pacing for free tiers. Neither setting changes any prompt, reply or
        # result: they only decide WHEN a request is sent.
        self.min_interval = float(min_interval)         # seconds between two uncached requests
        self.quota_waits = int(quota_waits)             # waits allowed on a PER-MINUTE quota error
        self._last_request = 0.0
        # [NEW INFRASTRUCTURE] logical calls (every chat() call, including cache hits) are
        # different from ACTUAL uncached API requests, which are what the free tier limits.
        self.max_api_requests = max_api_requests        # None = no limit; 0 = replay the cache only
        self.api_requests = 0                           # uncached requests sent so far
        self.cache_hits = 0
        if provider == "mock":
            self.model, self.client = "mock", None
            return
        url, key_env, default_model = PROVIDERS[provider]
        self.model = model or default_model
        key = api_key or (os.getenv(key_env) if key_env else "ollama")
        if not key:
            raise SystemExit(f"Set {key_env} (a free key from the provider), or use --provider ollama")
        from openai import OpenAI
        # max_retries: the client waits and retries by itself on rate limits (HTTP 429), but only
        # a bounded number of times (default 5, was 8). After that the run stops safely (ApiStop).
        self.client = OpenAI(base_url=base_url or url, api_key=key, max_retries=max_retries, timeout=600)

    @property
    def name(self):
        return "mock (no LLM)" if self.provider == "mock" else f"{self.model} ({self.provider})"

    def chat(self, system, user, temperature, seed=0):
        """One call: system message + user message -> reply text."""
        key = hashlib.sha256(json.dumps([self.provider, self.model, round(temperature, 2), seed,
                                         system, user]).encode()).hexdigest()[:24]
        path = os.path.join(CACHE_DIR, key + ".json")
        if self.use_cache and os.path.exists(path):
            with open(path) as f:
                entry = json.load(f)
            self.log.append({**entry, "cached": True})
            self.cache_hits += 1
            return entry["reply"]
        t0 = time.time()
        if self.provider == "mock":
            reply = mock_reply(user, seed)
        else:
            # [NEW INFRASTRUCTURE] never send more real requests than the configured limit
            if self.max_api_requests is not None and self.api_requests >= self.max_api_requests:
                raise ApiStop(f"configured limit of {self.max_api_requests} uncached API requests reached")
            self.api_requests += 1
            reply = self._send(system, user, temperature)
        entry = {"model": self.model, "temperature": temperature, "system": system,
                 "user": user, "reply": reply, "seconds": round(time.time() - t0, 2)}
        if self.use_cache and self.provider != "mock":
            os.makedirs(CACHE_DIR, exist_ok=True)
            with open(path, "w") as f:
                json.dump(entry, f)
        self.log.append({**entry, "cached": False})
        return reply

    def _send(self, system, user, temperature):
        """One real request, with pacing and with waiting on per-minute quota errors.
        A daily quota error (or anything else) stops the experiment safely (ApiStop)."""
        waits = 0
        while True:
            pause = self.min_interval - (time.time() - self._last_request)
            if pause > 0:
                time.sleep(pause)
            self._last_request = time.time()
            try:
                return self.client.chat.completions.create(
                    model=self.model, temperature=temperature,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}],
                ).choices[0].message.content or ""
            except Exception as error:      # rate limit / quota / network / server error
                text = str(error)
                kind, delay = quota_kind(text)
                if kind == "per-minute" and waits < self.quota_waits:
                    waits += 1
                    print(f"    per-minute quota hit ({quota_summary(text)}); waiting {delay:.0f} s "
                          f"then retrying ({waits}/{self.quota_waits})", flush=True)
                    time.sleep(delay)
                    continue
                raise ApiStop(f"{type(error).__name__} from {self.provider}/{self.model} "
                              f"[{kind} limit] {quota_summary(text)}") from error


def quota_kind(text):
    """[NEW INFRASTRUCTURE] Read a provider's 429 text: is it a daily or a per-minute quota, and
    how long does the provider ask us to wait? Gemini names the quota (e.g. "...PerDay..." or
    "...PerMinute...") and says "Please retry in 23.4s"; Groq says "try again in 1m2.5s"."""
    if "429" not in text and "rate" not in text.lower() and "quota" not in text.lower():
        return "other", 0.0
    m = re.search(r"retry in ([\d.]+)\s*s", text, re.I) or re.search(r"retryDelay'?: '?(\d+)s", text)
    delay = float(m.group(1)) if m else 60.0
    g = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", text, re.I)
    if g:
        delay = 60 * float(g.group(1) or 0) + float(g.group(2))
    if re.search(r"per ?day|perday|requests per day|\bRPD\b|tokens per day|\bTPD\b", text, re.I):
        return "daily", delay
    if re.search(r"per ?minute|perminute|\bRPM\b|\bTPM\b", text, re.I) or m or g:
        return "per-minute", min(delay + 2, 120.0)
    return "unknown", delay


def quota_summary(text):
    """The useful part of a quota error: which metric, which limit, how long to wait."""
    parts = re.findall(r"Quota exceeded for metric:[^,\n]*,\s*limit:\s*\d+", text)
    parts += re.findall(r"quotaId'?:\s*'?([A-Za-z\-]+)", text)
    parts += re.findall(r"(?:Please retry in|try again in) [\dm.]+s", text, re.I)
    parts += re.findall(r"Limit \d+, Used \d+, Requested \d+", text)
    seen = []
    for p in parts:
        if p not in seen:
            seen.append(p)
    return "; ".join(seen)[:800] if seen else text[:800]


def mock_reply(user, seed):
    """Fake LLM: reads the allowed values and current designs from the official user message
    and answers in the official format with random edits. It has NO intelligence."""
    # [FIX] Python's hash() of a string changes between processes; SHA-256 does not.
    digest = hashlib.sha256(f"{user[-300:]}|{seed}".encode()).hexdigest()
    rng = random.Random(int(digest[:8], 16))
    field = lambda name: re.search(rf"{name}: (.*)", user).group(1).strip()
    allowed = ast.literal_eval(field("pragmas_possible_value"))
    population = ast.literal_eval(field("current_population"))
    n = int(field("result_number"))
    lines = []
    for i in range(n):
        d = dict(rng.choice(population)) if population else {k: rng.choice(v) for k, v in allowed.items()}
        for k in rng.sample(list(allowed), min(2, len(allowed))):
            d[k] = rng.choice(allowed[k])
        if rng.random() < 0.05:          # like real LLMs, sometimes break the rules
            d[next(iter(allowed))] = 999
        lines.append(f"{i + 1}.<start>{d}<end>")
    return "\n".join(lines)
