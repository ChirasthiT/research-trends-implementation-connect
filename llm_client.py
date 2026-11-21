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


class LLM:
    def __init__(self, provider="mock", model=None, api_key=None, base_url=None, use_cache=True):
        self.provider, self.use_cache, self.log = provider, use_cache, []
        if provider == "mock":
            self.model, self.client = "mock", None
            return
        url, key_env, default_model = PROVIDERS[provider]
        self.model = model or default_model
        key = api_key or (os.getenv(key_env) if key_env else "ollama")
        if not key:
            raise SystemExit(f"Set {key_env} (a free key from the provider), or use --provider ollama")
        from openai import OpenAI
        # max_retries: the client waits and retries by itself on rate limits (HTTP 429)
        self.client = OpenAI(base_url=base_url or url, api_key=key, max_retries=8, timeout=600)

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
            return entry["reply"]
        t0 = time.time()
        if self.provider == "mock":
            reply = mock_reply(user, seed)
        else:
            reply = self.client.chat.completions.create(
                model=self.model, temperature=temperature,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
            ).choices[0].message.content or ""
        entry = {"model": self.model, "temperature": temperature, "system": system,
                 "user": user, "reply": reply, "seconds": round(time.time() - t0, 2)}
        if self.use_cache and self.provider != "mock":
            os.makedirs(CACHE_DIR, exist_ok=True)
            with open(path, "w") as f:
                json.dump(entry, f)
        self.log.append({**entry, "cached": False})
        return reply


def mock_reply(user, seed):
    """Fake LLM: reads the allowed values and current designs from the official user message
    and answers in the official format with random edits. It has NO intelligence."""
    rng = random.Random(hash((user[-300:], seed)) & 0xFFFFFFFF)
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
