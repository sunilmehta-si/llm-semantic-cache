"""Which requests may be cached, and the keys they are cached under.

A chat request is split in two:

- the scope: everything except the last user message. Model, system prompt, earlier turns, sampling settings,
  max_tokens, response_format, stop. Two requests can share an answer only if their scopes are identical.
- the question: the text of the last user message. Only this is compared by meaning.

So "What is the refund window?" asked under a support bot's system prompt never matches the same words asked
under a different system prompt, or after a different conversation.
"""
import hashlib
import json
import re
from dataclasses import dataclass

# Request fields that change the answer and so belong to the scope. Anything else (user, metadata, seed when
# temperature is 0) does not change a deterministic answer.
SCOPE_FIELDS = ("model", "temperature", "top_p", "max_tokens", "max_completion_tokens", "response_format",
                "stop", "presence_penalty", "frequency_penalty", "logit_bias")


@dataclass(frozen=True)
class CacheKey:
    scope: str      # hex digest of the scope
    exact: str      # hex digest of scope + normalised question
    question: str   # the last user message, as sent
    space: str = "" # where the question's vector is searched: the scope under one embedding model

    def __post_init__(self):
        if not self.space:
            object.__setattr__(self, "space", self.scope)


def bypass_reason(body: dict, max_temperature: float, headers) -> str | None:
    """Why this request must go straight to the model, or None when it may be cached."""
    cc = headers.get("cache-control", "").lower()
    if "no-cache" in cc or "no-store" in cc:
        return "no-cache-header"
    if body.get("stream"):
        return "stream"
    if body.get("tools") or body.get("functions"):
        return "tools"
    if body.get("n", 1) != 1:
        return "n"
    if float(body.get("temperature", 1.0)) > max_temperature:
        return "temperature"
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs or not isinstance(msgs[-1], dict) or msgs[-1].get("role") != "user":
        return "no-user-message"
    if not isinstance(msgs[-1].get("content"), str):
        return "non-text-content"
    return None


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def cache_key(body: dict, embed_model: str = "") -> CacheKey:
    """The keys for a cacheable request. Vectors from two embedding models cannot be compared (they differ in length,
    and even at the same length their directions mean different things), so the vector search runs in a space named
    by the scope and the embedding model: switching SEMCACHE_EMBED_MODEL starts semantic matching afresh while exact
    hits, which need no vector, carry on."""
    msgs = body["messages"]
    question = msgs[-1]["content"]
    scope = _digest({"fields": {k: body[k] for k in SCOPE_FIELDS if k in body}, "history": msgs[:-1]})
    space = _digest([scope, embed_model]) if embed_model else scope
    return CacheKey(scope=scope, exact=_digest([scope, normalise(question)]), question=question, space=space)
