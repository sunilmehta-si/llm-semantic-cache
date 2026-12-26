"""Which requests may be cached, and the keys they are cached under.

A chat request is split in two:

- the scope: everything except the text of the last user message. Model, system prompt, earlier turns, sampling
  settings, max_tokens, response_format, stop, and any server-specific field. Only fields known not to change the answer
  (IGNORED_FIELDS) are left out. Two requests can share an answer only if their scopes are identical.
- the question: the text of the last user message. Only this is compared by meaning.

So "What is the refund window?" asked under a support bot's system prompt never matches the same words asked
under a different system prompt, or after a different conversation.
"""
import hashlib
import json
import math
import re
from dataclasses import dataclass

# Request fields that do not change the answer, so two requests differing only in them may share one. Every other
# field is part of the scope: a list of the fields that matter would miss the ones servers add (vLLM's top_k,
# min_p, repetition_penalty, chat_template_kwargs that turn thinking on, structured_outputs; OpenAI's
# reasoning_effort, logprobs), and two requests that differ in one of those would be served the same answer.
IGNORED_FIELDS = frozenset({
    "messages",            # split into history (scope) and question
    "stream", "stream_options",
    "user", "metadata", "store", "service_tier", "safety_identifier", "prompt_cache_key", "prompt_cache_retention",
    "n",                   # anything but 1 is a bypass, so what is left means one answer
})


@dataclass(frozen=True)
class CacheKey:
    scope: str      # hex digest of the scope
    exact: str      # hex digest of scope + normalised question
    question: str   # the last user message, as sent
    space: str = "" # where the question's vector is searched: the scope under one embedding model
    model: str = ""      # the request's model, kept with the answer so an operator can remove a model's answers
    partition: str = ""  # the tenant, kept with the answer so a tenant's answers can be removed

    def __post_init__(self):
        if not self.space:
            object.__setattr__(self, "space", self.scope)


def _not_json(name: str):
    """NaN, Infinity and -Infinity: Python's JSON reader takes them, JSON does not, and httpx refuses to send them on,
    so a body holding one was a 500 when it was forwarded to the model."""
    raise ValueError(f"{name} is not JSON")


def writable(doc):
    """Raise when a document Python's JSON reader took cannot be written again: 1e999, read as infinity, or half of a
    surrogate pair (an emoji cut in two). Such a request cannot be sent to the model, nor such an answer to a
    client."""
    json.dumps(doc, ensure_ascii=False, allow_nan=False).encode()


def read_json(raw: bytes):
    """A request body as the chat endpoint and /admin/lookup both read it. ValueError or RecursionError when it is not
    JSON that can be sent on."""
    body = json.loads(raw, parse_constant=_not_json)
    writable(body)
    return body


def cache_control(headers) -> str:
    """The request's Cache-Control in lower case, its lines joined when it was sent on several (RFC 9110 5.3): a
    proxy that adds a line of its own must not hide the client's no-cache."""
    if hasattr(headers, "getlist"):
        return ",".join(headers.getlist("cache-control")).lower()
    return headers.get("cache-control", "").lower()


def bypass_reason(body: dict, max_temperature: float, headers) -> str | None:
    """Why this request must go straight to the model, or None when it may be cached."""
    cc = cache_control(headers)
    if "no-cache" in cc or "no-store" in cc:
        return "no-cache-header"
    if body.get("tools") or body.get("functions"):
        return "tools"
    if body.get("n") not in (None, 1):   # null is OpenAI's default of one answer
        return "n"
    temperature = _temperature(body.get("temperature"))
    if temperature is None:
        return "invalid-temperature"    # the model will refuse it; caching would hide that
    if temperature > max_temperature:
        return "temperature"
    if not isinstance(body.get("stream_options"), dict | None):
        return "invalid-stream-options"
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs or not isinstance(msgs[-1], dict) or msgs[-1].get("role") != "user":
        return "no-user-message"
    if text_of(msgs[-1].get("content")) is None:
        return "non-text-content"
    return None


def _temperature(value) -> float | None:
    """The request's temperature: null or absent is OpenAI's default of 1. None when it is not a finite number: float()
    raised on a string or null, and on a whole number of 400 digits, and the request got a 500."""
    if value is None:
        return 1.0
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def text_of(content) -> str | None:
    """The text of a message's content: a string, or a list of parts that are all text (how the OpenAI SDKs and
    LangChain send it), joined by newlines. None when a part is an image, audio or file: those are not compared."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list) or not content:
        return None
    texts = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str):
            return None
        texts.append(part["text"])
    return "\n".join(texts)


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def cache_key(body: dict, embed_model: str = "", partition: str = "") -> CacheKey:
    """The keys for a cacheable request. Vectors from two embedding models cannot be compared (they differ in length,
    and even at the same length their directions mean different things), so the vector search runs in a space named
    by the scope and the embedding model: switching SEMCACHE_EMBED_MODEL starts semantic matching afresh while exact
    hits, which need no vector, carry on."""
    msgs = body["messages"]
    question = text_of(msgs[-1]["content"])
    # A whole number is one setting however it is written: Python clients send temperature 0.0 and top_p 1.0 where
    # JavaScript ones send 0 and 1, and the digest of the text kept the two from ever sharing an answer.
    fields = {k: int(v) if isinstance(v, float) and v.is_integer() else v
              for k, v in body.items() if k not in IGNORED_FIELDS}
    if fields.get("temperature") == 0:
        fields.pop("seed", None)   # greedy decoding does not sample, so the seed cannot change the answer
    scope = {"fields": fields, "history": msgs[:-1]}
    asker = {k: v for k, v in msgs[-1].items() if k not in ("role", "content") and v is not None}
    if asker:
        scope["question_fields"] = asker   # the asker's name, or whatever else a server reads beside the text
    if partition:
        scope["partition"] = partition   # a tenant's answers are only ever served to that tenant
    scope = _digest(scope)
    space = _digest([scope, embed_model]) if embed_model else scope
    model = body.get("model") if isinstance(body.get("model"), str) else ""
    return CacheKey(scope=scope, exact=_digest([scope, normalise(question)]), question=question, space=space,
                    model=model, partition=partition)
