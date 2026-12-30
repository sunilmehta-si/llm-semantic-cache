"""Server-sent events for chat completions: replaying a stored answer as a stream, and assembling a streamed answer
into one completion so it can be stored.

The stream format is OpenAI's, which vLLM, SGLang, Ollama and llm-d all speak: `data: {chat.completion.chunk}`
events, the first carrying the role, then the content in pieces, then one with the finish_reason, then (when the
request set stream_options.include_usage) one with no choices and the usage, then `data: [DONE]`.
"""
import json
import re


def event(obj) -> bytes:
    return b"data: " + json.dumps(obj, separators=(",", ":")).encode() + b"\n\n"


DONE = b"data: [DONE]\n\n"

# Pieces of about a word, so a replayed answer arrives the way a generated one does and a client that renders
# tokens as they come shows text, not one block.
_PIECE = re.compile(r"\S+\s*|\s+")


def replay(doc: dict, include_usage: bool = False) -> list[bytes]:
    """A stored chat.completion as the events a streaming request expects."""
    base = {"id": doc.get("id", "chatcmpl-semcache"), "object": "chat.completion.chunk",
            "created": doc.get("created", 0), "model": doc.get("model", "")}
    out = []
    for c in doc.get("choices", []):
        i = c.get("index", 0)
        msg = c.get("message") or {}
        out.append(event({**base, "choices": [{"index": i, "delta": {"role": msg.get("role", "assistant"),
                                                                       "content": ""}, "finish_reason": None}]}))
        for k, v in msg.items():         # reasoning_content, refusal, annotations: not only the text
            if v and k not in ("role", "content", "tool_calls"):
                out.append(event({**base, "choices": [{"index": i, "delta": {k: v}, "finish_reason": None}]}))
        text = msg.get("content") or ""
        for piece in _PIECE.findall(text) if isinstance(text, str) else [text]:
            out.append(event({**base, "choices": [{"index": i, "delta": {"content": piece},
                                                   "finish_reason": None}]}))
        end = {"index": i, "delta": {}, "finish_reason": c.get("finish_reason")}
        if c.get("logprobs"):            # all of them at once: the pieces above are words, not the model's tokens
            end["logprobs"] = c["logprobs"]
        out.append(event({**base, "choices": [end]}))
    if include_usage and doc.get("usage"):
        out.append(event({**base, "choices": [], "usage": doc["usage"]}))
    out.append(DONE)
    return out


class Assembler:
    """Reads a chat completion stream, as it passes through, into the chat.completion it amounts to.

    complete() is the stored form: None unless the stream ended with [DONE], so a stream cut off by the model or
    the network is never stored as if it were the whole answer.
    """

    def __init__(self):
        self.buf = b""
        self.done = False
        self.bad = False
        self.head: dict = {}
        self.choices: dict[int, dict] = {}
        self.usage = None

    def feed(self, data: bytes):
        # Line endings may be CRLF; the whole unread buffer is normalised, so a CR and its LF split across two
        # reads still meet.
        self.buf = (self.buf + data).replace(b"\r\n", b"\n")
        while b"\n\n" in self.buf:
            raw, self.buf = self.buf.split(b"\n\n", 1)
            self._event(raw)

    def _event(self, raw: bytes):
        data = b"\n".join(line[5:].lstrip() for line in raw.split(b"\n") if line.startswith(b"data:"))
        if not data:
            return                       # a comment or keep-alive
        if data == b"[DONE]":
            self.done = True
            return
        try:
            chunk = json.loads(data)
        except ValueError:
            self.bad = True
            return
        if not isinstance(chunk, dict):
            self.bad = True
            return
        for k in ("id", "created", "model", "system_fingerprint"):
            if k in chunk and k not in self.head:
                self.head[k] = chunk[k]
        if chunk.get("usage"):
            self.usage = chunk["usage"]
        choices = chunk.get("choices") or []
        if not isinstance(choices, list) or not all(self._choice(c) for c in choices):
            self.bad = True              # not a shape this can put together: passed on, never stored

    def _choice(self, c) -> bool:
        """Add one choice of a chunk to its slot. False when it is not of the shape OpenAI streams: raising here would
        cut off a stream the client may well understand."""
        if not isinstance(c, dict) or not isinstance(c.get("index", 0), int):
            return False
        slot = self.choices.setdefault(c.get("index", 0), {"role": "assistant", "content": [],
                                                           "finish_reason": None, "tool_calls": False,
                                                           "extra": {}, "logprobs": {}})
        delta = c.get("delta") or {}
        if not isinstance(delta, dict):
            return False
        if delta.get("role"):
            slot["role"] = delta["role"]
        if delta.get("content"):
            if not isinstance(delta["content"], str):
                return False
            slot["content"].append(delta["content"])
        if delta.get("tool_calls") or delta.get("function_call"):
            slot["tool_calls"] = True
        for k, v in delta.items():       # reasoning_content, refusal: streamed in pieces beside the content
            if not v or k in ("role", "content", "tool_calls", "function_call"):
                continue
            pieces = slot["extra"].setdefault(k, [])
            if not isinstance(v, str | list) or (pieces and type(v) is not type(pieces[0])):
                return False             # audio, say: how its pieces add up is not known here
            pieces.append(v)
        logprobs = c.get("logprobs") or {}
        if not isinstance(logprobs, dict) or not all(v is None or isinstance(v, list) for v in logprobs.values()):
            return False
        for k, v in logprobs.items():
            if slot["logprobs"].get(k) is None:
                slot["logprobs"][k] = None if v is None else list(v)
            elif v:
                slot["logprobs"][k] += v
        if c.get("finish_reason"):
            slot["finish_reason"] = c["finish_reason"]
        return True

    def completion(self) -> dict:
        doc = {**self.head, "object": "chat.completion", "choices": []}
        for i in sorted(self.choices):
            slot = self.choices[i]
            msg = {"role": slot["role"], "content": "".join(slot["content"])}
            for k, pieces in slot["extra"].items():
                msg[k] = "".join(pieces) if isinstance(pieces[0], str) else [x for p in pieces for x in p]
            if slot["tool_calls"]:
                msg["tool_calls"] = [{"streamed": True}]   # marks it unstorable; the calls themselves are not kept
            choice = {"index": i, "message": msg, "finish_reason": slot["finish_reason"]}
            if slot["logprobs"]:
                choice["logprobs"] = slot["logprobs"]
            doc["choices"].append(choice)
        if self.usage:
            doc["usage"] = self.usage
        return doc

    def complete(self) -> dict | None:
        if not self.done and b"".join(self.buf.split()) == b"data:[DONE]":
            self.done = True             # the last event, with no blank line after it: clients read it as the end too
        if not self.done or self.bad or not self.choices:
            return None
        return self.completion()


class DropUsage:
    """Removes the usage-only event from a stream the client did not ask usage of.

    semcache asks the model for usage on every streamed miss, so a stored answer records the tokens it saves; a
    client that did not set stream_options.include_usage must still get the stream it asked for. Events are passed
    on whole, as soon as each one is complete."""

    def __init__(self):
        self.buf = b""

    def feed(self, data: bytes) -> bytes:
        self.buf += data
        out = []
        while True:
            i, n = _boundary(self.buf)
            if i < 0:
                break
            ev, self.buf = self.buf[:i + n], self.buf[i + n:]
            if not _usage_only(ev):
                out.append(ev)
        return b"".join(out)

    def flush(self) -> bytes:
        rest, self.buf = self.buf, b""
        return rest


def _boundary(buf: bytes) -> tuple[int, int]:
    found = [(buf.find(sep), len(sep)) for sep in (b"\r\n\r\n", b"\n\n")]
    found = [f for f in found if f[0] >= 0]
    return min(found) if found else (-1, 0)


def _usage_only(ev: bytes) -> bool:
    data = b"".join(line[5:].strip() for line in ev.splitlines() if line.startswith(b"data:"))
    if not data.startswith(b"{") or b'"usage"' not in data:
        return False
    try:
        chunk = json.loads(data)
    except ValueError:
        return False
    return isinstance(chunk, dict) and not chunk.get("choices") and bool(chunk.get("usage"))
