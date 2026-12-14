"""A stand-in model and embedding server for the end-to-end test: Python's standard library only, so it runs in
the plain python image with nothing installed.

  POST /v1/chat/completions   answers "Answer to: <question>", plain or streamed (OpenAI chunk events)
  POST /v1/embeddings         a bag of words: each word (lower-case, punctuation dropped) hashed into one of 256
                              dimensions, so two questions with the same words have cosine 1 and the vector does
                              not depend on case, punctuation or word order
  GET  /calls                 how many chat and embedding calls it has answered
"""
import json
import math
import re
import sys
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CALLS = {"chat": 0, "embed": 0}


def embedding(text: str) -> list[float]:
    v = [0.0] * 256
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        v[zlib.crc32(w.encode()) % 256] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def completion(body: dict) -> dict:
    question = body["messages"][-1]["content"]
    if isinstance(question, list):
        question = "\n".join(p.get("text", "") for p in question)
    answer = f"Answer to: {question}"
    return {"id": f"chatcmpl-stub-{CALLS['chat']}", "object": "chat.completion", "created": 0,
            "model": body.get("model", "stub"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": len(answer.split()),
                      "total_tokens": 10 + len(answer.split())}}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _json(self, status: int, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/calls":
            return self._json(200, CALLS)
        if self.path == "/health":
            return self._json(200, {"status": "ok"})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
        if self.path == "/v1/embeddings":
            CALLS["embed"] += 1
            return self._json(200, {"data": [{"index": 0, "embedding": embedding(body["input"])}]})
        if self.path != "/v1/chat/completions":
            return self._json(404, {"error": "not found"})
        CALLS["chat"] += 1
        doc = completion(body)
        if not body.get("stream"):
            return self._json(200, doc)
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()
        head = {k: doc[k] for k in ("id", "created", "model")} | {"object": "chat.completion.chunk"}
        msg = doc["choices"][0]["message"]["content"]
        events = [{"role": "assistant", "content": ""}] + [{"content": w} for w in re.findall(r"\S+\s*", msg)]
        out = [{**head, "choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in events]
        out.append({**head, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        if (body.get("stream_options") or {}).get("include_usage"):
            out.append({**head, "choices": [], "usage": doc["usage"]})
        for e in out:
            self._chunk(b"data: " + json.dumps(e).encode() + b"\n\n")
        self._chunk(b"data: [DONE]\n\n")
        self._chunk(b"")

    def _chunk(self, data: bytes):
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
