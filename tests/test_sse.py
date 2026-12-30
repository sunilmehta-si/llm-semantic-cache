import json

import pytest

from semcache.sse import DONE, Assembler, replay
from tests.conftest import completion


def chunks(events):
    return [json.loads(e[6:]) for e in events if e != DONE]


def test_replay_streams_a_stored_answer_in_openai_chunks():
    ev = replay(completion("It is 30 days."))
    assert ev[-1] == DONE
    cs = chunks(ev)
    assert all(c["object"] == "chat.completion.chunk" and c["id"] == "chatcmpl-1" for c in cs)
    assert cs[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in cs) == "It is 30 days."
    assert [c["choices"][0]["delta"]["content"] for c in cs[1:-1]] == ["It ", "is ", "30 ", "days."]
    assert cs[-1]["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "stop"}
    assert not any("usage" in c for c in cs)


def test_replay_ends_with_usage_when_asked():
    cs = chunks(replay(completion(completion_tokens=7), include_usage=True))
    assert cs[-1]["choices"] == [] and cs[-1]["usage"]["completion_tokens"] == 7


@pytest.mark.parametrize("split", [1, 7, 64, 10_000])
def test_assembling_a_replay_gives_back_the_answer_however_the_bytes_arrive(split):
    doc = completion("Line one.\n\nLine two, with  two spaces.")
    raw = b"".join(replay(doc, include_usage=True))
    a = Assembler()
    for i in range(0, len(raw), split):
        a.feed(raw[i:i + split])
    got = a.complete()
    assert got["choices"][0]["message"]["content"] == doc["choices"][0]["message"]["content"]
    assert got["choices"][0]["finish_reason"] == "stop"
    assert got["usage"] == doc["usage"] and got["id"] == doc["id"] and got["model"] == doc["model"]


def test_crlf_events_and_keep_alive_comments():
    a = Assembler()
    a.feed(b": keep-alive\r\n\r\n")
    a.feed(b'data: {"id":"x","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}\r\n\r\n')
    a.feed(b"data: [DONE]\r\n\r\n")
    assert a.complete()["choices"][0]["message"]["content"] == "hi"


def test_a_stream_without_done_is_not_complete():
    raw = b"".join(replay(completion()))
    a = Assembler()
    a.feed(raw[: -len(DONE)])
    assert a.complete() is None
    assert a.completion()["choices"][0]["message"]["content"] == "It is 30 days."


@pytest.mark.parametrize("end", [b"data: [DONE]", b"data: [DONE]\n", b"data:[DONE]\r\n"])
def test_a_done_with_no_blank_line_after_it_ends_the_stream(end):
    """Clients read [DONE] line by line and take such a stream as whole; its answer was never stored."""
    a = Assembler()
    a.feed(b"".join(replay(completion()))[: -len(DONE)] + end)
    assert a.complete()["choices"][0]["message"]["content"] == "It is 30 days."


def test_an_event_cut_off_at_the_end_is_not_a_done():
    a = Assembler()
    a.feed(b"".join(replay(completion()))[: -len(DONE)] + b"data: [DON")
    assert a.complete() is None


def test_a_garbled_event_spoils_the_stream():
    a = Assembler()
    a.feed(b"data: {not json\n\n" + DONE)
    assert a.complete() is None


def test_a_streamed_tool_call_is_marked():
    a = Assembler()
    a.feed(b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"f"}}]},'
           b'"finish_reason":"tool_calls"}]}\n\n' + DONE)
    msg = a.complete()["choices"][0]["message"]
    assert msg["tool_calls"]


def test_a_crlf_split_across_two_reads():
    a = Assembler()
    a.feed(b'data: {"choices":[{"index":0,"delta":{"content":"x"},"finish_reason":"stop"}]}\r')
    a.feed(b"\n\r")
    a.feed(b"\ndata: [DONE]\r\n\r\n")
    assert a.complete()["choices"][0]["message"]["content"] == "x"


def sse(*choices) -> bytes:
    return b"".join(b"data: " + json.dumps({"id": "c", "model": "m", "choices": [{"index": 0, **c}]}).encode()
                    + b"\n\n" for c in choices) + DONE


def test_reasoning_and_refusals_survive_a_stream_and_a_replay():
    """vLLM streams a reasoning model's thinking as reasoning_content, OpenAI a refusal as refusal. The stored answer
    had neither, so a refusal was served from the cache as an empty answer."""
    a = Assembler()
    a.feed(sse({"delta": {"role": "assistant", "content": "", "reasoning_content": None}},
               {"delta": {"reasoning_content": "Policy says "}}, {"delta": {"reasoning_content": "30."}},
               {"delta": {"content": "30 days."}}, {"delta": {}, "finish_reason": "stop"}))
    msg = a.complete()["choices"][0]["message"]
    assert msg == {"role": "assistant", "content": "30 days.", "reasoning_content": "Policy says 30."}

    doc = completion(None)
    doc["choices"][0]["message"] |= {"refusal": "I can't help with that.", "annotations": [], "audio": None}
    b = Assembler()
    b.feed(b"".join(replay(doc)))
    assert b.complete()["choices"][0]["message"]["refusal"] == "I can't help with that."


def test_an_answer_with_a_field_that_cannot_be_put_together_is_not_complete():
    a = Assembler()
    a.feed(sse({"delta": {"content": "30 days."}}, {"delta": {"audio": {"data": "UklG"}}},
               {"delta": {}, "finish_reason": "stop"}))
    assert a.complete() is None


def test_content_in_parts_is_replayed():
    doc = completion([{"type": "text", "text": "30 days."}])
    deltas = [c["choices"][0]["delta"] for c in chunks(replay(doc))]
    assert {"content": [{"type": "text", "text": "30 days."}]} in deltas


def test_logprobs_survive_a_stream_and_a_replay():
    """A request with logprobs shares answers, streamed or not, with others that ask for them; a stored stream had
    none, and a stored answer was replayed without them."""
    t1, t2 = {"token": "30", "logprob": -0.1}, {"token": " days", "logprob": -0.2}
    a = Assembler()
    a.feed(sse({"delta": {"content": "30"}, "logprobs": {"content": [t1], "refusal": None}},
               {"delta": {"content": " days"}, "logprobs": {"content": [t2], "refusal": None}},
               {"delta": {}, "logprobs": None, "finish_reason": "stop"}))
    doc = a.complete()
    assert doc["choices"][0]["logprobs"] == {"content": [t1, t2], "refusal": None}
    b = Assembler()
    b.feed(b"".join(replay(doc)))
    assert b.complete()["choices"][0]["logprobs"] == {"content": [t1, t2], "refusal": None}


def test_an_answer_without_logprobs_has_none():
    a = Assembler()
    a.feed(b"".join(replay(completion())))
    assert "logprobs" not in a.complete()["choices"][0]
