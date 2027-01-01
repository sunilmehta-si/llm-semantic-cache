import pytest

from semcache.config import Settings
from semcache.guard import conflict, parse, tokens
from tests.conftest import Harness

BOTH = ("numbers", "negation")


def test_tokens_split_contractions_into_not():
    assert tokens("Why can't I log in?") == ["why", "ca", "not", "i", "log", "in"]
    assert tokens("Costs 1,200.50 USD") == ["costs", "1,200.50", "usd"]
    assert tokens("From -5 to 5") == ["from", "-5", "to", "5"]


@pytest.mark.parametrize("asked, stored, want", [
    ("Tax brackets for 2024", "Tax brackets for 2025", "numbers"),
    ("Is 1,000 enough?", "Is 1000 enough?", None),                       # same number, other spelling
    ("What happens at -40 degrees?", "What happens at 40 degrees?", "numbers"),
    ("What happens at \u221240 degrees?", "What happens at -40 degrees?", None),   # the minus sign U+2212
    ("Why is my balance -$40?", "Why is my balance $40?", "numbers"),   # the sign goes before the currency's
    ("Why is my balance \u2212\u20ac1,000?", "Why is my balance -\u20ac1000?", None),
    ("Is it $10-$20?", "Is it $10 to $20?", None),                       # a range, as in 1-2 days
    ("Is a 1,5 mg dose safe?", "Is a 15 mg dose safe?", "numbers"),     # a decimal comma, not a thousands one
    ("Is a .5 mg dose safe?", "Is a 5 mg dose safe?", "numbers"),
    ("Is a .5 mg dose safe?", "Is a 0.5 mg dose safe?", None),
    ("What happens at -.5 V?", "What happens at -0.5 V?", None),
    ("Median of 1,2,3", "Median of 12,3", "numbers"),
    ("Is 12,34,567 rupees taxed?", "Is 1234567 rupees taxed?", None),   # Indian grouping
    ("Is 1,200.50 enough?", "Is 1200.50 enough?", None),
    ("Ends in 5.", "Ends in 5", None),                                  # a full stop is not a decimal point
    ("How much is \u00bd cup?", "How much is \u00bc cup?", "numbers"),
    ("Graph of x\u00b2", "Graph of x\u00b3", "numbers"),
    ("Symptoms of covid-19", "Symptoms of covid 19", None),             # a hyphen is not a minus
    ("Takes 1-2 days", "Takes 1 to 2 days", None),
    ("Top 10 laptops", "Best laptops", "numbers"),
    ("Can I take 2 tablets 2 times a day?", "Can I take 2 tablets a day?", "numbers"),   # the same number, once more
    ("What is 2 + 2 + 2?", "What is 2 + 2?", "numbers"),
    ("Is 2 plus 3 the same as 3 plus 2?", "Is 3 plus 2 the same as 2 plus 3?", None),
    ("Can I cancel my order?", "Can I not cancel my order?", "negation"),
    ("Why doesn't it start?", "Why does it start?", "negation"),
    ("Why won't it start?", "Why doesn't it start?", None),             # both negate
    ("Why can\u2019t I cancel?", "Why can I cancel?", "negation"),       # a phone keyboard's apostrophe
    ("Why can\u2019t I cancel?", "Why can't I cancel?", None),
    ("Why can\u00b4t I cancel?", "Why can I cancel?", "negation"),       # the accent key beside it, on many layouts
    ("Why can`t I cancel?", "Why can I cancel?", "negation"),
    ("Why can\u00b4t I cancel?", "Why can't I cancel?", None),
    ("Shops open on Noël", "Shops open on Christmas", None),       # a letter outside a-z does not end a word: no "no"
    ("Shops open on Noël", "Shops open on Christmas", None),      # the same name with a combining mark
    ("Can I not cancel my Noël order?", "Can I cancel my Noël order?", "negation"),
    ("百度是什么?", "什么是百度?", None),   # what is Baidu, both ways round: 百 was read as 100 and 什 as 10
    ("什么是 2024 年的税率?", "什么是 2025 年的税率?", "numbers"),
    ("三天可以退货吗?", "五天可以退货吗?", "numbers"),   # returns within three days, or five: still told apart
    ("Chapter Ⅳ summary", "Chapter Ⅴ summary", "numbers"),
    ("Flights from Paris to Rome", "Flights from Rome to Paris", None),  # word order: not a word check
])
def test_conflict(asked, stored, want):
    assert conflict(asked, stored, BOTH) == want


def test_only_the_named_checks_run():
    assert conflict("Tax brackets for 2024", "Tax brackets for 2025", ("negation",)) is None
    assert conflict("Can I cancel?", "Can I not cancel?", ()) is None


def test_parse_reads_a_comma_list_and_rejects_unknown_checks():
    assert parse("") == ()
    assert parse(" numbers , negation ") == BOTH
    with pytest.raises(ValueError, match="order"):
        parse("numbers,order")


def test_from_env_validates_the_guard():
    assert Settings.from_env({"SEMCACHE_GUARD": "numbers"}).guard == "numbers"
    assert Settings.from_env({}).guard == ""                             # off by default
    with pytest.raises(ValueError, match="spelling"):
        Settings.from_env({"SEMCACHE_GUARD": "spelling"})


Y24, Y25 = "Tax brackets for 2024", "Tax brackets for 2025"


async def test_a_guarded_semantic_hit_goes_to_the_model_and_is_counted(store_kind):
    h = Harness(store_kind, guard="numbers,negation")
    h.embedder.set(Y24, 0.0)
    h.embedder.set(Y25, 5.0)                       # cosine 0.996: above the threshold
    await h.ask(Y24)
    r = await h.ask(Y25)
    assert r.headers["x-semcache"] == "miss"
    assert h.primary.calls == 2
    assert h.metric("semcache_guard_refused_total", check="numbers") == 1
    assert h.metric("semcache_requests_total", result="miss") == 2
    assert (await h.ask(Y25)).headers["x-semcache"] == "exact"   # its own answer was stored


async def test_without_the_guard_the_same_pair_is_a_semantic_hit(store_kind):
    h = Harness(store_kind)
    h.embedder.set(Y24, 0.0)
    h.embedder.set(Y25, 5.0)
    await h.ask(Y24)
    assert (await h.ask(Y25)).headers["x-semcache"] == "semantic"
    assert h.metric("semcache_guard_refused_total", check="numbers") == 0


async def test_a_paraphrase_passes_the_guard(store_kind):
    h = Harness(store_kind, guard="numbers,negation")
    h.embedder.set("How long do I have to return an item?", 0.0)
    h.embedder.set("What's the return window for an item?", 10.0)
    await h.ask("How long do I have to return an item?")
    assert (await h.ask("What's the return window for an item?")).headers["x-semcache"] == "semantic"


def test_an_unknown_check_stops_the_app_from_starting():
    with pytest.raises(ValueError, match="SEMCACHE_GUARD"):
        Harness("memory", guard="order")
