"""A check on a semantic hit before its answer is served.

An embedding scores two questions as close when they share most of their words, and it barely sees the few words
that change the answer: a different year or amount, or a "not". The guard compares the asked question with the
stored one and refuses the hit when one of the checks it is given finds such a difference:

  numbers    the questions do not hold the same numbers, each as often ("tax rules for 2024" / "tax rules for
             2025", "-40 degrees" / "40 degrees", "2 tablets 2 times a day" / "2 tablets a day")
  negation   one question negates and the other does not ("can I cancel" / "can I not cancel")

Measured on the threshold benchmark's pairs (bench/guard.py, results/guard-*.json): on Quora Question Pairs at 0.95
the two checks together refuse 1 in 7 (all-minilm) or 1 in 9 (nomic-embed-text) of the hits for a different
question, and under 2% of the paraphrase hits. They do nothing for word order ("from A to B" / "from B to A"): that
needs a model that reads the two questions together, not a word check.
"""
import re
import unicodedata
from collections import Counter

CHECKS = ("numbers", "negation")

NEGATIONS = frozenset({"not", "no", "never", "none", "nobody", "nothing", "neither", "nor", "cannot", "without"})
# A number keeps its minus sign when the sign stands on its own ("-40", not the hyphen in "covid-19" or "1-2"),
# so "-40 degrees" and "40 degrees" are different numbers, and ".5" its point. Fractions and superscripts written as
# one character ("½ cup", "x²") are numbers too.
_ONE_CHAR = "\u00b2\u00b3\u00b9\u00bc-\u00be\u2070\u2074-\u2079\u2080-\u2089\u2150-\u215e"
# A word is letters of any alphabet: with a-z alone "Noël" was read as "no" and "l", a negation.
_LETTERS = rf"[^\W\d_{_ONE_CHAR}]+"
_TOKEN = re.compile(rf"{_LETTERS}(?:'{_LETTERS})?|(?<![\w.,])-(?:\d+(?:[.,]\d+)*|\.\d+)|(?<![\w.])\.\d+"
                    rf"|\d+(?:[.,]\d+)*|[{_ONE_CHAR}]")
# The minus of an amount of money stands before the currency's sign: -$40.
_MINUS_MONEY = re.compile(r"(?<![\w.,])-([$\u20ac\u00a3\u00a5\u20b9])(?=\.?\d)")
# Commas between groups of digits, 1,000 or the Indian 12,34,567; in "1,5 mg" the comma is a decimal point.
_GROUPED = re.compile(r"-?\d{1,3}(?:,\d{2,3})*,\d{3}(?:\.\d+)?")
# Chinese numerals that count in tens and up. In front of a word that is no number they are mostly part of a name or a
# phrase (百度, 什么); one to nine are not, and 三天 (three days) must stay apart from 五天 (five days).
_MULTIPLIERS = frozenset("什百千万亿仟佰萬億")


# Apostrophes as phones and word processors type them: "can’t" from an iPhone keyboard was read as "can" and "t",
# so the negation check saw no "not" in it. The same for the acute accent and the backtick, the keys beside the
# apostrophe that many type in its place ("can´t", "can`t").
_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "\uff07": "'", "\u00b4": "'", "`": "'",
                              "\u2212": "-"})   # and the typographic minus sign, for numbers


def tokens(text: str) -> list[str]:
    """Lower-case words and numbers; "don't" (and "don’t") is read as "do" and "not"."""
    out = []
    text = unicodedata.normalize("NFC", text).lower().translate(_APOSTROPHES)
    for t in _TOKEN.findall(_MINUS_MONEY.sub(r"\1-", text)):
        if t.endswith("n't"):
            out += [t[:-3], "not"]
        else:
            out.append(t)
    return out


def _numbers(ts: list[str]) -> Counter:
    """The numbers and how often each stands there: as a set, "2 tablets 2 times a day" held the same numbers as
    "2 tablets a day", and "2 + 2 + 2" the same as "2 + 2"."""
    out = Counter()
    for t in ts:
        digits = t.lstrip("-")
        if not digits[:1].isnumeric() and digits[:1] != ".":
            continue
        if digits[0] in _MULTIPLIERS and digits[1:] and not digits[1].isnumeric():
            continue          # a word that starts with a numeral: 百度 (Baidu) is not 100, nor 什么 (what) 10
        if digits[0] == ".":
            t = t.replace(".", "0.", 1)                    # .5 is 0.5
        elif not digits[0].isdecimal():
            t = f"{unicodedata.numeric(digits[0]):g}"      # ½ is 0.5, ² is 2
        elif _GROUPED.fullmatch(t):
            t = t.replace(",", "")
        out[t] += 1
    return out


def conflict(asked: str, stored: str, checks: tuple[str, ...]) -> str | None:
    """The first check that finds the two questions different, or None."""
    a, b = tokens(asked), tokens(stored)
    if "numbers" in checks and _numbers(a) != _numbers(b):
        return "numbers"
    if "negation" in checks and bool(NEGATIONS.intersection(a)) != bool(NEGATIONS.intersection(b)):
        return "negation"
    return None


def parse(value: str) -> tuple[str, ...]:
    """SEMCACHE_GUARD: a comma-separated list of checks, or empty for none."""
    checks = tuple(c.strip() for c in value.split(",") if c.strip())
    unknown = [c for c in checks if c not in CHECKS]
    if unknown:
        raise ValueError(f"SEMCACHE_GUARD takes {', '.join(CHECKS)}; got {', '.join(unknown)}")
    return checks
