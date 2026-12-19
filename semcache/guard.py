"""A check on a semantic hit before its answer is served.

An embedding scores two questions as close when they share most of their words, and it barely sees the few words
that change the answer: a different year or amount, or a "not". The guard compares the asked question with the
stored one and refuses the hit when one of the checks it is given finds such a difference:

  numbers    the questions do not hold the same numbers ("tax rules for 2024" / "tax rules for 2025", "-40 degrees"
             / "40 degrees")
  negation   one question negates and the other does not ("can I cancel" / "can I not cancel")

Measured on the threshold benchmark's pairs (bench/guard.py, results/guard-*.json): on Quora Question Pairs at 0.95
the two checks together refuse 1 in 7 (all-minilm) or 1 in 9 (nomic-embed-text) of the hits for a different
question, and under 2% of the paraphrase hits. They do nothing for word order ("from A to B" / "from B to A"): that
needs a model that reads the two questions together, not a word check.
"""
import re

CHECKS = ("numbers", "negation")

NEGATIONS = frozenset({"not", "no", "never", "none", "nobody", "nothing", "neither", "nor", "cannot", "without"})
# A number keeps its minus sign when the sign stands on its own ("-40", not the hyphen in "covid-19" or "1-2"),
# so "-40 degrees" and "40 degrees" are different numbers.
_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|(?<![\w.,])-\d+(?:[.,]\d+)*|\d+(?:[.,]\d+)*")


# Apostrophes as phones and word processors type them: "can’t" from an iPhone keyboard was read as "can" and "t",
# so the negation check saw no "not" in it.
_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "\uff07": "'",
                              "\u2212": "-"})   # and the typographic minus sign, for numbers


def tokens(text: str) -> list[str]:
    """Lower-case words and numbers; "don't" (and "don’t") is read as "do" and "not"."""
    out = []
    for t in _TOKEN.findall(text.lower().translate(_APOSTROPHES)):
        if t.endswith("n't"):
            out += [t[:-3], "not"]
        else:
            out.append(t)
    return out


def _numbers(ts: list[str]) -> set[str]:
    return {t.replace(",", "") for t in ts if t.lstrip("-")[:1].isdigit()}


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
