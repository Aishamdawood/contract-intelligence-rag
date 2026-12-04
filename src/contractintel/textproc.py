"""Tokenisation shared by every retriever (and mirrored exactly in the browser demo)."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    "a an and are as at be by can for from has have how if in is it its of on or shall that the their there this to "
    "was were what when where which who will with within under any each must may not no our us we".split()
)  # fmt: skip
_SUFFIXES = ("ings", "ing", "edly", "ed", "es", "s")


def stem(word: str) -> str:
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]
