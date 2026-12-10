"""tr-norm-v1, the text normalizer every system here is scored with.

It runs on references and hypotheses alike before WER and CER, so casing, punctuation, numbers written as digits or
words and apostrophe style never count as recognition errors. Real spelling and suffix errors still do.

tr-norm-v2 fixes two number forms from the TDK spelling guide that v1 misreads: the ordinal period ("3. madde" is
"üçüncü madde", not "üç madde") and digits right after a thousands group ("29.10.1923" is read as "29 10 1923"). The
published numbers use v1, and every claim also has to hold under v2.
"""

import re
import unicodedata

VERSION = "tr-norm-v1"

_ONES = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
_TENS = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]
_SCALES = [(10**12, "trilyon"), (10**9, "milyar"), (10**6, "milyon"), (10**3, "bin")]

_BRACKETED = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_PERCENT = re.compile(r"%\s*(?=\d)")
# 1.500.000 with thousand dots, or plain digits, each with optional decimals after a comma
_NUMBER = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?")
# v2 stops a group before another digit, so the 10.192 inside 29.10.1923 is not read as one
_NUMBER_V2 = re.compile(r"\d{1,3}(?:\.\d{3})+(?!\d)(?:,\d+)?|\d+(?:,\d+)?")
_ORDINAL = re.compile(r"\b(\d+)\.(?= +[a-zçğıöşü])")  # TDK: a period after digits marks an ordinal
_HARMONY = {"a": "ı", "ı": "ı", "o": "u", "u": "u", "e": "i", "i": "i", "ö": "ü", "ü": "ü"}
_APOSTROPHES = re.compile(r"['’‘ʼ`´]")
_NON_WORD = re.compile(r"[^\w\s]|_")
_CIRCUMFLEX = str.maketrans("âîû", "aiu")


def _below_thousand(n: int) -> list[str]:
    hundreds, rest = divmod(n, 100)
    tens, ones = divmod(rest, 10)
    words = []
    if hundreds:
        words += ["yüz"] if hundreds == 1 else [_ONES[hundreds], "yüz"]
    return words + [w for w in (_TENS[tens], _ONES[ones]) if w]


def number_to_words(n: int) -> str:
    """Turkish cardinal: 1000 -> 'bin' (never 'bir bin'), 1001 -> 'bin bir'."""
    if n == 0:
        return "sıfır"
    if n >= 10**15:  # spell digit by digit past trilyon, never seen in speech
        return " ".join(number_to_words(int(d)) for d in str(n))
    words = []
    for value, name in _SCALES:
        count, n = divmod(n, value)
        if count:
            words += [name] if (value == 1000 and count == 1) else _below_thousand(count) + [name]
    return " ".join(words + _below_thousand(n))


def ordinal_to_words(n: int) -> str:
    """Turkish ordinal: 1 -> 'birinci', 4 -> 'dördüncü', 6 -> 'altıncı', 1000 -> 'bininci'."""
    words = number_to_words(n)
    if words.endswith("dört"):
        words = words[:-1] + "d"  # t becomes d before the vowel
    vowel = _HARMONY[next(c for c in reversed(words) if c in _HARMONY)]
    return words + ("" if words[-1] in _HARMONY else vowel) + "nc" + vowel


def _verbalize(match: re.Match) -> str:
    integer, _, fraction = match.group().replace(".", "").partition(",")
    words = number_to_words(int(integer))
    if fraction:
        leading_zeros = len(fraction) - len(fraction.lstrip("0"))
        rest = fraction.lstrip("0")
        words += " virgül " + " ".join(["sıfır"] * leading_zeros + ([number_to_words(int(rest))] if rest else []))
    return words


def _turkish_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower().replace("̇", "")


def normalize(text: str, version: str = VERSION) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _BRACKETED.sub(" ", text)
    text = _PERCENT.sub("yüzde ", text)
    if version == "tr-norm-v2":
        text = _ORDINAL.sub(lambda m: ordinal_to_words(int(m.group(1))), text)
        text = _NUMBER_V2.sub(_verbalize, text)
    elif version == VERSION:
        text = _NUMBER.sub(_verbalize, text)
    else:
        raise ValueError(f"unknown normalizer {version}")
    text = _turkish_lower(text).translate(_CIRCUMFLEX)
    text = _APOSTROPHES.sub("", text)  # "Gazze'ye" -> "gazzeye", "2024'te" -> "...dörtte"
    text = _NON_WORD.sub(" ", text)
    return " ".join(text.split())
