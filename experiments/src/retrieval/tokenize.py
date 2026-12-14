import re
import unicodedata
from functools import cache

WORD = re.compile(r"(?:[^\W_]|\u0301)+")
RUSSIAN = re.compile("[а-яё]+")


@cache
def _stemmer():
    import Stemmer

    return Stemmer.Stemmer("russian")


@cache
def _morph():
    import pymorphy3

    return pymorphy3.MorphAnalyzer()


@cache
def normal_form(word: str, mode: str) -> str:
    if not RUSSIAN.fullmatch(word):
        return word
    if mode == "stem":
        return _stemmer().stemWord(word)
    if mode == "lemma":
        return _morph().parse(word)[0].normal_form
    raise ValueError(mode)


def tokenize(text: str, mode: str = "word", accents: bool = True) -> list[str]:
    text = unicodedata.normalize("NFC", text.lower())
    if accents:
        text = text.replace("\u0301", "")
    words = WORD.findall(text)
    if mode == "word":
        return words
    return [normal_form(word, mode) for word in words]
