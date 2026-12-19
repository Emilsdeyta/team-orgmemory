"""Is a question only small talk about the conversation itself? Then /ask answers without a search.

    smalltalk("Salam Mehin!")            -> "greeting"
    smalltalk("sağ ol")                  -> "thanks"
    smalltalk("Mən kiməm?")              -> "identity"  (the UI answers from the signed-in account)
    smalltalk("what can I see?")         -> "access"    (the UI explains the user's reading rights)
    smalltalk("what can you do?")        -> "help"
    smalltalk("salam, what is the budget?") -> None   (has content: the normal pipeline answers)

Azerbaijani, English and Russian phrases. Letters are folded (ə->e, ı->i, ş->s, ...) so "sag ol" and
"sağ ol" match alike. Besides the phrases the text may hold at most two other words, and each must be
a form of address ("team", "xanım"), a known first name, or a capitalised word (a name). Anything
else goes to the pipeline: a false "greeting" would hide a real question, a missed one costs a search.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Literal

Kind = Literal["greeting", "thanks", "identity", "access", "help"]

# When one text holds several kinds, the more specific one is answered: "salam, mən kiməm?" -> identity.
_PRIORITY: tuple[Kind, ...] = ("identity", "access", "help", "thanks", "greeting")

MAX_CHARS = 80
MAX_EXTRA_WORDS = 2

_FOLD = str.maketrans({"ə": "e", "ı": "i", "ğ": "g", "ş": "s", "ç": "c", "ö": "o", "ü": "u", "ё": "е"})
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)

_GREETINGS = """
salam | salamlar | salam aleykum | salam eleykum | salam aleykum | salamun aleykum | aleykum salam
sabahiniz xeyir | sabahin xeyir | gunortaniz xeyir | axsaminiz xeyir | axsamin xeyir | xos gordum
necesen | necesiz | nece sen | nece siz | ne var ne yox | isler nece | necesen necesiz
hello | hi | hey | hiya | howdy | greetings | good morning | good afternoon | good evening | morning
how are you | how are you doing | how is it going | hows it going | how r u | whats up | what is up | sup
yo | hello there | hi there | hey there
привет | приветствую | здравствуйте | здравствуй | добрый день | доброе утро | добрый вечер | салам
как дела | как ты | как вы | как поживаете
"""
_THANKS = """
thanks | thank you | thank you very much | thanks a lot | many thanks | thx | ty | cheers | much appreciated
sag ol | sagol | sag olun | sagolun | cox sag ol | cox sag olun | tesekkurler | tesekkur edirem
cox tesekkurler | cox tesekkur edirem | minnetdaram | var ol
спасибо | спасибо большое | большое спасибо | благодарю
"""
_IDENTITY = """
who am i | whoami | what is my name | whats my name | my name | tell me who i am | who is logged in
men kimem | men kim | menim adim ne | menim adim nedir | adim ne | adim nedir | kim oldugumu | men kimem axi
кто я | как меня зовут
"""
_ACCESS = """
what can i see | what can i access | what do i have access to | which mails can i see | which emails can i see
which messages can i see | what is my access | my access | my rights | what are my rights
hansi mailleri gorurem | hansi mektublari gorurem | ne gore bilerem | neyi gore bilerem
nelere baxa bilerem | menim icazem
icazelerim | menim icazelerim | hansi mektublara baxa bilerem
что я вижу | что мне доступно | мой доступ
"""
_HELP = """
help | help me | what can you do | how do you work | what do you do | how can you help | how can you help me
how to use | how do i use this | who are you | what are you | what can i ask | what should i ask
komek | komek et | ne ede bilersen | nece komek ede bilersen | ne bacarirsan | nece isleyirsen | sen kimsen
sen nesen | ne sorusa bilerem | nece istifade edim
помощь | помоги | что ты умеешь | кто ты | что можно спросить
"""
_ADDRESS = frozenset(
    (
        "team everyone all there guys folks friends dear sir madam colleagues bot assistant again "
        "xanim bey muellim muellime dostlar hamiya hamiya komanda yoldaslar ezizim "
        "коллеги друзья все всем"
    ).split()
)


def _fold(text: str) -> str:
    return text.replace("İ", "i").lower().translate(_FOLD)


def _phrases(block: str) -> list[tuple[str, ...]]:
    found = {tuple(_fold(p).split()) for p in block.replace("\n", "|").split("|") if p.strip()}
    return sorted(found, key=len, reverse=True)  # longest first: "thank you very much" before "thank you"


_PHRASES = (
    [(p, "greeting") for p in _phrases(_GREETINGS)]
    + [(p, "thanks") for p in _phrases(_THANKS)]
    + [(p, "identity") for p in _phrases(_IDENTITY)]
    + [(p, "access") for p in _phrases(_ACCESS)]
    + [(p, "help") for p in _phrases(_HELP)]
)
_PHRASES.sort(key=lambda item: len(item[0]), reverse=True)


def smalltalk(text: str, names: Iterable[str] = ()) -> Kind | None:
    """The kind of small talk if the text is nothing more than that; None otherwise."""
    if not text or len(text) > MAX_CHARS or any(ch.isdigit() for ch in text):
        return None
    raw = _WORD.findall(re.sub(r"['’`]", "", text))  # "what's up" -> "whats up"
    words = [_fold(w) for w in raw]
    known = {_fold(n) for n in names}
    kinds: list[str] = []
    extra = 0
    i = 0
    while i < len(words):
        for phrase, kind in _PHRASES:
            if tuple(words[i : i + len(phrase)]) == phrase:
                kinds.append(kind)
                i += len(phrase)
                break
        else:
            word, original = words[i], raw[i]
            if word not in _ADDRESS and word not in known and not original[:1].isupper():
                return None
            extra += 1
            if extra > MAX_EXTRA_WORDS:
                return None
            i += 1
    if not kinds:
        return None
    return next(k for k in _PRIORITY if k in kinds)
