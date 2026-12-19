"""离线 CLAP-IPA 分支使用的关键词到 IPA/音素文本转换。

中文关键词转为带声调拼音，英文从 ARPAbet 转为 IPA。这样清单中的 ``keyword_ipa``
可以省略；若调用方提供经过人工校对的 IPA，则优先使用该显式值。
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any


_ARPABET_TO_IPA = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ",
    "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "EH": "ɛ", "ER": "ɝ",
    "EY": "eɪ", "F": "f", "G": "ɡ", "HH": "h", "IH": "ɪ", "IY": "i",
    "JH": "dʒ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ",
    "OW": "oʊ", "OY": "ɔɪ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ",
    "T": "t", "TH": "θ", "UH": "ʊ", "UW": "u", "V": "v", "W": "w",
    "Y": "j", "Z": "z", "ZH": "ʒ",
}


@lru_cache(maxsize=256)
def keyword_to_ipa(keyword: str) -> str:
    """Return CLAP-IPA tokenizer text for a Chinese or English wake keyword.

    Chinese follows the upstream CLAP-IPA smoke test and uses tone-number
    pinyin. English uses the same bundled ARPAbet-to-IPA conversion. This is
    a deterministic convenience conversion, not a replacement for a curated
    pronunciation lexicon; a supplied ``keyword_ipa`` always takes priority.
    The cache is keyed by normalized wake text so repeated keywords do not
    repeatedly construct ``g2p_en.G2p`` during a long rejection benchmark.
    """

    text = re.sub(r"\s+", " ", keyword.strip())
    if not text:
        raise ValueError("wake_text must not be empty when generating keyword_ipa")
    if any("\u4e00" <= char <= "\u9fff" for char in text):
        from pypinyin import Style, lazy_pinyin

        return " ".join(
            lazy_pinyin(text, style=Style.TONE3, neutral_tone_with_five=True)
        )

    from g2p_en import G2p

    phones = G2p()(text)
    return " ".join(
        _ARPABET_TO_IPA.get(re.sub(r"[0-9]", "", phone), phone.lower())
        for phone in phones
        if phone.strip() and not phone.startswith(" ")
    )


def resolve_keyword_ipa(input_data: dict[str, Any]) -> str:
    """Use explicit IPA when present, otherwise derive it from ``wake_text``."""

    explicit = input_data.get("keyword_ipa")
    if explicit is not None and str(explicit).strip():
        return re.sub(r"\s+", " ", str(explicit).strip())
    return keyword_to_ipa(str(input_data["wake_text"]))
