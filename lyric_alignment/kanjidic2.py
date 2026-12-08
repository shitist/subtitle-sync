"""Japanese readings for single kanji missing from the MeCab word dictionary."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import gzip
import io
import os
from pathlib import Path
import re
import tempfile
from urllib.request import urlopen
from xml.etree import ElementTree

from g2pflow import G2PPipeline, G2PWord, converter
from g2pflow.converters._kana import KanaReading, KanaSegment
from g2pflow.converters.japanese import JapaneseMecabConverter

from .resources import cache_root


URL = "https://www.edrdg.org/pub/Nihongo/kanjidic2.xml.gz"
_KANJI = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]")
_KANA = re.compile(r"[ぁ-ゖァ-ヺー]+")
_MAX_BYTES = 4 * 1024 * 1024


def is_single_kanji(text: str) -> bool:
    return _KANJI.fullmatch(text) is not None


def parse_readings(data: bytes) -> dict[str, tuple[str, ...]]:
    index = {}
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
        for _, item in ElementTree.iterparse(stream, events=("end",)):
            if item.tag != "character":
                continue
            literal = item.findtext("literal", "")
            readings = tuple(dict.fromkeys(
                reading.text for reading in item.findall("reading_meaning/rmgroup/reading")
                if reading.get("r_type") in {"ja_on", "ja_kun"}
                and _KANA.fullmatch(reading.text or "")
            ))
            # Dotted readings require okurigana; dashed readings require a compound.
            if is_single_kanji(literal) and readings:
                index[literal] = readings
            item.clear()
    return index


@lru_cache(maxsize=1)
def _load_readings(path: Path) -> dict[str, tuple[str, ...]]:
    try:
        index = parse_readings(path.read_bytes())
        if index:
            return index
    except (OSError, EOFError, ElementTree.ParseError):
        pass
    try:
        with urlopen(URL, timeout=12) as response:
            data = response.read(_MAX_BYTES + 1)
        if len(data) > _MAX_BYTES or not (index := parse_readings(data)):
            return {}
    except (OSError, EOFError, ElementTree.ParseError):
        return {}
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data)
        os.replace(temporary, path)
    except OSError:
        pass  # The validated in-memory dictionary remains usable for this run.
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return index


@dataclass
class KanjiWord(G2PWord):
    chosen: int = 0

    def select(self, index: int) -> None:
        self.readings = [self.readings[index]]
        self.chosen = 0


@converter(id="subtitlesync-japanese-mecab", language="ja,jpn")
class KanjiFallbackConverter(JapaneseMecabConverter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fallback_words: set[str] = set()

    def _word_readings(self, text: str) -> list[KanaReading]:
        primary = super()._word_readings(text)
        if not is_single_kanji(text) or (primary and not self._only_omitted_forms(text)):
            return primary
        readings = _load_readings(cache_root() / "dictionaries" / "kanjidic2.xml.gz").get(text, ())
        if readings:
            self.fallback_words.add(text)
            return [KanaReading(kana) for kana in readings]
        return primary

    def _only_omitted_forms(self, text: str) -> bool:
        # A verb entry with omitted okurigana isn't a standalone kanji reading.
        features = [nodes[0].feature for nodes in self._get_tagger().nbestToNodeList(text, self._nbest)
                    if len(nodes) == 1 and nodes[0].surface == text
                    and nodes[0].feature.pron not in (None, "", "*", "-")]
        return bool(features) and all(feature.pos1 == "動詞" and feature.cForm.endswith("-省略")
                                      for feature in features)

    def _readings(self, text: str, segments: list[KanaSegment]) -> list[list[KanaReading]]:
        readings = super()._readings(text, segments)
        for index, (segment, candidates) in enumerate(zip(segments, readings)):
            # Keep contextual kana pronunciations ahead of isolated-word alternatives.
            if _KANA.fullmatch(segment.surface) and segment.pron and segment.pron != segment.kana:
                contextual = KanaReading(segment.kana or segment.pron, segment.pron)
                if contextual in candidates:
                    readings[index] = [contextual, *(item for item in candidates if item != contextual)]
        return readings


class KanjiFallbackPipeline(G2PPipeline):
    def convert(self, text: str, *, languages=None) -> list[G2PWord]:
        words = super().convert(text, languages=languages)
        fallback = next(c.fallback_words for c in self._converters if isinstance(c, KanjiFallbackConverter))
        return [KanjiWord(word.text, word.language, word.readings) if word.text in fallback else word
                for word in words]
