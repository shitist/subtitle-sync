import gzip
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from g2pflow import G2PGroup, G2PReading
from g2pflow.converters._kana import KanaReading, KanaSegment
from g2pflow.converters.japanese import JapaneseMecabConverter

from lyric_alignment.backend import _roman_word, _select_acoustic_readings
from lyric_alignment.core import LineSpan
from lyric_alignment.kanjidic2 import KanjiFallbackConverter, KanjiWord, parse_readings


class KanjidicTests(unittest.TestCase):
    def test_index_keeps_only_standalone_japanese_readings(self):
        xml = '''<kanjidic2><character><literal>滅</literal><reading_meaning><rmgroup>
            <reading r_type="ja_on">メツ</reading><reading r_type="ja_on">メツ</reading>
            <reading r_type="ja_kun">ほろ.びる</reading><reading r_type="ja_kun">-ぼす</reading>
            <reading r_type="pinyin">mie4</reading>
        </rmgroup></reading_meaning></character></kanjidic2>'''
        self.assertEqual(parse_readings(gzip.compress(xml.encode())), {"滅": ("メツ",)})

    def test_fallback_only_applies_to_missing_single_kanji(self):
        converter = KanjiFallbackConverter.__new__(KanjiFallbackConverter)
        converter.fallback_words = set()
        existing = [object()]
        with (patch.object(JapaneseMecabConverter, "_word_readings", side_effect=[existing, [], []]),
              patch("lyric_alignment.kanjidic2._load_readings", return_value={"滅": ("メツ",)}) as load):
            self.assertIs(converter._word_readings("消滅"), existing)
            self.assertEqual(converter._word_readings("未知語"), [])
            load.assert_not_called()
            self.assertEqual([item.kana for item in converter._word_readings("滅")], ["メツ"])
            load.assert_called_once()
        self.assertEqual(converter.fallback_words, {"滅"})

    def test_kana_context_reading_stays_first(self):
        converter = KanjiFallbackConverter.__new__(KanjiFallbackConverter)
        literal, contextual = KanaReading("ハ", "ハ"), KanaReading("ハ", "ワ")
        with patch.object(JapaneseMecabConverter, "_readings", return_value=[[literal, contextual]]):
            readings = converter._readings("俺は", [KanaSegment(1, 2, "は", "ワ", "ハ")])
        self.assertEqual(readings, [[contextual, literal]])

    def test_omitted_verb_is_not_a_standalone_reading(self):
        converter = KanjiFallbackConverter.__new__(KanjiFallbackConverter)
        converter.fallback_words = set()
        converter._nbest = 32
        node = SimpleNamespace(surface="滅", feature=SimpleNamespace(
            pos1="動詞", cForm="連体形-省略", pron="ホロボ"))
        tagger = SimpleNamespace(nbestToNodeList=lambda _text, _count: [[node]])
        with (patch.object(converter, "_get_tagger", return_value=tagger),
              patch.object(JapaneseMecabConverter, "_word_readings", return_value=[KanaReading("ホロボ")]),
              patch("lyric_alignment.kanjidic2._load_readings", return_value={"滅": ("メツ",)})):
            self.assertEqual([item.kana for item in converter._word_readings("滅")], ["メツ"])
        self.assertEqual(converter.fallback_words, {"滅"})

    def test_multiple_readings_follow_the_audio_score(self):
        word = KanjiWord("空", "ja", [G2PReading([[G2PGroup("ku", ["k", "u"])]],),
                                       G2PReading([[G2PGroup("sora", ["s", "o", "r", "a"])]],)])
        with patch("lyric_alignment.backend._reading_likelihood",
                   side_effect=lambda _frames, roman, _vocab: {"ku": -4, "sora": -1}[roman[0]]):
            result = _select_acoustic_readings(np.zeros((50, 2)), np.arange(50) * .02, {}, [[word]],
                                               [LineSpan(0, 0, 1, "coarse")], lambda *args: None,
                                               KanjiWord, "汉字读音")
        self.assertEqual(result[0]["roman"], "sora")
        self.assertEqual(_roman_word(word), "sora")
        self.assertEqual(len(word.readings), 1)
