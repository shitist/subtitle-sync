from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from subtitle_delivery import OutputPlan

from review_project import open_project, review_rows, save_project, write_json
from subtitle_review_gui import ReviewDialog, time_choices


def _pairs(count):
    return [dict(source="ワイワイ", text="热热闹闹") for _ in range(count)]


def _missing_first_phone():
    start, end = 63.52246875, 66.20246875
    attempts = [
        dict(mode="isolated", coverage=1.0, start=dict(start=63.18245833, missing=False),
             end=dict(end=66.70245833, missing=False)),
        dict(mode="wider_context", coverage=1.0, start=dict(start=63.35245833, missing=False),
             end=dict(end=66.64245833, missing=False)),
    ]
    return {
        "lines": [dict(line_id=0, start=start, end=end, flags=["refinement_unresolved", "missing_edge_phoneme"])],
        "coarse": [dict(line_id=0, start=start, end=end)],
        "refinement": [dict(line_id=0, start=None, end=None)],
        "endpoint_checks": [
            dict(line_id=0, start=dict(edge_phone=dict(missing=True), context_positions=[63.18245833, 63.35245833]),
                 end=dict(context_positions=[66.70245833, 66.64245833]), context_attempts=attempts,
                 combined_candidate=None),
        ],
    }


class ReviewAlertTests(unittest.TestCase):
    def test_small_applied_shift_does_not_hide_unsettled_same_edge(self):
        report = dict(
            lines=[dict(line_id=0, start=1.01, end=3.2)],
            coarse=[dict(line_id=0, start=1., end=3.)],
            refinement=[dict(line_id=0, start=1.87, end=3.3)],
            endpoint_checks=[dict(line_id=0, start=dict(applied=True, context_positions=[1.85, 1.01]),
                                  end=dict(applied=True, context_positions=[3.2,3.2]))])
        row, = review_rows(_pairs(1), report)
        self.assertEqual(row["risk"], 2)
        self.assertIn("句首", row["reasons"][0])

    def test_one_corrected_boundary_does_not_silence_the_other(self):
        report = dict(
            lines=[dict(line_id=0, start=.98, end=3.)],
            coarse=[dict(line_id=0, start=1., end=3.)],
            refinement=[dict(line_id=0, start=.98, end=3.34)],
            endpoint_checks=[dict(line_id=0, start=dict(applied=True),
                                  end=dict(applied=False, context_positions=[3.57,3.5]))])
        row, = review_rows(_pairs(1), report)
        self.assertEqual(row["risk"], 2)
        self.assertIn("句尾", row["reasons"][0])

    def test_legacy_report_offers_two_distinct_windows_when_tifa_loses_first_phone(self):
        row, = review_rows(_pairs(1), _missing_first_phone())
        self.assertEqual(row["risk"], 2)
        self.assertIn("TIFA 缺失首音", row["reasons"][0])
        self.assertIsNone(row["tifa"])
        self.assertEqual([(c["label"], c["start"], c["end"]) for c in time_choices(row)], [
            ("当前字幕", 63.52246875, 66.20246875),
            ("单句复查", 63.18245833, 66.70245833),
            ("宽窗复查", 63.35245833, 66.64245833),
        ])

    def test_applied_and_confirmed_boundaries_do_not_report_old_disagreement(self):
        coarse = [dict(line_id=0, start=1, end=2)]
        refined = [dict(line_id=0, start=1.9, end=2.5)]
        for applied, positions in ((True, [1.9, 2.4]), (False, [1.88, 1.92])):
            with self.subTest(applied=applied):
                acoustic = dict(lines=refined, coarse=coarse, refinement=refined, endpoint_checks=[
                    dict(line_id=0, start=dict(applied=applied, context_positions=positions),
                         combined_candidate=dict(start=1.9, end=2.5, applied=applied), review_candidates=[]),
                ])
                row, = review_rows(_pairs(1), acoustic)
                self.assertEqual(row["risk"], 0)
                if applied:
                    self.assertEqual(row["alternatives"], [])

    def test_repeat_or_fallback_alone_does_not_alert(self):
        row, = review_rows(_pairs(1), {
            "lines": [dict(line_id=0, start=1, end=1.55, stage="coarse_only", flags=["refinement_unresolved"])],
            "repeat_line_ids": [0],
            "repeat_checks": [dict(line_ids=[0], alternate=dict(lines=[dict(line_id=0, start=4, end=4.6)]))],
        })
        self.assertEqual(row["risk"], 0)
        self.assertIn("备选", [c["label"] for c in time_choices(row)])

    def test_repeat_candidate_with_unstable_windows_marks_that_boundary(self):
        row, = review_rows(_pairs(1), {
            "lines": [dict(line_id=0, start=29.16, end=29.82)],
            "coarse": [dict(line_id=0, start=29.16, end=29.82)],
            "refinement": [dict(line_id=0, start=29.18, end=30)],
            "repeat_checks": [dict(alternate=dict(lines=[dict(line_id=0, start=28.26, end=29.82)]))],
            "endpoint_checks": [dict(line_id=0, start=dict(context_positions=[29.08, 28.79]))],
        })
        self.assertEqual(row["risk"], 2)
        self.assertEqual(row["reasons"], ["句首：段落候选相差 0.90 秒，两个复查窗口相差 0.29 秒"])


class ReviewAlertDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _dialog(self, pairs, acoustic):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.lyrics = root / "lyrics.txt"
        self.output = root / "video.mp4"
        report = self.output.with_suffix(".alignment.json")
        self.lyrics.write_text("".join(f"{p['source']}|{p['text']}\n" for p in pairs), encoding="utf-8")
        write_json(report, {"subtitles": pairs, "acoustic_alignment": acoustic})
        config = dict(video=self.output, output=self.output, report=report)
        dialog = ReviewDialog(open_project(self.lyrics, self.output), config,
                              {"save": lambda project, _: save_project(project, self.output)})
        self.addCleanup(dialog.close)
        return dialog

    def test_only_triggering_repeat_lines_appear_in_filter(self):
        lines = [dict(line_id=i, start=i, end=i + .7) for i in range(8)]
        for i in (2, 5):
            lines[i].update(end=i + .2, flags=["missing_edge_phoneme"])
        dialog = self._dialog(_pairs(8), dict(lines=lines, repeat_line_ids=list(range(8))))
        self.assertEqual(dialog.table.item(0).data(Qt.UserRole + 1)[2], 0)
        dialog.only_alerts.click()
        self.assertEqual([dialog.table.item(i).data(Qt.UserRole) for i in range(dialog.table.count())], [3, 6])
        self.assertIn("2 句疑似错位", dialog.summary.text())
        self.assertIn("整句只有", dialog.reason_label.text())

    def test_direct_listening_adoption_dedup_and_restoring_manual_times(self):
        acoustic = _missing_first_phone()
        check, = acoustic["endpoint_checks"]
        check["review_candidates"] = [
            dict(label="单句复查", start=63.18245833, end=66.70245833, source="isolated", reasons=[]),
            dict(label="宽窗复查", start=63.35245833, end=66.64245833, source="wider_context", reasons=[]),
        ]
        check["combined_candidate"] = dict(start=63.18245833, end=66.70245833, applied=False)
        dialog = self._dialog(_pairs(1), acoustic)
        self.assertEqual(len(dialog.choices), 3)
        candidate = next(c for c in dialog.choices if c["start"] == 63.18245833)
        self.assertEqual(set(candidate["sources"]), {"端点复查", "单句复查"})
        dialog.start_edit.setText("01:03.450")
        self.assertTrue(dialog._save_selected_row())
        with patch.object(dialog.preview, "listen") as listen:
            dialog.listen_buttons["宽窗复查"].click()
            listen.assert_called_once_with(63.352, 66.642)
        self.assertEqual(open_project(self.lyrics, self.output)["rows"][0]["start"], 63.45)
        dialog.adopt_btn.click()
        row, = open_project(self.lyrics, self.output)["rows"]
        self.assertEqual((row["start"], row["end"]), (63.35245833, 66.64245833))
        self.assertTrue(row["lock_start"] and row["lock_end"])
        self.assertEqual(row["risk"], 0)
        dialog.undo_btn.click()
        self.assertEqual(open_project(self.lyrics, self.output)["rows"][0]["start"], 63.45)

    def test_reusing_save_dismisses_only_unchanged_suspect_until_times_change(self):
        lines = [dict(line_id=i, start=i, end=i+.2, flags=["missing_edge_phoneme"]) for i in range(2)]
        dialog = self._dialog(_pairs(2), dict(lines=lines))
        dialog.only_alerts.click()
        self.assertEqual(dialog.save_btn.text(), "标为正常")
        dialog.reading_edit.setText("あ")
        self.assertEqual(dialog.save_btn.text(), "保存修改")
        dialog.reading_edit.clear()
        self.assertEqual(dialog.save_btn.text(), "标为正常")
        dialog.save_btn.click()
        self.assertEqual(dialog.table.count(), 1)
        self.assertEqual(dialog._selected_line(), 2)
        first, second = open_project(self.lyrics, self.output)["rows"]
        self.assertEqual([first["risk"], second["risk"]], [0, 2])
        self.assertFalse(first["lock_start"] or first["lock_end"])
        dialog.undo_btn.click()
        self.assertEqual(dialog.rows[1]["risk"], 2)
        dialog.redo_btn.click()
        self.assertEqual(dialog.rows[1]["risk"], 0)
        lines[0]["end"] = .24
        write_json(self.output.with_suffix(".alignment.json"),
                   dict(subtitles=_pairs(2), acoustic_alignment=dict(lines=lines)))
        self.assertEqual(open_project(self.lyrics, self.output)["rows"][0]["risk"], 2)

    def test_adopt_trims_both_neighbors_undo_redo_and_reset(self):
        lines = [dict(line_id=i, start=i, end=i+1) for i in range(3)]
        checks = [dict(line_id=1, review_candidates=[dict(label="单句复查", start=.81, end=2.25)])]
        dialog = self._dialog(_pairs(3), dict(lines=lines, endpoint_checks=checks))
        dialog.table.setCurrentRow(1)
        with patch.object(dialog.preview, "listen"):
            dialog.listen_buttons["单句复查"].click()
        dialog.adopt_btn.click()
        def times():
            return [(r["start"], r["end"]) for r in open_project(self.lyrics, self.output)["rows"]]
        self.assertEqual(times(), [(0, .81), (.81, 2.25), (2.25, 3)])
        self.assertFalse(dialog.rows[1]["lock_end"] or dialog.rows[3]["lock_start"])
        dialog.undo_btn.click()
        self.assertEqual(times(), [(0, 1), (1, 2), (2, 3)])
        dialog.redo_btn.click()
        self.assertEqual(times(), [(0, .81), (.81, 2.25), (2.25, 3)])
        dialog.reset_btn.click()
        self.assertEqual(times(), [(0, 1), (1, 2), (2, 3)])

    def test_manual_neighbor_priority_is_per_edge_and_reversible(self):
        lines = [dict(line_id=i, start=i, end=i+1) for i in range(3)]
        dialog = self._dialog(_pairs(3), dict(lines=lines))
        dialog.end_edit.setText("1.200")
        dialog.save_btn.click()
        self.assertEqual(dialog.rows[2]["start"], 1.2)
        dialog.table.setCurrentRow(1)
        dialog.start_edit.setText("0.850")
        dialog.end_edit.setText("2.150")
        dialog.save_btn.click()
        a,b,c = open_project(self.lyrics, self.output)["rows"]
        self.assertEqual((a["end"], b["start"], b["end"], c["start"]), (.85, .85, 2.15, 2.15))
        dialog.end_edit.setText("1.950")
        dialog.save_btn.click()
        self.assertEqual(dialog.rows[3]["start"], 2)
        dialog.reset_btn.click()
        self.assertEqual(dialog.rows[1]["end"], 1.2)
        self.assertEqual(dialog.rows[2]["start"], 1.2)

    def test_adoption_rejected_if_candidate_consumes_preceding_line(self):
        lines = [dict(line_id=0, start=1, end=2), dict(line_id=1, start=2, end=3)]
        checks = [dict(line_id=1, review_candidates=[dict(label="单句复查", start=.9, end=2.5)])]
        dialog = self._dialog(_pairs(2), dict(lines=lines, endpoint_checks=checks))
        dialog.table.setCurrentRow(1)
        with patch.object(dialog.preview, "listen"):
            dialog.listen_buttons["单句复查"].click()
        dialog.adopt_btn.click()
        self.assertIn("第 1 句将无法显示", dialog.feedback.text())
        self.assertEqual(dialog.rows[2]["start"], 2)
        self.assertFalse(dialog.history)
        self.assertFalse(OutputPlan(self.output, True).existing("review.json").exists())
