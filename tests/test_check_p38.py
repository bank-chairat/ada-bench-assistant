"""Tests for tools/check_p38.py and the bench table of tools/score_checkpoints.py. Run:  python -m unittest -v"""
import json
import os
import tempfile
import unittest

from tools.check_p38 import by_source, cut_short, split_name
from tools.score_checkpoints import OUT, bench_row


class TestCheckP38(unittest.TestCase):
    def test_names_split_into_source_copy_and_picture(self):
        self.assertEqual(split_name("commons_r2__c0002.jpg"), ("commons", 2, "c0002.jpg"))
        self.assertEqual(split_name("commons3__c0002.jpg"), ("commons3", 0, "c0002.jpg"))

    def test_copies_counted_apart_from_different_pictures(self):
        names = ["commons__a.jpg", "commons_r1__a.jpg", "commons__b.jpg", "ec61__a.jpg"]
        self.assertEqual(by_source(names), {"commons": (3, 2), "ec61": (1, 1)})

    def test_cut_short_jpeg(self):
        with tempfile.TemporaryDirectory() as d:
            good, bad = os.path.join(d, "g.jpg"), os.path.join(d, "b.jpg")
            open(good, "wb").write(b"\xff\xd8" + b"x" * 9000 + b"\xff\xd9")
            open(bad, "wb").write(b"\xff\xd8" + b"x" * 9000)
            self.assertFalse(cut_short(good))
            self.assertTrue(cut_short(bad))


class TestBenchRow(unittest.TestCase):
    def test_saved_commons_s_score_gives_the_notebook_numbers(self):
        with open(os.path.join(OUT, "scores_commons_s_bench.json"), encoding="utf-8") as fh:
            row = bench_row(json.load(fh))
        self.assertEqual((row["bench"], row["inv/fr"], row["precis"], row["b01"], row["b02"], row["old9"]),
                         ("22.2%", "0.55", "81.8%", "53.4%", "12.0%", "11.2%"))
