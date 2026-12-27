"""Tests for tools/score_detections.py (scoring rules only). Run:  python -m unittest -v"""
import unittest
import os

from tools.score_detections import key_files, add, iou, median, merge, rates, score_frame, share_inside, size_bucket


def P(kind, x, y, w, h):
    return {"kind": kind, "box": [x, y, w, h]}


class TestScoring(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(iou([0, 0, 10, 10], [5, 0, 10, 10]), 50 / 150)
        self.assertEqual(iou([0, 0, 10, 10], [20, 20, 5, 5]), 0.0)
        self.assertAlmostEqual(share_inside([0, 0, 10, 10], [0, 0, 5, 10]), 0.5)

    def test_found_named_missed_invented(self):
        key = [P("resistor", 0, 0, 10, 10), P("LED", 50, 50, 10, 10), P("chip", 100, 0, 10, 10)]
        ada = [P("resistor", 1, 0, 10, 10),      # right
               P("capacitor", 50, 51, 10, 10),   # found, wrong name
               P("LED", 300, 300, 10, 10)]       # invented
        c = score_frame(key, ada)
        self.assertEqual((c["parts"], c["found"], c["named_right"], c["missed"], c["invented"]), (3, 2, 1, 1, 1))
        self.assertEqual(c["confusions"], {"LED -> capacitor": 1})

    def test_ignore_and_tools_excuse_boxes(self):
        key = [P("ignore", 0, 0, 100, 100), P("tool: multimeter", 200, 0, 50, 50)]
        ada = [P("LED", 10, 10, 10, 10), P("other", 205, 5, 40, 40), P("LED", 400, 400, 10, 10)]
        c = score_frame(key, ada)
        self.assertEqual((c["parts"], c["invented"], c["ada_boxes"]), (0, 1, 1))

    def test_one_to_one(self):
        key = [P("LED", 0, 0, 10, 10)]
        ada = [P("LED", 0, 0, 10, 10), P("LED", 1, 1, 10, 10)]
        c = score_frame(key, ada)
        self.assertEqual((c["named_right"], c["invented"]), (1, 1))

    def test_totals_and_rates(self):
        t = {}
        add(t, score_frame([P("LED", 0, 0, 10, 10)], [P("LED", 0, 0, 10, 10)]))
        add(t, score_frame([], [P("LED", 0, 0, 10, 10)]))
        r = rates(t)
        self.assertEqual(t["frames"], 2)
        self.assertAlmostEqual(r["named_right"], 1.0)
        self.assertAlmostEqual(r["invented_per_frame"], 0.5)


class TestKeyFiles(unittest.TestCase):
    def test_skips_backups(self):
        import os, tempfile
        with tempfile.TemporaryDirectory() as d:
            for n in ("a.json", "a.bak.json", "b.json"):
                open(os.path.join(d, n), "w").close()
            self.assertEqual([os.path.basename(p) for p in key_files(d)], ["a.json", "b.json"])


class TestSizes(unittest.TestCase):
    def test_buckets(self):
        self.assertEqual([size_bucket(x) for x in (0.0005, 0.005, 0.05, 0.5)], ["tiny", "small", "medium", "large"])

    def test_per_size_counts_and_merge(self):
        key = [P("LED", 0, 0, 1, 1), P("breadboard", 0, 10, 50, 50)]          # shares 0.0001 and 0.25
        ada = [P("breadboard", 0, 10, 50, 50)]
        c = score_frame(key, ada, img_area=100 * 100)
        self.assertEqual(c["per_size"]["tiny"], {"parts": 1, "found": 0, "named_right": 0})
        self.assertEqual(c["per_size"]["large"], {"parts": 1, "found": 1, "named_right": 1})
        t = merge(merge({}, c, frames=1), c, frames=1)
        self.assertEqual((t["frames"], t["per_size"]["large"]["parts"], len(t["sizes"])), (2, 2, 4))
        self.assertAlmostEqual(median([3, 1, 2]), 2)


class TestEnvelope(unittest.TestCase):
    def test_small_and_other_kinds_become_ignore(self):
        from tools.score_detections import envelope
        parts = [{"kind": "LED", "box": [0, 0, 10, 10]}, {"kind": "LED", "box": [0, 0, 30, 30]},
                 {"kind": "fuse", "box": [50, 50, 40, 40]}]
        preds = [{"kind": "fuse", "box": [50, 50, 40, 40]}, {"kind": "LED", "box": [0, 0, 30, 30]}]
        p, d = envelope(parts, preds, min_px=20, kinds={"LED"})
        self.assertEqual([x["kind"] for x in p], ["ignore", "LED", "ignore"])
        self.assertEqual([x["kind"] for x in d], ["LED"])

    def test_no_envelope_unchanged(self):
        from tools.score_detections import envelope
        parts = [{"kind": "LED", "box": [0, 0, 10, 10]}]
        self.assertEqual(envelope(parts, [], 0, None), (parts, []))


if __name__ == "__main__":
    unittest.main()


class TestCommonsTest(unittest.TestCase):
    def test_kinds_labels_and_checked_only(self):
        import tempfile
        from tools.score_detections import checked_images, kinds_labels
        kinds = ["resistor", "chip", "hidden"]
        with tempfile.TemporaryDirectory() as d:
            for sub in ("images", "labels"):
                os.makedirs(os.path.join(d, sub))
            with open(os.path.join(d, "labels", "c1.txt"), "w") as fh:
                fh.write("1 0.5 0.5 0.2 0.4\n2 0.1 0.1 0.1 0.1\n")
            with open(os.path.join(d, "checked.txt"), "w") as fh:
                fh.write("c1.jpg\n")
            self.assertEqual(checked_images(d), [os.path.join(d, "images", "c1.jpg")])
            parts = kinds_labels(os.path.join(d, "images", "c1.jpg"), kinds, 100, 50)
            self.assertEqual(parts[0]["kind"], "chip")
            self.assertEqual([round(v, 6) for v in parts[0]["box"]], [40.0, 15.0, 20.0, 20.0])
            self.assertEqual(parts[1]["kind"], "ignore")


class TestClipOf(unittest.TestCase):
    def test_clip_name(self):
        from tools.score_detections import clip_of
        self.assertEqual(clip_of("data/bench_v1/images/b02_hastings_irbeam_014.00.jpg"), "b02_hastings_irbeam")


class TestBenchFrames(unittest.TestCase):
    def test_rule(self):
        from tools.score_detections import is_bench_frame
        self.assertTrue(is_bench_frame([{"kind": "LED"}, {"kind": "breadboard"}]))
        self.assertFalse(is_bench_frame([{"kind": "board/module"}]))
        self.assertFalse(is_bench_frame([]))
