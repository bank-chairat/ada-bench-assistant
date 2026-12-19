"""Tests for ada/tracker.py IouTracker (D45). Run:  python -m unittest -v"""
import unittest


class TestIouTracker(unittest.TestCase):
    def setUp(self):
        from ada.tracker import IouTracker
        self.tr = IouTracker(min_iou=0.3, hold_s=1.0, confirm_hits=1, nested=0)  # D45 only

    def D(self, kind, x, y=0, w=10, h=10):
        from ada.records import Box, Detection
        return Detection(kind, kind, Box(x, y, w, h), 0.9)

    def test_same_part_keeps_tag_when_order_changes(self):
        a = self.tr.update([self.D("resistor", 0), self.D("resistor", 100)], 0.0)
        b = self.tr.update([self.D("resistor", 101), self.D("resistor", 1)], 0.1)
        tag_at = lambda ts, x: next(t.tag for t in ts if abs(t.box.x - x) < 5)
        self.assertEqual(tag_at(a, 0), tag_at(b, 1))
        self.assertEqual(tag_at(a, 100), tag_at(b, 101))

    def test_hold_then_drop_and_never_reuse(self):
        self.tr.update([self.D("resistor", 0)], 0.0)
        held = self.tr.update([], 0.5)
        self.assertEqual([(t.tag, t.held) for t in held], [("R1", True)])
        self.assertEqual(self.tr.update([], 1.6), ())
        again = self.tr.update([self.D("resistor", 0)], 2.0)
        self.assertEqual(again[0].tag, "R2")

    def test_back_within_hold_keeps_tag(self):
        self.tr.update([self.D("LED", 0)], 0.0)
        self.tr.update([], 0.4)
        back = self.tr.update([self.D("LED", 2)], 0.8)
        self.assertEqual((back[0].tag, back[0].held), ("D1", False))

    def test_different_kind_is_a_new_part(self):
        self.tr.update([self.D("resistor", 0)], 0.0)
        out = self.tr.update([self.D("capacitor", 0)], 0.1)
        self.assertEqual(sorted(t.tag for t in out), ["C1", "R1"])


class TestD47(unittest.TestCase):
    def D(self, kind, x, y=0, w=10, h=10, conf=0.9):
        from ada.records import Box, Detection
        return Detection(kind, kind, Box(x, y, w, h), conf)

    def test_flash_never_gets_a_tag(self):
        from ada.tracker import IouTracker
        tr = IouTracker()
        self.assertEqual(tr.update([self.D("resistor", 0)], 0.0), ())
        self.assertEqual(tr.update([], 0.1), ())
        self.assertEqual(tr.update([], 1.5), ())
        out = [tr.update([self.D("LED", 50)], t) for t in (2.0, 2.1, 2.2)]
        self.assertEqual((out[0], out[1]), ((), ()))
        self.assertEqual(out[2][0].tag, "D1")  # numbers start at 1: the flash used none

    def test_confirm_needs_hits_within_time(self):
        from ada.tracker import IouTracker
        tr = IouTracker(confirm_hits=3, confirm_s=1.0)
        for t in (0.0, 0.6, 1.2):  # third hit 1.2 s after the first: too late
            out = tr.update([self.D("resistor", 0)], t)
        self.assertEqual(out, ())

    def test_nested_boxes_merge(self):
        from ada.tracker import merge_nested
        whole = self.D("breadboard", 0, 0, 100, 50, conf=0.6)
        half = self.D("breadboard", 0, 0, 50, 50, conf=0.8)
        other = self.D("resistor", 10, 10, 5, 5)
        out = merge_nested([half, other, whole])
        self.assertEqual(sorted((d.kind, d.box.w, d.conf) for d in out),
                         [("breadboard", 100, 0.8), ("resistor", 5, 0.9)])


class TestD50(unittest.TestCase):
    def D(self, kind, x, y=0, w=10, h=10):
        from ada.records import Box, Detection
        return Detection(kind, kind, Box(x, y, w, h), 0.9)

    def confirmed(self, tr, dets, t0=0.0):
        for k in range(3):
            out = tr.update(dets, t0 + 0.1 * k)
        return out

    def test_piece_of_board_is_dropped(self):
        from ada.tracker import IouTracker
        tr = IouTracker()
        self.confirmed(tr, [self.D("board/module", 0, 0, 200, 100)])
        out = tr.update([self.D("board/module", 0, 0, 200, 100), self.D("breadboard", 10, 10, 60, 40)], 0.3)
        out = tr.update([self.D("board/module", 0, 0, 200, 100), self.D("breadboard", 10, 10, 60, 40)], 0.4)
        out = tr.update([self.D("board/module", 0, 0, 200, 100), self.D("breadboard", 10, 10, 60, 40)], 0.5)
        self.assertEqual([t.tag for t in out], ["A1"])

    def test_bigger_box_round_a_missed_part_continues_it(self):
        from ada.tracker import IouTracker
        tr = IouTracker()
        self.confirmed(tr, [self.D("resistor", 50, 50, 10, 30)])
        out = tr.update([self.D("resistor", 40, 40, 40, 60)], 0.3)   # IoU 0.125 but R1 lies inside it
        self.assertEqual([(t.tag, t.held) for t in out], [("R1", False)])



class TestSmoothBox(unittest.TestCase):
    def test_moves_part_way(self):
        from ada.tracker import smooth_box
        from ada.records import Box
        b = smooth_box(Box(0, 0, 10, 10), Box(10, 0, 20, 10), 0.4)
        self.assertAlmostEqual(b.x, 4.0)
        self.assertAlmostEqual(b.w, 14.0)
        self.assertEqual(smooth_box(Box(0, 0, 1, 1), Box(5, 5, 2, 2), 1.0), Box(5, 5, 2, 2))


if __name__ == "__main__":
    unittest.main()
