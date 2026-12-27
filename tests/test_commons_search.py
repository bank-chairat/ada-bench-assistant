import csv
import os
import tempfile
import unittest

from tools.commons_search import blocked, skip_lists


class TestSkip(unittest.TestCase):
    def test_skip_titles_and_bench_creators(self):
        d = tempfile.mkdtemp()
        cand, bench = os.path.join(d, "c.csv"), os.path.join(d, "b.csv")
        with open(cand, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["n", "title"])
            w.writeheader()
            w.writerow({"n": 0, "title": "File:A.jpg"})
        with open(bench, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["file", "creator"])
            w.writeheader()
            w.writerow({"file": "b02.webm", "creator": "Aaron Hastings"})
        titles, creators = skip_lists([cand], bench)
        self.assertEqual(titles, {"File:A.jpg"})
        self.assertTrue(blocked("Photo by Aaron Hastings", creators))
        self.assertFalse(blocked("Someone Else", creators))


if __name__ == "__main__":
    unittest.main()
