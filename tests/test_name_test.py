import unittest

from tools.name_test_run import NAMES, kind_of


class NameTest(unittest.TestCase):
    def test_every_name_on_the_list_is_read_back(self):
        for kind, name in NAMES.items():
            self.assertEqual(kind_of(name), kind, name)

    def test_unknown_answer_counts_as_not_a_part(self):
        self.assertEqual(kind_of("a cat"), "none")


if __name__ == "__main__":
    unittest.main()
