import json
import os
import tempfile
import unittest

import numpy as np

from tools.get_dino import read_safetensors


class TestReader(unittest.TestCase):
    def test_reads_back_the_numbers(self):
        a = {"x": np.arange(6, dtype="<f4").reshape(2, 3), "y": np.ones(4, "<f4")}
        head, at = {"__metadata__": {"format": "pt"}}, 0
        for k, v in a.items():
            head[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [at, at + v.nbytes]}
            at += v.nbytes
        j = json.dumps(head).encode()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.safetensors")
            with open(p, "wb") as fh:
                fh.write(len(j).to_bytes(8, "little") + j + b"".join(v.tobytes() for v in a.values()))
            got = read_safetensors(p)
        self.assertTrue(all((got[k] == v).all() for k, v in a.items()))


if __name__ == "__main__":
    unittest.main()
