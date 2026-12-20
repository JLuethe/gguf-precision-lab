import struct
import tempfile
import unittest
from pathlib import Path

from gguf_lab.hexengine import inspect


def fixture(offset=32):
    data = struct.pack("<4sIQQ", b"GGUF", 3, 2, 0)
    for name, off in [(b"a",0), (b"b",offset)]:
        data += struct.pack("<Q",1) + name + struct.pack("<IQIQ",1,1,0,off)
    return data + bytes(-len(data)%32 + 36)


class LayoutTests(unittest.TestCase):
    def test_alignment_and_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"toy.gguf"
            path.write_bytes(fixture())
            report = inspect(path)
            self.assertEqual(report["inter_tensor_gap_bytes"],28)
            self.assertEqual(report["tensor_bytes"],{"other":8})
            self.assertEqual(report["trailing_bytes"],0)
            self.assertTrue(report["screening_flags"])
            for data, error in [(fixture(16),"Unaligned"),(fixture(0),"Overlapping"),
                                (fixture()[:-1],"Truncated")]:
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError,error):
                    inspect(path)
