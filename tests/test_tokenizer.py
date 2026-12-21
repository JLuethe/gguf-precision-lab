import io
import unittest
from gguf_lab.headers import gguf
from gguf_lab.tokenizer import compare
from test_lab import gguf as fixture, text


class Tokenizer(unittest.TestCase):
    def test_order(self):
        data = fixture()
        a, b = {}, {}
        for fields, raw in [(a, data), (b, data.replace(text("a")+text("ab"), text("ab")+text("a")))]:
            gguf(io.BytesIO(raw), len(raw)+1024, tokenizer=fields)
        self.assertEqual(compare(a,a), ("equal","missing","missing","equal"))
        self.assertEqual(compare(a,b)[0], "different")
        self.assertEqual(compare(a,{})[-1], "missing")
