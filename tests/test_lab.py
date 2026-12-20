import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch, MagicMock

from gguf_lab import headers, hub
from gguf_lab.analysis import analyze
from gguf_lab.headers import Tensor


def text(value):
    return struct.pack("<Q", len(value)) + value.encode()


def gguf(width=1856):
    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 2)
    header += text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + text("a") + text("ab")
    header += text("general.architecture") + struct.pack("<I", 8) + text("test")
    header += text("blk.1.ffn_down_exps.weight") + struct.pack("<IQQIQ", 2, width, 2, 2, 0)
    return header + bytes(-len(header) % 32)


def safe(name):
    data = json.dumps({name: {"dtype": "F16", "shape": [4, 32], "data_offsets": [0, 256]}}).encode()
    return struct.pack("<Q", len(data)) + data


class HeaderTests(unittest.TestCase):
    def test_header_only(self):
        header = gguf()
        tensors, meta = headers.gguf(io.BytesIO(header), len(header) + 2088)
        self.assertEqual(meta["general.architecture"], "test")
        self.assertEqual(tensors[0].shape, (1856, 2))

    def test_truncated(self):
        for cut in (0, 7, 24, 80):
            with self.assertRaises(ValueError):
                headers.gguf(io.BytesIO(gguf()[:cut]), 9999)

    def test_safe_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            mapping = {}
            for i in range(2):
                name = f"m.experts.{i}.up_proj.weight"
                mapping[name] = f"shard-{i}.safetensors"
                (base / mapping[name]).write_bytes(safe(name) + bytes(256))
            (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
            result = analyze(*headers.local(base))
            self.assertEqual(result["expert_weights"], 256)
            self.assertEqual(result["widths"][0]["width"], 32)

    def test_bad_offsets_or_index(self):
        with self.assertRaises(ValueError):
            headers.safe_header(safe("bad")[8:], 8)
        with self.assertRaises(ValueError):
            headers.shards({"weight_map": {"a": "../other.safetensors"}})

    def test_ranges_only(self):
        data = safe("dense.weight")
        requests = []

        def respond(req, timeout):
            self.assertIn("a" * 40, req.full_url)
            start, end = map(int, req.get_header("Range").split("=")[1].split("-"))
            requests.append((start, end))
            response = io.BytesIO(data[start:end+1])
            response.status = 206
            response.headers = {"Content-Range": f"bytes {start}-{end}/{len(data)+256}"}
            return response

        info = {"sha": "a"*40, "siblings": [{"rfilename": "model.safetensors"}]}
        with patch.object(hub, "metadata", return_value=info), patch.object(hub, "urlopen", respond):
            rows, size, _ = hub.remote("owner/model")
        self.assertEqual(requests, [(0, 7), (8, len(data)-1)])
        self.assertEqual(size, len(data)+256)
        self.assertEqual(rows[0].shape, (32, 4))

    def test_full_response_rejected_before_body(self):
        response = MagicMock(status=200, headers={})
        response.__enter__.return_value = response
        with patch.object(hub, "urlopen", return_value=response), self.assertRaises(ValueError):
            hub.byte_range("https://example.org/model", 0, 7)
        response.read.assert_not_called()


class LayoutTests(unittest.TestCase):
    def test_cascade_like(self):
        ts = [Tensor("blk.1.ffn_up_exps.weight", (2688, 1856, 128), "Q5_0"),
              Tensor("blk.1.ffn_down_exps.weight", (1856, 2688, 128), "Q8_0"),
              Tensor("blk.1.ffn_up_shexp.weight", (2688, 3712), "BF16"),
              Tensor("blk.1.ffn_gate_inp.weight", (2688, 128), "F32")]
        n = 2688 * 1856 * 128 // 32
        size = n * (22 + 34) + 2688 * 3712 * 2 + 2688 * 128 * 4
        report = analyze(ts, size, {})
        self.assertEqual(report["expert_weights"], n * 64)
        q = report["estimates"]
        self.assertEqual(q["Q4_K"]["incompatible_widths"], [1856, 2688])
        self.assertEqual(q["Q4_0"], q["IQ4_NL"])
        self.assertEqual(q["Q4_0"]["bytes"], size - n * 20)
        self.assertEqual(q["Q4_0"]["with_shared_q8_bytes"],
                         n * 36 + 2688 * 3712 // 32 * 34 + 2688 * 128 * 4)

    def test_cascade_reports(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        original = json.loads((examples / "cascade-q4km.json").read_text())
        mixed = json.loads((examples / "cascade-mixed.json").read_text())
        self.assertEqual(original["expert_formats"], {"Q5_0": 35, "Q8_0": 11})
        self.assertEqual(mixed["expert_formats"], {"Q4_0": 46})
        estimate = original["estimates"]["Q4_0"]["with_shared_q8_bytes"]
        self.assertAlmostEqual(estimate / 2**30, mixed["file_bytes"] / 2**30, places=2)

    def test_dense(self):
        result = analyze([Tensor("layer.weight", (256, 2), "BF16")], 1024, {})
        self.assertEqual(result["estimates"]["Q4_K"]["bytes"], 288)
        self.assertEqual(result["expert_weights"], 0)

    def test_unknown_format(self):
        result = analyze([Tensor("layer.weight", (32, 3), "NEW")], 100, {})
        self.assertIn("warning", result)
        self.assertFalse(result["estimates"])

    def test_bad_source_alignment(self):
        with self.assertRaises(ValueError):
            analyze([Tensor("layer.weight", (33, 3), "Q4_0")], 100, {})


if __name__ == "__main__":
    unittest.main()
