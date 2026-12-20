"""Small in-memory shapes and byte counts. No model runtime, hardware probes or network."""

import io
import json
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from gguf_lab.__main__ import main
from gguf_lab.analysis import analyze
from gguf_lab.hardware import GIB, available_memory, host_cpu, linux_available, resolve
from gguf_lab.headers import Tensor, config_meta, local
from gguf_lab.hub import remote
from gguf_lab.planner import cache_info, plan


def cascade_shapes():
    # Six real K/V widths, plus two tensors representing the entire expert pool.
    ts = [
        Tensor("blk.1.ffn_up_exps.weight", (2688, 1856, 128 * 23), "BF16"),
        Tensor("blk.1.ffn_down_exps.weight", (1856, 2688, 128 * 23), "BF16"),
        Tensor("blk.0.ssm_in.weight", (2688, 10304 * 23), "BF16"),
        Tensor("blk.0.ssm_conv1d.weight", (4, 6144), "F32"),
        Tensor("blk.1.ffn_gate_inp.weight", (2688, 128), "F32"),
    ]
    ts += [
        Tensor(f"blk.{layer}.attn_{letter}.weight", (2688, 256), "BF16")
        for layer in (5, 12, 19, 26, 33, 42)
        for letter in "kv"
    ]
    size = sum(t.count * (2 if t.dtype == "BF16" else 4) for t in ts)
    return ts, size, {"general.architecture": "test", "test.block_count": 52}


def shard(number, *, width=256):
    def string(value):
        return struct.pack("<Q", len(value)) + value.encode()

    data = struct.pack("<4sIQQ", b"GGUF", 3, 1, 3)
    data += string("split.count") + struct.pack("<IH", 2, 2)
    data += string("split.no") + struct.pack("<IH", 2, number)
    data += string("split.tensors.count") + struct.pack("<Ii", 5, 2)
    data += string(f"blk.{number}.ffn_up_exps.weight")
    data += struct.pack("<IQQIQ", 2, width, 32, 1, 0)
    return data + bytes(-len(data) % 32 + width * 32 * 2)


class SplitTests(unittest.TestCase):
    def test_splits_are_complete_and_numbered(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "test-00001-of-00002.gguf"
            b = Path(tmp) / "test-00002-of-00002.gguf"
            b.write_bytes(shard(1))
            with self.assertRaises(FileNotFoundError):
                local(b)
            a.write_bytes(shard(1))
            with self.assertRaisesRegex(ValueError, "Inconsistent"):
                local(b)
            a.write_bytes(shard(0))
            self.assertEqual(local(a), local(b))
            ts, size, meta = local(b)
            self.assertEqual(size, a.stat().st_size + b.stat().st_size)
            self.assertEqual(len(ts), 2)
            self.assertEqual(meta["split.count"], 2)

    def test_duplicate_and_swapped_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "test-00001-of-00002.gguf"
            b = Path(tmp) / "test-00002-of-00002.gguf"
            a.write_bytes(shard(1))
            b.write_bytes(shard(0))
            with self.assertRaisesRegex(ValueError, "Inconsistent"):
                local(a)
            a.write_bytes(shard(0))
            b.write_bytes(shard(1).replace(b"blk.1.", b"blk.0."))
            with self.assertRaisesRegex(ValueError, "Duplicate tensor"):
                local(b)

    def test_ple_and_indexer(self):
        ts, size, meta = cascade_shapes()
        extra = [
            Tensor("per_layer_token_embd.weight", (128, 16), "IQ4_NL"),
            Tensor("blk.3.indexer.k_proj.weight", (2048, 128), "BF16"),
            Tensor("blk.1.ple_conv1d.weight", (4, 8192), "F32"),
        ]
        extra_size = 128 * 16 // 32 * 18 + 2048 * 128 * 2 + 4 * 8192 * 4
        hw = resolve("snapdragon", 32 * GIB)
        plain = plan(ts, size, meta, hw)
        ext = plan(ts + extra, size + extra_size, meta, hw)
        self.assertEqual(ext["memory"]["attention_layers"], 6)
        self.assertEqual(
            ext["recommendation"]["weight_bytes"],
            plain["recommendation"]["weight_bytes"] + extra_size,
        )
        self.assertIn("per-layer", " ".join(ext["reasons"]))


class HostTests(unittest.TestCase):
    def test_detect_arm(self):
        with patch("gguf_lab.hardware.platform.machine", return_value="aarch64"):
            with patch("gguf_lab.hardware._read", return_value="Snapdragon"):
                self.assertEqual(host_cpu(), "snapdragon")
            with patch("gguf_lab.hardware._read", return_value=""):
                self.assertEqual(host_cpu(), "arm64")

    def test_linux_limits(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            proc = base / "proc"
            (proc / "self").mkdir(parents=True)
            (proc / "meminfo").write_text("MemAvailable: 1024 kB\nSwapFree: 16384 kB")
            (proc / "self/cgroup").write_text("0::/session/app\n")
            root = base / "cgroup"
            (root / "session/app").mkdir(parents=True)
            self.assertEqual(linux_available(proc, root)[0], 1024 * 1024)
            (root / "session/app/memory.max").write_text("max")
            (root / "session/memory.max").write_text("1250")
            (root / "session/memory.current").write_text("1000")
            self.assertEqual(linux_available(proc, root)[0], 250)
            (root / "session/memory.current").write_text("1260")
            self.assertEqual(linux_available(proc, root)[0], 0)

    def test_mac_free_pages(self):
        with (
            patch("gguf_lab.hardware.platform.system", return_value="Darwin"),
            patch(
                "gguf_lab.hardware.subprocess.check_output",
                return_value="(page size of 16384 bytes)\nPages free:  343.\n",
            ),
        ):
            self.assertEqual(available_memory()[0], 16384 * 343)

    def test_single_pool(self):
        with patch("gguf_lab.hardware.available_memory", return_value=(100, "detected")):
            self.assertEqual(resolve("snapdragon").available, 100)
            self.assertEqual(resolve("metal", 80).available, 80)
            self.assertEqual(resolve("cuda", vram=70).available, 70)
            self.assertEqual(resolve("vulkan", vram=60).pool, "VRAM")
            for args in (("cuda", 100, None), ("cpu", None, 40), ("metal", 100, 20)):
                with self.assertRaises(ValueError):
                    resolve(*args)


class MemoryTests(unittest.TestCase):
    def test_cascade_header_regression(self):
        # A grouped transcription of all 401 tensors in the published Cascade Q4_K_M.
        root = Path(__file__).resolve().parents[1]
        groups = json.loads((root / "tests/data/cascade-q4km.json").read_text())
        tensors = []
        for group in groups:
            for layer in group["layers"] or [None]:
                prefix = f"blk.{layer}." if layer is not None else ""
                tensors.append(
                    Tensor(prefix + group["name"], tuple(group["shape"]), group["dtype"])
                )

        def example(filename):
            return json.loads((root / "examples" / filename).read_text())

        source = example("cascade-q4km.json")
        data = tensors, source["file_bytes"], source["metadata"]
        self.assertEqual(analyze(*data), source)
        result = plan(*data, resolve("snapdragon", 32 * GIB), context=8192)
        self.assertEqual(result, example("cascade-plan-32gib.json"))
        self.assertEqual(
            result["recommendation"]["weight_bytes"], example("cascade-mixed.json")["file_bytes"]
        )
        for gib, repack, shared in [
            (16, False, None),
            (20, False, "Q5_0"),
            (24, False, "Q8_0"),
            (32, True, None),
        ]:
            with self.subTest(available_gib=gib, repack=repack):
                out = plan(*data, resolve("snapdragon", gib * GIB), repack=repack)
                pick = out["recommendation"]
                if shared is None:
                    self.assertIsNone(pick)
                else:
                    self.assertEqual((pick["format"], pick["shared_format"]), ("Q4_0", shared))

    def test_hybrid_cache_with_padded_projections(self):
        ts, _, meta = cascade_shapes()
        for axes in ((1,), (1, 1)):
            padded = [
                Tensor(t.name, t.shape + axes, t.dtype) if ".attn_" in t.name else t
                for t in ts
            ]
            self.assertEqual(cache_info(padded, meta), cache_info(ts, meta))
        bad = [Tensor(t.name, t.shape + (1, 2), t.dtype) for t in ts]
        self.assertIsNone(cache_info(bad, meta)[0])

    def test_hybrid_attention(self):
        ts, size, meta = cascade_shapes()
        self.assertEqual(cache_info(ts, meta)[:2], (6144, 6))
        result = plan(ts, size, meta, resolve("snapdragon", 32 * GIB))
        self.assertEqual(result["memory"]["kv_bytes"], 48 * 1024**2)
        self.assertEqual(result["model_kind"], "moe")
        pick = result["recommendation"]
        self.assertEqual((pick["format"], pick["shared_format"]), ("Q4_0", "Q8_0"))
        self.assertAlmostEqual(result["memory"]["reserve_bytes"] / GIB, 4.8)
        self.assertEqual(pick["planned_bytes"] + pick["remaining_bytes"], 32 * GIB)
        blocked = next(x for x in result["candidates"] if x["format"] == "Q4_K")
        self.assertIn("1856, 2688", blocked["reason"])
        self.assertIsNone(blocked["planned_bytes"])

    def test_fused_metadata(self):
        meta = config_meta(
            {
                "text_config": {
                    "model_type": "toy",
                    "num_hidden_layers": 12,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 2,
                    "hidden_size": 512,
                    "max_position_embeddings": 1024,
                }
            }
        )
        ts = [Tensor("layer.qkv_proj.weight", (512, 768), "F16")]
        self.assertEqual(cache_info(ts, meta)[:2], (12 * 2 * 64 * 4, 12))
        self.assertEqual(plan(ts, GIB, meta, resolve("cpu", 4 * GIB))["memory"]["context"], 1024)
        with self.assertRaisesRegex(ValueError, "declared"):
            plan(ts, GIB, meta, resolve("cpu", 4 * GIB), context=2048)

    def test_missing_cache_and_override(self):
        ts = [Tensor("a.k_proj.weight", (256, 128), "F16")]
        with self.assertRaisesRegex(ValueError, "kv-gib"):
            plan(ts, GIB, {}, resolve("arm64", 4 * GIB))
        out = plan(ts, GIB, {}, resolve("arm64", 4 * GIB), kv=12345)
        self.assertEqual(out["memory"]["kv_bytes"], 12345)
        self.assertIsNone(out["memory"]["attention_layers"])

    def test_cache_grows_with_context(self):
        data = cascade_shapes()
        hw = resolve("snapdragon", 20 * GIB)
        self.assertIsNotNone(plan(*data, hw, context=1024)["recommendation"])
        self.assertIsNone(plan(*data, hw, context=1_048_576)["recommendation"])

    def test_reserve_and_repack(self):
        data = cascade_shapes()
        hw = resolve("snapdragon", 32 * GIB)
        for kwargs in ({"reserve": 20 * GIB}, {"repack": True}):
            result = plan(*data, hw, **kwargs)
            self.assertIsNone(result["recommendation"])
            self.assertEqual(result["status"], "no_fit")
        with self.assertRaisesRegex(ValueError, "CPU-only"):
            plan(*data, resolve("cuda", vram=24 * GIB), repack=True)

    def test_exact_boundary(self):
        ts = [Tensor("m.weight", (32, 32), "BF16")]
        for delta in (-1, 0, 1):
            out = plan(ts, 2048, {}, resolve("cpu", 18 * 32 + 2 + 3 + delta), reserve=2, kv=3)
            self.assertEqual(out["status"], "recommended" if delta >= 0 else "no_fit")

    def test_changed_hardware_and_priorities(self):
        data = cascade_shapes()
        result = plan(*data, resolve("cuda", vram=24 * GIB))
        self.assertEqual(result["recommendation"]["format"], "Q5_0")
        self.assertAlmostEqual(result["memory"]["reserve_bytes"] / GIB, 2.4)
        snap = resolve("snapdragon", 48 * GIB)
        self.assertEqual(
            plan(*data, snap, priority="precision")["recommendation"]["format"], "Q8_0"
        )
        self.assertEqual(
            plan(*data, snap, priority="size")["recommendation"]["shared_format"], "Q4_0"
        )
        adreno = plan(*data, resolve("adreno-opencl", 24 * GIB), priority="precision")
        self.assertEqual(adreno["recommendation"]["format"], "Q4_0")
        self.assertFalse(
            any(row["eligible"] and row["format"] == "IQ4_NL" for row in adreno["candidates"])
        )

    def test_shared_fallback(self):
        data = cascade_shapes()
        hw = resolve("snapdragon", 32 * GIB)
        out = plan(*data, hw)
        q5 = next(c for c in out["candidates"] if c["shared_format"] == "Q5_0")
        fit = plan(*data, resolve("snapdragon", q5["weight_bytes"]), reserve=0, kv=0)
        self.assertEqual(fit["recommendation"]["shared_format"], "Q5_0")

    def test_unaligned_and_unknown_experts(self):
        ts = [Tensor("layer.weight", (17, 64), "F32")]
        cpu = resolve("x86_64", 4 * GIB)
        self.assertEqual(plan(ts, 4352, {}, cpu, kv=0)["status"], "no_fit")
        for meta in (
            {"general.architecture": "x", "x.expert_count": 8},
            {"source.packed": True},
            {"source.multimodal": True},
        ):
            with self.assertRaises(ValueError):
                plan(ts, 4352, meta, cpu, kv=0)

    def test_dense_aligned_prefers_k(self):
        ts = [Tensor("layer.weight", (4096, 1048576), "BF16")]
        out = plan(ts, 8 * GIB, {}, resolve("cpu", 8 * GIB), kv=GIB)
        self.assertEqual(out["recommendation"]["format"], "Q4_K")
        self.assertIsNone(out["recommendation"]["shared_format"])
        self.assertEqual(out["model_kind"], "dense")

    def test_breakdown_preserves_routers_and_overhead(self):
        tensors = [
            Tensor("layer.experts.2.up_proj.weight", (32, 8), "F16"),
            Tensor("layer.shared_expert.up_proj.weight", (32, 2), "F16"),
            Tensor("layer.shared_expert_gate.weight", (32, 1), "F32"),
        ]
        size = 512 + 128 + 128 + 64
        out = plan(tensors, size, {}, resolve("snapdragon", 8 * GIB), priority="size", kv=0)
        rows = out["file_breakdown"]
        self.assertEqual([row["input_bytes"] for row in rows], [512, 128, 192])
        self.assertEqual([row["proposed_bytes"] for row in rows], [144, 36, 192])

    def test_unaligned_shared_group_retained_as_stored(self):
        tensors = [
            Tensor("blk.0.ffn_up_exps.weight", (256, 8, 4), "F16"),
            Tensor("blk.0.attn_output.weight", (31, 64), "F16"),
        ]
        size = sum(t.count * 2 for t in tensors)
        out = plan(tensors, size, {}, resolve("cpu", 8 * GIB), kv=0)
        self.assertIsNone(out["recommendation"]["shared_format"])
        self.assertEqual(out["file_breakdown"][-1]["proposed_bytes"], 31 * 64 * 2)
        self.assertIn("stay as stored", " ".join(out["warnings"]))

    def test_memory_sweep_never_selects_over_budget(self):
        data = cascade_shapes()
        for name in ("cpu", "snapdragon", "adreno-opencl", "metal", "cuda"):
            for priority in ("size", "precision", "balanced"):
                for gib in (0, 1, 16, 20, 21, 24, 48, 128):
                    mem = {"vram" if name == "cuda" else "memory": gib * GIB}
                    out = plan(*data, resolve(name, **mem), priority=priority)
                    fits = [row for row in out["candidates"] if row["eligible"]]
                    self.assertTrue(all(row["planned_bytes"] <= gib * GIB for row in fits))
                    self.assertEqual(out["recommendation"], fits[0] if fits else None)
                    parts = out["file_breakdown"]
                    if fits:
                        self.assertEqual(sum(p["input_bytes"] for p in parts), data[1])
                        self.assertEqual(
                            sum(p["proposed_bytes"] for p in parts), fits[0]["weight_bytes"]
                        )
                    else:
                        self.assertEqual(parts, [])


class CliTests(unittest.TestCase):
    def test_json_and_no_fit(self):
        with patch("gguf_lab.__main__.local", return_value=cascade_shapes()):
            for amount, expected in (("32", 0), ("8", 1)):
                output = io.StringIO()
                with redirect_stdout(output):
                    code = main(
                        [
                            "recommend",
                            "m.gguf",
                            "--json",
                            "--hardware",
                            "arm64",
                            "--memory-gib",
                            amount,
                        ]
                    )
                self.assertEqual(code, expected)
                self.assertEqual(
                    json.loads(output.getvalue())["status"], "no_fit" if expected else "recommended"
                )

    def test_bad_options_before_network(self):
        with patch("gguf_lab.__main__.remote") as fetch:
            for flags in (
                ["--memory-gib", "-1"],
                ["--context", "0"],
                ["--hardware", "cuda"],
                ["--hardware", "cuda", "--vram-gib", "32", "--repack"],
                ["--reserve-gib", "nan"],
                ["--kv-gib", "inf"],
                ["--vram-gib", "16"],
            ):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                    main(["recommend", "hf://test/demo", *flags])
                self.assertEqual(exc.exception.code, 2)
            fetch.assert_not_called()

    def test_local_directory(self):
        with tempfile.TemporaryDirectory() as dirname:
            folder = Path(dirname)
            info = {"model_type": "tiny", "num_hidden_layers": 1}
            (folder / "config.json").write_text(json.dumps(info))
            hdr = {
                f"m.{kind}_proj.weight": {
                    "shape": [16, 32],
                    "dtype": "BF16",
                    "data_offsets": [i * 1024, (i + 1) * 1024],
                }
                for i, kind in enumerate("kv")
            }
            data = json.dumps(hdr).encode()
            (folder / "model.safetensors").write_bytes(
                struct.pack("<Q", len(data)) + data + bytes(2048)
            )
            out = io.StringIO()
            with redirect_stdout(out):
                main(["recommend", dirname, "--hardware", "cpu", "--memory-gib", "8"])
            self.assertIn("tiny  /  dense", out.getvalue())
            self.assertIn("Try Q8_0", out.getvalue())
            with self.assertRaisesRegex(ValueError, "all shards"):
                local(folder / "model-00001-of-00002.safetensors", config=True)

    def test_hub_config_loaded_at_same_revision(self):
        info = {
            "sha": "f" * 40,
            "siblings": [{"rfilename": name} for name in ("model.safetensors", "config.json")],
        }
        with (
            patch("gguf_lab.hub.metadata", side_effect=[info, {"model_type": "example"}]) as get,
            patch("gguf_lab.hub.byte_range", side_effect=[(struct.pack("<Q", 2), 10), (b"{}", 10)]),
        ):
            _, _, meta = remote("test/demo", config=True)
        self.assertIn("f" * 40 + "/config.json", get.call_args.args[0])
        self.assertEqual(meta["general.architecture"], "example")


if __name__ == "__main__":
    unittest.main()
