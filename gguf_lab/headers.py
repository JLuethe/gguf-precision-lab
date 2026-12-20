"""Metadata readers. Shapes are normalized to put the row width first."""
from dataclasses import dataclass
import json
from math import prod
from pathlib import Path
import struct

MAX_HEADER = 128 * 1024**2
MAX_COUNT = 1_000_000
# GGML enum order. Retain numeric labels for future or retired types.
TYPES = """F32 F16 Q4_0 Q4_1 - - Q5_0 Q5_1 Q8_0 Q8_1 Q2_K Q3_K Q4_K Q5_K
Q6_K Q8_K IQ2_XXS IQ2_XS IQ3_XXS IQ1_S IQ4_NL IQ3_S IQ2_S IQ4_XS I8 I16 I32 I64
F64 IQ1_M BF16 - - - TQ1_0 TQ2_0 - - - MXFP4 NVFP4 Q1_0 Q2_0 F8_E4M3""".split()


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    dtype: str

    @property
    def count(self):
        return prod(self.shape)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def gguf(f, size):
    limit = min(size, MAX_HEADER)

    def read(n):
        check(f.tell() + n <= limit, "Truncated or oversized GGUF header")
        data = f.read(n)
        check(len(data) == n, "Truncated GGUF")
        return data

    def number(n=8):
        return int.from_bytes(read(n), "little")

    def skip(n):
        check(f.tell() + n <= limit, "Invalid metadata length")
        f.seek(n, 1)

    def string():
        length = number()
        check(length <= 65536, "Oversized name")
        return read(length).decode("utf-8")

    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def discard(kind, depth=0):
        check(depth < 8, "Excessive array nesting")
        if kind in sizes:
            skip(sizes[kind])
        elif kind == 8:
            skip(number())
        elif kind == 9:
            item, length = number(4), number()
            if item in sizes:
                skip(length * sizes[item])
            else:
                check(length <= MAX_COUNT, "Oversized metadata array")
                for _ in range(length):
                    discard(item, depth + 1)
        else:
            raise ValueError(f"Unknown GGUF metadata type {kind}")

    check(read(4) == b"GGUF" and number(4) in (2, 3), "Expected little-endian GGUF v2 or v3")
    count, pairs = number(), number()
    check(0 < count <= MAX_COUNT and pairs <= MAX_COUNT, "Invalid tensor or metadata count")
    meta = {}
    for _ in range(pairs):
        key, kind = string(), number(4)
        if key == "general.architecture" and kind == 8:
            meta[key] = string()
        elif (key in ("general.alignment", "split.count") or
              key.endswith((".expert_count", ".expert_used_count", ".block_count"))) and kind in (2, 4, 10):
            meta[key] = number(sizes[kind])
        else:
            discard(kind)
    check(meta.get("split.count", 1) == 1, "Split GGUF files are not supported yet")
    tensors = []
    last = 0
    for _ in range(count):
        name, rank = string(), number(4)
        check(1 <= rank <= 4, "Invalid GGUF rank")
        shape = tuple(number() for _ in range(rank))
        check(all(shape), "Empty GGUF dimension")
        code, offset = number(4), number()
        last = max(last, offset)
        dtype = TYPES[code] if code < len(TYPES) else "-"
        tensors.append(Tensor(name, shape, dtype if dtype != "-" else f"GGML_{code}"))
    align = meta.get("general.alignment", 32)
    check(align > 0 and (align & (align - 1)) == 0, "Invalid GGUF alignment")
    start = (f.tell() + align - 1) // align * align
    check(start + last < size, "GGUF tensor offset outside file")
    return tensors, meta


def safe_header(data, payload_size):
    header = json.loads(data)
    check(isinstance(header, dict), "Invalid Safetensors header")
    tensors = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        check(isinstance(info, dict), "Invalid tensor entry")
        shape, offsets = info.get("shape"), info.get("data_offsets")
        check(isinstance(shape, list) and len(shape) <= 32 and
              all(type(x) is int and x > 0 for x in shape), "Invalid tensor shape")
        check(isinstance(offsets, list) and len(offsets) == 2 and
              all(type(x) is int for x in offsets) and
              0 <= offsets[0] < offsets[1] <= payload_size, "Invalid data offsets")
        check(isinstance(info.get("dtype"), str) and info["dtype"].isidentifier(), "Invalid dtype")
        tensors.append(Tensor(name, tuple(reversed(shape)), info["dtype"]))
    return tensors


def safe_file(path):
    size = path.stat().st_size
    with path.open("rb", buffering=0) as f:
        prefix = f.read(8)
        check(len(prefix) == 8, "Truncated Safetensors file")
        n = struct.unpack("<Q", prefix)[0]
        check(0 < n <= min(MAX_HEADER, size - 8), "Invalid Safetensors header length")
        return safe_header(f.read(n), size - 8 - n), size


def shards(index):
    check(isinstance(index, dict), "Invalid index")
    mapping = index.get("weight_map")
    check(isinstance(mapping, dict) and mapping, "Missing weight_map")
    check(all(isinstance(x, str) and x.endswith(".safetensors") and
              "/" not in x and "\\" not in x and ":" not in x for x in mapping.values()),
          "Only sibling Safetensors shards are supported")
    return sorted(set(mapping.values()))


def read_shards(index, reader):
    tensors, total = [], 0
    for filename in shards(index):
        rows, size = reader(filename)
        check(all(index["weight_map"].get(t.name) == filename for t in rows),
              f"Index mismatch in {filename}")
        tensors.extend(rows)
        total += size
    check({t.name for t in tensors} == set(index["weight_map"]), "Missing indexed tensors")
    return tensors, total


def local(path):
    path = Path(path)
    if path.is_dir():
        index = path / "model.safetensors.index.json"
        path = index if index.exists() else path / "model.safetensors"
    size = path.stat().st_size
    if path.suffix.lower() == ".gguf":
        with path.open("rb") as f:
            tensors, meta = gguf(f, size)
        return tensors, size, meta
    if path.name.endswith(".index.json"):
        check(size <= MAX_HEADER, "Oversized index")
        tensors, size = read_shards(json.loads(path.read_bytes()), lambda n: safe_file(path.parent / n))
    else:
        check(path.suffix == ".safetensors", "Expected .gguf, .safetensors or .index.json")
        tensors, size = safe_file(path)
    return tensors, size, {}
