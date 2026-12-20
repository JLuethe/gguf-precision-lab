"""Read GGUF directories to screen single-file inputs for HexEngine v0.2."""
import argparse
import json
from collections import Counter
from pathlib import Path

from .analysis import storage
from .headers import check, gguf

WEIGHTS = {"Q4_0", "Q4_1", "Q4_K", "Q6_K", "Q8_0"}


def inspect(path):
    path = Path(path)
    offsets = []
    size = path.stat().st_size
    with path.open("rb") as f:
        rows, meta = gguf(f, size, directory=offsets)
    align = meta.get("general.alignment", 32)
    arch = meta.get("general.architecture", "")
    blockers = []
    if arch not in {"llama", "qwen2", "qwen3"} or meta.get(f"{arch}.expert_count", 0):
        blockers.append("Requires a supported dense architecture")
    if meta.get("split.count", 1) > 1:
        blockers.append("Shard only. Supply a complete single file")
    groups = Counter()
    names = set()
    end = min(offsets)
    header = end
    padding = 0
    for start, t in sorted(zip(offsets, rows), key=lambda x: x[0]):
        check(t.name not in names, f"Duplicate tensor {t.name}")
        names.add(t.name)
        check(start % align == 0, f"Unaligned tensor {t.name}")
        check(start >= end, f"Overlapping tensor {t.name}")
        padding += start - end
        try:
            length = storage(t)
        except KeyError as exc:
            raise ValueError(f"Unknown storage for {t.dtype}") from exc
        end = start + length
        check(end <= size, f"Truncated tensor {t.name}")
        if len(t.shape) >= 2 and t.dtype not in WEIGHTS:
            blockers.append(f"{t.name} has unverified matrix encoding {t.dtype}")
        if t.name.startswith(("token_embd.", "output.")):
            group = "embedding_or_head"
        elif ".attn_" in t.name:
            group = "attention"
        elif ".ffn_" in t.name:
            group = "ffn"
        else:
            group = "other"
        groups[group] += length
    report = dict(architecture=arch, file_bytes=size, tensor_count=len(rows),
                  metadata_and_alignment_bytes=header, inter_tensor_gap_bytes=padding,
                  trailing_bytes=size-end, tensor_bytes=dict(groups), screening_flags=blockers)
    layers = meta.get(f"{arch}.block_count")
    heads = meta.get(f"{arch}.attention.head_count")
    kv = meta.get(f"{arch}.attention.head_count_kv", heads)
    dim = meta.get(f"{arch}.embedding_length")
    if not blockers and all((layers, heads, kv, dim)) and dim % heads == 0:
        key = meta.get(f"{arch}.attention.key_length", dim // heads)
        value = meta.get(f"{arch}.attention.value_length", dim // heads)
        if key % 32 == value % 32 == 0:
            per_token = layers * kv * ((key + value) // 32) * 34
            report["q8_kv_payload_bytes"] = {
                n: per_token*n for n in (512, 2048, 4096, 8192)
            }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="+", type=Path)
    print(json.dumps({str(p): inspect(p) for p in parser.parse_args().file}, indent=2))
