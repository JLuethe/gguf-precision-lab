"""Storage scenarios, not a simulation of llama-quantize's preset heuristics."""

import re
from collections import Counter

from .headers import check

# Values per block and bytes per block, including scales.
BLOCKS = {
    "Q4_0": (32, 18),
    "IQ4_NL": (32, 18),
    "Q5_0": (32, 22),
    "Q8_0": (32, 34),
    "Q4_K": (256, 144),
    "Q6_K": (256, 210),
}

# Also account for these existing GGUF encodings when comparing alternative layouts.
STORED = {
    **BLOCKS,
    "Q4_1": (32, 20),
    "Q5_1": (32, 24),
    "Q8_1": (32, 36),
    "Q2_K": (256, 84),
    "Q3_K": (256, 110),
    "Q5_K": (256, 176),
    "Q8_K": (256, 292),
    "IQ4_XS": (256, 136),
    "IQ3_XXS": (256, 98),
    "IQ3_S": (256, 110),
    "IQ2_XXS": (256, 66),
    "IQ2_XS": (256, 74),
    "IQ2_S": (256, 82),
    "IQ1_S": (256, 50),
    "IQ1_M": (256, 56),
    "MXFP4": (32, 17),
    "NVFP4": (64, 36),
    "TQ1_0": (256, 54),
    "TQ2_0": (256, 66),
    "Q1_0": (128, 18),
    "Q2_0": (64, 18),
    "F8_E4M3": (1, 1),
}

EXPERT = re.compile(
    r"(?:^|\.)(?:ffn_(?:up|down|gate|gate_up)_exps|experts(?:\.\d+)?\.(?:gate_up_proj|up_proj|down_proj|gate_proj|w[123]))(?:\.weight)?$"
)


def projection(tensor):
    return len(tensor.shape) >= 2 and (
        tensor.name.endswith(".weight") or EXPERT.search(tensor.name)
    )


RAW = {"F32": 4, "F16": 2, "BF16": 2, "F64": 8}


def storage(t):
    if t.dtype in RAW:
        return t.count * RAW[t.dtype]
    block, nbytes = STORED[t.dtype]
    check(t.shape[0] % block == 0, f"Invalid {t.dtype} width for {t.name}")
    return t.count // block * nbytes


def encoded_size(tensors, dtype):
    """Byte count for a layout after verifying every row tiles the requested block."""
    block, nbytes = BLOCKS[dtype]
    return sum(t.count // block * nbytes for t in tensors)


def shared(t):
    # Keep separate n-gram embedding tables, indexers, routers and state tensors intact.
    if ".indexer." in t.name:
        return False
    excluded = r"(?:^|\.)(?:ffn_gate_inp(?:_shexp)?|shared_expert_gate|router|gate|(?:\w+_)?conv1d|per_layer_token_embd|[^.]*norm)\.weight$"
    return not EXPERT.search(t.name) and not re.search(excluded, t.name)


def analyze(tensors, size, meta):
    check(
        tensors and len({x.name for x in tensors}) == len(tensors), "No tensors or duplicate names"
    )
    total = sum(t.count for t in tensors)
    matrices = [t for t in tensors if projection(t)]
    experts = [t for t in matrices if EXPERT.search(t.name)]
    pool = sum(t.count for t in experts)
    widths = Counter(t.shape[0] for t in matrices)
    expert_widths = Counter(t.shape[0] for t in experts)
    report = {
        "metadata": meta,
        "file_bytes": size,
        "parameters": total,
        "file_bits_per_weight": 8 * size / total,
        "tensor_count": len(tensors),
        "formats": dict(sorted(Counter(t.dtype for t in tensors).items())),
        "expert_weights": pool,
        "expert_share": pool / total,
        "expert_formats": dict(sorted(Counter(t.dtype for t in experts).items())),
        "widths": [
            {
                "width": w,
                "matrices": widths[w],
                "experts": expert_widths[w],
                "remainder_32": w % 32,
                "remainder_256": w % 256,
            }
            for w in sorted(widths)
        ],
        "estimates": {},
    }
    # Preserve all bytes outside the tensors being changed, including file metadata.
    targets = experts or [t for t in matrices if shared(t)]
    report["scope"] = "routed experts" if experts else "recognized dense projections"
    if not targets:
        report["warning"] = "No recognized weight matrices"
        return report
    try:
        existing = sum(storage(t) for t in targets)
    except KeyError as exc:
        report["warning"] = f"Cannot estimate storage for source type {exc.args[0]}"
        return report
    check(existing <= size, "Matrix data exceeds file size")
    for dtype, (block, _) in BLOCKS.items():
        bad = sorted({t.shape[0] for t in targets if t.shape[0] % block})
        report["estimates"][dtype] = {
            "incompatible_widths": bad,
            "bytes": None if bad else size - existing + encoded_size(targets, dtype),
        }

    # A second scenario for full precision source checkpoints and baseline GGUFs.
    # A 2-D convolution/state or router tensor is not a dense projection.
    if experts:
        rest = [t for t in matrices if shared(t)]
        if rest and all(
            t.shape[0] % 32 == 0 and (t.dtype in RAW or t.dtype in STORED) for t in rest
        ):
            shared_size = sum(storage(t) for t in rest)
            check(existing + shared_size <= size, "Projection data exceeds file size")
            delta = encoded_size(rest, "Q8_0") - shared_size
            for row in report["estimates"].values():
                if row["bytes"] is not None:
                    row["with_shared_q8_bytes"] = row["bytes"] + delta
    return report
