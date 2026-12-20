"""Storage scenarios, not a simulation of llama-quantize's preset heuristics."""
from collections import Counter
import re
from .headers import check

# Values per block and bytes per block, including scales.
BLOCKS = {"Q4_0": (32, 18), "IQ4_NL": (32, 18), "Q5_0": (32, 22),
          "Q8_0": (32, 34), "Q4_K": (256, 144), "Q6_K": (256, 210)}

EXPERT = re.compile(r"(?:^|\.)(?:ffn_(?:up|down|gate|gate_up)_exps|experts(?:\.\d+)?\.(?:gate_up_proj|up_proj|down_proj|gate_proj|w[123]))(?:\.weight)?$")


def projection(tensor):
    return len(tensor.shape) >= 2 and (tensor.name.endswith(".weight") or EXPERT.search(tensor.name))


RAW = {"F32": 4, "F16": 2, "BF16": 2, "F64": 8}


def storage(t):
    if t.dtype in RAW:
        return t.count * RAW[t.dtype]
    block, nbytes = BLOCKS[t.dtype]
    check(t.shape[0] % block == 0, f"Invalid {t.dtype} width for {t.name}")
    return t.count // block * nbytes


def shared(t):
    excluded = r"(?:^|\.)(?:ffn_gate_inp|router|gate|conv1d|ssm_conv1d|.*norm)\.weight$"
    return not EXPERT.search(t.name) and not re.search(excluded, t.name)


def analyze(tensors, size, meta):
    check(tensors and len({x.name for x in tensors}) == len(tensors), "No tensors or duplicate names")
    total = sum(t.count for t in tensors)
    matrices = [t for t in tensors if projection(t)]
    experts = [t for t in matrices if EXPERT.search(t.name)]
    pool = sum(t.count for t in experts)
    widths = Counter(t.shape[0] for t in matrices)
    expert_widths = Counter(t.shape[0] for t in experts)
    report = {
        "metadata": meta, "file_bytes": size, "parameters": total,
        "file_bits_per_weight": 8 * size / total,
        "tensor_count": len(tensors), "formats": dict(sorted(Counter(t.dtype for t in tensors).items())),
        "expert_weights": pool, "expert_share": pool / total,
        "expert_formats": dict(sorted(Counter(t.dtype for t in experts).items())),
        "widths": [{"width": w, "matrices": widths[w], "experts": expert_widths[w],
                    "remainder_32": w % 32, "remainder_256": w % 256} for w in sorted(widths)],
        "estimates": {},
    }
    # Preserve all bytes outside the tensors being changed, including file metadata.
    targets = experts or matrices
    report["scope"] = "routed experts" if experts else "all recognized matrices"
    if not targets:
        report["warning"] = "No recognized weight matrices"
        return report
    try:
        existing = sum(storage(t) for t in targets)
    except KeyError as exc:
        report["warning"] = f"Cannot estimate storage for source type {exc.args[0]}"
        return report
    check(existing <= size, "Matrix data exceeds file size")
    for dtype, (block, nbytes) in BLOCKS.items():
        bad = sorted({t.shape[0] for t in targets if t.shape[0] % block})
        report["estimates"][dtype] = {
            "incompatible_widths": bad,
            "bytes": None if bad else size - existing + sum(t.count // block * nbytes for t in targets),
        }

    # A second scenario for full precision source checkpoints and baseline GGUFs.
    # A 2-D convolution/state or router tensor is not a dense projection.
    if experts:
        rest = [t for t in matrices if shared(t)]
        if rest and all(t.shape[0] % 32 == 0 and (t.dtype in RAW or t.dtype in BLOCKS) for t in rest):
            shared_size = sum(storage(t) for t in rest)
            check(existing + shared_size <= size, "Projection data exceeds file size")
            delta = sum(t.count // 32 * 34 for t in rest) - shared_size
            for row in report["estimates"].values():
                if row["bytes"] is not None:
                    row["with_shared_q8_bytes"] = row["bytes"] + delta
    return report
