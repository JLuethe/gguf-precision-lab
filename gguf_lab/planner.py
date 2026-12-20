"""Explainable single-device inference budgets. No inference or conversions."""

import re

from .analysis import (
    BLOCKS,
    EXPERT,
    RAW,
    analyze,
    encoded_size,
    projection,
    shared,
    storage,
)
from .hardware import CPU, DISCRETE, GIB
from .headers import check

PRIORITIES = ("balanced", "precision", "size")
# Distinguish K/V projections from fused QKV, cross-attention and other state.
KV_NAME = re.compile(r"^((?:.*\.)?)(?:attn_([kv])|([kv])_proj)\.weight$")


def cache_info(tensors, meta):
    """Return (FP16 bytes/token, attention layers, method) for a single sequence."""
    arch = meta.get("general.architecture", "")
    layers = meta.get(f"{arch}.block_count")
    parts = {"k": {}, "v": {}}
    fused = False
    for t in tensors:
        if ".indexer." in t.name:
            continue
        if t.name.endswith(("attn_qkv.weight", ".qkv_proj.weight", "query_key_value.weight")):
            fused = True
        m = KV_NAME.match(t.name)
        # GGUF exporters can retain trailing unit axes on a matrix.
        # Preserve the row and output dimensions, including width one.
        if m and len(t.shape) >= 2 and all(axis == 1 for axis in t.shape[2:]):
            parts[m[2] or m[3]][m[1]] = t.shape[1]
    keys, values = parts["k"], parts["v"]
    hybrid = any(
        t.name.endswith(("ssm_in.weight", "ssm_a", ".A_log", "linear_attn.in_proj_qkv.weight"))
        for t in tensors
    )
    complete = not layers or len(keys) == layers or hybrid
    if keys and keys.keys() == values.keys() and not fused and complete:
        # Some hybrid models have far fewer attention layers than total layers.
        width = sum(keys.values()) + sum(values.values())
        return 2 * width, len(keys), "FP16 from paired K/V projection shapes"

    # Standard decoder attention fallback when only fused QKV projections exist.
    heads = meta.get(f"{arch}.attention.head_count")
    kv_heads = meta.get(f"{arch}.attention.head_count_kv")
    embedding = meta.get(f"{arch}.embedding_length")
    key_width = meta.get(f"{arch}.attention.key_length")
    if not key_width and embedding and heads and embedding % heads == 0:
        key_width = embedding // heads
    value_width = meta.get(f"{arch}.attention.value_length", key_width)
    if layers and kv_heads and key_width and value_width:
        per_token = 2 * layers * kv_heads * (key_width + value_width)
        return per_token, layers, "FP16 from head metadata assuming attention in every layer"
    return None, None, "unknown"


def policy(hardware, moe, priority, roomy):
    """Return the candidates in evaluation order, with no speed or accuracy claims."""
    arm = hardware in ("arm64", "snapdragon")
    adreno = hardware == "adreno-opencl"
    if priority == "precision":
        order = ["Q8_0", "Q6_K", "Q5_0", "Q4_K", "IQ4_NL", "Q4_0"]
        reason = "Prefer wider weight formats within budget. Validate fidelity separately."
    elif priority == "size":
        order = ["Q4_0", "Q4_K", "IQ4_NL", "Q5_0", "Q6_K", "Q8_0"]
        reason = "Minimize weight storage, using Q4_0 to break 4.5-bit ties."
    else:
        if (arm and moe) or adreno:
            order = ["Q4_0", "Q4_K", "IQ4_NL", "Q5_0", "Q6_K", "Q8_0"]
            reason = (
                "The Adreno profile starts with the smaller of its two allowed formats."
                if adreno
                else "On ARM CPUs the balanced policy starts with Q4_0 to keep routed experts compact."
            )
        else:
            order = ["Q4_K", "Q5_0", "Q4_0", "IQ4_NL", "Q6_K", "Q8_0"]
            reason = "Try Q4_K on aligned rows, then Q5_0 or Q4_0 for smaller blocks."
        if roomy:
            order.remove("Q8_0")
            order.insert(0, "Q8_0")
            reason = "Q8_0 uses at most half the weight budget, so try the wider format first."
    return order, reason


def layouts(report, shared_targets, profile, priority, budget):
    """Keep shared projections at Q8_0 first, then try two explicit compact options."""
    estimates = report["estimates"]
    separate = "with_shared_q8_bytes" in estimates["Q8_0"]
    field = "with_shared_q8_bytes" if separate else "bytes"
    q8 = estimates["Q8_0"].get(field)
    order, reason = policy(
        profile, bool(report["expert_weights"]), priority, q8 is not None and 2 * q8 <= budget
    )
    rows = [(code, "Q8_0" if separate else None, estimates[code].get(field)) for code in order]
    if separate:
        # All three shared formats use blocks of 32 weights.
        shared_q8 = encoded_size(shared_targets, "Q8_0")
        for code in ("Q5_0", "Q4_0"):
            diff = shared_q8 - encoded_size(shared_targets, code)
            rows.append(("Q4_0", code, estimates["Q4_0"][field] - diff))
    if priority == "size":
        rows.sort(key=lambda row: row[2] if row[2] is not None else float("inf"))
    return rows, reason


def file_breakdown(size, scope, targets, shared_targets, selected):
    """Account for every input byte, including unchanged tensors and file overhead."""
    groups = [(scope, targets, selected["format"])]
    if selected["shared_format"]:
        groups.append(("shared projections", shared_targets, selected["shared_format"]))
    rows = []
    for name, matrices, code in groups:
        rows.append(
            {
                "group": name,
                "format": code,
                "input_bytes": sum(storage(t) for t in matrices),
                "proposed_bytes": encoded_size(matrices, code),
            }
        )
    kept = size - sum(row["input_bytes"] for row in rows)
    rows.append(
        {
            "group": "unchanged tensors and overhead",
            "format": None,
            "input_bytes": kept,
            "proposed_bytes": kept,
        }
    )
    check(
        kept >= 0 and sum(row["proposed_bytes"] for row in rows) == selected["weight_bytes"],
        "Inconsistent weight totals",
    )
    return rows


def plan(
    tensors,
    size,
    meta,
    hardware,
    *,
    context=None,
    reserve=None,
    kv=None,
    priority="balanced",
    repack=False,
):
    """All memory arguments and result sizes are in bytes."""
    check(priority in PRIORITIES, "Unknown priority")
    check(hardware.available >= 0, "Negative memory")
    check(reserve is None or reserve >= 0, "Negative reserve")
    check(kv is None or kv >= 0, "Negative cache")
    check(not repack or hardware.profile in CPU, "--repack is a CPU-only planning option")
    check(
        not meta.get("source.packed")
        and not any(t.name.endswith((".qweight", ".qzeros", ".weight_scale_inv")) for t in tensors),
        "Packed source weights need a dedicated layout reader. Use the original checkpoint.",
    )
    check(
        not meta.get("source.multimodal"),
        "Multimodal memory is unsupported. Use a text-only checkpoint.",
    )
    arch = meta.get("general.architecture", "unspecified")
    context_limit = meta.get(f"{arch}.context_length")
    if context is None:
        context = min(8192, context_limit or 8192)
    check(context > 0, "Context must be positive")
    check(
        not context_limit or context <= context_limit,
        f"Context exceeds the declared {context_limit} tokens. Choose a shorter --context.",
    )

    report = analyze(tensors, size, meta)
    moe = bool(report["expert_weights"])
    check(
        moe or not meta.get(f"{arch}.expert_count"),
        "Model declares experts but none were recognized. No dense fallback.",
    )
    check(bool(report["estimates"]), report.get("warning", "No usable matrices"))
    per_token, attention_layers, method = cache_info(tensors, meta)
    if kv is None:
        check(per_token is not None, "Cannot infer K/V size. Set --kv-gib for the entire context.")
        kv = per_token * context
    else:
        method = "manual cache allowance"
    capacity = hardware.available
    if reserve is None:
        if hardware.profile in DISCRETE:
            reserve = max(GIB, (capacity + 9) // 10)
        else:
            reserve = max(2 * GIB, (capacity * 15 + 99) // 100)
    copies = 2 if repack else 1
    budget = max(0, capacity - reserve - kv) // copies

    # Keep unrecognized small weights as-is. Never silently substitute a block type.
    shared_targets = [t for t in tensors if projection(t) and shared(t)] if moe else []
    rows, policy_reason = layouts(report, shared_targets, hardware.profile, priority, budget)
    candidates = []
    for dtype, shared_format, weight in rows:
        remainder = report["estimates"][dtype]["incompatible_widths"]
        reason = None
        if remainder:
            reason = f"Block {BLOCKS[dtype][0]} does not fit row widths " + ", ".join(
                map(str, remainder)
            )
        elif hardware.profile == "adreno-opencl" and (
            dtype not in ("Q4_0", "Q8_0") or shared_format == "Q5_0"
        ):
            reason = "Excluded by the conservative Adreno OpenCL profile"
        need = None if weight is None else weight * copies + kv + reserve
        if reason is None and need > capacity:
            diff = need - capacity
            shortage = f"{diff / GIB:.3f} GiB" if diff >= GIB // 1000 else f"{diff:,} bytes"
            reason = f"Over budget by {shortage}"
        candidates.append(
            {
                "format": dtype,
                "shared_format": shared_format,
                "weight_bytes": weight,
                "planned_bytes": need,
                "remaining_bytes": capacity - need if need is not None else None,
                "eligible": reason is None,
                "reason": reason,
            }
        )

    selected = next((row for row in candidates if row["eligible"]), None)
    breakdown = []
    warnings = []
    reasons = []
    if moe:
        reasons.append(
            f"Routed experts hold {report['expert_share']:.2%} of weights. "
            "All experts must be stored, including inactive ones."
        )
        if selected and selected["shared_format"] == "Q8_0":
            reasons.append("Use Q8_0 on shared projections and keep small tensors unchanged.")
        elif selected and selected["shared_format"]:
            warnings.append(
                "Shared projections use fewer bits to save space. Check fidelity on held-out tasks."
            )
        elif selected and shared_targets:
            warnings.append(
                "Some shared matrices cannot use Q8_0. All other weights stay as stored."
            )
    else:
        reasons.append("No routed experts found. Apply one format to recognized matrices.")
    if any(t.name.endswith(("ssm_in.weight", "ssm_a", ".A_log")) for t in tensors):
        warnings.append("Hybrid model. Include recurrent state in the runtime reserve.")
    if any(".indexer." in t.name for t in tensors):
        warnings.append(
            "Account for extra indexer memory in the reserve. Indexer projections stay unchanged."
        )
    for t in tensors:
        if t.name.endswith("per_layer_token_embd.weight"):
            reasons.append(
                f"Keep the separate per-layer embedding table in {t.dtype} "
                f"({t.count / report['parameters']:.2%} of stored elements)."
            )
    if hardware.profile in CPU and not repack:
        warnings.append(
            "One weight copy assumed. Use --no-repack in llama.cpp or recheck with --repack."
        )
    if hardware.profile == "adreno-opencl":
        warnings.append(
            "Only Q4_0 and Q8_0 considered. Verify indexed expert placement on your build."
        )
    if hardware.profile in DISCRETE:
        warnings.append(
            "Single GPU only. Host memory and multi-device offload are outside this budget."
        )
    if any(t.dtype not in RAW for t in tensors if projection(t)):
        warnings.append("For a new layout, convert from the original high-precision weights.")
        if selected and selected["weight_bytes"] > size:
            warnings.append(
                "The current file is smaller than this proposal. Benchmark it as a control."
            )
    if selected:
        if selected["remaining_bytes"] < capacity // 20:
            warnings.append(
                "Less than 5% remains after the reserve. Test peak memory before committing."
            )
        reasons.append(policy_reason)
        chosen = selected["format"]
        reasons.append(
            f"{chosen} uses {BLOCKS[chosen][0]}-weight blocks that fit every target row."
        )
        targets = [
            t for t in tensors if projection(t) and (EXPERT.search(t.name) if moe else shared(t))
        ]
        breakdown = file_breakdown(size, report["scope"], targets, shared_targets, selected)
        if chosen == "Q4_0" and any(
            row["format"] == "IQ4_NL"
            and row["eligible"]
            and row["weight_bytes"] == selected["weight_bytes"]
            for row in candidates
        ):
            reasons.append("IQ4_NL uses the same space. Compare quality and speed on your backend.")
        if all(t.dtype == chosen for t in targets) and (
            not selected["shared_format"]
            or all(t.dtype == selected["shared_format"] for t in shared_targets)
        ):
            reasons.append("The input already matches this layout.")
    else:
        over = [row for row in candidates if row["reason"].startswith("Over budget")]
        if over:
            least = min(over, key=lambda row: row["planned_bytes"])
            warnings.append(
                f"The smallest allowed layout needs {least['planned_bytes'] / GIB:.3f} GiB "
                "with this reserve. Free memory or reduce context and check again."
            )
        else:
            warnings.append(
                "No allowed format covers these widths. Review the weights individually."
            )
    return {
        "status": "recommended" if selected else "no_fit",
        "architecture": arch,
        "model_kind": "moe" if moe else "dense",
        "input_bytes": size,
        "parameters": report["parameters"],
        "source_revision": meta.get("revision"),
        "expert_share": report["expert_share"],
        "source_parts": meta.get("split.count", meta.get("source.parts", 1)),
        "target": report["scope"],
        "hardware": hardware.profile,
        "priority": priority,
        "memory": {
            "pool": hardware.pool,
            "source": hardware.source,
            "available_bytes": capacity,
            "reserve_bytes": reserve,
            "context": context,
            "attention_layers": attention_layers,
            "kv_bytes": kv,
            "kv_method": method,
            "weight_copies": copies,
            "weight_budget_bytes": budget,
        },
        "recommendation": selected,
        "file_breakdown": breakdown,
        "candidates": candidates,
        "reasons": reasons,
        "warnings": warnings,
    }
