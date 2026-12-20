import argparse
import json
import math
import sys
from http.client import HTTPException

from .analysis import analyze
from .hardware import CPU, GIB, PROFILES, resolve
from .headers import local
from .hub import remote
from .planner import PRIORITIES, plan


def display(r):
    def gib(n):
        return f"{n / 2**30:,.2f} GiB"

    arch = r["metadata"].get("general.architecture", "unspecified")
    print("Architecture     ", ascii(arch)[1:-1])
    for key, label in (
        ("block_count", "Layers"),
        ("expert_count", "Experts per layer"),
        ("expert_used_count", "Selected experts"),
    ):
        if f"{arch}.{key}" in r["metadata"]:
            print(f"{label:<18}" + str(r["metadata"][f"{arch}.{key}"]))
    if "revision" in r["metadata"]:
        print("Hub revision     ", r["metadata"]["revision"])
    print(f"Parameters        {r['parameters']:,}")
    print(
        f"File size         {gib(r['file_bytes'])}   ({r['file_bits_per_weight']:.3f} bits/weight)"
    )
    for name, key in [("Tensor types", "formats"), ("Expert types", "expert_formats")]:
        if r[key]:
            print(f"{name:<18}" + "  ".join(f"{t} × {n}" for t, n in r[key].items()))
    if r["expert_weights"]:
        print(f"Routed experts    {r['expert_weights']:,} weights ({r['expert_share']:.2%})")
    print("\nRow width   Matrices   Expert tensors   Block 32   Block 256")
    for w in r["widths"]:

        def fit(n):
            return f"+{n} left" if n else "fits"

        print(
            f"{w['width']:9,} {w['matrices']:10} {w['experts']:16} "
            f"{fit(w['remainder_32']):>10} {fit(w['remainder_256']):>11}"
        )
    if r.get("warning"):
        print(r["warning"])
        return
    print("\nEstimated file size varying " + r["scope"])
    print("Format    Others unchanged    With shared Q8_0")
    for name, item in r["estimates"].items():
        if item["bytes"] is None:
            print(
                f"{name:<10}incompatible widths: "
                + ", ".join(map(str, item["incompatible_widths"]))
            )
        else:
            other = gib(item["with_shared_q8_bytes"]) if "with_shared_q8_bytes" in item else "—"
            print(f"{name:<10}{gib(item['bytes']):>16}  {other:>18}")
    print("Estimates preserve source overhead. Presets and runtime RAM may differ.")


def show_plan(result):
    m = result["memory"]
    rec = result["recommendation"]
    print(
        f"{ascii(result['architecture'])[1:-1]}  /  {result['model_kind']}  /  "
        f"{result['hardware']}  /  {result['priority']}"
    )
    if result["source_parts"] > 1:
        print(f"Combined {result['source_parts']} model shards.")
    if result["source_revision"]:
        print("Hub revision     ", result["source_revision"])
    if rec:
        shared = f" + {rec['shared_format']} shared projections" if rec["shared_format"] else ""
        print(f"Try {rec['format']} for {result['target']}{shared}")
        print(
            f"Estimated weights {rec['weight_bytes'] / GIB:.2f} GiB   "
            f"Headroom {rec['remaining_bytes'] / GIB:.2f} GiB"
        )
        print(f"\n{'File contents':<33}{'Format':<12}{'Input':>10}{'Proposed':>14}")
        for row in result["file_breakdown"]:
            print(
                f"{row['group'].capitalize():<33}{row['format'] or 'as stored':<12}"
                f"{row['input_bytes'] / GIB:>6.2f} GiB{row['proposed_bytes'] / GIB:>10.2f} GiB"
            )
        print(
            f"{'Total':<45}{result['input_bytes'] / GIB:>6.2f} GiB{rec['weight_bytes'] / GIB:>10.2f} GiB"
        )
    else:
        print("No layout fits this plan.")
    print(f"\nAvailable {m['pool']}   {m['available_bytes'] / GIB:.2f} GiB ({m['source']})")
    print(f"Runtime reserve   {m['reserve_bytes'] / GIB:.2f} GiB")
    print(
        f"KV cache          {m['kv_bytes'] / GIB:.3f} GiB for {m['context']:,} tokens "
        f"({m['kv_method']})"
    )
    if m["attention_layers"] and m["kv_method"].startswith("FP16"):
        print(f"Attention layers  {m['attention_layers']}")
    copies = "1 copy" if m["weight_copies"] == 1 else "2 copies, including repacking"
    print(f"Weight budget     {m['weight_budget_bytes'] / GIB:.2f} GiB per copy ({copies})")
    mixed = any(row["shared_format"] for row in result["candidates"])
    column = "Experts / shared" if mixed else "Format"
    print(f"\n{column:<19}   Weights   Total incl. reserve    Decision")
    for row in result["candidates"]:
        weights, total = row["weight_bytes"], row["planned_bytes"]
        amounts = (
            f"{weights / GIB:>8.2f} GiB  {total / GIB:>9.2f} GiB"
            if weights is not None
            else "        —              —   "
        )
        decision = row["reason"] or ("try first" if rec == row else "alternative")
        name = row["format"] + (" / " + row["shared_format"] if mixed else "")
        print(f"{name:<19}{amounts}       {decision}")
    print()
    for line in result["reasons"] + result["warnings"]:
        print("- " + line)
    print("Planning estimates only. Verify memory, speed and task quality on your hardware.")


def gib_arg(value):
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 2**32:
        raise argparse.ArgumentTypeError("expected a finite, nonnegative number of GiB")
    return int(number * GIB)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Inspect model metadata and plan quantization.")
    cmds = parser.add_subparsers(dest="action", required=True)
    analyze_cmd = cmds.add_parser("analyze", help="Inspect tensor headers and block alignment")
    recommend = cmds.add_parser("recommend", help="Rank compatible layouts for one device")
    for cmd in (analyze_cmd, recommend):
        cmd.add_argument("source", help="File, checkpoint directory or hf://owner/model")
        cmd.add_argument("--revision", default="main", help="Hugging Face branch, tag or commit")
        cmd.add_argument("--json", action="store_true", help="Write machine-readable output")
    recommend.add_argument(
        "--hardware",
        choices=PROFILES,
        default="auto",
        help="Default detects the host CPU without probing accelerators",
    )
    pool = recommend.add_mutually_exclusive_group()
    pool.add_argument(
        "--memory-gib",
        type=gib_arg,
        metavar="N",
        help="Available RAM or unified memory in GiB (default: detect)",
    )
    pool.add_argument(
        "--vram-gib",
        type=gib_arg,
        metavar="N",
        help="Available VRAM on one discrete CUDA or Vulkan device",
    )
    recommend.add_argument(
        "--reserve-gib",
        type=gib_arg,
        metavar="N",
        help="Budget for buffers, state and safety margin in GiB",
    )
    recommend.add_argument(
        "--context", type=int, help="Tokens for one sequence (default: up to 8192)"
    )
    recommend.add_argument(
        "--kv-gib",
        type=gib_arg,
        metavar="N",
        help="Override the total KV cache in GiB for this context",
    )
    recommend.add_argument(
        "--repack", action="store_true", help="Allow an extra weight copy on CPU"
    )
    recommend.add_argument("--priority", choices=PRIORITIES, default="balanced")
    args = parser.parse_args(argv)
    planning = args.action == "recommend"
    try:
        if planning:
            hardware = resolve(args.hardware, args.memory_gib, args.vram_gib)
            if args.repack and hardware.profile not in CPU:
                parser.error("--repack is a CPU-only planning option")
            if args.context is not None and not 0 < args.context <= 2**31 - 1:
                parser.error("--context must be a positive 32-bit integer")
        if args.source.startswith("hf://"):
            data = remote(args.source[5:], args.revision, config=planning)
        else:
            data = local(args.source, config=planning)
        if planning:
            report = plan(
                *data,
                hardware,
                context=args.context,
                reserve=args.reserve_gib,
                kv=args.kv_gib,
                priority=args.priority,
                repack=args.repack,
            )
        else:
            report = analyze(*data)
    except (ValueError, OSError, KeyError, TypeError, OverflowError, HTTPException) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=True))
    elif planning:
        show_plan(report)
    else:
        display(report)
    return 1 if planning and report["status"] == "no_fit" else 0


if __name__ == "__main__":
    sys.exit(main())
