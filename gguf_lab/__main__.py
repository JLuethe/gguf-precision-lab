import argparse
import json
import sys
from http.client import HTTPException
from .analysis import analyze
from .headers import local
from .hub import remote


def display(r):
    def gib(n):
        return f"{n / 2**30:,.2f} GiB"

    arch = r["metadata"].get("general.architecture", "unspecified")
    print("Architecture     ", ascii(arch)[1:-1])
    for key, label in (("block_count", "Layers"), ("expert_count", "Experts per layer"),
                       ("expert_used_count", "Selected experts")):
        if f"{arch}.{key}" in r["metadata"]:
            print(f"{label:<18}" + str(r["metadata"][f"{arch}.{key}"]))
    if "revision" in r["metadata"]:
        print("Hub revision     ", r["metadata"]["revision"])
    print(f"Parameters        {r['parameters']:,}")
    print(f"File size         {gib(r['file_bytes'])}   ({r['file_bits_per_weight']:.3f} bits/weight)")
    for name, key in [("Tensor types", "formats"), ("Expert types", "expert_formats")]:
        if r[key]:
            print(f"{name:<18}" + "  ".join(f"{t} × {n}" for t, n in r[key].items()))
    if r["expert_weights"]:
        print(f"Routed experts    {r['expert_weights']:,} weights ({r['expert_share']:.2%})")
    print("\nRow width   Matrices   Expert tensors   Block 32   Block 256")
    for w in r["widths"]:
        def fit(n):
            return f"+{n} left" if n else "fits"
        print(f"{w['width']:9,} {w['matrices']:10} {w['experts']:16} "
              f"{fit(w['remainder_32']):>10} {fit(w['remainder_256']):>11}")
    if r.get("warning"):
        print(r["warning"])
        return
    print("\nEstimated file size varying " + r["scope"])
    print("Format    Others unchanged    With shared Q8_0")
    for name, item in r["estimates"].items():
        if item["bytes"] is None:
            print(f"{name:<10}incompatible widths: " + ", ".join(map(str, item["incompatible_widths"])))
        else:
            other = gib(item["with_shared_q8_bytes"]) if "with_shared_q8_bytes" in item else "—"
            print(f"{name:<10}{gib(item['bytes']):>16}  {other:>18}")
    print("Estimates preserve source overhead. Presets and runtime RAM may differ.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Inspect GGUF or Safetensors metadata without inference.")
    parser.add_argument("action", choices=["analyze"])
    parser.add_argument("source", help="File, checkpoint directory or hf://owner/model")
    parser.add_argument("--revision", default="main", help="Hugging Face branch, tag or commit")
    parser.add_argument("--json", action="store_true", help="Write machine-readable output")
    args = parser.parse_args(argv)
    try:
        if args.source.startswith("hf://"):
            data = remote(args.source[5:], args.revision)
        else:
            data = local(args.source)
        report = analyze(*data)
    except (ValueError, OSError, KeyError, TypeError, OverflowError, HTTPException) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=True))
    else:
        display(report)


if __name__ == "__main__":
    sys.exit(main())
