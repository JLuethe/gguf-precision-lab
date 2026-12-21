"""Compare exact GGUF tokenizer metadata without loading model tensors."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

from .headers import gguf


def fingerprint(path):
    fields = {}
    with path.open("rb") as stream:
        _, meta = gguf(stream, path.stat().st_size, tokenizer=fields)
    return meta.get("general.architecture", ""), fields


def compare(a, b):
    def status(keys):
        if not keys or any(k not in a or k not in b for k in keys):
            return "missing"
        return "equal" if all(a[k] == b[k] for k in keys) else "different"

    keys = a.keys() | b.keys()
    return (status(["tokenizer.ggml.tokens"]),
            status([k for k in keys if k.endswith("_token_id")]),
            status([k for k in keys if "chat_template" in k]),
            status(keys))


def digest(fields):
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest() if fields else ""


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("target", type=Path)
    p.add_argument("candidates", type=Path, nargs="+")
    args = p.parse_args()
    arch, target = fingerprint(args.target)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("target candidate ordinal vocabulary special_ids template all_fields target_sha256 candidate_sha256".split())
    for i, path in enumerate(args.candidates, 1):
        name, candidate = fingerprint(path)
        out.writerow([arch, name, i, *compare(target, candidate), digest(target), digest(candidate)])
