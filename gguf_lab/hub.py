"""Read public Hugging Face Safetensors headers using bounded HTTP ranges."""
import json
from urllib.parse import quote
from urllib.request import Request, urlopen
import re

from .headers import MAX_HEADER, check, read_shards, safe_header

HUB = "https://huggingface.co"


def metadata(url):
    with urlopen(url, timeout=30) as response:
        data = response.read(16 * 1024**2 + 1)
    check(len(data) <= 16 * 1024**2, "Metadata response exceeds 16 MiB")
    return json.loads(data)


def byte_range(url, start, end):
    request = Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=30) as response:
        span = response.headers.get("Content-Range", "")
        match = re.fullmatch(rf"bytes {start}-{end}/(\d+)", span)
        check(response.status == 206 and match, "Server did not honor byte range, refusing full download")
        size = int(match[1])
        data = response.read(end - start + 1)
        check(len(data) == end - start + 1, "Incomplete range")
        return data, size


def remote(repo, revision="main"):
    check(re.fullmatch(r"[\w.-]+/[\w.-]+", repo) and ".." not in repo, "Use hf://owner/model")
    info = metadata(f"{HUB}/api/models/{repo}/revision/{quote(revision, safe='')}")
    commit = info["sha"]
    check(re.fullmatch("[0-9a-f]{40}", commit), "Missing model revision")
    prefix = f"{HUB}/{repo}/resolve/{commit}/"
    names = {s["rfilename"] for s in info["siblings"]}
    meta = {"revision": commit}
    config = info.get("config") or {}
    if config.get("model_type"):
        meta["general.architecture"] = config["model_type"]

    def read_one(name):
        url = prefix + quote(name, safe="")
        prefix_bytes, size = byte_range(url, 0, 7)
        length = int.from_bytes(prefix_bytes, "little")
        check(0 < length <= min(MAX_HEADER, size - 8), "Invalid header size")
        data, total = byte_range(url, 8, 7 + length)
        check(total == size, "Shard size changed")
        return safe_header(data, size - length - 8), size

    index = "model.safetensors.index.json"
    if index in names:
        tensors, size = read_shards(metadata(prefix + index), read_one)
    else:
        check("model.safetensors" in names, "No standard Safetensors checkpoint at this revision")
        tensors, size = read_one("model.safetensors")
    return tensors, size, meta
