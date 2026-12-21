# GGUF Precision Lab

Which quantization layout could fit your machine? This Python CLI inspects tensor headers, checks row widths and recommends a starting layout for the model, hardware and available memory. It runs without a GPU, an inference engine or third-party runtime packages.

I built it after [quantizing Nemotron Cascade 3 on a Snapdragon laptop](https://github.com/JLuethe/nemotron-cascade-3-snapdragon). My first Q4_K_M file averaged 6.21 bits per weight. I wanted to see why and try different layouts before converting a model again.

[![Whiteboard showing GGUF Precision Lab inspecting Nemotron Cascade 3. A 1,856-weight row leaves 64 weights over in blocks of 256 and fits 58 blocks of 32. The Q4_0 expert and Q8_0 shared layout is estimated at 17.60 GiB.](docs/gguf-precision-lab.png)](docs/gguf-precision-lab.png)

[Open the full-size whiteboard](docs/gguf-precision-lab.png) · [Read the Cascade 3 example](#what-happened-with-cascade-3)

## Try it

Python 3.10 or newer. Run directly from the checkout.

```bash
git clone https://github.com/JLuethe/gguf-precision-lab.git
cd gguf-precision-lab
python3 -m gguf_lab analyze hf://nvidia/Nemotron-Labs-Cascade-3-30B-A3B
```

The `hf://` form reads a public Safetensors checkpoint. It resolves the requested revision to a commit and uses two byte ranges per shard for the length and JSON header. It refuses a full-file response if the host ignores the range. Model weights are never needed. Use `--revision` to select a branch, tag or commit.

For local files, use a GGUF, a single Safetensors file, a Safetensors index or a checkpoint directory. Local inspection works offline.

```bash
python3 -m gguf_lab analyze ./model.gguf
python3 -m gguf_lab analyze ./model.safetensors.index.json --json > report.json
```

To install the shorter command in a Python environment, run `python3 -m pip install .` and then `gguf-lab analyze ./model.gguf`.

## Get a recommendation

```bash
# Use the local CPU and currently available RAM
python3 -m gguf_lab recommend ./model.gguf

# Try a specific machine using only public model metadata
python3 -m gguf_lab recommend hf://nvidia/Nemotron-Labs-Cascade-3-30B-A3B \
  --hardware snapdragon --memory-gib 32 --context 8192
```

With 32 GiB available, both the source checkpoint and the original Cascade GGUF suggest **Q4_0 routed experts and Q8_0 shared projections**. Here is the breakdown from the GGUF.

| File contents | Original Q4_K_M | Proposed |
|---|---:|---:|
| Routed experts | 21.26 GiB | 15.39 GiB |
| Shared projections | 1.53 GiB | 2.17 GiB |
| Unchanged tensors and overhead | 0.04 GiB | 0.04 GiB |
| **Total** | **22.83 GiB** | **17.60 GiB** |

Cascade 3 has six attention layers. The planner counts paired key and value
projections even when a GGUF writer pads a matrix with trailing dimensions
of size one. At FP16 this gives 6,144 bytes per token, or 48, 96 and 192 MiB
at 8K, 16K and 32K tokens. Recurrent state still needs separate headroom.

The 32 GiB example reserves 4.80 GiB for runtime headroom in addition to the cache. This assumes CPU repacking is off. Use `--repack` to plan for an extra copy. Build a new layout from the original high-precision weights.

The default detects the host CPU without touching a GPU driver. You can specify a different CPU, shared-memory accelerator, or dedicated GPU. For a single NVIDIA GPU, for example, use `--hardware cuda --vram-gib 24` if it has 24 GiB available. The report shows rejected formats, alternatives and a clear no-fit result.

[How recommendations work](docs/recommend.md) · [Example JSON report](examples/cascade-plan-32gib.json)

## What happened with Cascade 3?

The [original GGUF report](examples/cascade-q4km.json) shows 35 Q5_0 and 11 Q8_0 routed expert tensors. Together they hold 93.02% of the stored parameters. Each mixture-of-experts layer selects six of 128 experts per token, but all 128 need space in the file.

| Row width | Blocks of 32 | Blocks of 256 |
|---:|---:|---:|
| 1,856 | 58 | 7 with 64 left |
| 2,688 | 84 | 10 with 128 left |
| 3,712 | 116 | 14 with 128 left |

Q4_K_M uses multiple formats by design. In this conversion, the 256-weight blocks used by Q4_K and Q6_K also failed to fit several important rows. The [conversion log findings](https://github.com/JLuethe/nemotron-cascade-3-snapdragon#why-the-first-gguf-was-larger-than-expected) explain why llama.cpp used other formats for those tensors.

I kept shared projections at Q8_0 and used Q4_0 for routed experts. Both formats use blocks of 32.

| Input or measurement | Size |
|---|---:|
| Original Q4_K_M file | 22.83 GiB |
| Mixed estimate from NVIDIA Safetensors headers | 17.58 GiB |
| Mixed estimate from original GGUF header | 17.60 GiB |
| [Finished mixed GGUF](examples/cascade-mixed.json) | 17.60 GiB |

The source estimate used [NVIDIA revision 69f8b67](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/tree/69f8b672dd1512d2c3025183798d2276ef400c52). The two GGUF reports come from [the published community conversions](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF). These example reports contain metadata only.

[Dino Vitale's follow-up](https://github.com/randomchaos7800-hub/inference-research/tree/master/gtx1080ti-nvdriver/cascade3-quant-v2-20261219) explored IQ4_NL for the experts. IQ4_NL and Q4_0 both store 32 weights in 18 bytes. The same storage estimate can correspond to different numerical fidelity and speed.

## How to read the estimates

- **File bits per weight** is eight times file bytes divided by the number of tensor elements. It includes headers, scales and padding. For indexed Safetensors the file sizes are summed across shards.
- **Block compatibility** checks the innermost dimension of recognized weight matrices. GGUF lists this dimension first and Safetensors lists it last. A remainder means a direct assignment of that format cannot fit every row.
- **Others unchanged** replaces only the recognized routed matrices. If no routed experts are recognized, the tool models eligible dense projections instead. A uniform Q4_K estimate is different from llama.cpp's Q4_K_M preset.
- **With shared Q8_0** also estimates Q8_0 for other eligible matrix weights, excluding common router, normalization and convolution names. A dash means that scenario was unavailable. Original file overhead and other tensor bytes stay fixed in both estimates.
- Tensor names are heuristics. The tool recognizes common GGUF `ffn_*_exps` and Hugging Face `experts.<id>.*_proj` or stacked expert names. Check the reported expert share against your model. Conversion can rename, reshape, combine or duplicate tensors and change metadata or padding. Packed checkpoints such as GPTQ and AWQ need their own layout handling.

## Scope

Supports little-endian GGUF v2/v3, including numbered local splits, local Safetensors and public Hub checkpoints with standard filenames. For split GGUF, point to any numbered shard with all siblings present. For sharded Safetensors, pass the index. Gated downloads and custom checkpoint layouts are outside this version. The parser limits each header to 128 MiB and Hub metadata responses to 16 MiB.

Memory budgets are estimates. This tool does not convert weights, execute model code, check numerical correctness or measure runtime RAM, speed or quality. It reads headers and file sizes, so it cannot verify model payload integrity.

## Development

```bash
python3 -m unittest discover -s tests -v
```

Tests use synthetic headers, simulated HTTP responses and [the 401 Cascade tensor shapes grouped by name, format and layer](tests/data/cascade-q4km.json). They reproduce the 32 GiB recommendation and check its size against the finished mixed file. No model download is required.

See the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), [llama.cpp block sizes](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/gguf-py/gguf/constants.py), [Safetensors metadata parsing](https://huggingface.co/docs/safetensors/metadata_parsing).

[MIT license](LICENSE)

## Screen a local GGUF for HexEngine v0.2

Run `python -m gguf_lab.hexengine model.gguf` to inspect a tensor directory without mapping model payloads. The JSON report groups bytes by tensor names, checks row widths and file bounds, and flags unverified architectures or matrix encodings. A split file is reported as one shard. The full model planner checks the entire shard set and rejects repeated tensor names.

For dense candidates, Q8_0 KV estimates count one copy of keys and values across layers at each context. A full read of those bytes per step assumes perfect reuse among query heads. Scratch storage, extra copies, padding and runtime workspaces are separate costs. Passing these checks does not prove the runtime can execute a model.

On the A16, predicted 4096-token payloads of 68 MiB for Llama 3.2 1B and 59.5 MiB for Qwen2.5 1.5B matched the HexEngine allocation logs. The 306 MiB Qwen3 8B estimate still needs hardware confirmation.

### Offline draft compatibility

Run `python -m gguf_lab.tokenizer TARGET.gguf CANDIDATE.gguf ...` with the first shard of each model. The CSV gives 1-based candidate order and SHA-256 digests of the tokenizer metadata only. The reader hashes typed GGUF values in bounded chunks and keeps token order. It compares vocabulary, special-token IDs, chat templates and all tokenizer fields separately. A missing field yields missing. Equal metadata is only one prerequisite for a draft. Confirm architecture, state rollback, model revision and end-to-end acceptance separately.
