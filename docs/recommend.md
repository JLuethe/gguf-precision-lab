# Choosing a quantization layout

Run `gguf-lab recommend` to pick a starting layout for a **single model, one sequence and one memory pool**. It uses tensor shapes, an explicit ranking policy and a memory budget. It never starts a model, compiles a kernel or benchmarks a device.

From a checkout, substitute `python3 -m gguf_lab` for `gguf-lab` below.

## Examples

```bash
# Detect this host's CPU and available RAM
gguf-lab recommend ./model.gguf

# Try a specific laptop budget before downloading the weights
gguf-lab recommend hf://nvidia/Nemotron-Labs-Cascade-3-30B-A3B \
  --hardware snapdragon --memory-gib 32 --context 8192

# Budget for a single GPU, with 24 GiB actually available
gguf-lab recommend ./model.gguf --hardware cuda --vram-gib 24 --context 16384

# Allow two CPU weight copies and prioritize wider formats
gguf-lab recommend ./model.gguf --repack --priority precision --json

# Plan for an explicit memory allowance and an externally measured cache size
gguf-lab recommend ./model.gguf --hardware metal --memory-gib 26 \
  --reserve-gib 4 --context 32768 --kv-gib 1.5
```

For a split GGUF, point the command at any numbered sibling in the same directory. For sharded Safetensors, use the index or checkpoint directory. The Hub reader and standard local Safetensors reader use the optional `config.json` for model limits and attention dimensions. They never import Python from a checkpoint.

## Worked example

We inspected [the 22.83 GiB Cascade 3 GGUF](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/blob/main/cascade-3-Q4_K_M.gguf) using a Snapdragon CPU profile, 8,192 tokens and one weight copy. These are example budgets for memory **available to inference**, not installed capacities.

| Available RAM | First layout to try (experts / shared) | Estimated weight file | Planned total with reserve |
|---:|---|---:|---:|
| 16 GiB | None fits | — | — |
| 20 GiB | Q4_0 / Q5_0 | 16.83 GiB | 19.88 GiB |
| 24 GiB | Q4_0 / Q8_0 | 17.60 GiB | 21.25 GiB |
| 32 GiB | Q4_0 / Q8_0 | 17.60 GiB | 22.45 GiB |
| 32 GiB with `--repack` | None fits the two-copy allowance | — | — |

The [full 32 GiB report](../examples/cascade-plan-32gib.json) shows how the allocation changes. Q4_0 saves 5.87 GiB on the expert pool. Q8_0 adds 0.64 GiB to shared projections. The estimate keeps the input GGUF's overhead fixed. The original Safetensors headers give a slightly different estimate. In either case, use the original high-precision checkpoint to create the proposed layout. Requantizing a low-bit file cannot recover lost detail.

**Why this layout?** Cascade has 52 layers, but only six pairs of key and value projections. Storing those projections' outputs at FP16 takes 6 × (256 + 256) × 2 bytes per token. At 8,192 tokens the estimated cache is 48 MiB. The experts contain 93.02% of the weights, including experts that are inactive on a given token. Both 1,856 and 2,688 divide evenly by 32. Neither fits a 256-weight block. A Q4_0 expert layout fits, and at 32 GiB there is room for Q8_0 shared projections.

The 20 GiB example has little headroom and uses an untested shared format. Compare task quality and peak memory before adopting any layout. [The original A16 measurements](https://github.com/JLuethe/nemotron-cascade-3-snapdragon/blob/main/RESULTS.md) reached 34.76 GiB peak RSS with default repacking in a short native 8K run of the 17.60 GiB model. The one-copy example assumes CPU repacking is off.

## How memory is accounted for

1. **Available memory.** The default profile reads the local CPU architecture. On Linux, it checks the Snapdragon family label and uses [MemAvailable](https://www.kernel.org/doc/html/latest/filesystems/proc.html) capped by tighter visible [cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html) memory limits after current usage. Windows uses available physical memory. macOS uses free pages only, which can be conservative. Set `--memory-gib` to replace detection or simulate a target. Do not include swap.
2. **Runtime reserve.** By default set aside the larger of 2 GiB and 15% of available RAM or unified memory. Dedicated GPUs use the larger of 1 GiB and 10% of available VRAM. These are adjustable planning margins for buffers, recurrent state, extra allocations and uncertainty. Use `--reserve-gib` to replace the margin with a measurement.
3. **KV cache.** The default context is 8,192 tokens or the smaller declared context limit. The planner sums the output widths of paired K and V projections and allows two bytes per element per token. With fused projections it tries metadata for head dimensions, KV head count and layer count. That fallback assumes attention in every layer. Supply `--kv-gib` for the entire sequence if the cache is unknown or uses another representation. For hybrid or sparse attention, reserve extra space for recurrent state, indexers and implementation-specific padding.
4. **Weights.** Planned total = weight-file estimate × copies + KV cache + reserve. The default assumes one copy. For CPU inference, use `--no-repack` in llama.cpp or specify `--repack` here for a conservative second full copy. This flag only changes the plan. It does not start a server or predict exact peak RSS. Negative headroom rejects a candidate.

## How the planner ranks candidates

**Architecture.** Dense models use one format across eligible matrices. For a mixture of experts, the first choices vary the routed weights and use Q8_0 for shared projections. If that does not fit, also consider Q4_0 experts with Q5_0 or Q4_0 shared projections. Routers, norms, convolution weights, indexer tensors and separate per-layer embedding tables stay in their source formats where recognized. For example, Qwen4's large per-layer table can have its own precision. If a shared group cannot be estimated, the report warns and retains the other tensors as stored.

**Hardware.** `auto` detects the CPU only. Use `cpu`, `arm64`, `snapdragon` or `x86_64` to override it. The `metal` and `adreno-opencl` profiles assume a shared pool. `cuda` and `vulkan` model full residency on a single discrete GPU and require `--vram-gib`. No profile adds RAM to VRAM or probes a driver. The Adreno OpenCL profile conservatively considers only Q4_0 and Q8_0 based on [indexed matrix multiplication in llama.cpp 59b7165](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-opencl/ggml-opencl.cpp#L13116-L13154). Backend versions, placement and actual kernel support need local verification.

**Priority.** These are explicit heuristics, not measured accuracy or speed rankings.

| Setting | Order after checking alignment, profile and available memory |
|---|---|
| `balanced` | Try Q8_0 when it takes at most half the weight budget. Otherwise start with Q4_0 for ARM MoE or Adreno. Else try Q4_K, Q5_0, then Q4_0. |
| `precision` | Prefer wider weight formats in order Q8_0, Q6_K, Q5_0, Q4_K, IQ4_NL, Q4_0. Test fidelity independently. |
| `size` | Pick the smallest estimated file among supported scenarios. Break equal-size ties in favor of Q4_0. |

A block that cannot tile every targeted row is rejected. Actual llama.cpp presets may use multiple formats. The tool models explicit assignments rather than predicting a preset's exceptions. The plan deliberately leaves out quantizations below four bits.

## Reading the output

- Exit 0 means at least one layout meets the plan. Exit 1 means no candidate fits. Exit 2 indicates a missing input, invalid option or unsupported model. No-fit still produces a complete report.
- `--json` returns `recommendation`, all `candidates`, the memory breakdown in bytes, the ranking reasons and warnings. A null recommendation means no fit. The available memory is a snapshot, so use explicit allowances for repeatable comparisons.
- `file_breakdown` compares the input and proposed bytes for each group in a single weight file. It excludes runtime memory and is empty when no layout fits.
- Formats describe weight storage. Backend support, generated answers, calibration needs, real memory usage and throughput still need testing. Confirm the header of any finished file with `gguf-lab analyze`.
