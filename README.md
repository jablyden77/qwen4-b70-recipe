# Qwen4-35B-A3B on one Intel Arc Pro B70

A reproducible W4A16 recipe for one 32 GiB Intel Arc Pro B70 using vLLM XPU, native MTP2, QSA attn2, a qualified 64-bit GDN implementation, and an FP8 PLE table staged from host memory.

The repository preserves the exact runtime overlay, native source and qualified binary, tokenizer compatibility files, bootstrap code, launch profiles, benchmark workloads, and provenance. Model weights and runtime caches are excluded.

## Current results

The C8 graph configuration passed 31 deterministic normal-stop canary requests with exact eager-reference token IDs, then all 10 historical December 2 benchmark waves (45 requests).

| Offered load | Graph aggregate decode tok/s | Mean per-user decode tok/s | Mean TTFT |
|---|---:|---:|---:|
| C1, mean of warm repetitions |112.363|112.363|84.3 ms|
| C4 |327.709|83.330|176.2 ms|
| C8 |554.369|70.984|250.7 ms|
| C16, maximum 8 active slots |538.144|69.541|4.004 s|

C8 aggregate **end-to-end** throughput was 544.834 tok/s. Engine iteration records prove distinct decode batch sizes 4 and 8. C16 is an offered-load queueing test: 8 running plus 8 waiting were observed. Prefill remained chunked and serialized at approximately 5.1k input tok/s for exact 4,096-token prompts.

See [the complete concurrency comparison](docs/CONCURRENCY-RESULTS.md), [machine-readable results and evidence hashes](results/comparison-dec2.json), and [qualification status](RESULTS-status.md). The full long-context capacity suite is tracked separately; short concurrency results do not prove 8-way residency at the maximum context.

## Profiles

| Profile | Purpose | Active sequence limit | Graph mode | Qualification |
|---|---|---:|---|---|
| [c1-graph](configs/c1-graph.json) | Preserved earlier single-request deployment |1|FULL_DECODE_ONLY, captures 1/3|C1 speed and actual 20k/50k/100k prefill measured|
| [c8-eager](configs/c8-eager.json) | Genuine batching reference |8|NONE|31 normal-stop canaries and 10 historical waves passed|
| [c8-graph](configs/c8-graph.json) | Winning tested short concurrency recipe |8|FULL_DECODE_ONLY, captures 1/2/4/8/12/24|Exact eager-reference canaries and historical waves passed; see capacity status|

All profiles retain 120,064 total context, a 1,024-token prefill budget, MTP2, BF16 KV/state, and a 3 GiB shared KV/state pool.

## Pinned inputs

| Component | Pin |
|---|---|
| Dependency image | `ghcr.io/riceharvest/b70-vllm@sha256:79bb3725d8eb820a6b6fcdd3fd470a765fcdeecc6c63de34ba0d89d13816536d` |
| Complete runtime source | [Lumnus/vllm](https://github.com/Lumnus/vllm), commit `252441f609505fe2b4b83ad14d7428ea448466dc` |
| Checkpoint | [Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE), revision `ee8dacf40c7a45f43a4ede1843499e99cbfb09b1` |
| Native source | [wu1ff/B70-LLM-Controller](https://github.com/wu1ff/B70-LLM-Controller), commit `5e5cf43f048d9b32146bb22925d4a2cf198400b0`, plus preserved NULL-skip patch |
| Qualified native binary SHA-256 | `1a833e08bcc036ecc72423e022994cd11d14958e903253479d11c79ad3a519f9` |

The dependency image's bundled vLLM source is a different revision. Applying only the eight-file overlay to that source is insufficient: the full pinned Lumnus source contains required QSA and cache-planner code. [Source pins](provenance/source-pins.json) and [runtime manifest](runtime/manifest.json) document this explicitly.

## Prepare a deployment

Host prerequisites: Linux with the B70 exposed through DRM, Docker, Git, Python 3.12 or newer for the standalone preparation tools, and sufficient host RAM for the approximately 20.48 GB resident PLE table plus the server. The measured host had 64 GiB RAM. The container memory limit was 26 GiB with no container swap.

1. Copy `.env.example` to `.env` and configure paths, the intended physical GPU's render/card nodes, and its xpu-smi index. Device selection is explicit; the launcher supplies no default GPU.

2. Download the pinned checkpoint using an available Hugging Face CLI:

   ```bash
   hf download Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE \
     --revision ee8dacf40c7a45f43a4ede1843499e99cbfb09b1 \
     --local-dir /absolute/path/to/checkpoint
   ```

   [Checkpoint manifests](assets/checkpoint-manifest.json) record every core and PLE shard size and SHA-256. The repository includes the exact five-file tokenizer compatibility artifact separately.

3. Load the configured environment and prepare the source:

   ```bash
   set -a
   source .env
   set +a
   python3 scripts/verify_artifacts.py
   python3 scripts/prepare_runtime.py
   ```

   For an already available Git checkout, `--local-source /path/to/Lumnus-vllm` archives the exact pinned commit, ignoring local modifications. The script checks patch applicability, applies the verified overlay, and verifies its hashes.

4. Build the image and create a model metadata view:

   ```bash
   docker build --pull=false -t "$QWEN_IMAGE" .
   python3 scripts/prepare_model.py \
     --source "$QWEN_MODEL_DIR" --view "$QWEN_VIEW_DIR"
   ```

   The view changes architecture identifiers for the matching runtime and excludes PLE table tensors from the generic loader. It does not change checkpoint bytes or quantization. The preserved tokenizer is mounted independently at `/tokenizer`.

5. Review the launch configuration, then create the selected service:

   ```bash
   python3 scripts/launch.py --profile c8-graph --dry-run
   python3 scripts/launch.py --profile c8-graph
   docker inspect "$QWEN_CONTAINER" --format '{{.State.Health.Status}}'
   ```

   The launcher creates a new container and refuses an existing name. It has no stop/remove/restart operation. It binds only the configured address, defaulting to localhost, exposes only the chosen GPU's two nodes, and keeps the checkpoint/model view/tokenizer read-only.

Wait for Docker health `healthy` before timing requests. Readiness includes the PLE bootstrap completion and residency gate, not merely an open HTTP port.

## Reproduce the checks

Run the normal-stop canary first:

```bash
python3 benchmarks/batch_canary.py \
  --container "$QWEN_CONTAINER" --out runs/canary
```

For an eager-versus-graph comparison, use a fresh output directory and add `--reference runs/eager-canary/results.json` when running the graph candidate.

Run the preserved short benchmark:

```bash
python3 benchmarks/bench-historical-qwen4.py \
  --container "$QWEN_CONTAINER" --label c8-graph --out runs/dec2
```

The extended capacity driver is separate:

```bash
python3 benchmarks/bench-capacity-qwen4.py \
  --container "$QWEN_CONTAINER" --label c8-graph --out runs/capacity
```

Both performance suites capture complete request/SSE/token evidence when run. They contact only the explicitly configured localhost endpoint and inspect the selected container. Their core historical workload and metric formulas remain intact; portable endpoint/device changes are preserved as reviewable diffs in [benchmark provenance](benchmarks/provenance/portability-manifest.json).

## Repository layout

- `runtime/`: exact overlay, review patch, archive, and checksums.
- `native/gdn-index64/`: complete native source, NULL-skip patch, build commands, qualified binary, and qualification manifest.
- `bootstrap/`: PLE readiness, host-cache warming, and core-loader cache release helpers.
- `assets/`: checkpoint metadata/hashes and exact tokenizer compatibility files; no weights.
- `configs/`: complete profile commands and environments without host-specific paths.
- `scripts/`: source preparation, model view, image/native preparation, verification, and single-device launch.
- `benchmarks/`: normal-stop canaries, historical short and capacity drivers, accounting audit, and original source provenance.
- `results/`, `docs/`, `analysis/`: measured comparisons, qualification status, and CPU capacity planning.

See [the full recipe](RECIPE.md), [native build notes](native/gdn-index64/README.md), and [licensing/attribution](NOTICE.md). AI assistance was used to prepare the local integration, benchmarks, and this repository. No upstream pull request is implied.
