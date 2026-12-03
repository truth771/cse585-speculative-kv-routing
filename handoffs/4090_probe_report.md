# RTX 4090 Bring-Up and Same-GPU NIXL Probe Report

This report records the hardware verification run on the RTX 4090 host (`agent-box`) against the pinned `vllm==0.34.0` and `nixl==1.5.2` stack. It resolves the 4090 bring-up questions and several release unknowns in [04_benchmarking.md](../plan/04_benchmarking.md) and [03_policies.md](../plan/03_policies.md).

## Environment and Prerequisites

| Item | Observed value |
|---|---|
| Host | `agent-box` (Incus container, Linux `6.17.0-41-generic`, `x86_64`, 12 CPUs, 64 GiB RAM) |
| GPU | 1× NVIDIA GeForce RTX 4090 (`24,564 MiB`), Compute Mode `Default` |
| Driver / CUDA | Driver `595.58.03`, CUDA `13.2` (torch wheel `2.14.0+cu130`) |
| Python environment | `uv sync --group serve --frozen` from `pyproject.toml` and `uv.lock` |
| Serving packages | `vllm==0.34.0`, `nixl==1.5.2`, `torch==2.14.0`, `transformers==5.22.2`, `flashinfer-python==0.7.3` |
| Model | `Qwen/Qwen3-1.7B` at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |

### Host prerequisites and container layout

- `gcc` and `python3.12-dev` (`Python.h`) are required on the host for Triton's `CudaUtils` JIT compilation during `vllm serve` startup.
- `nvcc` and `ninja` were absent (`flashinfer-cubin` is not installed), so vLLM logged `FlashInfer kernels are disabled` and fell back without blocking startup or sampling.
- `agent-box` is an unprivileged Incus container (`uid_map: 0 1065536 65536`) on an `idmapped` Btrfs subvolume (`/var/lib/incus/disks/default.img`, `250 GiB` total, `234 GiB` free after probe setup) with cgroup v2, `/dev/fuse`, and `overlay` support.
- Docker Engine is not installed yet. Trace capture ([02_agent_traces.md](../plan/02_agent_traces.md)) requires installing Docker, enabling `security.nesting=true` on the container, verifying `docker run` / `docker stats` / `--internal` bridge networking on Btrfs, and pruning finished SWE-bench images per task or block so disk usage stays within `234 GiB`.

## Server Configuration Tested

Two vLLM servers (`P` on `:8100`, `kv_producer`, side-channel `5600`; `D` on `:8200`, `kv_consumer`, side-channel `5601`) were started sequentially on `CUDA_VISIBLE_DEVICES=0` with:

- `--gpu-memory-utilization 0.45`
- `--no-enable-extensible-kv-cache`
- `--enable-prefix-caching`
- `--max-num-batched-tokens 2048`
- `--generation-config vllm`
- `--enable-prompt-tokens-details`
- `--enable-per-request-metrics`
- `--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":...,"kv_load_failure_policy":"fail","kv_connector_extra_config":{"bidirectional_kv_xfer":true}}'`
- `UCX_NET_DEVICES=all`, `UCX_PROTO_INFO=y`, `VLLM_SERVER_DEV_MODE=1`

## Results

### 1. Sequential Same-GPU Startup and Memory Fit

- **Pass.** P became healthy in `82.2 s`; D started after P reported `200` on `/health` and became healthy in `80.1 s`.
- On startup, P observed `22.97 / 23.49 GiB` free; D observed `12.15 / 23.49 GiB` free against the `10.57 GiB` (`0.45`) target.
- Both instances reported identical memory accounting: `3.52 GiB` weights/non-torch, `0.88 GiB` peak activation, `0.19 GiB` CUDAGraph memory, `6.17 GiB` available KV cache memory, and `57,792` KV cache tokens (`1.41x` max concurrency for `40,960` tokens).
- `/v1/models` reported `max_model_len: 40960`.

### 2. Same-GPU NIXL Transfers (G1b and G1c)

- **G1b (P to D, 4,096 tokens): Pass.**
  - P returned `kv_transfer_params` and recorded `vllm:prompt_tokens_by_source_total{source="local_compute"} = 4096`.
  - D transferred `469,762,048` bytes (`448 MiB`) in `1.670 s` (`vllm:nixl_num_failed_transfers_total = 0`).
  - D recorded `vllm:prompt_tokens_by_source_total{source="external_kv_transfer"} = 4096` and `vllm:prompt_tokens_cached_by_source_total{source="p2p"} = 4096`.
- **G1c (D to P pull after `POST /reset_prefix_cache` on P, 4,368-token resume): Pass.**
  - `POST /reset_prefix_cache` returned `200`.
  - P pulled `4,111` tokens (`477,102,080` bytes in `1.700 s`, `vllm:nixl_num_failed_transfers_total = 0`), recorded `external_kv_transfer = 4111`, and computed only the `257` new tokens (`local_compute = 257`).
  - Forwarding P's resulting `kv_transfer_params` to D completed with HTTP `200`.
- **UCX transport:** With `UCX_NET_DEVICES=all` and no `UCX_TLS` override, `UCX_PROTO_INFO=y` reported `tcp/eth0` software emulation (~281 MB/s), not `cuda_ipc`. This satisfies the 4090 correctness criterion in [04_benchmarking.md](../plan/04_benchmarking.md) and confirms P/D timing must run on the 2×A40 RunPod host.

### 3. Early-Staged Prefix Reuse (G1d)

- **Pass.** After `POST /reset_prefix_cache` on P, a `pull` warm-up (`max_tokens=1`, `4,112`-token prompt, `do_remote_decode=True`, `do_remote_prefill=False`) with D's `kv_transfer_params` pulled `4,111` tokens from D (`477,102,080` bytes in `1.779 s`, `external_kv_transfer = 4111`, `local_compute = 1`).
- A subsequent `4,368`-token resume sent to P without D's handle (`fresh_remote_decode_params`) reported:
  - `usage.prompt_tokens_details.cached_tokens = 4096` (aligned to 64-token blocks);
  - `vllm:prompt_tokens_by_source_total{source="local_cache_hit"} = 4096`;
  - `vllm:prompt_tokens_by_source_total{source="local_compute"} = 272` (`16` unaligned prefix tokens plus `256` appended tokens);
  - `vllm:prompt_tokens_cached_by_source_total{source="device"} = 4096`;
  - `vllm:prefix_cache_hits_total = 4096` and `0` failed NIXL transfers.
- `staging.mode` can remain `pull` without falling back to `recompute`.

### 4. `litellm` Extra Sampling Field Forwarding

- **Pass.** `litellm.completion` (`model="hosted_vllm/Qwen/Qwen3-1.7B"`) with `temperature=0.7`, `top_p=0.8`, `seed=17`, and `extra_body={"top_k": 20, "min_p": 0, "chat_template_kwargs": {"enable_thinking": False}, "return_token_ids": True}` sent all fields at the top level of the HTTP JSON body to vLLM `0.34.0`.
- vLLM suppressed `<think>` tokens (`Contains <think>: False`); omitting `chat_template_kwargs` emitted `<think>` reasoning as expected.

### 5. Aborting a Warm-Up Mid-Transfer

- **Tested across three mechanisms** during a `24,591`-token D-to-P pull (~2.6 GiB over `tcp/eth0`, taking ~9.1 s):
  1. `stream=False` HTTP client cancel at `1.5 s`: P did not abort; the transfer completed in the background (`2,825,912,320` bytes, `0` failures).
  2. `stream=True` HTTP client cancel at `1.5 s`: P did not abort; the transfer completed in the background (`2,825,912,320` bytes, `0` failures).
  3. `POST /abort_requests` (`{}`) at `1.5 s`: P returned `{"status":"aborted","aborted":1}` and the HTTP call ended immediately with `finish_reason: "abort"`, **but the underlying NIXL read still ran to completion** (`2,825,912,320` bytes transferred on P by `+10.0 s`, `0` failed transfers).
- **Worker and handle state after abort:**
  - Both P and D stayed healthy and served subsequent `P->D` requests cleanly.
  - D freed its held blocks once the background NIXL read completed (`kv_cache_usage_perc` dropped from `0.408` to `0.0`).
  - Reusing the same `d_params` handle afterward caused D to log `Potentially invalid KV blocks for unrecognized request ...` and increment `vllm:nixl_num_notifications_after_expiry_total`.
- **Conclusion:** Because aborting a warm-up mid-read does not stop NIXL bytes on the wire and still consumes D's handle, keeping [03_policies.md](../plan/03_policies.md)'s rule ("never abort a sent warm-up") is confirmed.

### 6. Streamed `/v1/chat/completions` with `return_token_ids`

- **Pass (raw HTTP SSE).** Sending `stream=true`, `stream_options={"include_usage": true}`, `return_token_ids=true`, and `chat_template_kwargs={"enable_thinking": false}` to vLLM `0.34.0` `/v1/chat/completions` returned:
  - `chunk[0]`: `prompt_token_ids` (tail decoded to `...<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`);
  - token chunks: `choices[0]["token_ids"]` on each delta chunk, including the trailing stop token `151645` (`<|im_end|>`) on the `finish_reason="stop"` chunk (total `len(gen_ids) == usage.completion_tokens`);
  - final chunk: `choices=[]` and `usage` populated.
- **`litellm` streaming caveat:** Calling `litellm.completion(..., stream=True)` directly strips vLLM's custom `prompt_token_ids` and `choices[0]["token_ids"]` from streamed chunk objects. This confirms [02_agent_traces.md](../plan/02_agent_traces.md)'s design where `InstrumentedTextModel._query` streams directly over HTTP and assembles `litellm.ModelResponse`.

### 7. Capture Dependencies, Pins, and Upstream Proxy Check

- **`uv` dependency resolution (`capture` + `serve`):** `uv lock --dry-run` with `mini-swe-agent==2.4.6` and `datasets` added to `pyproject.toml` resolved cleanly alongside `vllm==0.34.0`, `nixl==1.5.2`, `torch==2.14.0`, and `transformers==5.22.2` (`datasets v5.2.0`, `litellm v1.112.1`).
- **Model and trace pins:**
  - `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`: `tokenizer.chat_template` SHA-256 matches `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8`; `generation_config.json` has `temperature=0.6`, `top_p=0.95`, `top_k=20`, `min_p=None`; `config.json` matches [01_math_model.md](../plan/01_math_model.md).
  - `SWE-agent/mini-swe-agent` tag `v2.4.6` resolves to `a83fcae82d2a08f0ee0c688f9d137b3566c097f8`; `texttron/BrowseComp-Plus` commit `046949032b0328319cc9a02663a759ec601d9402` exists (`HTTP 200`); `princeton-nlp/SWE-bench_Verified`, `Tevatron/browsecomp-plus`, `Tevatron/browsecomp-plus-indexes`, and `Qwen/Qwen3-0.6B` all resolved via `HfApi`.
- **Upstream `v0.34.0` proxy (`disagg_proxy_multiturn.py`):** Fetched from tag `v0.34.0` (`sha256: d6c1459bd706e9d68c7bd36e53e3b5b11345413db31c8b4d2d5c27532d469c34`). All seven behaviors listed in [03_policies.md](../plan/03_policies.md) match (`conversation_id` pop/fallback, single-use handle cache with `450.0` s TTL, `P` call keeping `return_token_ids` and popping `max_completion_tokens`/`min_tokens`/`stream_options`, `remote_host` attachment, `D` stream capture, endpoints, and round-robin selection). Note that upstream's non-streaming branch hardcodes `"usage": None`, matching `03_policies.md`'s focus on streaming.

### 8. Resolved vLLM `0.34.0` Details

| Question | Observed answer |
|---|---|
| Extensible KV cache flag | `--no-enable-extensible-kv-cache` (`enable_extensible_kv_cache: False`). Also, `vllm/config/vllm.py` automatically disables extensible KV cache when `NixlConnector` runs without an IMEX channel, and passing `--no-enable-extensible-kv-cache` explicitly keeps `colocated` and `single` consistent. |
| Direct-D `kv_transfer_params` | `False`. Requests sent to D without `kv_transfer_params` returned `kv_transfer_params: None`. |
| Local vs transferred token metrics | Present as `vllm:prompt_tokens_by_source_total` (`source` labels `local_compute`, `local_cache_hit`, `external_kv_transfer`) and `vllm:prompt_tokens_cached_by_source_total` (`device`, `p2p`), plus `vllm:prefix_cache_hits_total`. |
| Held-block gauge on D | Absent. `vllm:nixl_*` exposes `bytes_transferred`, `xfer_time_seconds`, `post_time_seconds`, `num_descriptors`, `num_failed_transfers`, `num_failed_notifications`, `num_kv_expired_reqs`, and `num_notifications_after_expiry`. |
| Effective NIXL / cache defaults | `LBHNC` KV layout, `block_size = 64` (4,112 aligned to 4,096), `kv_recompute_threshold = 64`, `decoder_kv_blocks_ttl = 480` s. |

## Follow-Up Items for Implementation

1. Implement sequential health-checked startup in [`deploy/launch.py`](../deploy/launch.py) (wait for each instance's `/health` before starting the next) so `4090` `pd` and `colocated` deployments do not race memory profiling.
2. Add `gcc` and `python3.12-dev` to the 4090 host setup instructions in [04_benchmarking.md](../plan/04_benchmarking.md).
3. Record `direct_returns_handle = false` and `staging.mode = pull` for the proxy in [03_policies.md](../plan/03_policies.md), and use the outstanding-handle estimate for D held-block memory in [04_benchmarking.md](../plan/04_benchmarking.md).
4. In `bench/gates.py`'s `nixl_same_gpu` probe retry list, include a `cuda_ipc`-excluded fallback (`UCX_TLS=cuda_copy,sm,tcp,self`) in case `cuda_ipc` triggers a transport error on other single-GPU hosts.
5. Set `cost.objective` to TPOT SLO attainment in [04_benchmarking.md](../plan/04_benchmarking.md) (decided).
6. Baseline local repo tests pass (`uv run pytest -q`: `37 passed in 24.98s`).
7. Remaining hardware/runtime checks are post-implementation (`G1a`, `G1e`, `G1f`, 4090 single-instance microbenchmarks, capture smoke + Gate G3, and RunPod `2×A40` gates `G2`, `G4`, `G5`, pilot, E1/E5, and context-length sensitivity of $L^*_0$).

## Host State After Probe

Both vLLM processes were terminated at the end of the runs (`nvidia-smi` confirmed 0 GPU processes). The temporary probe directory `/root/probe-4090/` (with `.venv`, `probe.py`, `test_litellm.py`, `test_abort.py`, `test_abort2.py`, `test_stream_token_ids.py`, `disagg_proxy_multiturn.py`, `check_deps/`, and `logs/`) and Hugging Face cache under `/root/.cache/huggingface/` remain on `agent-box`.
