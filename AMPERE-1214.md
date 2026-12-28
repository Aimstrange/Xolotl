# RTX 3090 as the main GPU with a Tesla V100 decode peer

Experimental Linux x86-64 build of Xolotl-Ada for DeepSeek V4.1 Flash 1214. The RTX 3090 (SM86) runs the model and owns KV. The V100 (SM70) helps with expert decode. This source snapshot matches the engine patch from the 3090 + V100 test package. The main GPU is selected at build time with `86-real`. The upstream `PEER_AMPERE` option selects helper kernels.

[SM86 changes only](https://github.com/Aimstrange/Xolotl/compare/b575763...fcbe9c3) · [Volta peer support](https://github.com/Indras-Mirror/Xolotl/pull/259) · [Volta small batches](https://github.com/Indras-Mirror/Xolotl/pull/261)

On SM86 the affected E4M3 paths convert inputs to FP16 for tensor core operations. The build reuses the Volta small-batch EXL3 kernel. This branch is based on b575763 to preserve the tested package. The original Volta port is by astaradanov. Aimstrange adapted the port and added the SM86 changes with AI assistance.

## Reported RTX 3090 + V100 results

A tester supplied a screenshot dated 2026-12-27. Only the tester's 3090 + V100 column and long-response results are included. Rates are tokens/s. The screenshot reports a warm model, reasoning off, zero reused prompt tokens, Focus v2, DSpark 192 and a 12 GiB RAM reserve.

| Task | 256 output tokens | 1024 output tokens |
|---|---:|---:|
| Prose | 45.0 | 47.5 |
| Copy code | 81.1 | 94.5 |
| Generate Python | 65.7 | 87.5 |

The reported 256-token aggregate was **60.3 tok/s** over generation time. Reported prefill was **394.5 tok/s**. The tester ran each short task twice. The long prose task ran once and each long code task twice.

Raw timings, an exact launch command, numerical parity checks on SM86 and a solo 3090 control were unavailable. These results cannot establish the speedup from adding a V100 or a comparison with another port. The build host has no RTX 3090. The local CUDA 12.9 build produced both executables and the main executable contained SM86 and SM70 cubins.

## Build and smoke test

Use CUDA 12.9 with a compatible host compiler, CMake, uv and the repository's Python dependencies. Use this branch's source. Build from the repository root with CUDA_HOME pointing to the toolkit.

```bash
cmake -S src/ada -B build-3090 \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=86-real -DPEER_VOLTA=ON \
  -DXOLOTL_MODELS=deepseek41 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build-3090 -j8 --target xolotl xolotl-vision python_env
```

Set MODEL to your converted 1214 XQ EXL3 .xolotl pack. Keep the two matching external Engram tables in V41-1214-Engram-IQ4NL beside it. Adjust GPU IDs to your PCI bus order, with the RTX 3090 first. This example starts a local server. It does not reconstruct the tester's exact settings.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
src/ada/bin/xolotl-ada serve "$MODEL" --gpu 0,1 --gpu-mode peer \
  --max-context 524288 --ram-reserve-mib 12288 --kv fp8 --spec 4 \
  --host 127.0.0.1 --port 8150 --web-host 127.0.0.1 --web-port 8151
```

For a solo control, replace `--gpu 0,1 --gpu-mode peer` with `--gpu 0`. Keep the model, prompts, draft configuration and routing identical. Record expert placement, peak RAM, prefill, decode and accepted drafts. The context setting is a limit. The reported tests did not validate full-context use.

See also the independent [he-be SM86/SM70 port](https://github.com/he-be/Xolotl/tree/ada-ampere-volta). We have not benchmarked that implementation.
