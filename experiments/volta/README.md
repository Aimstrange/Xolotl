# DeepSeek V4.1 on Ada with Volta decode peers

Linux x86_64, CUDA 12.9, RTX 4090 and V100 SXM2 16 GiB, DeepSeek V4.1 Flash 1214 XQ EXL3 with a local ablation, 524288 context limit, FP8 KV, spec 4, route-prior 0.7 (lossy), temperature 0. **V100 HBM was set to 999 MHz on both cards for these tests.** We did not continuously log clocks during the runs.

## What changes when you add a V100?

**The most consistent benefit was freeing host RAM.** One V100 reduced host weight placement from 126.9 to 113.1 GiB in both Unlock modes. Two brought it down to 99.0 GiB in the unlocked run.

On this dual EPYC 7K62 system with 256 GiB RAM, the fastest overall run used the unlocked RTX 4090 alone. With GPU Unlock disabled on the 4090, adding one optimized V100 improved aggregate decode by 4.4%. **The roughly 2x gain compares two kernels on the same pair of GPUs.**

Client streaming decode in tokens/s. Each row covers two rounds of three tasks with 256 generated tokens per request. Task columns average the two rates. Aggregate divides 1,530 tokens by combined decode time, excluding each first token and its latency. Calculations use the rounded client timings in [measurements.jsonl](measurements.jsonl).

| 4090 Unlock | V100 peer | Prose | Copy | Python | Aggregate | Host weights (GiB) | Run |
|---|---|---:|---:|---:|---:|---:|---|
| Off | None | 57.00 | 93.42 | 63.69 | 68.07 | 126.9 | [off-solo](off-solo.txt) |
| Off | FP32 fallback | 37.14 | 34.75 | 31.98 | 34.49 | 113.1 | [off-baseline](off-baseline.txt) |
| Off | Optimized | 62.00 | 92.44 | 65.75 | 71.06 | 113.1 | [off-peer](off-peer.txt) |
| On | None | 61.14 | 117.66 | 69.78 | 76.52 | 126.9 | [on-solo](on-solo.txt) |
| On | FP32 fallback | 36.47 | 34.28 | 31.70 | 34.03 | 113.1 | [ref70](ref70.txt) |
| On | Optimized | 53.44 | 95.44 | 75.78 | 70.09 | 113.1 | [one70](one70.txt) |
| On | Two optimized | 49.83 | 74.84 | 63.73 | 60.15 | 99.0 | [two70](two70.txt) |

With Unlock enabled, the 4090 alone led by 9.2% overall, especially on copying. The optimized pair still led on repetitive Python generation. With Unlock off, solo and optimized pair reached 65.61 vs 70.10 in round one and 70.72 vs 72.05 in round two. Treat that small lead cautiously. The unlocked peer runs came from an earlier session. We verified the module was absent after reboot for the three Off runs. V100 HBM remained at the same 999 MHz setting.

If the weights fit comfortably in host RAM, benchmark the 4090 alone first. A V100 may be most useful when saving 13.8 GiB would keep experts off SSD. We did not constrain RAM, vary memory channels or measure a system spilling experts to SSD. In peer mode the 4090 still holds KV. A second V100 saved another 14.1 GiB but reduced throughput in the unlocked test.

Prompt lengths were 61, 2477 and 2528 tokens with zero cached prompt tokens. Copy outputs matched across all 14 requests. Free-form outputs and speculative acceptance varied. These are short decode benchmarks on local builds. No comparison to an RTX 3060, full-context test or quality evaluation.

**Passed** — 39 cross-GPU numerical checks and a mixed 52-row peer test. Worst relative L1 in the mixed test was 7.8e-7.

**Failed** — One immediate restart after the two-peer run failed to create a CUDA copy stream. A retry succeeded. Cause unknown.

**Not run** — Windows, two V100s with Unlock disabled, other GPU pairings, other models, and full-context workloads. These are exploratory local results.

[Engine changes](https://github.com/Aimstrange/Xolotl/compare/6a56648...b575763)

Credit to astaradanov@gmail.com for the original V100 port. We adapted it to Xolotl-Ada and optimized the small-row EXL3 path with AI assistance.

## Host RAM and expert placement

The host had 256 GiB of RAM installed. Linux reported 251.7 GiB usable. We launched the server with `numactl --interleave=all`, `--gpu-mode peer` and `--ram-reserve-mib 16384`. The 16 GiB setting is a reserve for the system. Xolotl sized the RAM expert pool automatically.

| Setup | Expert weights in host RAM | Experts in RAM per layer | On V100 peers per layer | File-backed experts per layer |
|---|---:|---:|---:|---:|
| RTX 4090 + one V100, baseline and optimized | 113.1 GiB | 350 | 34 | 0 |
| RTX 4090 + two V100s, optimized | 99.0 GiB | 313 | 71 | 0 |

All 384 experts per layer fit across host RAM and GPU memory. The engine assigned zero experts to its disk tier. The RTX 4090 also cached copies of 26 experts per layer. Initial loading and access to external Engram tables can still involve disk I/O. We did not benchmark SSD offload.

### RTX 4090 alone vs. RTX 4090 with one optimized V100

| Metric | 4090 (Unlock off) | Pair (off) | 4090 (Unlock on) | Pair (on) |
|---|---:|---:|---:|---:|
| Prose (tok/s) | 57.00 | 62.00 | 61.14 | 53.44 |
| Copy (tok/s) | 93.42 | 92.44 | 117.66 | 95.44 |
| Python generation (tok/s) | 63.69 | 65.75 | 69.78 | 75.78 |
| Aggregate (tok/s) | 68.07 | 71.06 | 76.52 | 70.09 |
| Weights in host RAM (GiB) | 126.9 | 113.1 | 126.9 | 113.1 |
| Peak service RAM (GiB) | 130.17 | 115.67 | 128.79 | 116.41 |

The V100 reduced peak service RAM by **14.50 GiB with Unlock off** and **12.38 GiB with Unlock on**. Peaks come from systemd’s `MEMORY_PEAK` for the whole server unit, including startup. Other applications and the OS need additional headroom. Each peak comes from a single service run.

The journal recorded 139,766,808,576 bytes for off-solo, 138,288,435,200 for on-solo, 124,197,101,568 for off-peer, 124,990,578,688 for one70 and 124,226,453,504 for off-baseline. Divide by 2^30 for GiB. Both solo runs placed 10.5 GiB of weights on the 4090.

## Reproduction notes

All runs used local builds based on 6a56648. The published commits reconstruct the tested code. Use 7a967ca for ref70 and b575763 for one70 and two70. Keep a separate copy of this experiments directory or use the results branch for the optimized build. Scripts here have been adapted for portable paths. Weights, the local ablation file and generated responses are excluded.

Set CUDA_HOME to the CUDA 12.9 toolkit and use a compatible host compiler. From the repository root, build each revision in a fresh build directory.

```bash
cmake -S src/ada -B build-ada -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=89-real -DPEER_VOLTA=ON -DXOLOTL_MODELS=deepseek41 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build-ada -j16 --target xolotl xolotl-vision python_env
```

Set MODEL to your converted .xolotl pack, ABLATION to your corresponding local .abl2 file, and GPUS to 0,2 for one V100 or 0,2,1 for two in our PCI bus order. Adjust IDs for your system. The first card must be the RTX 4090. Changing weights or disabling the ablation can change results.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
numactl --interleave=all src/ada/bin/xolotl-ada serve "$MODEL" --host 127.0.0.1 --port 8150 --web-host 127.0.0.1 --web-port 8151 --alias deepseek-v4.1-flash-1214 --gpu "$GPUS" --gpu-mode peer --max-context 524288 --ram-reserve-mib 16384 --kv fp8 --spec 4 --vision dynamic --route-prior 0.7 --ablate "$ABLATION"
```

Run the client once per configuration from a writable output directory. Set TESTS to the absolute path of this directory and MODE to the run label in the table. For solo runs use the optimized build with `--gpu 0` and omit `--gpu-mode peer`. Use the fallback build for off-baseline and ref70. GPU Unlock is a host setting independent of the server flags.

```bash
python3 "$TESTS/bench.py" 8150 "$MODE" > "$MODE.jsonl"
```

The client measures (completion tokens minus one) divided by the time between the first and last content chunks. measurements.jsonl omits output samples. The .txt files are server summaries. Timing boundaries differ slightly. The prose runs varied considerably. Highly repetitive code benefits from speculative decoding.

## Numerical checks

With the server stopped, set SOURCE to the directory containing the original 1214 GGUF and EXL3 files. Use Python with NumPy and converter dependencies. Run from the results branch root with the optimized build. The fixture script extracts private local weight samples into build-ada/samples. Keep those files local.

```bash
python3 experiments/volta/fixtures.py "$SOURCE"
cd build-ada
cuda="$CUDA_HOME"
g++ -std=c++20 -O2 -I../src/ada/include -I"$cuda/include" ../experiments/volta/ada-parity.cpp -o parity -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -Wl,--start-group libtiers.a libmodel.a libmodel_file.a libkernels.a libkernels_cpu.a libkernels_tile.a libcore.a libplatform.a libggml_quants.a -Wl,--end-group -lcudart_static -ldl -lrt -pthread
cd samples
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,2 ../parity
```
