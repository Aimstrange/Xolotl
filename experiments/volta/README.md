# DeepSeek V4.1 on Ada with Volta decode peers

Linux x86_64, CUDA 12.9, RTX 4090 and V100 SXM2 16 GiB, DeepSeek V4.1 Flash 1214 XQ EXL3 with a local ablation, 524288 context limit, FP8 KV, spec 4, route-prior 0.7 (lossy), temperature 0. **V100 HBM was set to 999 MHz on both cards for these tests.** We did not continuously log clocks during the runs.

**GPU Unlock was enabled on the RTX 4090 for every baseline and optimized run.** It targets full-rate Tensor Core operations with FP32 accumulation. We did not benchmark a stock RTX 4090, so the effect of GPU Unlock on these results is unknown.

Two 256-token completions per task, 61 to 2528 prompt tokens. Client streaming decode rates in tokens/s, arithmetic mean per task.

| Task | Local SM70 fallback | Optimized SM70 | Optimized with two V100 peers |
|---|---:|---:|---:|
| Prose | 36.47 | 53.44 | 49.83 |
| Copy code | 34.29 | 95.44 | 74.84 |
| Generate repetitive Python code | 31.71 | 75.78 | 63.73 |

The baseline and optimized runs used the local port. These measurements do not compare against stock Xolotl or an RTX 3060. Speculative acceptance varies. Copy outputs matched, free-form outputs differed. No full-context or model-quality evaluation.

**Passed** — 39 cross-GPU numerical checks and a mixed 52-row peer test. Worst relative L1 in the mixed test was 7.8e-7.

**Failed** — One immediate restart after the two-peer run failed to create a CUDA copy stream. A retry succeeded. Cause unknown.

**Not run** — Windows, other GPU pairings, other models, and full-context workloads. These are exploratory local results.

[Engine changes](https://github.com/Aimstrange/Xolotl/compare/6a56648...b575763)

Credit to astaradanov@gmail.com for the original V100 port. We adapted it to Xolotl-Ada and optimized the small-row EXL3 path with AI assistance.

## Host RAM and expert placement

The host had 256 GiB of RAM installed. Linux reported 251.7 GiB usable. We launched the server with `numactl --interleave=all`, `--gpu-mode peer` and `--ram-reserve-mib 16384`. The 16 GiB setting is a reserve for the system. Xolotl sized the RAM expert pool automatically.

| Setup | Expert weights in host RAM | Experts in RAM per layer | On V100 peers per layer | File-backed experts per layer |
|---|---:|---:|---:|---:|
| RTX 4090 + one V100, baseline and optimized | 113.1 GiB | 350 | 34 | 0 |
| RTX 4090 + two V100s, optimized | 99.0 GiB | 313 | 71 | 0 |

All 384 experts per layer fit across host RAM and GPU memory. The engine assigned zero experts to its disk tier. The RTX 4090 also cached copies of 26 experts per layer. Initial loading and access to external Engram tables can still involve disk I/O. We did not benchmark SSD offload.

After the tests, systemd reported 116.3 GiB of memory use and zero swap for the entire server service with one V100. This was a single observation after restarting the service. We did not measure peak memory during the benchmarks.

## Reproduction notes

The original runs used local builds based on 6a56648. The published commits reconstruct the tested code. Use 7a967ca for ref70 and b575763 for one70 and two70. Keep a separate copy of this experiments directory or use the results branch for the optimized build. Scripts here have been adapted for portable paths. Weights, the local ablation file and generated responses are excluded.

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

Run the client once per configuration from a writable output directory. Set TESTS to the absolute path of this directory and MODE to ref70, one70 or two70.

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
