# CS683 Assignments

Programming assignments for **CS683 (Advanced Computer Architecture)**, covering hardware-conscious kernel optimization on modern x86 CPUs and microarchitectural cache/prefetcher simulation in ChampSim.

## Repository Structure

```text
CS683_Assignments/
├── LICENSE
├── README.md
├── pa1-dhurandhar-microarchitecture-main/   # PA1: Kernel optimization (2D Conv & SGEMM)
│   ├── README.md
│   ├── plots/                               # Speedup and parameter sensitivity plots
│   ├── task1/
│   │   ├── src/                             # Loop reordering, unrolling, tiling, AVX2 SIMD
│   │   └── task1_report.pdf
│   └── task2/
│       ├── src/                             # AVX2 SIMD, software prefetching, cache blocking
│       └── task2_report.pdf
└── pa2/                                     # PA2: ChampSim prefetchers & L2C replacement
    ├── README.md                            # ChampSim build and simulation instructions
    ├── Makefile
    ├── build_champsim.sh
    ├── extract.sh                           # Batch simulation runner & metric extractor
    ├── parse.sh                             # Simulation output metric parser
    ├── prefetcher/                          # L1D prefetchers (ip_stride, spp, no)
    ├── replacement/                         # L2C replacement policies (lru, rrip, irrip, dyn_irrip)
    ├── branch/                              # Branch predictor (hashed_perceptron)
    ├── inc/ & src/                          # ChampSim simulator headers and core sources
    ├── summary_task1A.md                    # Walkthrough of IP-based stride prefetcher
    └── summary_drrip.md                     # Overview of Dynamic I-RRIP replacement
```

---

## Assignments

### PA1: Hardware-Conscious Performance Engineering

Location: [`pa1-dhurandhar-microarchitecture-main/`](pa1-dhurandhar-microarchitecture-main/README.md)

Focuses on optimizing compute- and memory-intensive C++ kernels for cache locality, instruction-level parallelism, and AVX2 SIMD execution:

| Task | Workload | Implemented Stages & Files | Report |
| :--- | :--- | :--- | :--- |
| **Task 1** | 2D Convolution | [`conv_reorder.cpp`](pa1-dhurandhar-microarchitecture-main/task1/src/conv_reorder.cpp) (loop reordering), [`conv_unroll.cpp`](pa1-dhurandhar-microarchitecture-main/task1/src/conv_unroll.cpp) (unrolling), [`conv_tile.cpp`](pa1-dhurandhar-microarchitecture-main/task1/src/conv_tile.cpp) (cache tiling), [`conv_simd.cpp`](pa1-dhurandhar-microarchitecture-main/task1/src/conv_simd.cpp) (AVX2 FMA), [`conv_optimized.cpp`](pa1-dhurandhar-microarchitecture-main/task1/src/conv_optimized.cpp) (16×64 tiling + multi-way unrolled AVX2) | [`task1_report.pdf`](pa1-dhurandhar-microarchitecture-main/task1/task1_report.pdf) |
| **Task 2** | Matrix Multiplication (SGEMM) | [`matmul_simd.cpp`](pa1-dhurandhar-microarchitecture-main/task2/src/matmul_simd.cpp) (AVX2 FMA), [`matmul_prefetch.cpp`](pa1-dhurandhar-microarchitecture-main/task2/src/matmul_prefetch.cpp) (software prefetching), [`matmul_optimized.cpp`](pa1-dhurandhar-microarchitecture-main/task2/src/matmul_optimized.cpp) (128×128×512 blocking + 2×4 register tiling + AVX2 + prefetching) | [`task2_report.pdf`](pa1-dhurandhar-microarchitecture-main/task2/task2_report.pdf) |

Benchmark plots comparing speedup across matrix/image sizes, kernel sizes, prefetch distances, and prefetch locality hints are stored in [`pa1-dhurandhar-microarchitecture-main/plots/`](pa1-dhurandhar-microarchitecture-main/plots/).

---

### PA2: Cache Replacement & Data Prefetching in ChampSim

Location: [`pa2/`](pa2/README.md)

Built on the trace-driven **ChampSim** simulator (single-core configuration with a `hashed_perceptron` branch predictor), implementing custom L1D data prefetchers and L2C cache replacement policies:

#### L1D Data Prefetchers ([`pa2/prefetcher/`](pa2/prefetcher/))
- **`ip_stride`** ([`ip_stride.l1d_pref`](pa2/prefetcher/ip_stride.l1d_pref), docs: [`summary_task1A.md`](pa2/summary_task1A.md)): PC-indexed stride prefetcher using a 24-entry LRU IP tracker, prefetch degree 3, 4 KB page-boundary checks, and MSHR occupancy-aware L1/L2 fill targeting.
- **`spp`** ([`spp.l1d_pref`](pa2/prefetcher/spp.l1d_pref)): Signature Path Prefetcher featuring a 512-entry IP tracker, 3-stride (15-bit) signature history, 4096-entry pattern table, 256-entry recent-prefetch filter, and adaptive degree throttling (degree 1–16 adjusted every 32 resolved L1D prefetches).
- **`no`** ([`no.l1d_pref`](pa2/prefetcher/no.l1d_pref)): Baseline with no L1D prefetching.

#### L2C Replacement Policies ([`pa2/replacement/`](pa2/replacement/))
- **`rrip`** ([`rrip.l2c_repl`](pa2/replacement/rrip.l2c_repl)): Static RRIP (SRRIP) with `maxRRPV = 3`.
- **`irrip`** ([`irrip.l2c_repl`](pa2/replacement/irrip.l2c_repl)): Instruction-prioritized RRIP that inserts instruction blocks at `maxRRPV - 1` and data blocks at `maxRRPV`, evicting data blocks before instruction blocks.
- **`dyn_irrip`** ([`dyn_irrip.l2c_repl`](pa2/replacement/dyn_irrip.l2c_repl), docs: [`summary_drrip.md`](pa2/summary_drrip.md)): Dynamic I-RRIP combining fixed SRRIP sets (`numSRRIP = 32`) with dynamic I-RRIP switching on remaining sets based on instruction access/miss ratio against `threshold = 0.25`.
- **`lru`** ([`lru.l2c_repl`](pa2/replacement/lru.l2c_repl)): Baseline LRU replacement policy.

#### Building & Running PA2

From inside `pa2/`:

```bash
# Build ChampSim: ./build_champsim.sh <L1D_PREFETCHER> <L2C_REPLACEMENT> <BINARY_NAME>
./build_champsim.sh spp dyn_irrip task3

# Run a single trace simulation
./bin/hashed_perceptron-no-spp-no-no-no-no-no-lru-lru-lru-dyn_irrip-lru-lru-lru-lru-1core-task3 \
    -warmup_instructions 25000000 \
    -simulation_instructions 25000000 \
    -traces <PATH_TO_TRACE>
```

Helper scripts [`extract.sh`](pa2/extract.sh) and [`parse.sh`](pa2/parse.sh) automate running multiple traces and filtering IPC, L1D, and L2C MPKI metrics. See [`pa2/README.md`](pa2/README.md) for compiler setup and full usage details.

---

## License

This repository is licensed under the [MIT License](LICENSE).
