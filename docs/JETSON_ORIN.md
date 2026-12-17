# Strata Link on Jetson Orin (sm_87, JetPack 7.2)

> **Not run on an Orin yet.** This page says how to build Strata with Strata Link's remote stage for a Jetson Orin
> and how three Orin NX 16GB boards on one 1 GbE switch would be set up. Every step below is written from the code
> and from the DGX Spark build. Nothing here has been measured on an Orin.

## What was changed for the Orin

| Change | Why |
|---|---|
| `STRATA_ARM64_ARCH` sets the `-march` of the Arm quant tier files too (`engine/cmake/backends/quant.cmake`, `engine/src/inkling2/CMakeLists.txt`), not only ggml-cpu's | Those files had `armv8.2-a+dotprod+fp16+i8mm` fixed. The Orin's Cortex-A78AE has dotprod and fp16 but no i8mm |
| `engine/cmake/strata_arm64_arch.cmake`: the default drops i8mm when the build CPU has none (Linux, not cross-compiling, `/proc/cpuinfo` without `i8mm`) | A build on the Orin itself is right without a flag. On a Spark or a Mac (they have i8mm) the default is the same as before, so their builds do not change |
| `engine/jetson/build_engine.sh` | The Spark build (`engine/spark/build_engine.sh`) with `ARCHS=87`, `-DSTRATA_ARM64_ARCH=armv8.2-a+dotprod+fp16`, and the job count from the free memory (one nvcc job a 4 GiB) |

What was checked, off the Orin:

- The Arm quant tier, built without i8mm and with it (Apple clang 21, M3 Pro): `quant_selftest` passes both ways
  (44 dot kernels, 6 activation kernels, 0 failures). Neither build has an SMMLA instruction in `dot_neon.o` or
  `act_neon.o`.
- A CUDA build with sm_87 (x86 host, CUDA 12.9, `-DCMAKE_CUDA_ARCHITECTURES="86;87" -DSTRATA_GEOMETRY=q4_lite`): it
  builds, and the binary holds sm_87 code beside the sm_86 code (57 and 58 named images).
- A cross build for aarch64 (x86 host, `aarch64-linux-gnu-g++` 13.3, nvcc 12.9 with the linux-sbsa cudart and cuBLAS
  12.9 from NVIDIA's redist, OpenSSL 3.0.13 arm64 from Ubuntu's ports, `STRATA_PORTABLE=ON`, sm_87, q4_lite): `strata`
  compiles and links (TLS on). Its disassembly has no SMMLA / UMMLA / USMMLA / BFMMLA / BFDOT / USDOT / SUDOT, and
  258 SDOT. It is a check only: JetPack 7.2.2 ships CUDA 13.2, so build on the board (or cross-build with 13.2's libraries).
- Not checked: a run of anything on an Orin.

The CUDA code has no test that picks out sm_86 alone except the RTX 30 speed defaults (`engine/src/core/nv_defaults.cpp`:
the `STRATA_*` list for compute capability 8.6). An Orin is 8.7, so it gets none of them. They were measured on RTX 30
cards only. Try them on the Orin by hand before you take any of them.

## The boards (assumed)

| | |
|---|---|
| Board | Jetson Orin NX 16GB, three of them |
| Software | JetPack 7.2.2: Jetson Linux 39.2.2, Ubuntu 24.04, kernel 6.8, CUDA 13.2.2, GCC 13.2 |
| GPU | Ampere, 1024 CUDA cores, compute capability 8.7, up to 918 MHz (MAXN) or 1173 MHz (MAXN_SUPER / 40W) |
| Memory | 16 GB LPDDR5, 102.4 GB/s, shared by the CPU and the GPU. CUDA can use about 15 GiB with the desktop off |
| Network | the module's 1 GbE (a Realtek on PCIe x1), one switch |

JetPack 7.2.2 has no image of its own: install 7.2.1 and then `sudo apt update && sudo apt dist-upgrade`.

## Prepare each board

```sh
sudo apt install cmake ninja-build libssl-dev python3-venv
sudo systemctl set-default multi-user.target     # no desktop: about 800 MB more for CUDA
sudo nvpmodel -m 0 && sudo jetson_clocks         # MAXN; MAXN_SUPER / 40W need the "super" flash configuration
sudo ethtool --set-eee eth0 eee off              # reports of the link coming up at 100 Mbps with EEE on (JetPack 7)
```

Reports to keep in mind (NVIDIA's forums and the Jetson Linux 39.2.2 release notes):

- Asking CUDA for more memory than the board has can reboot it (release notes, bug 5699079). Size the expert cache
  and the context so that the sum stays under the memory, and watch `tegrastats` the first time.
- The Ethernet interrupts land on CPU 0 and share their path with the NVMe drive. Heavy NVMe reads (the expert file
  tier, `--ple-io direct`) can add jitter to the link.
- One way at a time the link reaches about 930 Mbit/s. Both ways at once, about 700-800 Mbit/s in total.

## Build

On each board (or on one and copy `out-orin/engine` to the others; all of them must run the same build):

```sh
python3 -m venv terminal/.venv-build
terminal/.venv-build/bin/pip install -r terminal/requirements.txt -r terminal/requirements-build.txt
PATH="$PWD/terminal/.venv-build/bin:/usr/local/cuda/bin:$PATH" PYTHON="$PWD/terminal/.venv-build/bin/python" \
  SHAPE=q4_lite sh engine/jetson/build_engine.sh          # Qwen4-35B-A3B; without SHAPE: the Qwen3.8-Flash-Next engine
```

The engine lands in `out-orin/engine`. With 16 GB the script runs about 3 nvcc jobs. Add a swap file first if
a job is killed. How long it takes on an Orin is not measured.

## Memory: the open question

On a PC the remote stage keeps each worker's experts twice in some setups: pinned in RAM (the expert arena) and as
a cache in the card's memory. On an Orin both are the same 16 GB. Nothing in Strata Link plans for that yet:

- `device_free_bytes()` (`engine/src/core/expert_cache.cpp`) already sees an integrated GPU (`cudaDevAttrIntegrated`)
  and counts `MemAvailable` minus `STRATA_UMA_HEADROOM_GIB` (default 6). On a 16 GB board 6 GiB is a third of it.
  Try 2 or 3.
- `--mmap-experts` (the Spark's way to hold the experts once) is "not checked" with a remote stage, and its mapped
  source "gets no layer range; it maps the whole pack" (REMOTE_STAGE.md). With `stage_ship.py`'s sparse files a
  node only has its own layers' bytes, so the mapping may still work. That is not checked.
- The first thing to measure on one board is which of these holds its layers' experts once: the arena with a small
  `--expert-cache`, or `--mmap-experts`. Measure the decode speed and `tegrastats`' memory for each.

## Three boards

Qwen4-35B-A3B has 40 layers (`engine/include/strata/core/geometries/q4_lite.hpp`). The main board also runs the head,
the draft layer and the PLE table's reads, so give it fewer layers. An example split (not measured):

```sh
# board C (192.0.2.13), layers 27-39 - start it first
strata --serve --stage-worker 7841 --stage-begin 27 --stage-bind 192.0.2.13 ...model and context args...
# board B (192.0.2.12), layers 14-26, relaying to C
strata --serve --stage-worker 7841 --stage-begin 14 --stage-end 27 --stage-next 192.0.2.13:7841 --stage-bind 192.0.2.12 ...
# board A (main): in the model's config "args"
--layer-split 14 --split-device 0 --remote-stage 192.0.2.12:7841
```

Keys, certificates, what must agree between the boards and the tools (`stage_node.py`, `stage_ship.py`) are as in
[REMOTE_STAGE.md](REMOTE_STAGE.md). `stage_ship.py` sends each node only its layers, so a board does not need the
whole model on its NVMe.

What the 1 GbE link costs (arithmetic, not measured). The hand-off is `n_embd 2048 x 4 streams` a token: 32 KiB in
fp32, 16 KiB with `STRATA_REMOTE_ROWS=bf16` (opt-in on the main board: it changes answers a little). At about
117 MB/s:

| | one link | three boards (the relay carries it twice) |
|---|---|---|
| a decode window of 5 rows, fp32 | 160 KiB, about 1.4 ms each way | about 4 links: 5-6 ms a window |
| a 4,096-token prompt chunk, fp32 | 128 MiB, about 1.1 s | the relay's link is the limit: about 2.3 s a chunk |
| the same with bf16 rows | half of each | half of each |

In Strata Link's own three-PC test on 1 GbE, the relay's link ran at line rate on prompts (REMOTE_STAGE.md).
On three Orins the GPU's time per layer is likely to be longer than the link's, but that is not measured.

## Three stages on one PC, with a 1 GbE-like link (measured)

The three-board layout was run on one Linux PC before any Orin: three processes on one RTX 3090 (layers 0-13 with
the head and the draft layer, 14-26 as a relay, 27-39), the two workers in their own network namespaces, every link
a veth pair. With `tc netem rate 1gbit delay 100us` on each end, a socket test moved 119 MB/s and ping said
0.33 ms round trip (a real 1 GbE switch: about 117 MB/s).

Qwen4-35B-A3B Q8_0 (unsloth, PLE IQ4_NL), `--expert-cache 1600` in each process (4,800 in one process), int8 KV,
`--spec 2` with the MTP head, temperature 0, three short prompts of 400 tokens each and one 4,029-token prompt.
Engine 0.1.74-link (this branch), driver 580, CUDA 12.9, 2026-12-18.

| | decode, short (mean of 3) | prompt, 4,029 tokens |
|---|---|---|
| one process, no split | 136.1 tok/s | 3,630 tok/s (1.11 s) |
| three stages, link not limited | 70.2 tok/s | 2,327 tok/s (1.73 s) |
| three stages, 1 GbE, fp32 rows | 66.3 tok/s | 699 tok/s (5.77 s) |
| three stages, 1 GbE, `STRATA_REMOTE_ROWS=bf16` | 68.1 tok/s | 1,134 tok/s (3.55 s) |

- The link: 1 GbE against no limit cost 6% of the decode (about 0.8 ms a token) and made a 4K prompt 4.0 s
  slower in fp32 rows, 1.8 s with bf16 rows. On an Orin each token takes longer to compute, so the decode's share
  would be smaller; the prompt's added seconds would be the same.
- One process against three stages without a limit (136 against 70) is not the link: three processes shared one
  GPU and one CPU here, which boards do not. That number says nothing about three Orins.
- Answers: with temperature 0 the short answers differed from run to run in one process as well as in three, so
  the split is not what changes them (the engine's CPU expert path depends on timing: `STRATA_VERIFY_DEFER_CPU`, the
  Strata Link default, says it changes the output). The 4K prompt's answer was the same in every fp32 run.
- Memory, as the logs say it: each worker pinned only its layers' experts (`expert arena: layers 27-39 only
  (10.36 of 31.88 GiB)`) and kept its own GPU cache of them on top. On an Orin both come out of the same 16 GB.

The scripts (namespaces, keys, workers, the bench) are in [engine/jetson/sim](../engine/jetson/sim/README.md).

## Order of the first tests

1. One board: build, then run Qwen4-35B-A3B (a pack that fits one board) with no split. Note the decode speed, the
   prompt speed and `tegrastats`' memory.
2. One board: the memory question above (the arena or `--mmap-experts`).
3. Two boards, then three: the same model and prompts, with `STRATA_REMOTE_ROWS` unset and `bf16`.
