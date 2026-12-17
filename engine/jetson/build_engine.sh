#!/bin/sh
# Build the Strata CUDA engine (with Strata Link's remote stage) for an NVIDIA Jetson Orin: sm_87, arm64 Linux, JetPack 7.2 (CUDA 13.2).
# NOT RUN ON AN ORIN YET: written from the DGX Spark build (engine/spark/build_engine.sh), which this calls with the Orin's settings.
#
#   engine/jetson/build_engine.sh                     # -> ./out-orin/engine
#   SHAPE=q4_lite engine/jetson/build_engine.sh       # the engine of a model shape (Qwen4-35B-A3B; tools/packaging/shape_build.sh)
#   BUILD_VISION=0 JOBS=2 engine/jetson/build_engine.sh
#
# What differs from the Spark build:
# - ARCHS=87 (Orin; AGX Orin, Orin NX and Orin Nano are all sm_87) instead of 121.
# - STRATA_ARM64_ARCH=armv8.2-a+dotprod+fp16: the Orin's Cortex-A78AE has no i8mm, which the Spark build's default assumes
#   (cmake/strata_arm64_arch.cmake also drops it by itself when it reads /proc/cpuinfo on such a CPU; this says it for a cross build too).
# - JOBS from the free memory, not the core count: nvcc jobs on a 16 GB board that shares its memory with the GPU run it out (one job a 4 GiB).
#
# Needs on the board: JetPack 7.2 (CUDA 13.2 in /usr/local/cuda), cmake, ninja-build, libssl-dev (the remote stage's TLS 1.3), Python 3.10+.
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd -P)

case "$(uname -s)-$(uname -m)" in
  Linux-aarch64|Linux-arm64) ;;
  *) echo "jetson/build_engine.sh: this builds on the Jetson (arm64 Linux)" >&2; exit 2 ;;
esac
model=$(tr -d '\000' </proc/device-tree/model 2>/dev/null || true)
case "$model" in
  *Orin*) echo "jetson/build_engine.sh: $model" ;;
  *) if [ "${FORCE:-0}" != 1 ]; then
       echo "jetson/build_engine.sh: /proc/device-tree/model says '${model:-nothing}', not a Jetson Orin (FORCE=1 builds anyway)" >&2
       exit 2
     fi ;;
esac
if grep -q '^Features.*[[:space:]]i8mm\([[:space:]]\|$\)' /proc/cpuinfo 2>/dev/null; then
  echo "jetson/build_engine.sh: note: this CPU reports i8mm; the build still leaves it out (STRATA_ARM64_ARCH to change that)" >&2
fi

avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
jobs_mem=$((avail_kb / 4194304))           # one nvcc job a 4 GiB of available memory
[ "$jobs_mem" -ge 1 ] || jobs_mem=1
cores=$(nproc)
[ "$jobs_mem" -lt "$cores" ] && jobs_auto=$jobs_mem || jobs_auto=$cores

ARCHS=${ARCHS:-87}
JOBS=${JOBS:-$jobs_auto}
OUT=${OUT:-$repo/out-orin/engine}
BUILD=${BUILD:-$repo/build-orin}
BUILD_VISION_DIR=${BUILD_VISION_DIR:-$repo/build-vision-orin}
arm64_arch=${STRATA_ARM64_ARCH:-armv8.2-a+dotprod+fp16}
STRATA_CMAKE_EXTRA="-DSTRATA_ARM64_ARCH=$arm64_arch ${STRATA_CMAKE_EXTRA:-}"
export ARCHS JOBS OUT BUILD BUILD_VISION_DIR STRATA_CMAKE_EXTRA
echo "jetson/build_engine.sh: sm_$ARCHS, -march=$arm64_arch, $JOBS jobs ($((avail_kb / 1048576)) GiB available, $cores cores)"
sh "$repo/engine/spark/build_engine.sh"

# the Spark script writes its own name and no CPU flavour into BUILD.json: say where this one came from
if [ -f "$OUT/BUILD.json" ]; then
  sed -i "s#\"source\": \"engine/spark/build_engine.sh\"#\"source\": \"engine/jetson/build_engine.sh\", \"arm64_arch\": \"$arm64_arch\"#" "$OUT/BUILD.json"
fi
