# cmake/strata_arm64_arch.cmake - the cache value STRATA_ARM64_ARCH: the -march of ggml-cpu's portable arm64 build (cmake/strata_ggml.cmake)
# and of the Arm tier files of strata_quant (cmake/backends/quant.cmake, src/inkling2/CMakeLists.txt).  Included where one of them is configured;
# the first include sets it, the later ones and a -DSTRATA_ARM64_ARCH=... on the command line are kept.
#
# The default is armv8.2-a+dotprod+fp16+i8mm, what a DGX Spark (Grace) and the Macs the builds ran on have, so their builds do not change.
# A Jetson Orin's Cortex-A78AE is Armv8.2 with dotprod and fp16 but no i8mm: built on such a CPU (Linux, not cross-compiling, /proc/cpuinfo's
# Features without i8mm) the default drops i8mm, so no SMMLA can reach it.  A cross build for an Orin passes the value itself
# (engine/jetson/build_engine.sh does).
if(NOT DEFINED CACHE{STRATA_ARM64_ARCH})
  set(_strata_arm64_default "armv8.2-a+dotprod+fp16+i8mm")
  if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CROSSCOMPILING AND EXISTS "/proc/cpuinfo")
    file(STRINGS "/proc/cpuinfo" _strata_cpu_features REGEX "^Features")
    if(_strata_cpu_features AND NOT _strata_cpu_features MATCHES "(^|[ \t;])i8mm([ \t;]|$)")
      set(_strata_arm64_default "armv8.2-a+dotprod+fp16")
      message(STATUS "Strata: this CPU has no i8mm (a Jetson Orin's Cortex-A78AE has none): arm64 code is built for ${_strata_arm64_default}")
    endif()
    unset(_strata_cpu_features)
  endif()
  set(STRATA_ARM64_ARCH "${_strata_arm64_default}" CACHE STRING "arm64: -march of ggml-cpu's portable build and of the Arm tier files")
  unset(_strata_arm64_default)
endif()
