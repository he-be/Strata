@echo off
rem Local build of the Sync-Strata engine for the RTX 3060 Ti (sm_86 only). Flags from the release's BUILD.json.
rem   build-3060ti.bat configure | build-3060ti.bat [targets]   (default: strata strata_kq)
setlocal
cd /d "%~dp0"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "NVCC=%CUDA_PATH:\=/%/bin/nvcc.exe"
chcp 65001 >nul
if /i "%~1"=="configure" goto :configure
set "TARGETS=%*"
if "%TARGETS%"=="" set "TARGETS=strata strata_kq"
rem 4 jobs: nvcc jobs take several GB each, and the PC is in use
ninja -C build-3060ti -j 4 %TARGETS%
exit /b %errorlevel%
:configure
cmake -S . -B build-3060ti -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GGML_CUDA=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=86 "-DCMAKE_CUDA_COMPILER=%NVCC%" ^
  -DSTRATA_GGML_DIR=%~dp0third_party/llama.cpp
exit /b %errorlevel%
