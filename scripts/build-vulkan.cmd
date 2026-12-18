@echo off
rem windows vulkan build: build-vulkan.cmd [build dir], needs the vulkan sdk
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "BUILD=%~1"
if "%BUILD%"=="" set "BUILD=build-vulkan"
cd /d "%~dp0.."
rem static crt so the release runs without the vc++ redist, avx2 is the cpu floor
cmake -S . -B "%BUILD%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_VULKAN=ON ^
    -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON ^
    -DCMAKE_POLICY_DEFAULT_CMP0091=NEW -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded || exit /b 1
cmake --build "%BUILD%" --parallel 14 --target runo-server || exit /b 1
echo BUILD OK
