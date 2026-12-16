@echo off
rem windows vulkan build: build-vulkan.cmd [build dir], needs the vulkan sdk
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "BUILD=%~1"
if "%BUILD%"=="" set "BUILD=build-vulkan"
cd /d "%~dp0.."
cmake -S . -B "%BUILD%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_VULKAN=ON || exit /b 1
cmake --build "%BUILD%" --parallel 14 --target runo-server || exit /b 1
echo BUILD OK
