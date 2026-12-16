@echo off
rem windows cuda build: build-cuda.cmd [build dir] [cuda archs], 12.9 so volta still builds
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if "%CUDA_PATH_V12_9%"=="" (set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9") else (set "CUDA_PATH=%CUDA_PATH_V12_9%")
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "BUILD=%~1"
if "%BUILD%"=="" set "BUILD=build-cuda"
set "ARCHS=%~2"
set "EXTRA="
if not "%ARCHS%"=="" set "EXTRA=-DCMAKE_CUDA_ARCHITECTURES=%ARCHS%"
cd /d "%~dp0.."
cmake -S . -B "%BUILD%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER="%CUDA_PATH%\bin\nvcc.exe" %EXTRA% || exit /b 1
cmake --build "%BUILD%" --parallel 14 --target runo-server || exit /b 1
echo BUILD OK
