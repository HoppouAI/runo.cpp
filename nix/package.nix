{
  lib,
  stdenv,
  cmake,
  ninja,
  shaderc,
  vulkan-headers,
  vulkan-loader,
  cudaPackages,
  autoAddDriverRunpath,
  cudaSupport ? false,
  vulkanSupport ? true,
  # null lets CMakeLists.txt pick every generation the toolkit supports,
  # a string such as "120a-real" builds for one and compiles much faster
  cudaArchitectures ? null,
  # "hash date", shown by the server as its version
  sourceRev ? "unknown",
}:

let
  buildStdenv = if cudaSupport then cudaPackages.backendStdenv else stdenv;
  onX86 = buildStdenv.hostPlatform.isx86_64;
in
buildStdenv.mkDerivation {
  pname = if cudaSupport then "runo-cpp-cuda" else "runo-cpp";
  version = "0.10.0";

  # the nix files stay out so editing them does not rebuild the engine
  src = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.difference ../. (
      lib.fileset.unions [
        ../nix
        ../flake.nix
        ../flake.lock
      ]
    );
  };

  # the source has no .git in the sandbox, cmake/version.cmake reads this instead
  postPatch = ''
    echo ${lib.escapeShellArg sourceRev} > SOURCE_REV
  '';

  nativeBuildInputs = [
    cmake
    ninja
  ]
  ++ lib.optionals vulkanSupport [ shaderc ]
  ++ lib.optionals cudaSupport [
    cudaPackages.cuda_nvcc
    autoAddDriverRunpath
  ];

  buildInputs =
    lib.optionals vulkanSupport [
      vulkan-headers
      vulkan-loader
    ]
    ++ lib.optionals cudaSupport (
      with cudaPackages;
      [
        cuda_cccl
        cuda_cudart
        cuda_nvml_dev
        libcublas
      ]
    );

  cmakeFlags = [
    (lib.cmakeFeature "CMAKE_BUILD_TYPE" "Release")
    (lib.cmakeBool "GGML_NATIVE" false)
    (lib.cmakeBool "GGML_VULKAN" vulkanSupport)
    (lib.cmakeBool "GGML_CUDA" cudaSupport)
  ]
  ++ lib.optionals onX86 [
    (lib.cmakeBool "GGML_AVX" true)
    (lib.cmakeBool "GGML_AVX2" true)
    (lib.cmakeBool "GGML_FMA" true)
    (lib.cmakeBool "GGML_F16C" true)
  ]
  ++ lib.optionals vulkanSupport [
    (lib.cmakeFeature "Vulkan_GLSLC_EXECUTABLE" "${shaderc.bin}/bin/glslc")
  ]
  ++ lib.optionals (cudaSupport && cudaArchitectures != null) [
    (lib.cmakeFeature "CMAKE_CUDA_ARCHITECTURES" cudaArchitectures)
  ];

  ninjaFlags = [ "runo-server" ];

  installPhase = ''
    runHook preInstall
    install -Dm755 bin/runo-server $out/bin/runo-server
    runHook postInstall
  '';

  meta = {
    description = "Every music model Runo uses in one C++ server, ACE Music v1 Flash, ACE-Step 1.5 and YuE2";
    homepage = "https://github.com/HoppouAI/runo.cpp";
    license = lib.licenses.agpl3Only;
    mainProgram = "runo-server";
    platforms = [
      "x86_64-linux"
      "aarch64-linux"
    ];
  };
}
