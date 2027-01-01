cmake_minimum_required(VERSION 3.21)
project(runo C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Threads REQUIRED)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# tensor names in the acestep and yue2 graphs run past ggml's default 64, every target has to agree
add_compile_definitions(GGML_MAX_NAME=128)
if(MSVC)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX)
    # nvcc reads a bare /utf-8 as a second input file
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>" "$<$<COMPILE_LANGUAGE:C,CXX>:/bigobj>")
endif()

# volta (v100) needs a 12.x toolkit, cuda 13 dropped sm_70
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.0")
        set(CMAKE_CUDA_ARCHITECTURES "75-virtual;80-virtual;86-real;89-real;120a-real")
    elseif(CUDAToolkit_FOUND AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
        set(CMAKE_CUDA_ARCHITECTURES "70-real;75-virtual;80-virtual;86-real;89-real;120a-real")
    else()
        set(CMAKE_CUDA_ARCHITECTURES "70-real;75-virtual;80-virtual;86-real;89-real")
    endif()
endif()
if(NOT DEFINED GGML_CUDA_GRAPHS)
    set(GGML_CUDA_GRAPHS_DEFAULT ON)
endif()

# one static ggml for every engine, cuda and vulkan can both be built in
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/llama.cpp)
set(LLAMA_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp)

set(VERSION_OUTPUT ${CMAKE_BINARY_DIR}/generated/version.h)
add_custom_target(runo-version ALL
    COMMAND ${CMAKE_COMMAND} -DSRC_DIR=${CMAKE_CURRENT_SOURCE_DIR} -DOUTPUT=${VERSION_OUTPUT} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/version.cmake
    BYPRODUCTS ${VERSION_OUTPUT})

set(HTTPLIB_DEFS
    CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=1048576
    CPPHTTPLIB_LISTEN_BACKLOG=512
    CPPHTTPLIB_REQUEST_URI_MAX_LENGTH=32768
    CPPHTTPLIB_TCP_NODELAY=1)

function(runo_engine target)
    target_include_directories(${target} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
        ${LLAMA_DIR}/vendor
        ${LLAMA_DIR}/vendor/cpp-httplib
        ${CMAKE_BINARY_DIR}/generated)
    target_include_directories(${target} SYSTEM PRIVATE ${LLAMA_DIR}/ggml/include ${LLAMA_DIR}/ggml/src)
    target_compile_definitions(${target} PRIVATE ${HTTPLIB_DEFS})
    target_link_libraries(${target} PUBLIC ggml cpp-httplib Threads::Threads)
    if(WIN32)
        target_compile_definitions(${target} PRIVATE WIN32_LEAN_AND_MEAN)
    endif()
    if(NOT MSVC)
        target_compile_options(${target} PRIVATE -Wall -Wno-unused-parameter -Wno-unused-function -Wno-unused-variable)
    endif()
    add_dependencies(${target} runo-version)
endfunction()

add_library(runo-yyjson STATIC third_party/yyjson/yyjson.c)
target_include_directories(runo-yyjson PUBLIC third_party/yyjson)
if(MSVC)
    target_compile_options(runo-yyjson PRIVATE /W0)
else()
    target_compile_options(runo-yyjson PRIVATE -w)
endif()

# acestep.cpp, built inside namespace ace through the wrappers so its names stay clear of flash's copies
set(ACE_DIR src/engines/ace)
add_library(runo-ace STATIC
    ${ACE_DIR}/wrap/request.cpp
    ${ACE_DIR}/wrap/model-store.cpp
    ${ACE_DIR}/wrap/pipeline-lm.cpp
    ${ACE_DIR}/wrap/pipeline-synth.cpp
    ${ACE_DIR}/wrap/pipeline-synth-ops.cpp
    ${ACE_DIR}/wrap/pipeline-align.cpp
    ${ACE_DIR}/wrap/pipeline-understand.cpp
    ${ACE_DIR}/wrap/routes.cpp)
target_include_directories(runo-ace PRIVATE ${ACE_DIR} ${ACE_DIR}/solvers ${ACE_DIR}/compat)
target_link_libraries(runo-ace PUBLIC runo-yyjson ${CMAKE_DL_LIBS})
runo_engine(runo-ace)

# yue2.cpp with the sheetsage2 transcriber and the audio tokenizers
set(YUE2_DIR src/engines/yue2)
set(YUE2_FILES
    common/log.cpp common/gguf_file.cpp common/weights.cpp common/backend.cpp common/graph.cpp common/rng.cpp
    common/audio_wav.cpp common/audio_codec.cpp common/resample.cpp tokenizer/unicode_data.cpp tokenizer/unicode.cpp
    tokenizer/bpe.cpp yue2/protocol.cpp yue2/model.cpp yue2/kv_cache.cpp yue2/graph.cpp yue2/slider.cpp yue2/sampler.cpp
    yue2/prompt.cpp yue2/engine.cpp yue2/nar.cpp yue2/pipeline.cpp yue2/request.cpp yue2/runner.cpp vae/oobleck.cpp
    vae/graph.cpp sheetsage/vocab.cpp sheetsage/spelling.cpp sheetsage/events.cpp sheetsage/model.cpp sheetsage/mel.cpp
    sheetsage/encoder.cpp sheetsage/decoder.cpp sheetsage/heads.cpp sheetsage/refine.cpp sheetsage/transcribe.cpp
    sheetsage/notation_grid.cpp sheetsage/notation_abc.cpp sheetsage/notation_render.cpp sheetsage/midi.cpp
    sheetsage/exports.cpp audiotok/tokenizer.cpp service/service.cpp service/results.cpp
    server/jobs.cpp server/handlers.cpp server/entry.cpp)
list(TRANSFORM YUE2_FILES PREPEND ${YUE2_DIR}/)
add_library(runo-yue2 STATIC ${YUE2_FILES})
target_include_directories(runo-yue2 PRIVATE ${YUE2_DIR} ${YUE2_DIR}/compat)
runo_engine(runo-yue2)

# ace-flash.cpp, the looped lm runs on the patched llama
set(FLASH_DIR src/engines/flash)
add_library(runo-flash STATIC
    ${FLASH_DIR}/flash/lm.cpp
    ${FLASH_DIR}/flash/lora.cpp
    ${FLASH_DIR}/flash/blend.cpp
    ${FLASH_DIR}/flash/audio.cpp
    ${FLASH_DIR}/flash/audiotok.cpp
    ${FLASH_DIR}/flash/song.cpp
    ${FLASH_DIR}/flash/describe.cpp
    ${FLASH_DIR}/flash/master.cpp
    ${FLASH_DIR}/server/jobs.cpp
    ${FLASH_DIR}/server/routes.cpp)
target_include_directories(runo-flash PRIVATE ${FLASH_DIR} ${FLASH_DIR}/acemusic)
target_link_libraries(runo-flash PUBLIC llama-common llama)
runo_engine(runo-flash)

# rvc voices, on the same device code as hsvc
add_library(runo-rvc STATIC
    src/engines/rvc/convert.cpp src/engines/rvc/audio/envelope.cpp src/engines/rvc/audio/filters.cpp src/engines/rvc/infer/f0_tools.cpp
    src/engines/rvc/infer/retrieval.cpp src/engines/rvc/models/flow.cpp src/engines/rvc/models/harmonic_source.cpp
    src/engines/rvc/models/nsf_hifigan.cpp src/engines/rvc/models/refinegan.cpp src/engines/rvc/models/synthesizer.cpp
    src/engines/rvc/models/text_encoder.cpp src/engines/rvc/models/voice_config.cpp src/engines/rvc/nn/ops.cpp src/engines/rvc/nn/weights.cpp)
target_include_directories(runo-rvc PRIVATE src/engines/rvc)
runo_engine(runo-rvc)

add_executable(runo-server src/server/main.cpp src/server/logs.cpp src/server/lyrics.cpp src/server/voice.cpp src/server/studio.cpp src/server/midi.cpp src/server/words.cpp)
target_link_libraries(runo-server PRIVATE runo-ace runo-yue2 runo-flash runo-rvc)
runo_engine(runo-server)
if(WIN32)
    target_link_libraries(runo-server PRIVATE ws2_32)
endif()
