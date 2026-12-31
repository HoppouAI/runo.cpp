// everything ace includes from outside itself, pulled in before namespace ace so it stays global
#pragma once

#include <httplib.h>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "yyjson.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cctype>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <complex>
#include <condition_variable>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <fcntl.h>
#    include <intrin.h>
#    include <io.h>
#    include <windows.h>
#else
#    include <dirent.h>
#    include <fcntl.h>
#    include <sys/mman.h>
#    include <unistd.h>
#endif
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#    include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(__ARM_NEON)
#    include <arm_neon.h>
#endif

// yue2 builds its own minimp3 with float output, so ace's copy gets its own names
#define mp3dec_init         ace_mp3dec_init
#define mp3dec_decode_frame ace_mp3dec_decode_frame
#define mp3dec_f32_to_s16   ace_mp3dec_f32_to_s16

#include "../../../server/card-load.h"
#include "../../../server/jobs.h"
#include "../../../server/memory.h"
#include "../../../server/routes.h"
#include "../../fatal.h"
