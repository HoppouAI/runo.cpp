# Generate version.h with the current git commit hash and date.
# Only rewrites the file if the content changed (avoids rebuild cascade).
# Usage: cmake -DSRC_DIR=... -DOUTPUT=... -P version.cmake

execute_process(
    COMMAND git rev-parse --short HEAD
    WORKING_DIRECTORY "${SRC_DIR}"
    OUTPUT_VARIABLE GIT_HASH
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
    RESULT_VARIABLE GIT_RESULT
)
if(NOT GIT_RESULT EQUAL 0)
    set(GIT_HASH "unknown")
endif()

execute_process(
    COMMAND git show -s --format=%cs HEAD
    WORKING_DIRECTORY "${SRC_DIR}"
    OUTPUT_VARIABLE GIT_DATE
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
    RESULT_VARIABLE DATE_RESULT
)
if(NOT DATE_RESULT EQUAL 0)
    set(GIT_DATE "unknown")
endif()

# source archives have no .git, a SOURCE_REV file holds "hash date" instead
if(GIT_HASH STREQUAL "unknown" AND EXISTS "${SRC_DIR}/SOURCE_REV")
    file(STRINGS "${SRC_DIR}/SOURCE_REV" REV LIMIT_COUNT 1)
    string(REPLACE " " ";" REV "${REV}")
    list(LENGTH REV REV_N)
    list(GET REV 0 GIT_HASH)
    if(REV_N GREATER 1)
        list(GET REV 1 GIT_DATE)
    endif()
endif()

set(CONTENT "#pragma once\n#define RUNO_VERSION \"${GIT_HASH} (${GIT_DATE})\"\n#define ACE_VERSION RUNO_VERSION\n")

if(EXISTS "${OUTPUT}")
    file(READ "${OUTPUT}" EXISTING)
    if("${EXISTING}" STREQUAL "${CONTENT}")
        return()
    endif()
endif()

file(WRITE "${OUTPUT}" "${CONTENT}")
