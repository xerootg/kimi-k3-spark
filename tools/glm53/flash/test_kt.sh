#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
B=tools/glm53/flash/build
mkdir -p "$B/tmp"
export TMPDIR="$PWD/$B/tmp"

echo "=== 1. C99 strict header check (tools/glm53/kt_trellis.h) ==="
${CC:-gcc} -std=c99 -O2 -Wall -Wextra -Werror -pedantic -x c -c tools/glm53/kt_trellis.h -o "$B/kt_c99.o"

BASE_FLAGS="-O3 -std=c++17 -pthread -march=x86-64-v3 ${G53_VNNI:--mavxvnni -mgfni} -fno-tree-loop-distribute-patterns -ffp-contract=off -fno-fast-math -Itools/bitexact"
WRAP_FLAGS="-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=posix_memalign,--wrap=aligned_alloc"

echo "=== 2. Build & run test_kt (MXCSR unchecked fast path + redo + offline pool) ==="
${CXX:-g++} $BASE_FLAGS -Wall -Wextra tools/glm53/flash/test_kt.cpp $WRAP_FLAGS -o "$B/test_kt"
"$B/test_kt"

echo "=== 3. Build & run test_kt_redo (-DF53_FORCE_REDO forced clean path) ==="
${CXX:-g++} $BASE_FLAGS -DF53_FORCE_REDO -Wall -Wextra tools/glm53/flash/test_kt.cpp $WRAP_FLAGS -o "$B/test_kt_redo"
"$B/test_kt_redo"

echo "=== 4. Build standalone f53q binary ==="
${CXX:-g++} $BASE_FLAGS tools/glm53/flash/f53q.cpp -o "$B/f53q"
