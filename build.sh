#!/bin/sh
# Build the three command line tools into build/.
#
# Everything is header only and standard library only, so this is three
# independent compiles with no link step to speak of.  CXX can be overridden;
# w64devkit's g++ and MSVC's cl both work, as does clang++.
set -e
CXX=${CXX:-g++}
CXXFLAGS=${CXXFLAGS:--std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter}
OUT=${OUT:-build}
SRC=$(dirname "$0")

mkdir -p "$OUT"
for tool in dlc2onnx onnx2dlc dlc_info; do
    echo "  CXX $tool"
    "$CXX" $CXXFLAGS -I"$SRC/cpp/dlc_flat" -o "$OUT/$tool" "$SRC/cpp/$tool.cpp"
done
echo "built: $OUT"
