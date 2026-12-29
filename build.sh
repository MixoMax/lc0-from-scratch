#!/usr/bin/bash
# Builds libbb_chess.so as a shared library
# Override the compiler with:  FC=ifx ./build.sh
set -e
FC=${FC:-gfortran}
ARCH_FLAGS=${ARCH_FLAGS:--march=native}
BASE_FFLAGS="-O3 -std=f2008 -Wno-unused-dummy-argument $ARCH_FLAGS -flto -fopenmp -fno-stack-check -fno-stack-protector -ffree-line-length-none"
# Isolate -fwrapv to modules requiring modular 64-bit integer wraparound so GCC
# preserves SCEV, IVOPTS, and auto-vectorization in the search & engine hot paths.
WRAPV_FFLAGS="$BASE_FFLAGS -fwrapv"
FAST_FFLAGS="$BASE_FFLAGS -fno-math-errno -fno-trapping-math"

mkdir -p bin/obj
MODFLAG=""
if [[ "$FC" == *gfortran* ]]; then
    MODFLAG="-J bin -I bin"
fi

WRAPV_SOURCES=(
    src/Engine/bb_magic.f90
    src/Engine/precomputed_attack_tables.f90
    src/Engine/bb_rng.f90
)
FAST_SOURCES=(
    src/Engine/bitboard_engine.f90
    src/Engine/bb_search.f90
    src/Engine/bb_nn_v2.f90
    src/Engine/bb_uci_search.f90
    src/Engine/bb_main.f90
)

OBJS=()
for src in "${WRAPV_SOURCES[@]}"; do
    obj="bin/obj/$(basename "${src%.f90}").o"
    $FC $WRAPV_FFLAGS $MODFLAG -fPIC -c "$src" -o "$obj"
    OBJS+=("$obj")
done
for src in "${FAST_SOURCES[@]}"; do
    obj="bin/obj/$(basename "${src%.f90}").o"
    $FC $FAST_FFLAGS $MODFLAG -fPIC -c "$src" -o "$obj"
    OBJS+=("$obj")
done

$FC $FAST_FFLAGS -fPIC -shared -o bin/libbb_chess.so "${OBJS[@]}"
echo "Built libbb_chess.so"
