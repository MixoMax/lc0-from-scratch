#!/usr/bin/bash
# Builds libbb_chess.so as a shared library
# Override the compiler with:  FC=ifx ./build.sh
set -e
FC=${FC:-gfortran}
ARCH_FLAGS=${ARCH_FLAGS:--march=native}
FFLAGS="-O3 -std=f2008 -fwrapv -Wno-unused-dummy-argument $ARCH_FLAGS -flto -fopenmp -fno-stack-check -fno-stack-protector -ffree-line-length-none"

mkdir -p bin
MODFLAG=""
if [[ "$FC" == *gfortran* ]]; then
    MODFLAG="-J bin"
fi
ENGINE_SOURCES=(
    src/Engine/bb_magic.f90
    src/Engine/precomputed_attack_tables.f90
    src/Engine/bitboard_engine.f90
    src/Engine/bb_search.f90
    src/Engine/bb_nn_v2.f90
    src/Engine/bb_uci_search.f90
) # Note: keep in this order!
$FC $FFLAGS $MODFLAG -fPIC -shared -o bin/libbb_chess.so "${ENGINE_SOURCES[@]}" src/Engine/bb_main.f90
echo "Built libbb_chess.so"
