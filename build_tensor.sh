#!/usr/bin/env bash
# Builds every compiled tensor version. The Python versions need no build (numba compiles them on the first call).
#
# Run from the repository root:   ./build_tensor.sh
set -e

# tensor-java: the Java ChromHMM with the tensor forward-backward (JDK 17+)
#   -> implementations/tensor-java/ChromHMM.jar
implementations/tensor-java/build.sh

# 2p-tensor-java: the same, with the forward and the backward pass on two threads (JDK 17+); its pipeline section is
# commented out, the jar is kept up to date
#   -> implementations/2p-tensor-java/ChromHMM.jar
implementations/2p-tensor-java/build.sh

# tensor-native: the Java ChromHMM calling the native tensor library, and the library's backends (JDK 22+, make, g++):
# one thread (tensor-cpp), OpenMP (tensor-cpp-omp), BLAS (tensor-cpp-blas, -omp; built only if a CBLAS is installed,
# e.g. openblas-devel), CUDA (built only if nvcc is installed)
#   -> implementations/tensor-native/build/ChromHMM.jar, libtensorfb_cpu.so, libtensorfb_omp.so, libtensorfb_blas.so,
#      libtensorfb_cuda.so
make -C implementations/tensor-native
