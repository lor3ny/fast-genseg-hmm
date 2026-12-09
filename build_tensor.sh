#!/usr/bin/env bash
# Builds the compiled tensor versions of the CPU, of the GPU or of both, for the machine it runs on (the C++ is
# compiled for this CPU, -march=native, and the CUDA for this GPU, -arch=native). The Python versions need no build
# (numba compiles them on the first call).
#
#   ./build_tensor.sh cpu  <cpu name>              the CPU versions
#   ./build_tensor.sh gpu  <gpu name>              the GPU version
#   ./build_tensor.sh both <cpu name> <gpu name>   both
# Give the names that run_pipeline.sh will get: the native libraries of each CPU and each GPU go to a folder of their
# own, implementations/tensor-native/build/<name>/, so that machines sharing this folder (the nodes of a cluster) each
# keep their own build. A name has letters, digits, dots, dashes and underscores.
#
# Run from the repository root, e.g.   ./build_tensor.sh both zen5-hx370 rtx4060
set -e


# The mode and the names; stop on anything else.
case $1 in
    cpu)  cpu=$2; gpu=""; ngiven=2 ;;
    gpu)  cpu=""; gpu=$2; ngiven=2 ;;
    both) cpu=$2; gpu=$3; ngiven=3 ;;
    *)    ngiven=0 ;;
esac
if [ $# -ne $ngiven ] || [ $ngiven -eq 0 ]; then
    echo "usage: ./build_tensor.sh cpu <cpu name> | gpu <gpu name> | both <cpu name> <gpu name>"
    exit 1
fi
for name in "${@:2}"; do
    case $name in ''|*[!A-Za-z0-9._-]*) echo "\"$name\": a name has only letters, digits, dots, dashes and underscores"; exit 1 ;; esac
done


# ChromHMM: every Java build compiles against the original jar, in the git submodule chromhmm/ (ChromHMM 1.28). A clone
# made without --recursive leaves that folder empty.
test -f chromhmm/ChromHMM.jar || { echo "chromhmm/ChromHMM.jar missing: run git submodule update --init (the submodule chromhmm/, ChromHMM 1.28)"; exit 1; }

# Java: a JDK 22+ first on the PATH compiles every Java version (the native versions call the C++ library through the
# FFM API). Stop at once on an older javac, e.g. a cluster's openjdk/11 (see "Java on a cluster" in the README).
javac -version 2>&1 | awk '/^javac / { split($2, v, "."); if (v[1] < 22) { print "javac is version " $2 ": the build needs a JDK 22+ first on the PATH (see \"Java on a cluster\" in the README)"; exit 1 } }'


# The CPU versions (modes cpu and both)
if [ $1 != gpu ]; then

# tensor-java: the Java ChromHMM with the tensor forward-backward (JDK 17+)
#   -> implementations/tensor-java/ChromHMM.jar (Java bytecode: the same for every machine)
implementations/tensor-java/build.sh

# 2p-tensor-java: the same, with the forward and the backward pass on two threads (JDK 17+); its pipeline section is
# commented out, the jar is kept up to date
#   -> implementations/2p-tensor-java/ChromHMM.jar
implementations/2p-tensor-java/build.sh

# tensor-native for this CPU: the Java ChromHMM calling the native tensor library (JDK 22+), and the library's CPU
# backends (make, g++): one thread (tensor-cpp), OpenMP (tensor-cpp-omp), BLAS (tensor-cpp-blas, -omp; needs a CBLAS,
# e.g. openblas-devel, see BLAS in implementations/tensor-native/Makefile)
#   -> implementations/tensor-native/build/<cpu name>/ChromHMM.jar, libtensorfb_cpu.so, libtensorfb_omp.so,
#      libtensorfb_blas.so
make -C implementations/tensor-native BUILD=build/$cpu jar cpu omp blas

fi


# The GPU version (modes gpu and both)
if [ $1 != cpu ]; then

# tensor-native for this GPU: the Java ChromHMM calling the native tensor library (JDK 22+), and the library's CUDA
# backend (tensor-cuda; needs nvcc)
#   -> implementations/tensor-native/build/<gpu name>/ChromHMM.jar, libtensorfb_cuda.so
make -C implementations/tensor-native BUILD=build/$gpu jar cuda

fi
