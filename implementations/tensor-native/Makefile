# Builds the native tensor forward-backward (libtensorfb) and the Java ChromHMM that calls it, for the machine it runs
# on (-march=native, -arch=native), into a build folder (BUILD, default build/).
#
#   make           the jar, the CPU libraries, the BLAS one if a CBLAS is installed, the CUDA one if nvcc is
#                  -> $(BUILD)/ChromHMM.jar, libtensorfb_cpu.so, libtensorfb_omp.so (, libtensorfb_blas.so,
#                     libtensorfb_cuda.so)
#   make cpu       the CPU library, one thread     -> $(BUILD)/libtensorfb_cpu.so
#   make omp       the CPU library, OpenMP threads -> $(BUILD)/libtensorfb_omp.so
#   make blas      the CPU library, GEMMs (CBLAS)  -> $(BUILD)/libtensorfb_blas.so (needs a BLAS, see BLAS below)
#   make cuda      the CUDA library (needs nvcc)   -> $(BUILD)/libtensorfb_cuda.so
#   make jar       the jar only                    -> $(BUILD)/ChromHMM.jar
#   make clean     removes build/, with the build folders of every machine
#
# Run from this folder, or from the repository root:   make -C implementations/tensor-native
# build_tensor.sh gives each CPU and each GPU its own build folder, named as in run_pipeline.sh, e.g.
#   make -C implementations/tensor-native BUILD=build/zen5-hx370 jar cpu omp blas
#   make -C implementations/tensor-native BUILD=build/rtx4060 jar cuda
# so that machines sharing this folder (the nodes of a cluster) each keep the libraries compiled for them.
#
# The jar is the original ChromHMM jar with three classes replaced or added: tensor-java's ChromHMM.java (option
# -tensor), unchanged; TensorForwardBackward.java of this folder, which calls the library; and tensor-java's pure-Java
# kernel renamed TensorForwardBackwardJava, the fallback. Which library runs is chosen when Java starts:
#   java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/zen5-hx370/libtensorfb_cpu.so \
#        -jar implementations/tensor-native/build/zen5-hx370/ChromHMM.jar LearnModel -tensor ...
# Without -Dtensorfb.library the jar runs the Java kernel, like tensor-java.

ROOT      = ../..
TENSORJAVA = $(ROOT)/implementations/tensor-java/edu/mit/compbio/ChromHMM

# the build folder, relative to this folder (make BUILD=build/<name>)
BUILD     = build

# C++ (CPU backend). -ffp-contract=off: no fused multiply-add, as in Java and in numba without fastmath, so that the
# arithmetic is that of tensor-java operation for operation; the loops are still vectorised (-O3 -march=native).
CXX       = g++
CXXFLAGS  = -O3 -march=native -ffp-contract=off -std=c++17 -fPIC -Wall -Wextra -Iinclude
OPENMP    = -fopenmp

# macOS (Apple silicon, Homebrew: brew install libomp openblas). g++ is Apple's clang there: no OpenMP of its own
# (Homebrew's libomp instead) and -mcpu=native for arm64; OpenBLAS from Homebrew. The libraries keep the .so name.
UNAME     := $(shell uname -s)
ifeq ($(UNAME),Darwin)
BREW      := $(shell brew --prefix 2> /dev/null || echo /opt/homebrew)
CXX       = clang++
CXXFLAGS  = -O3 -mcpu=native -ffp-contract=off -std=c++17 -fPIC -Wall -Wextra -Iinclude
OPENMP    = -Xpreprocessor -fopenmp -I$(BREW)/opt/libomp/include -L$(BREW)/opt/libomp/lib -lomp \
            -Wl,-rpath,$(BREW)/opt/libomp/lib
BLASINCLUDE ?= $(BREW)/opt/openblas/include
BLASLIBS  ?= -L$(BREW)/opt/openblas/lib -lopenblas -Wl,-rpath,$(BREW)/opt/openblas/lib
endif

# BLAS (BLAS backend): any CBLAS, single-threaded (the backend makes its own OpenMP threads). Default: Fedora's
# OpenBLAS (sudo dnf install openblas-devel; libopenblas.so is its serial build). Another one, on the command line or
# from the environment (build_tensor.sh, a cluster module), e.g.
#   make BLASINCLUDE=/usr/include/blis BLASLIBS=-lblis
#   export BLASINCLUDE=$OPENBLAS_ROOT/include BLASLIBS="-L$OPENBLAS_ROOT/lib -lopenblas"
BLASINCLUDE ?= /usr/include/openblas
BLASLIBS  ?= -lopenblas

# CUDA (GPU backend): nvcc from the PATH, else from /usr/local/cuda; -arch=native compiles for the GPU of this machine
NVCC      = $(firstword $(shell command -v nvcc) $(wildcard /usr/local/cuda/bin/nvcc) nvcc)
NVCCFLAGS = -O3 -std=c++17 -arch=native -Xcompiler -fPIC -Iinclude

# Java: the FFM API needs a JDK 22+ compiler (Fedora: sudo dnf install java-25-openjdk-devel). The newest javac
# under /usr/lib/jvm if there is one, else the one on the PATH; or give it:   make JAVAC=<path to javac>
JAVAC     = $(lastword javac $(sort $(wildcard /usr/lib/jvm/java-2[2-9]*/bin/javac)))
JAVASOURCES = $(TENSORJAVA)/ChromHMM.java \
              java/edu/mit/compbio/ChromHMM/TensorForwardBackward.java \
              java/edu/mit/compbio/ChromHMM/TensorNative.java \
              $(BUILD)/java/TensorForwardBackwardJava.java

.PHONY: all cpu omp blas cuda jar clean noblas nocuda

# the BLAS library only where a CBLAS header is found, the CUDA library only where nvcc is installed
all: jar cpu omp
ifneq ($(wildcard $(BLASINCLUDE)/cblas.h),)
all: blas
else
all: noblas
endif
ifneq ($(shell command -v $(NVCC)),)
all: cuda
else
all: nocuda
endif

noblas:
	@echo "$(BLASINCLUDE)/cblas.h not found: BLAS library not built (see BLAS in the Makefile)"

nocuda:
	@echo "nvcc not found: CUDA library not built"

cpu: $(BUILD)/libtensorfb_cpu.so

omp: $(BUILD)/libtensorfb_omp.so

blas: $(BUILD)/libtensorfb_blas.so

cuda: $(BUILD)/libtensorfb_cuda.so

jar: $(BUILD)/ChromHMM.jar

$(BUILD)/libtensorfb_cpu.so: src/cpu/tensorfb.cpp src/common/kernel.hpp include/tensorfb.h
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -shared -o $@ $<

$(BUILD)/libtensorfb_omp.so: src/omp/tensorfb.cpp src/common/kernel.hpp include/tensorfb.h
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(OPENMP) -shared -o $@ $<

$(BUILD)/libtensorfb_blas.so: src/blas/tensorfb.cpp src/common/kernel.hpp include/tensorfb.h
	@test -f $(BLASINCLUDE)/cblas.h || { echo "$(BLASINCLUDE)/cblas.h not found: install a CBLAS (openblas-devel) or give its folder (see BLAS in the Makefile)"; exit 1; }
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(OPENMP) -I$(BLASINCLUDE) -shared -o $@ $< $(BLASLIBS)

$(BUILD)/libtensorfb_cuda.so: src/cuda/tensorfb.cu include/tensorfb.h
	@command -v $(NVCC) > /dev/null || { echo "nvcc not found: install the CUDA toolkit"; exit 1; }
	mkdir -p $(BUILD)
	$(NVCC) $(NVCCFLAGS) -shared -o $@ $< -lcublas

# tensor-java's pure-Java kernel, renamed: the parent class of this folder's TensorForwardBackward (whole words only,
# written without \b, which macOS's sed does not know)
$(BUILD)/java/TensorForwardBackwardJava.java: $(TENSORJAVA)/TensorForwardBackward.java
	mkdir -p $(BUILD)/java
	sed -E 's/(^|[^A-Za-z0-9_])TensorForwardBackward([^A-Za-z0-9_]|$$)/\1TensorForwardBackwardJava\2/g' $< > $@

# the jar is written as ChromHMM.jar.new and renamed at the end: a run already using ChromHMM.jar keeps the old file
$(BUILD)/ChromHMM.jar: $(JAVASOURCES) $(ROOT)/chromhmm/ChromHMM.jar
	@$(JAVAC) -version 2>&1 | awk '{ split($$2, v, "."); if (v[1] < 22) { print "$(JAVAC) is version " $$2 ": the FFM API needs JDK 22+ (see JAVAC in the Makefile)"; exit 1 } }'
	rm -rf $(BUILD)/classes
	$(JAVAC) -nowarn -encoding UTF-8 --release 22 -cp $(ROOT)/chromhmm/ChromHMM.jar -d $(BUILD)/classes $(JAVASOURCES)
	cp $(ROOT)/chromhmm/ChromHMM.jar $@.new
	jar uf $@.new -C $(BUILD)/classes .
	mv $@.new $@
	rm -rf $(BUILD)/classes

clean:
	rm -rf build
