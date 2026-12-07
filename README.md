# fast-genseg-hmm

Faster training and segmentation for ChromHMM, using the tensor formulation of the SC26 tensor Viterbi for HSMMs.
ChromHMM is a plain HMM, so the Brick's duration axis becomes the position inside a run of identical bins: each run
is handled with precomputed matrix powers instead of one bin at a time. Every tensor version gives Java's model to
rounding and the same segmentation.

## Layout

```
chromhmm/                  original Java ChromHMM 1.28 (the reference)
implementations/
  port/                    ChromHMM in Python, a line-by-line port of the Java code
  tensor/                  tensor version in Python: NumPy, or compiled with numba (--numba-jit); tests
  tensor-java/             tensor version inside the Java ChromHMM (option -tensor); build.sh
  2p-tensor-java/          tensor-java's kernel with forward and backward on two threads (option -tensor); build.sh
  tensor-native/           native tensor kernel libtensorfb (C++ backends: one thread, OpenMP, BLAS; CUDA not written yet) called from
                           tensor-java through Java's FFM API, with the Java kernel as fallback; Makefile
input/                     the input of every version: bam/, cellmarkfiletable.txt, hg19.txt
build_tensor.sh            builds every compiled tensor version (tensor-java, 2p-tensor-java, tensor-native)
run_pipeline.sh            runs the pipeline with every version, one section each, with and without images
plot_pipeline.py           end-to-end plot of the last run, 1, 2 or 4 threads x with or without images: out/end_to_end.png
out/with-images/<version>/ results with ChromHMM's per-iteration images: binary/, model/, segmentation/, logs, times
out/no-images/<version>/   the same run with -noimage
benchmarks/                scaling benchmarks (threads, chromosomes, states) and E-step timings
```

## Versions

| Version | Implementation |
| --- | --- |
| `java`, `java-p4` | original Java ChromHMM; `-p 4` trains on 4 threads |
| `port-python`, `port-numba` | Python port, as plain Python (about 3 h, off by default) or compiled with numba |
| `tensor-numpy`, `tensor-numba`, `tensor-numba-p4` | tensor version in Python |
| `tensor-java`, `tensor-java-p4` | tensor version in Java |
| `2p-tensor-java` | tensor version in Java, forward and backward pass on 2 threads, then the runs split between them (section commented out: replaced in the runs by the OpenMP versions) |
| `tensor-cpp` | Java ChromHMM calling the C++ kernel of `libtensorfb`: tensor-java's kernel ported operation for operation, same model to the last digit |
| `tensor-cpp-omp` | the same with the OpenMP kernel: 4 threads inside each chromosome (boundary chains at the same time, then the runs split) |
| `tensor-cpp-blas`, `tensor-cpp-blas-omp` | the same with the BLAS kernel, on 1 or 4 threads: runs grouped by combination and length, the work inside them as matrix products (GEMM, single-threaded OpenBLAS); same model on 1 and 4 threads |
| `tensor-cuda` | the same with the CUDA kernel (not written yet: section commented out) |

Every training runs exactly 200 iterations (`-d -1` turns off ChromHMM's convergence test), so all versions do the
same work.
`-p 4` switches ChromHMM from its default incremental EM to standard Baum-Welch with one chromosome per thread, as Java does.
The `-omp` versions keep the default incremental EM and use 4 threads inside each chromosome; the plot compares them
with `java-p4`, ChromHMM's own parallel training on the same 4 cores.

## Dependencies

| Needed for | Dependency | Tested with |
| --- | --- | --- |
| `java`, `tensor-java`, `2p-tensor-java` | Java runtime 17+; JDK 17+ (`javac`, `jar`) to build | Java 25 |
| `tensor-native` | JDK 22+ (the FFM API), `make`, `g++` (C++17, OpenMP) | JDK 25, GCC 16, GNU Make 4.4 |
| `tensor-native`, BLAS backend | a single-threaded CBLAS (OpenBLAS by default) | OpenBLAS 0.3.29 |
| `tensor-native`, CUDA backend (optional) | CUDA toolkit (`nvcc`) | not installed yet |
| `port-*`, `tensor-*` in Python, plots | Python 3 with NumPy, numba, matplotlib; pytest for the tests | Python 3.14, NumPy 2.4, numba 0.64, matplotlib 3.10 |
| Pipeline | `taskset` (util-linux), GNU `time` (`/usr/bin/time`) | |
| Cutting the input BAMs (already in `input/`) | `samtools` | 1.25 |

On Fedora: `sudo dnf install java-25-openjdk-devel gcc-c++ make openblas-devel samtools util-linux time`, and
`pip install numpy numba matplotlib pytest`.

## Build

Run from the repository root. `./build_tensor.sh` runs the three builds below in order. Build before running the
pipeline: `run_pipeline.sh` does not build, it checks that the jars and the C++ library are there and stops otherwise.

```bash
implementations/tensor-java/build.sh       # -> implementations/tensor-java/ChromHMM.jar
implementations/2p-tensor-java/build.sh    # -> implementations/2p-tensor-java/ChromHMM.jar
make -C implementations/tensor-native      # -> implementations/tensor-native/build/ChromHMM.jar, libtensorfb_cpu.so,
                                           #    libtensorfb_omp.so, libtensorfb_blas.so if a CBLAS is installed,
                                           #    and libtensorfb_cuda.so if nvcc is installed
```

Each build compiles the modified classes against the original `chromhmm/ChromHMM.jar` and adds them to a copy of it.
`make -C implementations/tensor-native` also takes `cpu`, `omp`, `blas`, `cuda`, `jar` or `clean`; another BLAS:
`make -C implementations/tensor-native BLASINCLUDE=<folder of cblas.h> BLASLIBS=<link flags>`. It picks the newest `javac`
under `/usr/lib/jvm`; to use another one: `make -C implementations/tensor-native JAVAC=<path to javac>`.
The Python versions need no build: numba compiles them on the first call.

The native jar chooses its kernel when Java starts. Without `-Dtensorfb.library`, it runs the Java kernel, as
`tensor-java` does:

```bash
java --enable-native-access=ALL-UNNAMED \
     -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_cpu.so \
     -jar implementations/tensor-native/build/ChromHMM.jar LearnModel -tensor ...
```

## Run

```bash
./build_tensor.sh                    # once, and after every change to the Java or native code
./run_pipeline.sh full               # every chromosome; or a list and ranges: 19,21,22,Y  1-5  1-5,9,X
                                     # comment out a section to skip a version
python3 plot_pipeline.py             # times and speedups over the original, with and without images;
                                     # also checks each segmentation against Java's
python3 -m pytest implementations/tensor/test_ChromHMM.py
```

## Input

ENCODE H3K4me3 ChIP-seq of H1-hESC (Broad Histone, replicate 1), one BAM per chromosome, cut from the same hg19
alignment: the whole genome, chr1-22, chrX, chrY (about 15.5 M bins of 200 bp). Everything uses hg19, the assembly
the reads are aligned to: the chromosome sizes (input/hg19.txt, from chromhmm/CHROMSIZES) and ChromHMM's annotations.
