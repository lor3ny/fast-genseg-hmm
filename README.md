# fast-genseg-hmm

Faster training and segmentation for ChromHMM, using the tensor formulation of the SC26 tensor Viterbi for HSMMs.
ChromHMM is a plain HMM, so the Brick's duration axis becomes the position inside a run of identical bins: each run
is handled with precomputed matrix powers instead of one bin at a time. Every tensor version gives Java's model to
rounding and the same segmentation.

## Layout

```
chromhmm/                  original Java ChromHMM 1.28 (the reference), a git submodule: clone with --recursive
implementations/
  tensor/                  tensor version in Python: NumPy, or compiled with numba (--numba-jit)
  tensor-java/             tensor version inside the Java ChromHMM (option -tensor); build.sh
  2p-tensor-java/          tensor-java's kernel with forward and backward on two threads (option -tensor); build.sh
  tensor-native/           native tensor kernel libtensorfb (C++ backends: one thread, OpenMP, BLAS; CUDA not written yet) called from
                           tensor-java through Java's FFM API, with the Java kernel as fallback; Makefile
input/                     the input of every version: bam/, one cellmarkfiletable_<input>.txt per input, hg19.txt;
                           download_bam.sh
build_tensor.sh            builds the compiled tensor versions of the CPU, the GPU or both, for this machine
run_pipeline.sh            runs the pipeline with every version of the CPU, the GPU or both, one section each
run_pipeline.sbatch        the benchmark as a SLURM job (or locally): build_tensor.sh, then run_pipeline.sh
plot_pipeline.py           end-to-end plot of one run, sequential and parallel x with or without images
out/<name>_<input>_<date>_<time>/
                           one run: machine.txt, cellmarkfiletable.txt, end_to_end.png, and for every version
                           no-images/<version>/ (binary/, model/, segmentation/, logs, times) and with-images/<version>/
benchmarks/                scaling benchmarks (threads, chromosomes, states) and E-step timings
```

## Versions

| Version | Implementation |
| --- | --- |
| `java`, `java-p` | original Java ChromHMM; `-p <threads>` trains one chromosome per thread |
| `tensor-numpy`, `tensor-numba`, `tensor-numba-p` | tensor version in Python, binarized by Java (all three sections commented out) |
| `tensor-java`, `tensor-java-p` | tensor version in Java (`tensor-java-p`: section commented out) |
| `2p-tensor-java` | tensor version in Java, forward and backward pass on 2 threads, then the runs split between them (section commented out: replaced in the runs by the OpenMP versions) |
| `tensor-cpp` | Java ChromHMM calling the C++ kernel of `libtensorfb`: tensor-java's kernel ported operation for operation, same model to the last digit |
| `tensor-cpp-omp` | the same with the OpenMP kernel: `<threads>` threads inside each chromosome (boundary chains at the same time, then the runs split) |
| `tensor-cpp-blas`, `tensor-cpp-blas-omp` | the same with the BLAS kernel, on 1 or `<threads>` threads: runs grouped by combination and length, the work inside them as matrix products (GEMM, single-threaded OpenBLAS); same model on any number of threads |
| `tensor-cuda` | the same with the CUDA kernel, the GPU version (not written yet: the library falls back to the Java kernel, so its times are `tensor-java`'s) |

Every training runs exactly 200 iterations (`-d -1` turns off ChromHMM's convergence test), so all versions do the
same work.
`-p <threads>` switches ChromHMM from its default incremental EM to standard Baum-Welch with one chromosome per thread
(so at most as many threads as chromosomes), as Java does.
The `-omp` versions keep the default incremental EM and use `<threads>` threads inside each chromosome; the plot compares
them with `java-p`, ChromHMM's own parallel training on the same number of threads.
Nothing is pinned to cores. The sequential versions keep one BLAS thread (`OPENBLAS_NUM_THREADS=1`): NumPy's OpenBLAS
would otherwise start a thread on every CPU and slow `tensor-numpy` down.

## Dependencies

| Needed for | Dependency | Tested with |
| --- | --- | --- |
| `java`, `tensor-java`, `2p-tensor-java`, `tensor-native` | JDK 22+ (`java`, `javac`, `jar`) first on the `PATH`, for the FFM API of `tensor-native`; on a cluster without one, see [Java on a cluster](#java-on-a-cluster) | OpenJDK 25.0.5.1 (Fedora's build on the laptop, Temurin's on clusters) |
| `tensor-native` | `make`, `g++` (C++17, OpenMP) | GCC 16, GNU Make 4.4 |
| `tensor-native`, BLAS backend | a single-threaded CBLAS (OpenBLAS by default) | OpenBLAS 0.3.29 |
| `tensor-native`, CUDA backend (GPU mode) | CUDA toolkit (`nvcc`, on the `PATH` or in `/usr/local/cuda`) | CUDA 13.1 is installed on the laptop but can't compile there: GCC 16 and glibc 2.43 are newer than it supports |
| `tensor-*` in Python, plots | Python 3 with NumPy, numba, matplotlib | Python 3.14, NumPy 2.4, numba 0.64, matplotlib 3.10 |
| Pipeline | GNU `time` (`/usr/bin/time`); `lscpu`, `nvidia-smi` and `git` for the record of each run | |
| Downloading and cutting the input BAMs (`input/download_bam.sh`) | `curl`, `samtools` | 1.25 |

On Fedora: `sudo dnf install java-25-openjdk-devel gcc-c++ make openblas-devel samtools util-linux time`, and
`pip install numpy numba matplotlib`.

On macOS (Apple silicon, CPU mode, not tested yet): `xcode-select --install`, then
`brew install openjdk libomp openblas gnu-time samtools` and `pip3 install numpy matplotlib`, with Homebrew's JDK
first on the `PATH` (`export PATH="$(brew --prefix openjdk)/bin:$PATH"`). The Makefile switches by itself to Apple's
`clang++` with Homebrew's `libomp` and OpenBLAS, `run_pipeline.sh` to `gtime`. The threads: `sysctl -n hw.ncpu`.

## Build

`chromhmm/` is a git submodule: the official ChromHMM 1.28 (github.com/jernst98/ChromHMM), whose `ChromHMM.jar` is the
original version and the base of every Java build. Clone with `git clone --recursive`; in a clone made without it,
`chromhmm/` stays empty until `git submodule update --init`.

Run from the repository root. `./build_tensor.sh` builds the versions of the CPU, of the GPU or of both, for the
machine it runs on (`-march=native`, `-arch=native`). The name you give to the CPU or the GPU names its build folder, so
machines sharing the repository (the nodes of a cluster) keep their own builds:

```bash
./build_tensor.sh cpu  zen5-hx370             # CPU versions
./build_tensor.sh gpu  rtx4060                # GPU version
./build_tensor.sh both zen5-hx370 rtx4060     # both
```

| Mode | Builds |
| --- | --- |
| `cpu` | `implementations/tensor-java/build.sh`, `implementations/2p-tensor-java/build.sh` (the jars, the same on every machine), and `make -C implementations/tensor-native BUILD=build/<cpu name> jar cpu omp blas` |
| `gpu` | `make -C implementations/tensor-native BUILD=build/<gpu name> jar cuda` |

Build before running the pipeline: `run_pipeline.sh` does not build, it checks that the jars and the libraries of
its mode are there and stops otherwise.
Each build compiles the modified classes against the original `chromhmm/ChromHMM.jar` and adds them to a copy of it.
`make -C implementations/tensor-native` also takes `clean`, which removes the builds of every machine. For another BLAS,
give its folder and its link flags, on the command line or in the environment (a cluster module):
`export BLASINCLUDE=<folder of cblas.h> BLASLIBS=<link flags>`. `make` picks the newest `javac` under `/usr/lib/jvm`;
to use another one: `make -C implementations/tensor-native JAVAC=<path to javac>`.
The Python versions need no build: numba compiles them on the first call.

The native jar chooses its kernel when Java starts. Without `-Dtensorfb.library`, it runs the Java kernel, as
`tensor-java` does:

```bash
java --enable-native-access=ALL-UNNAMED \
     -Dtensorfb.library=implementations/tensor-native/build/zen5-hx370/libtensorfb_cpu.so \
     -jar implementations/tensor-native/build/zen5-hx370/ChromHMM.jar LearnModel -tensor ...
```

## Run

`run_pipeline.sh` takes the mode, the names, the number of threads of the parallel versions, the input, and the
chromosomes: `full`, or a list and ranges (`19,21,22,Y`, `1-5`, `1-5,9,X`). The input names the table
`input/cellmarkfiletable_<input>.txt`: `1mark` (H3K4me3) or `9marks` (see [Input](#input)); a new table is a new
input. The original ChromHMM (`java`, `java-p`) runs in every mode, as the baseline of the speedups.

```bash
./build_tensor.sh cpu zen5-hx370                          # once, and after every change to the Java or native code
./run_pipeline.sh cpu zen5-hx370 $(nproc) 9marks full     # or: gpu <gpu name> ..., both <cpu name> <gpu name> ...
python3 plot_pipeline.py out/zen5-hx370_9marks_<date>_<time>  # times and speedups over the original, sequential and
                                                               # parallel; also checks each segmentation against Java's
```

Each run writes to its own folder, `out/<cpu name>_<input>_<date>_<time>/`, `out/<gpu name>_...` or
`out/<cpu name>+<gpu name>_...`, and leaves the earlier runs in place. `machine.txt` records the command, the input, the
machine (CPU and GPU model, memory, `lscpu`, `nvidia-smi`), the software versions, the SLURM job and the git commit.
Comment out a section of `run_pipeline.sh` to skip a version. The logs (`*.log`) stay out of git, as `.gitignore` says.

### On a SLURM cluster

`run_pipeline.sbatch` builds on the node and then runs the pipeline with every CPU of the node as threads. It takes
the arguments of `run_pipeline.sh` without the threads:

```bash
sbatch run_pipeline.sbatch cpu epyc9654 9marks full
sbatch --gres=gpu:1 --partition=<gpu partition> run_pipeline.sbatch both epyc7763 a100 9marks full
./run_pipeline.sbatch both zen5-hx370 rtx4060 9marks full     # the same without SLURM, with every CPU of this machine
```

Adapt its `#SBATCH` lines (partition, account, time) and its `module load` line to the cluster first, and install
Java 25 if the cluster lacks it (below). The job takes a whole node (`--exclusive`, all its memory), and its output goes
to `out/slurm-<job>.log`. Jobs on different machines can run at the same time. Two jobs with the same names that start
together would build the same folder at once, so submit those one after the other.

### Java on a cluster

Every machine runs the same Java version, OpenJDK 25.0.5.1, so that the original ChromHMM, the baseline of the
speedups, runs on the same JVM everywhere. A cluster without it (CINECA Leonardo has only `openjdk/11`) gets
Temurin 25.0.5.1 in the home folder, once, from a login node (compute nodes often have no internet):

```bash
mkdir -p $HOME/jdk-25
curl -L https://github.com/adoptium/temurin25-binaries/releases/download/jdk-25.0.5.1%2B2/OpenJDK25U-jdk_x64_linux_hotspot_25.0.5.1_2.tar.gz | tar xz -C $HOME/jdk-25 --strip-components=1
$HOME/jdk-25/bin/javac -version     # javac 25.0.5.1
```

On ARM nodes, write `aarch64` for `x64`. `run_pipeline.sbatch` puts `$HOME/jdk-25/bin` first on the `PATH`, after the
modules, so a module's older Java does not hide it. To run `./build_tensor.sh` and `./run_pipeline.sh` by hand, run
`export PATH=$HOME/jdk-25/bin:$PATH` first: both stop at once if `javac` or `java` is older than 22.

## Input

Two inputs, one table each, both ENCODE ChIP-seq of H1-hESC (Broad Histone, replicate 1, single-end, no control):
`1mark` (`input/cellmarkfiletable_1mark.txt`) is H3K4me3 alone; `9marks` (`input/cellmarkfiletable_9marks.txt`) is
CTCF, H3K27me3, H3K36me3, H4K20me1, H3K4me1, H3K4me2, H3K4me3, H3K27ac and H3K9ac, as in Ernst et al. 2011.
`input/download_bam.sh` downloads the 9 marks and cuts each into one BAM per chromosome, `H1hesc_<mark>_chr<N>.bam`,
and writes the `9marks` table. Both cover the whole genome, chr1-22, chrX, chrY (about 15.5 M bins of 200 bp). Everything uses hg19, the assembly the reads are aligned to: the chromosome
sizes (input/hg19.txt, from chromhmm/CHROMSIZES) and ChromHMM's annotations.
