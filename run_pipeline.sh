#!/usr/bin/env bash
# The ChromHMM pipeline (BAM -> binarization -> training -> segmentation) with every implementation, one after the
# other, on the CPU, on the GPU or on both. Each version is one section: comment out a section to leave that version
# out.
#
# The parameters: the mode, the names of the CPU and of the GPU (they name the build folders and the folder of the
# results), the number of threads of the parallel versions, and the chromosomes:
#   ./run_pipeline.sh cpu  <cpu name>            <threads> <chromosomes>   the CPU versions
#   ./run_pipeline.sh gpu  <gpu name>            <threads> <chromosomes>   the GPU version
#   ./run_pipeline.sh both <cpu name> <gpu name> <threads> <chromosomes>   both
# with the chromosomes as
#   full          every chromosome of input/cellmarkfiletable.txt
#   19,21,22,Y    a list, separated by commas
#   1-5           a range, with a dash; lists and ranges mix: 1-5,9,X
# e.g.   ./run_pipeline.sh both zen5-hx370 rtx4060 $(nproc) full
# A name has letters, digits, dots, dashes and underscores. The original ChromHMM (java, and java-p on the given
# threads) runs in every mode: it is the baseline of the speedups. run_pipeline.sh does not build: ./build_tensor.sh,
# with the same mode and names, builds the versions for this machine first. On a SLURM cluster, run_pipeline.sbatch
# does both, with all the CPUs of the node.
#
# Every run writes to a folder of its own and leaves the earlier ones in out/:
#   out/<cpu name>_<date>_<time>/              mode cpu, e.g. out/zen5-hx370_2026-12-09_14-30-05/
#   out/<gpu name>_<date>_<time>/              mode gpu
#   out/<cpu name>+<gpu name>_<date>_<time>/   mode both
# It holds machine.txt (the parameters, the machine, the software, the git commit), cellmarkfiletable.txt (the rows of
# the chosen chromosomes, which every version binarizes) and two runs of the pipeline for every version:
#   with-images/<version>/  as ChromHMM runs by default: training rewrites the emission and transition images after
#                           every iteration (commented out for now, to save time)
#   no-images/<version>/    the same with -noimage: no images, everything else unchanged
# Each holds binary/ (step 1), model/ (step 2), segmentation/ (step 3), the log of each step (*.log) and its wall time
# in seconds (time_*.txt). python3 plot_pipeline.py <folder> draws the times.
#
# Input (the same for every version), in input/:
#   bam/                   the H3K4me3 BAM files of H1-hESC, one per chromosome (chr1-22, chrX, chrY)
#   cellmarkfiletable.txt  which BAM file holds which mark of which cell (all one track: H1-hESC, H3K4me3)
#   hg19.txt               the hg19 chromosome sizes (the BAM files are aligned to hg19), from chromhmm/CHROMSIZES
#
# Every version uses the same settings: 200 bp bins, 8 states, random initialization (seed 999), exactly 200 training
# iterations (-d -1 turns off the convergence test, so every version does the same work), no BED and no browser at
# the end of training. Without -p, training is ChromHMM's default incremental EM on one thread; with -p <threads>
# (java-p) it is standard Baum-Welch with one chromosome per thread (so at most as many threads as chromosomes), a
# slightly different model. tensor-cpp-omp and tensor-cpp-blas-omp train and segment on <threads> OpenMP threads
# inside each chromosome, without -p (ChromHMM's default incremental EM); plot_pipeline.py compares them with java-p,
# ChromHMM's own parallel training on the same number of threads.
# Nothing is pinned to cores: every step can use all the CPUs of the machine, or of the SLURM job. For steady times,
# run on an otherwise idle machine: on a cluster a whole node (run_pipeline.sbatch asks for one), on a laptop plugged
# in, with the power profile on performance.
#
# Run from the repository root, e.g.
#   ./build_tensor.sh cpu zen5-hx370
#   ./run_pipeline.sh cpu zen5-hx370 $(nproc) full
#   python3 plot_pipeline.py out/zen5-hx370_<date>_<time>
set -e


# The parameters: the mode, the names, the threads and the chromosomes ("full", or the list with its ranges expanded:
# 1-3,X -> 1 2 3 X). Stop on anything else, or on a chromosome that input/cellmarkfiletable.txt does not have.
case $1 in
    cpu)  cpu=$2; gpu="";  name=$2;    threads=$3; selection=$4; ngiven=4 ;;
    gpu)  cpu="";  gpu=$2; name=$2;    threads=$3; selection=$4; ngiven=4 ;;
    both) cpu=$2; gpu=$3; name=$2+$3; threads=$4; selection=$5; ngiven=5 ;;
    *)    ngiven=0 ;;
esac
if [ $# -ne $ngiven ] || [ $ngiven -eq 0 ]; then
    echo "usage: ./run_pipeline.sh cpu <cpu name> <threads> <chromosomes>"
    echo "       ./run_pipeline.sh gpu <gpu name> <threads> <chromosomes>"
    echo "       ./run_pipeline.sh both <cpu name> <gpu name> <threads> <chromosomes>"
    echo "  e.g. ./run_pipeline.sh both zen5-hx370 rtx4060 24 full   (chromosomes: full | 19,21,22,Y | 1-5 | 1-5,9,X)"
    exit 1
fi
mode=$1
for archname in "$cpu" "$gpu"; do
    case $archname in *[!A-Za-z0-9._-]*) echo "\"$archname\": a name has only letters, digits, dots, dashes and underscores"; exit 1 ;; esac
done
case $name in ''|+*|*+) echo "a name is missing"; exit 1 ;; esac
case $threads in ''|0*|*[!0-9]*) echo "\"$threads\": the threads are a whole number, 1 or more (e.g. \$(nproc))"; exit 1 ;; esac
chromosomes=""
if [ "$selection" != "full" ]; then
    for part in ${selection//,/ }; do
        case $part in
            *-*) chromosomes="$chromosomes $(seq -s ' ' ${part%-*} ${part#*-})" ;;
            *)   chromosomes="$chromosomes $part" ;;
        esac
    done
    for chromosome in $chromosomes; do
        grep -q "chr$chromosome\.bam$" input/cellmarkfiletable.txt || { echo "chromosome $chromosome is not in input/cellmarkfiletable.txt"; exit 1; }
    done
fi


# 0. Check that the original ChromHMM is there (chromhmm/ChromHMM.jar, in the git submodule chromhmm/: a clone made
#    without --recursive leaves it empty) and that java is 22+ (the native versions call the C++ library through the
#    FFM API; on a cluster with an older Java, see "Java on a cluster" in the README), so that a wrong Java stops the
#    run before the baselines, not after.
#    Then check that the versions of the mode are built (./build_tensor.sh with the same mode and names builds them)
#    and stop if one is missing. CPU: tensor-java needs its jar (2p-tensor-java its own, check commented out with its
#    section); tensor-cpp the native jar and the CPU library, tensor-cpp-omp the OpenMP library, tensor-cpp-blas(-omp)
#    the BLAS library, in the build folder of the CPU. GPU: tensor-cuda needs the native jar and the CUDA library, in
#    the build folder of the GPU.
test -f chromhmm/ChromHMM.jar || { echo "chromhmm/ChromHMM.jar missing: run git submodule update --init (the submodule chromhmm/, ChromHMM 1.28)"; exit 1; }
java -version 2>&1 | awk -F'"' '/ version "/ { split($2, v, "."); if (v[1] < 22) { print "java is version " $2 ": the tensor versions need Java 22+ first on the PATH (see \"Java on a cluster\" in the README)"; exit 1 } }'
if [ $mode != gpu ]; then
    test -f implementations/tensor-java/ChromHMM.jar || { echo "implementations/tensor-java/ChromHMM.jar missing: run ./build_tensor.sh with the same mode and names"; exit 1; }
    # test -f implementations/2p-tensor-java/ChromHMM.jar || { echo "implementations/2p-tensor-java/ChromHMM.jar missing: run ./build_tensor.sh with the same mode and names"; exit 1; }
    test -f implementations/tensor-native/build/$cpu/ChromHMM.jar || { echo "implementations/tensor-native/build/$cpu/ChromHMM.jar missing: run ./build_tensor.sh with the same mode and names"; exit 1; }
    test -f implementations/tensor-native/build/$cpu/libtensorfb_cpu.so || { echo "implementations/tensor-native/build/$cpu/libtensorfb_cpu.so missing: run ./build_tensor.sh with the same mode and names"; exit 1; }
    test -f implementations/tensor-native/build/$cpu/libtensorfb_omp.so || { echo "implementations/tensor-native/build/$cpu/libtensorfb_omp.so missing: run ./build_tensor.sh with the same mode and names"; exit 1; }
    test -f implementations/tensor-native/build/$cpu/libtensorfb_blas.so || { echo "implementations/tensor-native/build/$cpu/libtensorfb_blas.so missing: install a CBLAS (openblas-devel) and run ./build_tensor.sh with the same mode and names"; exit 1; }
fi
if [ $mode != cpu ]; then
    test -f implementations/tensor-native/build/$gpu/ChromHMM.jar || { echo "implementations/tensor-native/build/$gpu/ChromHMM.jar missing: run ./build_tensor.sh with the same mode and names"; exit 1; }
    test -f implementations/tensor-native/build/$gpu/libtensorfb_cuda.so || { echo "implementations/tensor-native/build/$gpu/libtensorfb_cuda.so missing: install nvcc and run ./build_tensor.sh with the same mode and names"; exit 1; }
fi


# The folder of this run, out/<name>_<date>_<time>; the earlier runs stay in out/. mkdir stops the script if the
# folder is there already (a run with the same names started in the same second).
run=out/${name}_$(date +%Y-%m-%d_%H-%M-%S)
mkdir -p out
mkdir $run
echo "--- results in $run"


# The record of the run, machine.txt: the parameters, the machine, the software and the git commit. A missing tool
# only leaves its lines empty (set +e).
set +e
{
    echo "command:      ./run_pipeline.sh $*"
    echo "mode:         $mode"
    echo "cpu name:     ${cpu:--}"
    echo "gpu name:     ${gpu:--}"
    echo "threads:      $threads"
    echo "chromosomes:  $selection"
    echo "started:      $(date '+%Y-%m-%d %H:%M:%S')"
    echo "host:         $(hostname)"
    echo "slurm job:    ${SLURM_JOB_ID:--}${SLURM_JOB_PARTITION:+, partition $SLURM_JOB_PARTITION}${SLURM_JOB_NODELIST:+, node $SLURM_JOB_NODELIST}"
    echo "git commit:   $(git log -1 --format='%h %cd' --date=short) $(git diff --quiet HEAD -- . ':(exclude)out' || echo '+ uncommitted changes')"
    echo "cpu model:    $(lscpu | sed -n 's/^Model name: *//p' | head -1), $(nproc) CPUs for this run"
    if [ $mode != cpu ]; then echo "gpu model:    $(nvidia-smi --query-gpu=name --format=csv,noheader 2> /dev/null | head -1 | grep -v -i failed || echo -)"; fi
    echo "memory:       $(free -g | awk '/^Mem:/ { print $2 " GB" }')"
    echo
    echo "--- lscpu"; lscpu
    if [ $mode != cpu ]; then echo "--- nvidia-smi"; nvidia-smi; fi
    if [ $mode != cpu ]; then echo "--- nvcc --version"; $(command -v nvcc || echo /usr/local/cuda/bin/nvcc) --version; fi
    echo "--- java -version"; java -version
    echo "--- g++ --version"; g++ --version
    if [ $mode != gpu ]; then echo "--- the BLAS of tensor-cpp-blas"; ldd implementations/tensor-native/build/$cpu/libtensorfb_blas.so | grep -i blas; fi
    if [ $mode != gpu ]; then echo "--- python3, numpy, numba"; python3 -c "import sys, numpy, numba; print(sys.version.split()[0], numpy.__version__, numba.__version__)"; fi
    echo "--- git status (uncommitted changes, out/ left out)"; git status --short -- . ':(exclude)out'
} > $run/machine.txt 2>&1
set -e


# The cell-mark table of this run: every row for "full", else the rows of the chosen chromosomes, each once.
if [ "$selection" = "full" ]; then
    cp input/cellmarkfiletable.txt $run/cellmarkfiletable.txt
else
    for chromosome in $(echo $chromosomes | tr ' ' '\n' | sort -u -V); do
        grep "chr$chromosome\.bam$" input/cellmarkfiletable.txt >> $run/cellmarkfiletable.txt
    done
fi
echo "--- chromosomes: $(cut -f3 $run/cellmarkfiletable.txt | sed 's/.*\(chr[^.]*\)\.bam$/\1/' | tr '\n' ' ')"
echo "--- threads of the parallel versions: $threads"


# One BLAS thread in every version: NumPy's OpenBLAS (or MKL) in the Python versions, OpenBLAS in tensor-cpp-blas.
# Their matrices are small, and by default OpenBLAS starts a thread on every CPU, which only slows them down
# (tensor-numpy, chr21: 13.6 s of training instead of 10.8 s). The parallel versions make their own threads.
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1





# ---- Every mode: the original ChromHMM, on one thread and on <threads> threads, the baselines of the speedups ----


# java: the original Java ChromHMM 1.28 (chromhmm/).
echo "--- java"
mkdir -p $run/with-images/java $run/no-images/java
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o $run/with-images/java/time_binarize.txt \
#     java -Xmx8000M -jar chromhmm/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/with-images/java/binary > $run/with-images/java/binarize.log 2>&1
# /usr/bin/time -f %e -o $run/with-images/java/time_learnmodel.txt \
#     java -Xmx8000M -jar chromhmm/ChromHMM.jar LearnModel -d -1 -init random -nobed -noautoopen \
#     $run/with-images/java/binary $run/with-images/java/model 8 hg19 > $run/with-images/java/learnmodel.log 2>&1
# /usr/bin/time -f %e -o $run/with-images/java/time_segmentation.txt \
#     java -Xmx8000M -jar chromhmm/ChromHMM.jar MakeSegmentation \
#     $run/with-images/java/model/model_8_999.txt $run/with-images/java/binary $run/with-images/java/segmentation > $run/with-images/java/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o $run/no-images/java/time_binarize.txt \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/no-images/java/binary > $run/no-images/java/binarize.log 2>&1
/usr/bin/time -f %e -o $run/no-images/java/time_learnmodel.txt \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar LearnModel -d -1 -noimage -init random -nobed -noautoopen \
    $run/no-images/java/binary $run/no-images/java/model 8 hg19 > $run/no-images/java/learnmodel.log 2>&1
/usr/bin/time -f %e -o $run/no-images/java/time_segmentation.txt \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar MakeSegmentation \
    $run/no-images/java/model/model_8_999.txt $run/no-images/java/binary $run/no-images/java/segmentation > $run/no-images/java/segmentation.log 2>&1


# java-p: the original Java ChromHMM, training on <threads> threads (-p <threads>, one chromosome per thread).
# The baseline of the parallel versions (tensor-cpp-omp, tensor-cpp-blas-omp): ChromHMM's own parallel training.
echo "--- java-p"
mkdir -p $run/with-images/java-p $run/no-images/java-p
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o $run/with-images/java-p/time_binarize.txt \
#     java -Xmx8000M -jar chromhmm/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/with-images/java-p/binary > $run/with-images/java-p/binarize.log 2>&1
# /usr/bin/time -f %e -o $run/with-images/java-p/time_learnmodel.txt \
#     java -Xmx8000M -jar chromhmm/ChromHMM.jar LearnModel -d -1 -p $threads -init random -nobed -noautoopen \
#     $run/with-images/java-p/binary $run/with-images/java-p/model 8 hg19 > $run/with-images/java-p/learnmodel.log 2>&1
# /usr/bin/time -f %e -o $run/with-images/java-p/time_segmentation.txt \
#     java -Xmx8000M -jar chromhmm/ChromHMM.jar MakeSegmentation \
#     $run/with-images/java-p/model/model_8_999.txt $run/with-images/java-p/binary $run/with-images/java-p/segmentation > $run/with-images/java-p/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o $run/no-images/java-p/time_binarize.txt \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/no-images/java-p/binary > $run/no-images/java-p/binarize.log 2>&1
/usr/bin/time -f %e -o $run/no-images/java-p/time_learnmodel.txt \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar LearnModel -d -1 -noimage -p $threads -init random -nobed -noautoopen \
    $run/no-images/java-p/binary $run/no-images/java-p/model 8 hg19 > $run/no-images/java-p/learnmodel.log 2>&1
/usr/bin/time -f %e -o $run/no-images/java-p/time_segmentation.txt \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar MakeSegmentation \
    $run/no-images/java-p/model/model_8_999.txt $run/no-images/java-p/binary $run/no-images/java-p/segmentation > $run/no-images/java-p/segmentation.log 2>&1





# ---- The CPU versions (modes cpu and both; the if ends after tensor-cpp-blas-omp) ----
if [ $mode != gpu ]; then


# port-python: the Python port as plain Python (implementations/port/). Training takes about 3 hours
# per variant, so this section is commented out.
# echo "--- port-python"
# mkdir -p $run/with-images/port-python $run/no-images/port-python
# #   with the images
# /usr/bin/time -f %e -o $run/with-images/port-python/time_binarize.txt \
#     python3 implementations/port/ChromHMM.py --numba-jit=no BinarizeBam \
#     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/with-images/port-python/binary > $run/with-images/port-python/binarize.log 2>&1
# /usr/bin/time -f %e -o $run/with-images/port-python/time_learnmodel.txt \
#     python3 implementations/port/ChromHMM.py --numba-jit=no LearnModel -d -1 \
#     $run/with-images/port-python/binary $run/with-images/port-python/model 8 > $run/with-images/port-python/learnmodel.log 2>&1
# /usr/bin/time -f %e -o $run/with-images/port-python/time_segmentation.txt \
#     python3 implementations/port/ChromHMM.py --numba-jit=no MakeSegmentation \
#     $run/with-images/port-python/model/model_8_999.txt $run/with-images/port-python/binary $run/with-images/port-python/segmentation > $run/with-images/port-python/segmentation.log 2>&1
# #   without the images (-noimage)
# /usr/bin/time -f %e -o $run/no-images/port-python/time_binarize.txt \
#     python3 implementations/port/ChromHMM.py --numba-jit=no BinarizeBam \
#     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/no-images/port-python/binary > $run/no-images/port-python/binarize.log 2>&1
# /usr/bin/time -f %e -o $run/no-images/port-python/time_learnmodel.txt \
#     python3 implementations/port/ChromHMM.py --numba-jit=no LearnModel -d -1 -noimage \
#     $run/no-images/port-python/binary $run/no-images/port-python/model 8 > $run/no-images/port-python/learnmodel.log 2>&1
# /usr/bin/time -f %e -o $run/no-images/port-python/time_segmentation.txt \
#     python3 implementations/port/ChromHMM.py --numba-jit=no MakeSegmentation \
#     $run/no-images/port-python/model/model_8_999.txt $run/no-images/port-python/binary $run/no-images/port-python/segmentation > $run/no-images/port-python/segmentation.log 2>&1


# port-numba: the Python port, forward-backward compiled with numba.
# Commented out for now; kept, so that it can still be run (uncomment it).
# echo "--- port-numba"
# mkdir -p $run/with-images/port-numba $run/no-images/port-numba
#   with the images: commented out for now, only the -noimage runs (to save time)
# # /usr/bin/time -f %e -o $run/with-images/port-numba/time_binarize.txt \
# #     python3 implementations/port/ChromHMM.py --numba-jit=yes BinarizeBam \
# #     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/with-images/port-numba/binary > $run/with-images/port-numba/binarize.log 2>&1
# # /usr/bin/time -f %e -o $run/with-images/port-numba/time_learnmodel.txt \
# #     python3 implementations/port/ChromHMM.py --numba-jit=yes LearnModel -d -1 \
# #     $run/with-images/port-numba/binary $run/with-images/port-numba/model 8 > $run/with-images/port-numba/learnmodel.log 2>&1
# # /usr/bin/time -f %e -o $run/with-images/port-numba/time_segmentation.txt \
# #     python3 implementations/port/ChromHMM.py --numba-jit=yes MakeSegmentation \
# #     $run/with-images/port-numba/model/model_8_999.txt $run/with-images/port-numba/binary $run/with-images/port-numba/segmentation > $run/with-images/port-numba/segmentation.log 2>&1
#   without the images (-noimage)
# /usr/bin/time -f %e -o $run/no-images/port-numba/time_binarize.txt \
#     python3 implementations/port/ChromHMM.py --numba-jit=yes BinarizeBam \
#     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/no-images/port-numba/binary > $run/no-images/port-numba/binarize.log 2>&1
# /usr/bin/time -f %e -o $run/no-images/port-numba/time_learnmodel.txt \
#     python3 implementations/port/ChromHMM.py --numba-jit=yes LearnModel -d -1 -noimage \
#     $run/no-images/port-numba/binary $run/no-images/port-numba/model 8 > $run/no-images/port-numba/learnmodel.log 2>&1
# /usr/bin/time -f %e -o $run/no-images/port-numba/time_segmentation.txt \
#     python3 implementations/port/ChromHMM.py --numba-jit=yes MakeSegmentation \
#     $run/no-images/port-numba/model/model_8_999.txt $run/no-images/port-numba/binary $run/no-images/port-numba/segmentation > $run/no-images/port-numba/segmentation.log 2>&1


# tensor-numpy: the tensor formulation in Python as NumPy operations (implementations/tensor/). It has no
# binarization of its own: step 1 is the port's.
# Commented out for now; kept, so that it can still be run (uncomment it).
# echo "--- tensor-numpy"
# mkdir -p $run/with-images/tensor-numpy $run/no-images/tensor-numpy
#   with the images: commented out for now, only the -noimage runs (to save time)
# # /usr/bin/time -f %e -o $run/with-images/tensor-numpy/time_binarize.txt \
# #     python3 implementations/port/ChromHMM.py BinarizeBam \
# #     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/with-images/tensor-numpy/binary > $run/with-images/tensor-numpy/binarize.log 2>&1
# # /usr/bin/time -f %e -o $run/with-images/tensor-numpy/time_learnmodel.txt \
# #     python3 implementations/tensor/ChromHMM.py --numba-jit=no LearnModel -d -1 \
# #     $run/with-images/tensor-numpy/binary $run/with-images/tensor-numpy/model 8 > $run/with-images/tensor-numpy/learnmodel.log 2>&1
# # /usr/bin/time -f %e -o $run/with-images/tensor-numpy/time_segmentation.txt \
# #     python3 implementations/tensor/ChromHMM.py --numba-jit=no MakeSegmentation \
# #     $run/with-images/tensor-numpy/model/model_8_999.txt $run/with-images/tensor-numpy/binary $run/with-images/tensor-numpy/segmentation > $run/with-images/tensor-numpy/segmentation.log 2>&1
#   without the images (-noimage)
# /usr/bin/time -f %e -o $run/no-images/tensor-numpy/time_binarize.txt \
#     python3 implementations/port/ChromHMM.py BinarizeBam \
#     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/no-images/tensor-numpy/binary > $run/no-images/tensor-numpy/binarize.log 2>&1
# /usr/bin/time -f %e -o $run/no-images/tensor-numpy/time_learnmodel.txt \
#     python3 implementations/tensor/ChromHMM.py --numba-jit=no LearnModel -d -1 -noimage \
#     $run/no-images/tensor-numpy/binary $run/no-images/tensor-numpy/model 8 > $run/no-images/tensor-numpy/learnmodel.log 2>&1
# /usr/bin/time -f %e -o $run/no-images/tensor-numpy/time_segmentation.txt \
#     python3 implementations/tensor/ChromHMM.py --numba-jit=no MakeSegmentation \
#     $run/no-images/tensor-numpy/model/model_8_999.txt $run/no-images/tensor-numpy/binary $run/no-images/tensor-numpy/segmentation > $run/no-images/tensor-numpy/segmentation.log 2>&1


# tensor-numba: the tensor formulation in Python, compiled with numba.
echo "--- tensor-numba"
mkdir -p $run/with-images/tensor-numba $run/no-images/tensor-numba
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o $run/with-images/tensor-numba/time_binarize.txt \
#     python3 implementations/port/ChromHMM.py BinarizeBam \
#     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/with-images/tensor-numba/binary > $run/with-images/tensor-numba/binarize.log 2>&1
# /usr/bin/time -f %e -o $run/with-images/tensor-numba/time_learnmodel.txt \
#     python3 implementations/tensor/ChromHMM.py --numba-jit=yes LearnModel -d -1 \
#     $run/with-images/tensor-numba/binary $run/with-images/tensor-numba/model 8 > $run/with-images/tensor-numba/learnmodel.log 2>&1
# /usr/bin/time -f %e -o $run/with-images/tensor-numba/time_segmentation.txt \
#     python3 implementations/tensor/ChromHMM.py --numba-jit=yes MakeSegmentation \
#     $run/with-images/tensor-numba/model/model_8_999.txt $run/with-images/tensor-numba/binary $run/with-images/tensor-numba/segmentation > $run/with-images/tensor-numba/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o $run/no-images/tensor-numba/time_binarize.txt \
    python3 implementations/port/ChromHMM.py BinarizeBam \
    input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/no-images/tensor-numba/binary > $run/no-images/tensor-numba/binarize.log 2>&1
/usr/bin/time -f %e -o $run/no-images/tensor-numba/time_learnmodel.txt \
    python3 implementations/tensor/ChromHMM.py --numba-jit=yes LearnModel -d -1 -noimage \
    $run/no-images/tensor-numba/binary $run/no-images/tensor-numba/model 8 > $run/no-images/tensor-numba/learnmodel.log 2>&1
/usr/bin/time -f %e -o $run/no-images/tensor-numba/time_segmentation.txt \
    python3 implementations/tensor/ChromHMM.py --numba-jit=yes MakeSegmentation \
    $run/no-images/tensor-numba/model/model_8_999.txt $run/no-images/tensor-numba/binary $run/no-images/tensor-numba/segmentation > $run/no-images/tensor-numba/segmentation.log 2>&1


# tensor-numba-p: the tensor formulation in Python with numba, training on <threads> threads (-p <threads>).
# Commented out for now; java-p runs, as the baseline of the parallel versions.
# echo "--- tensor-numba-p"
# mkdir -p $run/with-images/tensor-numba-p $run/no-images/tensor-numba-p
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o $run/with-images/tensor-numba-p/time_binarize.txt \
#     python3 implementations/port/ChromHMM.py BinarizeBam \
#     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/with-images/tensor-numba-p/binary > $run/with-images/tensor-numba-p/binarize.log 2>&1
# /usr/bin/time -f %e -o $run/with-images/tensor-numba-p/time_learnmodel.txt \
#     python3 implementations/tensor/ChromHMM.py --numba-jit=yes LearnModel -d -1 -p $threads \
#     $run/with-images/tensor-numba-p/binary $run/with-images/tensor-numba-p/model 8 > $run/with-images/tensor-numba-p/learnmodel.log 2>&1
# /usr/bin/time -f %e -o $run/with-images/tensor-numba-p/time_segmentation.txt \
#     python3 implementations/tensor/ChromHMM.py --numba-jit=yes MakeSegmentation \
#     $run/with-images/tensor-numba-p/model/model_8_999.txt $run/with-images/tensor-numba-p/binary $run/with-images/tensor-numba-p/segmentation > $run/with-images/tensor-numba-p/segmentation.log 2>&1
#   without the images (-noimage)
# /usr/bin/time -f %e -o $run/no-images/tensor-numba-p/time_binarize.txt \
#     python3 implementations/port/ChromHMM.py BinarizeBam \
#     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/no-images/tensor-numba-p/binary > $run/no-images/tensor-numba-p/binarize.log 2>&1
# /usr/bin/time -f %e -o $run/no-images/tensor-numba-p/time_learnmodel.txt \
#     python3 implementations/tensor/ChromHMM.py --numba-jit=yes LearnModel -d -1 -noimage -p $threads \
#     $run/no-images/tensor-numba-p/binary $run/no-images/tensor-numba-p/model 8 > $run/no-images/tensor-numba-p/learnmodel.log 2>&1
# /usr/bin/time -f %e -o $run/no-images/tensor-numba-p/time_segmentation.txt \
#     python3 implementations/tensor/ChromHMM.py --numba-jit=yes MakeSegmentation \
#     $run/no-images/tensor-numba-p/model/model_8_999.txt $run/no-images/tensor-numba-p/binary $run/no-images/tensor-numba-p/segmentation > $run/no-images/tensor-numba-p/segmentation.log 2>&1


# tensor-java: the Java ChromHMM with the tensor forward-backward (implementations/tensor-java/, option -tensor).
echo "--- tensor-java"
mkdir -p $run/with-images/tensor-java $run/no-images/tensor-java
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o $run/with-images/tensor-java/time_binarize.txt \
#     java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/with-images/tensor-java/binary > $run/with-images/tensor-java/binarize.log 2>&1
# /usr/bin/time -f %e -o $run/with-images/tensor-java/time_learnmodel.txt \
#     java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar LearnModel -d -1 -tensor -init random -nobed -noautoopen \
#     $run/with-images/tensor-java/binary $run/with-images/tensor-java/model 8 hg19 > $run/with-images/tensor-java/learnmodel.log 2>&1
# /usr/bin/time -f %e -o $run/with-images/tensor-java/time_segmentation.txt \
#     java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar MakeSegmentation -tensor \
#     $run/with-images/tensor-java/model/model_8_999.txt $run/with-images/tensor-java/binary $run/with-images/tensor-java/segmentation > $run/with-images/tensor-java/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o $run/no-images/tensor-java/time_binarize.txt \
    java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/no-images/tensor-java/binary > $run/no-images/tensor-java/binarize.log 2>&1
/usr/bin/time -f %e -o $run/no-images/tensor-java/time_learnmodel.txt \
    java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar LearnModel -d -1 -tensor -noimage -init random -nobed -noautoopen \
    $run/no-images/tensor-java/binary $run/no-images/tensor-java/model 8 hg19 > $run/no-images/tensor-java/learnmodel.log 2>&1
/usr/bin/time -f %e -o $run/no-images/tensor-java/time_segmentation.txt \
    java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar MakeSegmentation -tensor \
    $run/no-images/tensor-java/model/model_8_999.txt $run/no-images/tensor-java/binary $run/no-images/tensor-java/segmentation > $run/no-images/tensor-java/segmentation.log 2>&1


# tensor-java-p: the Java ChromHMM with the tensor forward-backward, training on <threads> threads (-p <threads>).
# Commented out for now; java-p runs, as the baseline of the parallel versions.
# echo "--- tensor-java-p"
# mkdir -p $run/with-images/tensor-java-p $run/no-images/tensor-java-p
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o $run/with-images/tensor-java-p/time_binarize.txt \
#     java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/with-images/tensor-java-p/binary > $run/with-images/tensor-java-p/binarize.log 2>&1
# /usr/bin/time -f %e -o $run/with-images/tensor-java-p/time_learnmodel.txt \
#     java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar LearnModel -d -1 -tensor -p $threads -init random -nobed -noautoopen \
#     $run/with-images/tensor-java-p/binary $run/with-images/tensor-java-p/model 8 hg19 > $run/with-images/tensor-java-p/learnmodel.log 2>&1
# /usr/bin/time -f %e -o $run/with-images/tensor-java-p/time_segmentation.txt \
#     java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar MakeSegmentation -tensor \
#     $run/with-images/tensor-java-p/model/model_8_999.txt $run/with-images/tensor-java-p/binary $run/with-images/tensor-java-p/segmentation > $run/with-images/tensor-java-p/segmentation.log 2>&1
#   without the images (-noimage)
# /usr/bin/time -f %e -o $run/no-images/tensor-java-p/time_binarize.txt \
#     java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/no-images/tensor-java-p/binary > $run/no-images/tensor-java-p/binarize.log 2>&1
# /usr/bin/time -f %e -o $run/no-images/tensor-java-p/time_learnmodel.txt \
#     java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar LearnModel -d -1 -tensor -noimage -p $threads -init random -nobed -noautoopen \
#     $run/no-images/tensor-java-p/binary $run/no-images/tensor-java-p/model 8 hg19 > $run/no-images/tensor-java-p/learnmodel.log 2>&1
# /usr/bin/time -f %e -o $run/no-images/tensor-java-p/time_segmentation.txt \
#     java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar MakeSegmentation -tensor \
#     $run/no-images/tensor-java-p/model/model_8_999.txt $run/no-images/tensor-java-p/binary $run/no-images/tensor-java-p/segmentation > $run/no-images/tensor-java-p/segmentation.log 2>&1


# 2p-tensor-java: the Java ChromHMM with the tensor forward-backward, forward and backward pass on two threads
# (implementations/2p-tensor-java/, option -tensor).
# Commented out: the OpenMP versions replace it in the runs; kept, so that it can still be run (uncomment it and its
# check in step 0).
# echo "--- 2p-tensor-java"
# mkdir -p $run/with-images/2p-tensor-java $run/no-images/2p-tensor-java
#   with the images: commented out for now, only the -noimage runs (to save time)
# # /usr/bin/time -f %e -o $run/with-images/2p-tensor-java/time_binarize.txt \
# #     java -Xmx8000M -jar implementations/2p-tensor-java/ChromHMM.jar BinarizeBam \
# #     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/with-images/2p-tensor-java/binary > $run/with-images/2p-tensor-java/binarize.log 2>&1
# # /usr/bin/time -f %e -o $run/with-images/2p-tensor-java/time_learnmodel.txt \
# #     java -Xmx8000M -jar implementations/2p-tensor-java/ChromHMM.jar LearnModel -d -1 -tensor -init random -nobed -noautoopen \
# #     $run/with-images/2p-tensor-java/binary $run/with-images/2p-tensor-java/model 8 hg19 > $run/with-images/2p-tensor-java/learnmodel.log 2>&1
# # /usr/bin/time -f %e -o $run/with-images/2p-tensor-java/time_segmentation.txt \
# #     java -Xmx8000M -jar implementations/2p-tensor-java/ChromHMM.jar MakeSegmentation -tensor \
# #     $run/with-images/2p-tensor-java/model/model_8_999.txt $run/with-images/2p-tensor-java/binary $run/with-images/2p-tensor-java/segmentation > $run/with-images/2p-tensor-java/segmentation.log 2>&1
#   without the images (-noimage)
# /usr/bin/time -f %e -o $run/no-images/2p-tensor-java/time_binarize.txt \
#     java -Xmx8000M -jar implementations/2p-tensor-java/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/no-images/2p-tensor-java/binary > $run/no-images/2p-tensor-java/binarize.log 2>&1
# /usr/bin/time -f %e -o $run/no-images/2p-tensor-java/time_learnmodel.txt \
#     java -Xmx8000M -jar implementations/2p-tensor-java/ChromHMM.jar LearnModel -d -1 -tensor -noimage -init random -nobed -noautoopen \
#     $run/no-images/2p-tensor-java/binary $run/no-images/2p-tensor-java/model 8 hg19 > $run/no-images/2p-tensor-java/learnmodel.log 2>&1
# /usr/bin/time -f %e -o $run/no-images/2p-tensor-java/time_segmentation.txt \
#     java -Xmx8000M -jar implementations/2p-tensor-java/ChromHMM.jar MakeSegmentation -tensor \
#     $run/no-images/2p-tensor-java/model/model_8_999.txt $run/no-images/2p-tensor-java/binary $run/no-images/2p-tensor-java/segmentation > $run/no-images/2p-tensor-java/segmentation.log 2>&1


# tensor-cpp: the Java ChromHMM calling the C++ tensor kernel of libtensorfb (implementations/tensor-native/, option
# -tensor, the library given by -Dtensorfb.library).
echo "--- tensor-cpp"
mkdir -p $run/with-images/tensor-cpp $run/no-images/tensor-cpp
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o $run/with-images/tensor-cpp/time_binarize.txt \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_cpu.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/with-images/tensor-cpp/binary > $run/with-images/tensor-cpp/binarize.log 2>&1
# /usr/bin/time -f %e -o $run/with-images/tensor-cpp/time_learnmodel.txt \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_cpu.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar LearnModel -d -1 -tensor -init random -nobed -noautoopen \
#     $run/with-images/tensor-cpp/binary $run/with-images/tensor-cpp/model 8 hg19 > $run/with-images/tensor-cpp/learnmodel.log 2>&1
# /usr/bin/time -f %e -o $run/with-images/tensor-cpp/time_segmentation.txt \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_cpu.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar MakeSegmentation -tensor \
#     $run/with-images/tensor-cpp/model/model_8_999.txt $run/with-images/tensor-cpp/binary $run/with-images/tensor-cpp/segmentation > $run/with-images/tensor-cpp/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o $run/no-images/tensor-cpp/time_binarize.txt \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_cpu.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/no-images/tensor-cpp/binary > $run/no-images/tensor-cpp/binarize.log 2>&1
/usr/bin/time -f %e -o $run/no-images/tensor-cpp/time_learnmodel.txt \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_cpu.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar LearnModel -d -1 -tensor -noimage -init random -nobed -noautoopen \
    $run/no-images/tensor-cpp/binary $run/no-images/tensor-cpp/model 8 hg19 > $run/no-images/tensor-cpp/learnmodel.log 2>&1
/usr/bin/time -f %e -o $run/no-images/tensor-cpp/time_segmentation.txt \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_cpu.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar MakeSegmentation -tensor \
    $run/no-images/tensor-cpp/model/model_8_999.txt $run/no-images/tensor-cpp/binary $run/no-images/tensor-cpp/segmentation > $run/no-images/tensor-cpp/segmentation.log 2>&1


# tensor-cpp-omp: the Java ChromHMM calling the OpenMP tensor kernel of libtensorfb (implementations/tensor-native/,
# option -tensor): the chromosomes one after the other, each on <threads> threads (OMP_NUM_THREADS): the forward
# and backward chains of the run boundaries at the same time, then the runs split over the threads.
echo "--- tensor-cpp-omp"
mkdir -p $run/with-images/tensor-cpp-omp $run/no-images/tensor-cpp-omp
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o $run/with-images/tensor-cpp-omp/time_binarize.txt \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_omp.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/with-images/tensor-cpp-omp/binary > $run/with-images/tensor-cpp-omp/binarize.log 2>&1
# OMP_NUM_THREADS=$threads /usr/bin/time -f %e -o $run/with-images/tensor-cpp-omp/time_learnmodel.txt \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_omp.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar LearnModel -d -1 -tensor -init random -nobed -noautoopen \
#     $run/with-images/tensor-cpp-omp/binary $run/with-images/tensor-cpp-omp/model 8 hg19 > $run/with-images/tensor-cpp-omp/learnmodel.log 2>&1
# OMP_NUM_THREADS=$threads /usr/bin/time -f %e -o $run/with-images/tensor-cpp-omp/time_segmentation.txt \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_omp.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar MakeSegmentation -tensor \
#     $run/with-images/tensor-cpp-omp/model/model_8_999.txt $run/with-images/tensor-cpp-omp/binary $run/with-images/tensor-cpp-omp/segmentation > $run/with-images/tensor-cpp-omp/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o $run/no-images/tensor-cpp-omp/time_binarize.txt \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_omp.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/no-images/tensor-cpp-omp/binary > $run/no-images/tensor-cpp-omp/binarize.log 2>&1
OMP_NUM_THREADS=$threads /usr/bin/time -f %e -o $run/no-images/tensor-cpp-omp/time_learnmodel.txt \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_omp.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar LearnModel -d -1 -tensor -noimage -init random -nobed -noautoopen \
    $run/no-images/tensor-cpp-omp/binary $run/no-images/tensor-cpp-omp/model 8 hg19 > $run/no-images/tensor-cpp-omp/learnmodel.log 2>&1
OMP_NUM_THREADS=$threads /usr/bin/time -f %e -o $run/no-images/tensor-cpp-omp/time_segmentation.txt \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_omp.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar MakeSegmentation -tensor \
    $run/no-images/tensor-cpp-omp/model/model_8_999.txt $run/no-images/tensor-cpp-omp/binary $run/no-images/tensor-cpp-omp/segmentation > $run/no-images/tensor-cpp-omp/segmentation.log 2>&1


# tensor-cpp-blas: the Java ChromHMM calling the BLAS tensor kernel of libtensorfb (implementations/tensor-native/,
# option -tensor) on one thread (OMP_NUM_THREADS=1): the runs grouped by combination and length, and the work
# inside them done as matrix products (GEMM) by a single-threaded BLAS (OpenBLAS; OPENBLAS_NUM_THREADS=1 above keeps
# it on one thread where the installed OpenBLAS has threads of its own).
echo "--- tensor-cpp-blas"
mkdir -p $run/with-images/tensor-cpp-blas $run/no-images/tensor-cpp-blas
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o $run/with-images/tensor-cpp-blas/time_binarize.txt \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/with-images/tensor-cpp-blas/binary > $run/with-images/tensor-cpp-blas/binarize.log 2>&1
# OMP_NUM_THREADS=1 /usr/bin/time -f %e -o $run/with-images/tensor-cpp-blas/time_learnmodel.txt \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar LearnModel -d -1 -tensor -init random -nobed -noautoopen \
#     $run/with-images/tensor-cpp-blas/binary $run/with-images/tensor-cpp-blas/model 8 hg19 > $run/with-images/tensor-cpp-blas/learnmodel.log 2>&1
# OMP_NUM_THREADS=1 /usr/bin/time -f %e -o $run/with-images/tensor-cpp-blas/time_segmentation.txt \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar MakeSegmentation -tensor \
#     $run/with-images/tensor-cpp-blas/model/model_8_999.txt $run/with-images/tensor-cpp-blas/binary $run/with-images/tensor-cpp-blas/segmentation > $run/with-images/tensor-cpp-blas/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o $run/no-images/tensor-cpp-blas/time_binarize.txt \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/no-images/tensor-cpp-blas/binary > $run/no-images/tensor-cpp-blas/binarize.log 2>&1
OMP_NUM_THREADS=1 /usr/bin/time -f %e -o $run/no-images/tensor-cpp-blas/time_learnmodel.txt \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar LearnModel -d -1 -tensor -noimage -init random -nobed -noautoopen \
    $run/no-images/tensor-cpp-blas/binary $run/no-images/tensor-cpp-blas/model 8 hg19 > $run/no-images/tensor-cpp-blas/learnmodel.log 2>&1
OMP_NUM_THREADS=1 /usr/bin/time -f %e -o $run/no-images/tensor-cpp-blas/time_segmentation.txt \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar MakeSegmentation -tensor \
    $run/no-images/tensor-cpp-blas/model/model_8_999.txt $run/no-images/tensor-cpp-blas/binary $run/no-images/tensor-cpp-blas/segmentation > $run/no-images/tensor-cpp-blas/segmentation.log 2>&1


# tensor-cpp-blas-omp: the same BLAS kernel on <threads> threads (OMP_NUM_THREADS): the batches of runs spread
# over the threads. Same model as tensor-cpp-blas to the last digit.
echo "--- tensor-cpp-blas-omp"
mkdir -p $run/with-images/tensor-cpp-blas-omp $run/no-images/tensor-cpp-blas-omp
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o $run/with-images/tensor-cpp-blas-omp/time_binarize.txt \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/with-images/tensor-cpp-blas-omp/binary > $run/with-images/tensor-cpp-blas-omp/binarize.log 2>&1
# OMP_NUM_THREADS=$threads /usr/bin/time -f %e -o $run/with-images/tensor-cpp-blas-omp/time_learnmodel.txt \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar LearnModel -d -1 -tensor -init random -nobed -noautoopen \
#     $run/with-images/tensor-cpp-blas-omp/binary $run/with-images/tensor-cpp-blas-omp/model 8 hg19 > $run/with-images/tensor-cpp-blas-omp/learnmodel.log 2>&1
# OMP_NUM_THREADS=$threads /usr/bin/time -f %e -o $run/with-images/tensor-cpp-blas-omp/time_segmentation.txt \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar MakeSegmentation -tensor \
#     $run/with-images/tensor-cpp-blas-omp/model/model_8_999.txt $run/with-images/tensor-cpp-blas-omp/binary $run/with-images/tensor-cpp-blas-omp/segmentation > $run/with-images/tensor-cpp-blas-omp/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o $run/no-images/tensor-cpp-blas-omp/time_binarize.txt \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/no-images/tensor-cpp-blas-omp/binary > $run/no-images/tensor-cpp-blas-omp/binarize.log 2>&1
OMP_NUM_THREADS=$threads /usr/bin/time -f %e -o $run/no-images/tensor-cpp-blas-omp/time_learnmodel.txt \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar LearnModel -d -1 -tensor -noimage -init random -nobed -noautoopen \
    $run/no-images/tensor-cpp-blas-omp/binary $run/no-images/tensor-cpp-blas-omp/model 8 hg19 > $run/no-images/tensor-cpp-blas-omp/learnmodel.log 2>&1
OMP_NUM_THREADS=$threads /usr/bin/time -f %e -o $run/no-images/tensor-cpp-blas-omp/time_segmentation.txt \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar MakeSegmentation -tensor \
    $run/no-images/tensor-cpp-blas-omp/model/model_8_999.txt $run/no-images/tensor-cpp-blas-omp/binary $run/no-images/tensor-cpp-blas-omp/segmentation > $run/no-images/tensor-cpp-blas-omp/segmentation.log 2>&1

fi   # the end of the CPU versions





# ---- The GPU version (modes gpu and both; the if ends after tensor-cuda) ----
if [ $mode != cpu ]; then


# tensor-cuda: the Java ChromHMM calling the CUDA tensor kernel of libtensorfb (implementations/tensor-native/, option
# -tensor), with the library built for this GPU. The CUDA kernel is not written yet: until it is, the library answers
# "not implemented" and the jar runs its Java kernel instead (learnmodel.log says so), so these are tensor-java's
# times and the section only checks that the GPU build and the pipeline work.
echo "--- tensor-cuda"
mkdir -p $run/with-images/tensor-cuda $run/no-images/tensor-cuda
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o $run/with-images/tensor-cuda/time_binarize.txt \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$gpu/libtensorfb_cuda.so -Xmx8000M -jar implementations/tensor-native/build/$gpu/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/with-images/tensor-cuda/binary > $run/with-images/tensor-cuda/binarize.log 2>&1
# /usr/bin/time -f %e -o $run/with-images/tensor-cuda/time_learnmodel.txt \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$gpu/libtensorfb_cuda.so -Xmx8000M -jar implementations/tensor-native/build/$gpu/ChromHMM.jar LearnModel -d -1 -tensor -init random -nobed -noautoopen \
#     $run/with-images/tensor-cuda/binary $run/with-images/tensor-cuda/model 8 hg19 > $run/with-images/tensor-cuda/learnmodel.log 2>&1
# /usr/bin/time -f %e -o $run/with-images/tensor-cuda/time_segmentation.txt \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$gpu/libtensorfb_cuda.so -Xmx8000M -jar implementations/tensor-native/build/$gpu/ChromHMM.jar MakeSegmentation -tensor \
#     $run/with-images/tensor-cuda/model/model_8_999.txt $run/with-images/tensor-cuda/binary $run/with-images/tensor-cuda/segmentation > $run/with-images/tensor-cuda/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o $run/no-images/tensor-cuda/time_binarize.txt \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$gpu/libtensorfb_cuda.so -Xmx8000M -jar implementations/tensor-native/build/$gpu/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/no-images/tensor-cuda/binary > $run/no-images/tensor-cuda/binarize.log 2>&1
/usr/bin/time -f %e -o $run/no-images/tensor-cuda/time_learnmodel.txt \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$gpu/libtensorfb_cuda.so -Xmx8000M -jar implementations/tensor-native/build/$gpu/ChromHMM.jar LearnModel -d -1 -tensor -noimage -init random -nobed -noautoopen \
    $run/no-images/tensor-cuda/binary $run/no-images/tensor-cuda/model 8 hg19 > $run/no-images/tensor-cuda/learnmodel.log 2>&1
/usr/bin/time -f %e -o $run/no-images/tensor-cuda/time_segmentation.txt \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$gpu/libtensorfb_cuda.so -Xmx8000M -jar implementations/tensor-native/build/$gpu/ChromHMM.jar MakeSegmentation -tensor \
    $run/no-images/tensor-cuda/model/model_8_999.txt $run/no-images/tensor-cuda/binary $run/no-images/tensor-cuda/segmentation > $run/no-images/tensor-cuda/segmentation.log 2>&1

fi   # the end of the GPU version


# The end of the run, in machine.txt
echo "finished:     $(date '+%Y-%m-%d %H:%M:%S')" >> $run/machine.txt
echo "--- done; the plot:   python3 plot_pipeline.py $run"
