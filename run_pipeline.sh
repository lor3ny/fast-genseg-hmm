#!/usr/bin/env bash
# The ChromHMM pipeline (BAM -> binarization -> training -> segmentation) with every implementation, one after the
# other. Each version is one section: comment out a section to leave that version out.
#
# Every version runs the pipeline twice:
#   out/with-images/<version>/  as ChromHMM runs by default: training rewrites the emission and transition images
#                               after every iteration
#   out/no-images/<version>/    the same with -noimage: no images, everything else unchanged
# Each holds binary/ (step 1), model/ (step 2), segmentation/ (step 3), the log of each step (*.log) and its wall
# time in seconds (time_*.txt). plot_pipeline.py draws the times of both side by side.
# Every run starts by deleting out/: only this run's results are left for plot_pipeline.py, so a version whose
# section is commented out leaves no old times behind (and ChromHMM, which reads every binary file of a folder,
# never sees the files of an earlier run).
#
# Input (the same for every version), in input/:
#   bam/                   the H3K4me3 BAM files of H1-hESC, one per chromosome (chr1-22, chrX, chrY)
#   cellmarkfiletable.txt  which BAM file holds which mark of which cell (all one track: H1-hESC, H3K4me3); the
#                          rows of the chromosomes chosen by the parameter go to out/cellmarkfiletable.txt
#   hg19.txt               the hg19 chromosome sizes (the BAM files are aligned to hg19), from chromhmm/CHROMSIZES
#
# Every version uses the same settings: 200 bp bins, 8 states, random initialization (seed 999), exactly 200 training
# iterations (-d -1 turns off the convergence test, so every version does the same work), no BED and no browser at
# the end of training. Without -p, training is ChromHMM's default incremental EM on one thread; with
# -p 4 it is standard Baum-Welch with one chromosome per thread (the chromosomes chosen), a slightly different model.
# tensor-cpp-omp and tensor-cpp-blas-omp train and segment on 4 OpenMP threads inside each chromosome, without -p
# (ChromHMM's default incremental EM); plot_pipeline.py compares them with java-p4, ChromHMM's own parallel training.
# Each step runs on its own fast cores (taskset: CPU 2; CPUs 0-3, the four Zen 5 cores of this machine, for -p 4
# and the 4-thread versions): on another machine, change or remove the taskset prefixes. For steady times, switch
# the machine's power profile to performance first.
#
# The chromosomes are the one parameter:
#   ./run_pipeline.sh full          every chromosome of input/cellmarkfiletable.txt
#   ./run_pipeline.sh 19,21,22,Y    a list, separated by commas
#   ./run_pipeline.sh 1-5           a range, with a dash; lists and ranges mix: 1-5,9,X
# The rows of the chosen chromosomes are copied to out/cellmarkfiletable.txt, which every version binarizes.
#
# Run from the repository root:   ./build_tensor.sh   then   ./run_pipeline.sh full   then   python3 plot_pipeline.py
set -e


# The chromosomes: "full", or the list with its ranges expanded (1-3,X -> 1 2 3 X). Stop on a missing parameter or
# on a chromosome that input/cellmarkfiletable.txt does not have, before anything is deleted.
if [ $# -ne 1 ]; then echo "usage: ./run_pipeline.sh full | 19,21,22 | 1-5 | 1-5,9,X"; exit 1; fi
chromosomes=""
if [ "$1" != "full" ]; then
    for part in ${1//,/ }; do
        case $part in
            *-*) chromosomes="$chromosomes $(seq -s ' ' ${part%-*} ${part#*-})" ;;
            *)   chromosomes="$chromosomes $part" ;;
        esac
    done
    for chromosome in $chromosomes; do
        grep -q "chr$chromosome\.bam$" input/cellmarkfiletable.txt || { echo "chromosome $chromosome is not in input/cellmarkfiletable.txt"; exit 1; }
    done
fi


# 0. Check that the compiled versions are built (./build_tensor.sh builds them) and stop if one is missing, before
#    anything is deleted. tensor-java needs its jar (2p-tensor-java its own, check commented out with its section),
#    tensor-cpp the native jar and the CPU
#    library, tensor-cpp-omp the OpenMP library, tensor-cpp-blas(-omp) the BLAS library, tensor-cuda the CUDA library (check commented out with its section).
test -f implementations/tensor-java/ChromHMM.jar || { echo "implementations/tensor-java/ChromHMM.jar missing: run ./build_tensor.sh"; exit 1; }
# test -f implementations/2p-tensor-java/ChromHMM.jar || { echo "implementations/2p-tensor-java/ChromHMM.jar missing: run ./build_tensor.sh"; exit 1; }
test -f implementations/tensor-native/build/ChromHMM.jar || { echo "implementations/tensor-native/build/ChromHMM.jar missing: run ./build_tensor.sh"; exit 1; }
test -f implementations/tensor-native/build/libtensorfb_cpu.so || { echo "implementations/tensor-native/build/libtensorfb_cpu.so missing: run ./build_tensor.sh"; exit 1; }
test -f implementations/tensor-native/build/libtensorfb_omp.so || { echo "implementations/tensor-native/build/libtensorfb_omp.so missing: run ./build_tensor.sh"; exit 1; }
test -f implementations/tensor-native/build/libtensorfb_blas.so || { echo "implementations/tensor-native/build/libtensorfb_blas.so missing: install a CBLAS (openblas-devel) and run ./build_tensor.sh"; exit 1; }
# test -f implementations/tensor-native/build/libtensorfb_cuda.so || { echo "implementations/tensor-native/build/libtensorfb_cuda.so missing: install nvcc and run ./build_tensor.sh"; exit 1; }


# Remove the results of earlier runs.
rm -rf out


# The cell-mark table of this run: every row for "full", else the rows of the chosen chromosomes, each once.
mkdir -p out
if [ "$1" = "full" ]; then
    cp input/cellmarkfiletable.txt out/cellmarkfiletable.txt
else
    for chromosome in $(echo $chromosomes | tr ' ' '\n' | sort -u -V); do
        grep "chr$chromosome\.bam$" input/cellmarkfiletable.txt >> out/cellmarkfiletable.txt
    done
fi
echo "--- chromosomes: $(cut -f3 out/cellmarkfiletable.txt | sed 's/.*\(chr[^.]*\)\.bam$/\1/' | tr '\n' ' ')"





# java: the original Java ChromHMM 1.28 (chromhmm/).
echo "--- java"
mkdir -p out/with-images/java out/no-images/java
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o out/with-images/java/time_binarize.txt taskset -c 2 \
#     java -Xmx8000M -jar chromhmm/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam out/cellmarkfiletable.txt out/with-images/java/binary > out/with-images/java/binarize.log 2>&1
# /usr/bin/time -f %e -o out/with-images/java/time_learnmodel.txt taskset -c 2 \
#     java -Xmx8000M -jar chromhmm/ChromHMM.jar LearnModel -d -1 -init random -nobed -noautoopen \
#     out/with-images/java/binary out/with-images/java/model 8 hg19 > out/with-images/java/learnmodel.log 2>&1
# /usr/bin/time -f %e -o out/with-images/java/time_segmentation.txt taskset -c 2 \
#     java -Xmx8000M -jar chromhmm/ChromHMM.jar MakeSegmentation \
#     out/with-images/java/model/model_8_999.txt out/with-images/java/binary out/with-images/java/segmentation > out/with-images/java/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o out/no-images/java/time_binarize.txt taskset -c 2 \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam out/cellmarkfiletable.txt out/no-images/java/binary > out/no-images/java/binarize.log 2>&1
/usr/bin/time -f %e -o out/no-images/java/time_learnmodel.txt taskset -c 2 \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar LearnModel -d -1 -noimage -init random -nobed -noautoopen \
    out/no-images/java/binary out/no-images/java/model 8 hg19 > out/no-images/java/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/no-images/java/time_segmentation.txt taskset -c 2 \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar MakeSegmentation \
    out/no-images/java/model/model_8_999.txt out/no-images/java/binary out/no-images/java/segmentation > out/no-images/java/segmentation.log 2>&1


# java-p4: the original Java ChromHMM, training on 4 threads (-p 4).
# The baseline of the 4-thread versions (tensor-cpp-omp, tensor-cpp-blas-omp): ChromHMM's own parallel training.
echo "--- java-p4"
mkdir -p out/with-images/java-p4 out/no-images/java-p4
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o out/with-images/java-p4/time_binarize.txt taskset -c 2 \
#     java -Xmx8000M -jar chromhmm/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam out/cellmarkfiletable.txt out/with-images/java-p4/binary > out/with-images/java-p4/binarize.log 2>&1
# /usr/bin/time -f %e -o out/with-images/java-p4/time_learnmodel.txt taskset -c 0-3 \
#     java -Xmx8000M -jar chromhmm/ChromHMM.jar LearnModel -d -1 -p 4 -init random -nobed -noautoopen \
#     out/with-images/java-p4/binary out/with-images/java-p4/model 8 hg19 > out/with-images/java-p4/learnmodel.log 2>&1
# /usr/bin/time -f %e -o out/with-images/java-p4/time_segmentation.txt taskset -c 2 \
#     java -Xmx8000M -jar chromhmm/ChromHMM.jar MakeSegmentation \
#     out/with-images/java-p4/model/model_8_999.txt out/with-images/java-p4/binary out/with-images/java-p4/segmentation > out/with-images/java-p4/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o out/no-images/java-p4/time_binarize.txt taskset -c 2 \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam out/cellmarkfiletable.txt out/no-images/java-p4/binary > out/no-images/java-p4/binarize.log 2>&1
/usr/bin/time -f %e -o out/no-images/java-p4/time_learnmodel.txt taskset -c 0-3 \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar LearnModel -d -1 -noimage -p 4 -init random -nobed -noautoopen \
    out/no-images/java-p4/binary out/no-images/java-p4/model 8 hg19 > out/no-images/java-p4/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/no-images/java-p4/time_segmentation.txt taskset -c 2 \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar MakeSegmentation \
    out/no-images/java-p4/model/model_8_999.txt out/no-images/java-p4/binary out/no-images/java-p4/segmentation > out/no-images/java-p4/segmentation.log 2>&1


# port-python: the Python port as plain Python (implementations/port/). Training takes about 3 hours
# per variant, so this section is commented out.
# echo "--- port-python"
# mkdir -p out/with-images/port-python out/no-images/port-python
# #   with the images
# /usr/bin/time -f %e -o out/with-images/port-python/time_binarize.txt taskset -c 2 \
#     python3 implementations/port/ChromHMM.py --numba-jit=no BinarizeBam \
#     input/hg19.txt input/bam out/cellmarkfiletable.txt out/with-images/port-python/binary > out/with-images/port-python/binarize.log 2>&1
# /usr/bin/time -f %e -o out/with-images/port-python/time_learnmodel.txt taskset -c 2 \
#     python3 implementations/port/ChromHMM.py --numba-jit=no LearnModel -d -1 \
#     out/with-images/port-python/binary out/with-images/port-python/model 8 > out/with-images/port-python/learnmodel.log 2>&1
# /usr/bin/time -f %e -o out/with-images/port-python/time_segmentation.txt taskset -c 2 \
#     python3 implementations/port/ChromHMM.py --numba-jit=no MakeSegmentation \
#     out/with-images/port-python/model/model_8_999.txt out/with-images/port-python/binary out/with-images/port-python/segmentation > out/with-images/port-python/segmentation.log 2>&1
# #   without the images (-noimage)
# /usr/bin/time -f %e -o out/no-images/port-python/time_binarize.txt taskset -c 2 \
#     python3 implementations/port/ChromHMM.py --numba-jit=no BinarizeBam \
#     input/hg19.txt input/bam out/cellmarkfiletable.txt out/no-images/port-python/binary > out/no-images/port-python/binarize.log 2>&1
# /usr/bin/time -f %e -o out/no-images/port-python/time_learnmodel.txt taskset -c 2 \
#     python3 implementations/port/ChromHMM.py --numba-jit=no LearnModel -d -1 -noimage \
#     out/no-images/port-python/binary out/no-images/port-python/model 8 > out/no-images/port-python/learnmodel.log 2>&1
# /usr/bin/time -f %e -o out/no-images/port-python/time_segmentation.txt taskset -c 2 \
#     python3 implementations/port/ChromHMM.py --numba-jit=no MakeSegmentation \
#     out/no-images/port-python/model/model_8_999.txt out/no-images/port-python/binary out/no-images/port-python/segmentation > out/no-images/port-python/segmentation.log 2>&1


# port-numba: the Python port, forward-backward compiled with numba.
echo "--- port-numba"
mkdir -p out/with-images/port-numba out/no-images/port-numba
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o out/with-images/port-numba/time_binarize.txt taskset -c 2 \
#     python3 implementations/port/ChromHMM.py --numba-jit=yes BinarizeBam \
#     input/hg19.txt input/bam out/cellmarkfiletable.txt out/with-images/port-numba/binary > out/with-images/port-numba/binarize.log 2>&1
# /usr/bin/time -f %e -o out/with-images/port-numba/time_learnmodel.txt taskset -c 2 \
#     python3 implementations/port/ChromHMM.py --numba-jit=yes LearnModel -d -1 \
#     out/with-images/port-numba/binary out/with-images/port-numba/model 8 > out/with-images/port-numba/learnmodel.log 2>&1
# /usr/bin/time -f %e -o out/with-images/port-numba/time_segmentation.txt taskset -c 2 \
#     python3 implementations/port/ChromHMM.py --numba-jit=yes MakeSegmentation \
#     out/with-images/port-numba/model/model_8_999.txt out/with-images/port-numba/binary out/with-images/port-numba/segmentation > out/with-images/port-numba/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o out/no-images/port-numba/time_binarize.txt taskset -c 2 \
    python3 implementations/port/ChromHMM.py --numba-jit=yes BinarizeBam \
    input/hg19.txt input/bam out/cellmarkfiletable.txt out/no-images/port-numba/binary > out/no-images/port-numba/binarize.log 2>&1
/usr/bin/time -f %e -o out/no-images/port-numba/time_learnmodel.txt taskset -c 2 \
    python3 implementations/port/ChromHMM.py --numba-jit=yes LearnModel -d -1 -noimage \
    out/no-images/port-numba/binary out/no-images/port-numba/model 8 > out/no-images/port-numba/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/no-images/port-numba/time_segmentation.txt taskset -c 2 \
    python3 implementations/port/ChromHMM.py --numba-jit=yes MakeSegmentation \
    out/no-images/port-numba/model/model_8_999.txt out/no-images/port-numba/binary out/no-images/port-numba/segmentation > out/no-images/port-numba/segmentation.log 2>&1


# tensor-numpy: the tensor formulation in Python as NumPy operations (implementations/tensor/). It has no
# binarization of its own: step 1 is the port's.
echo "--- tensor-numpy"
mkdir -p out/with-images/tensor-numpy out/no-images/tensor-numpy
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o out/with-images/tensor-numpy/time_binarize.txt taskset -c 2 \
#     python3 implementations/port/ChromHMM.py BinarizeBam \
#     input/hg19.txt input/bam out/cellmarkfiletable.txt out/with-images/tensor-numpy/binary > out/with-images/tensor-numpy/binarize.log 2>&1
# /usr/bin/time -f %e -o out/with-images/tensor-numpy/time_learnmodel.txt taskset -c 2 \
#     python3 implementations/tensor/ChromHMM.py --numba-jit=no LearnModel -d -1 \
#     out/with-images/tensor-numpy/binary out/with-images/tensor-numpy/model 8 > out/with-images/tensor-numpy/learnmodel.log 2>&1
# /usr/bin/time -f %e -o out/with-images/tensor-numpy/time_segmentation.txt taskset -c 2 \
#     python3 implementations/tensor/ChromHMM.py --numba-jit=no MakeSegmentation \
#     out/with-images/tensor-numpy/model/model_8_999.txt out/with-images/tensor-numpy/binary out/with-images/tensor-numpy/segmentation > out/with-images/tensor-numpy/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o out/no-images/tensor-numpy/time_binarize.txt taskset -c 2 \
    python3 implementations/port/ChromHMM.py BinarizeBam \
    input/hg19.txt input/bam out/cellmarkfiletable.txt out/no-images/tensor-numpy/binary > out/no-images/tensor-numpy/binarize.log 2>&1
/usr/bin/time -f %e -o out/no-images/tensor-numpy/time_learnmodel.txt taskset -c 2 \
    python3 implementations/tensor/ChromHMM.py --numba-jit=no LearnModel -d -1 -noimage \
    out/no-images/tensor-numpy/binary out/no-images/tensor-numpy/model 8 > out/no-images/tensor-numpy/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/no-images/tensor-numpy/time_segmentation.txt taskset -c 2 \
    python3 implementations/tensor/ChromHMM.py --numba-jit=no MakeSegmentation \
    out/no-images/tensor-numpy/model/model_8_999.txt out/no-images/tensor-numpy/binary out/no-images/tensor-numpy/segmentation > out/no-images/tensor-numpy/segmentation.log 2>&1


# tensor-numba: the tensor formulation in Python, compiled with numba.
echo "--- tensor-numba"
mkdir -p out/with-images/tensor-numba out/no-images/tensor-numba
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o out/with-images/tensor-numba/time_binarize.txt taskset -c 2 \
#     python3 implementations/port/ChromHMM.py BinarizeBam \
#     input/hg19.txt input/bam out/cellmarkfiletable.txt out/with-images/tensor-numba/binary > out/with-images/tensor-numba/binarize.log 2>&1
# /usr/bin/time -f %e -o out/with-images/tensor-numba/time_learnmodel.txt taskset -c 2 \
#     python3 implementations/tensor/ChromHMM.py --numba-jit=yes LearnModel -d -1 \
#     out/with-images/tensor-numba/binary out/with-images/tensor-numba/model 8 > out/with-images/tensor-numba/learnmodel.log 2>&1
# /usr/bin/time -f %e -o out/with-images/tensor-numba/time_segmentation.txt taskset -c 2 \
#     python3 implementations/tensor/ChromHMM.py --numba-jit=yes MakeSegmentation \
#     out/with-images/tensor-numba/model/model_8_999.txt out/with-images/tensor-numba/binary out/with-images/tensor-numba/segmentation > out/with-images/tensor-numba/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o out/no-images/tensor-numba/time_binarize.txt taskset -c 2 \
    python3 implementations/port/ChromHMM.py BinarizeBam \
    input/hg19.txt input/bam out/cellmarkfiletable.txt out/no-images/tensor-numba/binary > out/no-images/tensor-numba/binarize.log 2>&1
/usr/bin/time -f %e -o out/no-images/tensor-numba/time_learnmodel.txt taskset -c 2 \
    python3 implementations/tensor/ChromHMM.py --numba-jit=yes LearnModel -d -1 -noimage \
    out/no-images/tensor-numba/binary out/no-images/tensor-numba/model 8 > out/no-images/tensor-numba/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/no-images/tensor-numba/time_segmentation.txt taskset -c 2 \
    python3 implementations/tensor/ChromHMM.py --numba-jit=yes MakeSegmentation \
    out/no-images/tensor-numba/model/model_8_999.txt out/no-images/tensor-numba/binary out/no-images/tensor-numba/segmentation > out/no-images/tensor-numba/segmentation.log 2>&1


# tensor-numba-p4: the tensor formulation in Python with numba, training on 4 threads (-p 4).
# Multithreaded (-p 4): commented out for now; java-p4 runs, as the baseline of the 4-thread versions.
# echo "--- tensor-numba-p4"
# mkdir -p out/with-images/tensor-numba-p4 out/no-images/tensor-numba-p4
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o out/with-images/tensor-numba-p4/time_binarize.txt taskset -c 2 \
#     python3 implementations/port/ChromHMM.py BinarizeBam \
#     input/hg19.txt input/bam out/cellmarkfiletable.txt out/with-images/tensor-numba-p4/binary > out/with-images/tensor-numba-p4/binarize.log 2>&1
# /usr/bin/time -f %e -o out/with-images/tensor-numba-p4/time_learnmodel.txt taskset -c 0-3 \
#     python3 implementations/tensor/ChromHMM.py --numba-jit=yes LearnModel -d -1 -p 4 \
#     out/with-images/tensor-numba-p4/binary out/with-images/tensor-numba-p4/model 8 > out/with-images/tensor-numba-p4/learnmodel.log 2>&1
# /usr/bin/time -f %e -o out/with-images/tensor-numba-p4/time_segmentation.txt taskset -c 2 \
#     python3 implementations/tensor/ChromHMM.py --numba-jit=yes MakeSegmentation \
#     out/with-images/tensor-numba-p4/model/model_8_999.txt out/with-images/tensor-numba-p4/binary out/with-images/tensor-numba-p4/segmentation > out/with-images/tensor-numba-p4/segmentation.log 2>&1
#   without the images (-noimage)
# /usr/bin/time -f %e -o out/no-images/tensor-numba-p4/time_binarize.txt taskset -c 2 \
#     python3 implementations/port/ChromHMM.py BinarizeBam \
#     input/hg19.txt input/bam out/cellmarkfiletable.txt out/no-images/tensor-numba-p4/binary > out/no-images/tensor-numba-p4/binarize.log 2>&1
# /usr/bin/time -f %e -o out/no-images/tensor-numba-p4/time_learnmodel.txt taskset -c 0-3 \
#     python3 implementations/tensor/ChromHMM.py --numba-jit=yes LearnModel -d -1 -noimage -p 4 \
#     out/no-images/tensor-numba-p4/binary out/no-images/tensor-numba-p4/model 8 > out/no-images/tensor-numba-p4/learnmodel.log 2>&1
# /usr/bin/time -f %e -o out/no-images/tensor-numba-p4/time_segmentation.txt taskset -c 2 \
#     python3 implementations/tensor/ChromHMM.py --numba-jit=yes MakeSegmentation \
#     out/no-images/tensor-numba-p4/model/model_8_999.txt out/no-images/tensor-numba-p4/binary out/no-images/tensor-numba-p4/segmentation > out/no-images/tensor-numba-p4/segmentation.log 2>&1


# tensor-java: the Java ChromHMM with the tensor forward-backward (implementations/tensor-java/, option -tensor).
echo "--- tensor-java"
mkdir -p out/with-images/tensor-java out/no-images/tensor-java
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o out/with-images/tensor-java/time_binarize.txt taskset -c 2 \
#     java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam out/cellmarkfiletable.txt out/with-images/tensor-java/binary > out/with-images/tensor-java/binarize.log 2>&1
# /usr/bin/time -f %e -o out/with-images/tensor-java/time_learnmodel.txt taskset -c 2 \
#     java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar LearnModel -d -1 -tensor -init random -nobed -noautoopen \
#     out/with-images/tensor-java/binary out/with-images/tensor-java/model 8 hg19 > out/with-images/tensor-java/learnmodel.log 2>&1
# /usr/bin/time -f %e -o out/with-images/tensor-java/time_segmentation.txt taskset -c 2 \
#     java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar MakeSegmentation -tensor \
#     out/with-images/tensor-java/model/model_8_999.txt out/with-images/tensor-java/binary out/with-images/tensor-java/segmentation > out/with-images/tensor-java/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o out/no-images/tensor-java/time_binarize.txt taskset -c 2 \
    java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam out/cellmarkfiletable.txt out/no-images/tensor-java/binary > out/no-images/tensor-java/binarize.log 2>&1
/usr/bin/time -f %e -o out/no-images/tensor-java/time_learnmodel.txt taskset -c 2 \
    java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar LearnModel -d -1 -tensor -noimage -init random -nobed -noautoopen \
    out/no-images/tensor-java/binary out/no-images/tensor-java/model 8 hg19 > out/no-images/tensor-java/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/no-images/tensor-java/time_segmentation.txt taskset -c 2 \
    java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar MakeSegmentation -tensor \
    out/no-images/tensor-java/model/model_8_999.txt out/no-images/tensor-java/binary out/no-images/tensor-java/segmentation > out/no-images/tensor-java/segmentation.log 2>&1


# tensor-java-p4: the Java ChromHMM with the tensor forward-backward, training on 4 threads (-p 4).
# Multithreaded (-p 4): commented out for now; java-p4 runs, as the baseline of the 4-thread versions.
# echo "--- tensor-java-p4"
# mkdir -p out/with-images/tensor-java-p4 out/no-images/tensor-java-p4
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o out/with-images/tensor-java-p4/time_binarize.txt taskset -c 2 \
#     java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam out/cellmarkfiletable.txt out/with-images/tensor-java-p4/binary > out/with-images/tensor-java-p4/binarize.log 2>&1
# /usr/bin/time -f %e -o out/with-images/tensor-java-p4/time_learnmodel.txt taskset -c 0-3 \
#     java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar LearnModel -d -1 -tensor -p 4 -init random -nobed -noautoopen \
#     out/with-images/tensor-java-p4/binary out/with-images/tensor-java-p4/model 8 hg19 > out/with-images/tensor-java-p4/learnmodel.log 2>&1
# /usr/bin/time -f %e -o out/with-images/tensor-java-p4/time_segmentation.txt taskset -c 2 \
#     java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar MakeSegmentation -tensor \
#     out/with-images/tensor-java-p4/model/model_8_999.txt out/with-images/tensor-java-p4/binary out/with-images/tensor-java-p4/segmentation > out/with-images/tensor-java-p4/segmentation.log 2>&1
#   without the images (-noimage)
# /usr/bin/time -f %e -o out/no-images/tensor-java-p4/time_binarize.txt taskset -c 2 \
#     java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam out/cellmarkfiletable.txt out/no-images/tensor-java-p4/binary > out/no-images/tensor-java-p4/binarize.log 2>&1
# /usr/bin/time -f %e -o out/no-images/tensor-java-p4/time_learnmodel.txt taskset -c 0-3 \
#     java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar LearnModel -d -1 -tensor -noimage -p 4 -init random -nobed -noautoopen \
#     out/no-images/tensor-java-p4/binary out/no-images/tensor-java-p4/model 8 hg19 > out/no-images/tensor-java-p4/learnmodel.log 2>&1
# /usr/bin/time -f %e -o out/no-images/tensor-java-p4/time_segmentation.txt taskset -c 2 \
#     java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar MakeSegmentation -tensor \
#     out/no-images/tensor-java-p4/model/model_8_999.txt out/no-images/tensor-java-p4/binary out/no-images/tensor-java-p4/segmentation > out/no-images/tensor-java-p4/segmentation.log 2>&1


# 2p-tensor-java: the Java ChromHMM with the tensor forward-backward, forward and backward pass on two threads
# (implementations/2p-tensor-java/, option -tensor). Training and segmentation on 2 cores (CPUs 2-3).
# Commented out: the OpenMP versions replace it in the runs; kept, so that it can still be run (uncomment it and its
# check in step 0).
# echo "--- 2p-tensor-java"
# mkdir -p out/with-images/2p-tensor-java out/no-images/2p-tensor-java
#   with the images: commented out for now, only the -noimage runs (to save time)
# # /usr/bin/time -f %e -o out/with-images/2p-tensor-java/time_binarize.txt taskset -c 2 \
# #     java -Xmx8000M -jar implementations/2p-tensor-java/ChromHMM.jar BinarizeBam \
# #     input/hg19.txt input/bam out/cellmarkfiletable.txt out/with-images/2p-tensor-java/binary > out/with-images/2p-tensor-java/binarize.log 2>&1
# # /usr/bin/time -f %e -o out/with-images/2p-tensor-java/time_learnmodel.txt taskset -c 2,3 \
# #     java -Xmx8000M -jar implementations/2p-tensor-java/ChromHMM.jar LearnModel -d -1 -tensor -init random -nobed -noautoopen \
# #     out/with-images/2p-tensor-java/binary out/with-images/2p-tensor-java/model 8 hg19 > out/with-images/2p-tensor-java/learnmodel.log 2>&1
# # /usr/bin/time -f %e -o out/with-images/2p-tensor-java/time_segmentation.txt taskset -c 2,3 \
# #     java -Xmx8000M -jar implementations/2p-tensor-java/ChromHMM.jar MakeSegmentation -tensor \
# #     out/with-images/2p-tensor-java/model/model_8_999.txt out/with-images/2p-tensor-java/binary out/with-images/2p-tensor-java/segmentation > out/with-images/2p-tensor-java/segmentation.log 2>&1
#   without the images (-noimage)
# /usr/bin/time -f %e -o out/no-images/2p-tensor-java/time_binarize.txt taskset -c 2 \
#     java -Xmx8000M -jar implementations/2p-tensor-java/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam out/cellmarkfiletable.txt out/no-images/2p-tensor-java/binary > out/no-images/2p-tensor-java/binarize.log 2>&1
# /usr/bin/time -f %e -o out/no-images/2p-tensor-java/time_learnmodel.txt taskset -c 2,3 \
#     java -Xmx8000M -jar implementations/2p-tensor-java/ChromHMM.jar LearnModel -d -1 -tensor -noimage -init random -nobed -noautoopen \
#     out/no-images/2p-tensor-java/binary out/no-images/2p-tensor-java/model 8 hg19 > out/no-images/2p-tensor-java/learnmodel.log 2>&1
# /usr/bin/time -f %e -o out/no-images/2p-tensor-java/time_segmentation.txt taskset -c 2,3 \
#     java -Xmx8000M -jar implementations/2p-tensor-java/ChromHMM.jar MakeSegmentation -tensor \
#     out/no-images/2p-tensor-java/model/model_8_999.txt out/no-images/2p-tensor-java/binary out/no-images/2p-tensor-java/segmentation > out/no-images/2p-tensor-java/segmentation.log 2>&1


# tensor-cpp: the Java ChromHMM calling the C++ tensor kernel of libtensorfb (implementations/tensor-native/, option
# -tensor, the library given by -Dtensorfb.library).
echo "--- tensor-cpp"
mkdir -p out/with-images/tensor-cpp out/no-images/tensor-cpp
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o out/with-images/tensor-cpp/time_binarize.txt taskset -c 2 \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_cpu.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam out/cellmarkfiletable.txt out/with-images/tensor-cpp/binary > out/with-images/tensor-cpp/binarize.log 2>&1
# /usr/bin/time -f %e -o out/with-images/tensor-cpp/time_learnmodel.txt taskset -c 2 \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_cpu.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar LearnModel -d -1 -tensor -init random -nobed -noautoopen \
#     out/with-images/tensor-cpp/binary out/with-images/tensor-cpp/model 8 hg19 > out/with-images/tensor-cpp/learnmodel.log 2>&1
# /usr/bin/time -f %e -o out/with-images/tensor-cpp/time_segmentation.txt taskset -c 2 \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_cpu.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar MakeSegmentation -tensor \
#     out/with-images/tensor-cpp/model/model_8_999.txt out/with-images/tensor-cpp/binary out/with-images/tensor-cpp/segmentation > out/with-images/tensor-cpp/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o out/no-images/tensor-cpp/time_binarize.txt taskset -c 2 \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_cpu.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam out/cellmarkfiletable.txt out/no-images/tensor-cpp/binary > out/no-images/tensor-cpp/binarize.log 2>&1
/usr/bin/time -f %e -o out/no-images/tensor-cpp/time_learnmodel.txt taskset -c 2 \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_cpu.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar LearnModel -d -1 -tensor -noimage -init random -nobed -noautoopen \
    out/no-images/tensor-cpp/binary out/no-images/tensor-cpp/model 8 hg19 > out/no-images/tensor-cpp/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/no-images/tensor-cpp/time_segmentation.txt taskset -c 2 \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_cpu.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar MakeSegmentation -tensor \
    out/no-images/tensor-cpp/model/model_8_999.txt out/no-images/tensor-cpp/binary out/no-images/tensor-cpp/segmentation > out/no-images/tensor-cpp/segmentation.log 2>&1


# tensor-cpp-omp: the Java ChromHMM calling the OpenMP tensor kernel of libtensorfb (implementations/tensor-native/,
# option -tensor): the chromosomes one after the other, each on 4 threads (OMP_NUM_THREADS=4, CPUs 0-3): the forward
# and backward chains of the run boundaries at the same time, then the runs split over the threads.
echo "--- tensor-cpp-omp"
mkdir -p out/with-images/tensor-cpp-omp out/no-images/tensor-cpp-omp
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o out/with-images/tensor-cpp-omp/time_binarize.txt taskset -c 2 \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_omp.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam out/cellmarkfiletable.txt out/with-images/tensor-cpp-omp/binary > out/with-images/tensor-cpp-omp/binarize.log 2>&1
# OMP_NUM_THREADS=4 /usr/bin/time -f %e -o out/with-images/tensor-cpp-omp/time_learnmodel.txt taskset -c 0-3 \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_omp.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar LearnModel -d -1 -tensor -init random -nobed -noautoopen \
#     out/with-images/tensor-cpp-omp/binary out/with-images/tensor-cpp-omp/model 8 hg19 > out/with-images/tensor-cpp-omp/learnmodel.log 2>&1
# OMP_NUM_THREADS=4 /usr/bin/time -f %e -o out/with-images/tensor-cpp-omp/time_segmentation.txt taskset -c 0-3 \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_omp.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar MakeSegmentation -tensor \
#     out/with-images/tensor-cpp-omp/model/model_8_999.txt out/with-images/tensor-cpp-omp/binary out/with-images/tensor-cpp-omp/segmentation > out/with-images/tensor-cpp-omp/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o out/no-images/tensor-cpp-omp/time_binarize.txt taskset -c 2 \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_omp.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam out/cellmarkfiletable.txt out/no-images/tensor-cpp-omp/binary > out/no-images/tensor-cpp-omp/binarize.log 2>&1
OMP_NUM_THREADS=4 /usr/bin/time -f %e -o out/no-images/tensor-cpp-omp/time_learnmodel.txt taskset -c 0-3 \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_omp.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar LearnModel -d -1 -tensor -noimage -init random -nobed -noautoopen \
    out/no-images/tensor-cpp-omp/binary out/no-images/tensor-cpp-omp/model 8 hg19 > out/no-images/tensor-cpp-omp/learnmodel.log 2>&1
OMP_NUM_THREADS=4 /usr/bin/time -f %e -o out/no-images/tensor-cpp-omp/time_segmentation.txt taskset -c 0-3 \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_omp.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar MakeSegmentation -tensor \
    out/no-images/tensor-cpp-omp/model/model_8_999.txt out/no-images/tensor-cpp-omp/binary out/no-images/tensor-cpp-omp/segmentation > out/no-images/tensor-cpp-omp/segmentation.log 2>&1


# tensor-cpp-blas: the Java ChromHMM calling the BLAS tensor kernel of libtensorfb (implementations/tensor-native/,
# option -tensor) on one thread (OMP_NUM_THREADS=1, CPU 2): the runs grouped by combination and length, and the work
# inside them done as matrix products (GEMM) by a single-threaded BLAS (OpenBLAS).
echo "--- tensor-cpp-blas"
mkdir -p out/with-images/tensor-cpp-blas out/no-images/tensor-cpp-blas
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o out/with-images/tensor-cpp-blas/time_binarize.txt taskset -c 2 \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam out/cellmarkfiletable.txt out/with-images/tensor-cpp-blas/binary > out/with-images/tensor-cpp-blas/binarize.log 2>&1
# OMP_NUM_THREADS=1 /usr/bin/time -f %e -o out/with-images/tensor-cpp-blas/time_learnmodel.txt taskset -c 2 \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar LearnModel -d -1 -tensor -init random -nobed -noautoopen \
#     out/with-images/tensor-cpp-blas/binary out/with-images/tensor-cpp-blas/model 8 hg19 > out/with-images/tensor-cpp-blas/learnmodel.log 2>&1
# OMP_NUM_THREADS=1 /usr/bin/time -f %e -o out/with-images/tensor-cpp-blas/time_segmentation.txt taskset -c 2 \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar MakeSegmentation -tensor \
#     out/with-images/tensor-cpp-blas/model/model_8_999.txt out/with-images/tensor-cpp-blas/binary out/with-images/tensor-cpp-blas/segmentation > out/with-images/tensor-cpp-blas/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o out/no-images/tensor-cpp-blas/time_binarize.txt taskset -c 2 \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam out/cellmarkfiletable.txt out/no-images/tensor-cpp-blas/binary > out/no-images/tensor-cpp-blas/binarize.log 2>&1
OMP_NUM_THREADS=1 /usr/bin/time -f %e -o out/no-images/tensor-cpp-blas/time_learnmodel.txt taskset -c 2 \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar LearnModel -d -1 -tensor -noimage -init random -nobed -noautoopen \
    out/no-images/tensor-cpp-blas/binary out/no-images/tensor-cpp-blas/model 8 hg19 > out/no-images/tensor-cpp-blas/learnmodel.log 2>&1
OMP_NUM_THREADS=1 /usr/bin/time -f %e -o out/no-images/tensor-cpp-blas/time_segmentation.txt taskset -c 2 \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar MakeSegmentation -tensor \
    out/no-images/tensor-cpp-blas/model/model_8_999.txt out/no-images/tensor-cpp-blas/binary out/no-images/tensor-cpp-blas/segmentation > out/no-images/tensor-cpp-blas/segmentation.log 2>&1


# tensor-cpp-blas-omp: the same BLAS kernel on 4 threads (OMP_NUM_THREADS=4, CPUs 0-3): the batches of runs spread
# over the threads. Same model as tensor-cpp-blas to the last digit.
echo "--- tensor-cpp-blas-omp"
mkdir -p out/with-images/tensor-cpp-blas-omp out/no-images/tensor-cpp-blas-omp
#   with the images: commented out for now, only the -noimage runs (to save time)
# /usr/bin/time -f %e -o out/with-images/tensor-cpp-blas-omp/time_binarize.txt taskset -c 2 \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam out/cellmarkfiletable.txt out/with-images/tensor-cpp-blas-omp/binary > out/with-images/tensor-cpp-blas-omp/binarize.log 2>&1
# OMP_NUM_THREADS=4 /usr/bin/time -f %e -o out/with-images/tensor-cpp-blas-omp/time_learnmodel.txt taskset -c 0-3 \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar LearnModel -d -1 -tensor -init random -nobed -noautoopen \
#     out/with-images/tensor-cpp-blas-omp/binary out/with-images/tensor-cpp-blas-omp/model 8 hg19 > out/with-images/tensor-cpp-blas-omp/learnmodel.log 2>&1
# OMP_NUM_THREADS=4 /usr/bin/time -f %e -o out/with-images/tensor-cpp-blas-omp/time_segmentation.txt taskset -c 0-3 \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar MakeSegmentation -tensor \
#     out/with-images/tensor-cpp-blas-omp/model/model_8_999.txt out/with-images/tensor-cpp-blas-omp/binary out/with-images/tensor-cpp-blas-omp/segmentation > out/with-images/tensor-cpp-blas-omp/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o out/no-images/tensor-cpp-blas-omp/time_binarize.txt taskset -c 2 \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam out/cellmarkfiletable.txt out/no-images/tensor-cpp-blas-omp/binary > out/no-images/tensor-cpp-blas-omp/binarize.log 2>&1
OMP_NUM_THREADS=4 /usr/bin/time -f %e -o out/no-images/tensor-cpp-blas-omp/time_learnmodel.txt taskset -c 0-3 \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar LearnModel -d -1 -tensor -noimage -init random -nobed -noautoopen \
    out/no-images/tensor-cpp-blas-omp/binary out/no-images/tensor-cpp-blas-omp/model 8 hg19 > out/no-images/tensor-cpp-blas-omp/learnmodel.log 2>&1
OMP_NUM_THREADS=4 /usr/bin/time -f %e -o out/no-images/tensor-cpp-blas-omp/time_segmentation.txt taskset -c 0-3 \
    java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar MakeSegmentation -tensor \
    out/no-images/tensor-cpp-blas-omp/model/model_8_999.txt out/no-images/tensor-cpp-blas-omp/binary out/no-images/tensor-cpp-blas-omp/segmentation > out/no-images/tensor-cpp-blas-omp/segmentation.log 2>&1


# tensor-cuda: the Java ChromHMM calling the CUDA tensor kernel of libtensorfb (implementations/tensor-native/, option
# -tensor). Commented out until src/cuda/tensorfb.cu has its kernel; needs "make -C implementations/tensor-native cuda".
# echo "--- tensor-cuda"
# mkdir -p out/with-images/tensor-cuda out/no-images/tensor-cuda
# #   with the images
# /usr/bin/time -f %e -o out/with-images/tensor-cuda/time_binarize.txt taskset -c 2 \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_cuda.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam out/cellmarkfiletable.txt out/with-images/tensor-cuda/binary > out/with-images/tensor-cuda/binarize.log 2>&1
# /usr/bin/time -f %e -o out/with-images/tensor-cuda/time_learnmodel.txt taskset -c 2 \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_cuda.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar LearnModel -d -1 -tensor -init random -nobed -noautoopen \
#     out/with-images/tensor-cuda/binary out/with-images/tensor-cuda/model 8 hg19 > out/with-images/tensor-cuda/learnmodel.log 2>&1
# /usr/bin/time -f %e -o out/with-images/tensor-cuda/time_segmentation.txt taskset -c 2 \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_cuda.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar MakeSegmentation -tensor \
#     out/with-images/tensor-cuda/model/model_8_999.txt out/with-images/tensor-cuda/binary out/with-images/tensor-cuda/segmentation > out/with-images/tensor-cuda/segmentation.log 2>&1
# #   without the images (-noimage)
# /usr/bin/time -f %e -o out/no-images/tensor-cuda/time_binarize.txt taskset -c 2 \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_cuda.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar BinarizeBam \
#     input/hg19.txt input/bam out/cellmarkfiletable.txt out/no-images/tensor-cuda/binary > out/no-images/tensor-cuda/binarize.log 2>&1
# /usr/bin/time -f %e -o out/no-images/tensor-cuda/time_learnmodel.txt taskset -c 2 \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_cuda.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar LearnModel -d -1 -tensor -noimage -init random -nobed -noautoopen \
#     out/no-images/tensor-cuda/binary out/no-images/tensor-cuda/model 8 hg19 > out/no-images/tensor-cuda/learnmodel.log 2>&1
# /usr/bin/time -f %e -o out/no-images/tensor-cuda/time_segmentation.txt taskset -c 2 \
#     java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_cuda.so -Xmx8000M -jar implementations/tensor-native/build/ChromHMM.jar MakeSegmentation -tensor \
#     out/no-images/tensor-cuda/model/model_8_999.txt out/no-images/tensor-cuda/binary out/no-images/tensor-cuda/segmentation > out/no-images/tensor-cuda/segmentation.log 2>&1
