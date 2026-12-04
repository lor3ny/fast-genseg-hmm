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
#   cellmarkfiletable.txt  which BAM file holds which mark of which cell (all one track: H1-hESC, H3K4me3)
#   hg19.txt               the hg19 chromosome sizes (the BAM files are aligned to hg19), from chromhmm/CHROMSIZES
#
# Every version uses the same settings: 200 bp bins, 8 states, random initialization (seed 999), no BED and no
# browser at the end of training. Without -p, training is ChromHMM's default incremental EM on one thread; with
# -p 4 it is standard Baum-Welch with one chromosome per thread (24 chromosomes here), a slightly different model.
# 2p-tensor-java trains and segments on 2 threads (forward and backward pass at the same time) without -p.
# Each step runs on its own fast core (taskset: CPU 2, CPUs 2-3 for 2p-tensor-java, and CPUs 0-3 for -p 4; the four
# Zen 5 cores of this machine): on another machine, change or remove the taskset prefixes. For steady times, switch
# the machine's power profile to performance first.
#
# Run from the repository root:   ./run_pipeline.sh     then   python3 plot_pipeline.py
set -e


# Remove the results of earlier runs.
rm -rf out


# 0. Build the Java ChromHMM with the tensor forward-backward (implementations/tensor-java/ChromHMM.jar),
#    needed by the tensor-java sections, and the one with forward and backward on two threads
#    (implementations/2p-tensor-java/ChromHMM.jar), needed by the 2p-tensor-java section. Not timed.
implementations/tensor-java/build.sh
implementations/2p-tensor-java/build.sh



# java: the original Java ChromHMM 1.28 (chromhmm/).
echo "--- java"
mkdir -p out/with-images/java out/no-images/java
#   with the images
/usr/bin/time -f %e -o out/with-images/java/time_binarize.txt taskset -c 2 \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam input/cellmarkfiletable.txt out/with-images/java/binary > out/with-images/java/binarize.log 2>&1
/usr/bin/time -f %e -o out/with-images/java/time_learnmodel.txt taskset -c 2 \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar LearnModel -init random -nobed -noautoopen \
    out/with-images/java/binary out/with-images/java/model 8 hg19 > out/with-images/java/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/with-images/java/time_segmentation.txt taskset -c 2 \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar MakeSegmentation \
    out/with-images/java/model/model_8_999.txt out/with-images/java/binary out/with-images/java/segmentation > out/with-images/java/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o out/no-images/java/time_binarize.txt taskset -c 2 \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam input/cellmarkfiletable.txt out/no-images/java/binary > out/no-images/java/binarize.log 2>&1
/usr/bin/time -f %e -o out/no-images/java/time_learnmodel.txt taskset -c 2 \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar LearnModel -noimage -init random -nobed -noautoopen \
    out/no-images/java/binary out/no-images/java/model 8 hg19 > out/no-images/java/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/no-images/java/time_segmentation.txt taskset -c 2 \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar MakeSegmentation \
    out/no-images/java/model/model_8_999.txt out/no-images/java/binary out/no-images/java/segmentation > out/no-images/java/segmentation.log 2>&1


# java-p4: the original Java ChromHMM, training on 4 threads (-p 4).
echo "--- java-p4"
mkdir -p out/with-images/java-p4 out/no-images/java-p4
#   with the images
/usr/bin/time -f %e -o out/with-images/java-p4/time_binarize.txt taskset -c 2 \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam input/cellmarkfiletable.txt out/with-images/java-p4/binary > out/with-images/java-p4/binarize.log 2>&1
/usr/bin/time -f %e -o out/with-images/java-p4/time_learnmodel.txt taskset -c 0-3 \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar LearnModel -p 4 -init random -nobed -noautoopen \
    out/with-images/java-p4/binary out/with-images/java-p4/model 8 hg19 > out/with-images/java-p4/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/with-images/java-p4/time_segmentation.txt taskset -c 2 \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar MakeSegmentation \
    out/with-images/java-p4/model/model_8_999.txt out/with-images/java-p4/binary out/with-images/java-p4/segmentation > out/with-images/java-p4/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o out/no-images/java-p4/time_binarize.txt taskset -c 2 \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam input/cellmarkfiletable.txt out/no-images/java-p4/binary > out/no-images/java-p4/binarize.log 2>&1
/usr/bin/time -f %e -o out/no-images/java-p4/time_learnmodel.txt taskset -c 0-3 \
    java -Xmx8000M -jar chromhmm/ChromHMM.jar LearnModel -noimage -p 4 -init random -nobed -noautoopen \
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
#     input/hg19.txt input/bam input/cellmarkfiletable.txt out/with-images/port-python/binary > out/with-images/port-python/binarize.log 2>&1
# /usr/bin/time -f %e -o out/with-images/port-python/time_learnmodel.txt taskset -c 2 \
#     python3 implementations/port/ChromHMM.py --numba-jit=no LearnModel \
#     out/with-images/port-python/binary out/with-images/port-python/model 8 > out/with-images/port-python/learnmodel.log 2>&1
# /usr/bin/time -f %e -o out/with-images/port-python/time_segmentation.txt taskset -c 2 \
#     python3 implementations/port/ChromHMM.py --numba-jit=no MakeSegmentation \
#     out/with-images/port-python/model/model_8_999.txt out/with-images/port-python/binary out/with-images/port-python/segmentation > out/with-images/port-python/segmentation.log 2>&1
# #   without the images (-noimage)
# /usr/bin/time -f %e -o out/no-images/port-python/time_binarize.txt taskset -c 2 \
#     python3 implementations/port/ChromHMM.py --numba-jit=no BinarizeBam \
#     input/hg19.txt input/bam input/cellmarkfiletable.txt out/no-images/port-python/binary > out/no-images/port-python/binarize.log 2>&1
# /usr/bin/time -f %e -o out/no-images/port-python/time_learnmodel.txt taskset -c 2 \
#     python3 implementations/port/ChromHMM.py --numba-jit=no LearnModel -noimage \
#     out/no-images/port-python/binary out/no-images/port-python/model 8 > out/no-images/port-python/learnmodel.log 2>&1
# /usr/bin/time -f %e -o out/no-images/port-python/time_segmentation.txt taskset -c 2 \
#     python3 implementations/port/ChromHMM.py --numba-jit=no MakeSegmentation \
#     out/no-images/port-python/model/model_8_999.txt out/no-images/port-python/binary out/no-images/port-python/segmentation > out/no-images/port-python/segmentation.log 2>&1


# port-numba: the Python port, forward-backward compiled with numba.
echo "--- port-numba"
mkdir -p out/with-images/port-numba out/no-images/port-numba
#   with the images
/usr/bin/time -f %e -o out/with-images/port-numba/time_binarize.txt taskset -c 2 \
    python3 implementations/port/ChromHMM.py --numba-jit=yes BinarizeBam \
    input/hg19.txt input/bam input/cellmarkfiletable.txt out/with-images/port-numba/binary > out/with-images/port-numba/binarize.log 2>&1
/usr/bin/time -f %e -o out/with-images/port-numba/time_learnmodel.txt taskset -c 2 \
    python3 implementations/port/ChromHMM.py --numba-jit=yes LearnModel \
    out/with-images/port-numba/binary out/with-images/port-numba/model 8 > out/with-images/port-numba/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/with-images/port-numba/time_segmentation.txt taskset -c 2 \
    python3 implementations/port/ChromHMM.py --numba-jit=yes MakeSegmentation \
    out/with-images/port-numba/model/model_8_999.txt out/with-images/port-numba/binary out/with-images/port-numba/segmentation > out/with-images/port-numba/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o out/no-images/port-numba/time_binarize.txt taskset -c 2 \
    python3 implementations/port/ChromHMM.py --numba-jit=yes BinarizeBam \
    input/hg19.txt input/bam input/cellmarkfiletable.txt out/no-images/port-numba/binary > out/no-images/port-numba/binarize.log 2>&1
/usr/bin/time -f %e -o out/no-images/port-numba/time_learnmodel.txt taskset -c 2 \
    python3 implementations/port/ChromHMM.py --numba-jit=yes LearnModel -noimage \
    out/no-images/port-numba/binary out/no-images/port-numba/model 8 > out/no-images/port-numba/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/no-images/port-numba/time_segmentation.txt taskset -c 2 \
    python3 implementations/port/ChromHMM.py --numba-jit=yes MakeSegmentation \
    out/no-images/port-numba/model/model_8_999.txt out/no-images/port-numba/binary out/no-images/port-numba/segmentation > out/no-images/port-numba/segmentation.log 2>&1


# tensor-numpy: the tensor formulation in Python as NumPy operations (implementations/tensor/). It has no
# binarization of its own: step 1 is the port's.
echo "--- tensor-numpy"
mkdir -p out/with-images/tensor-numpy out/no-images/tensor-numpy
#   with the images
/usr/bin/time -f %e -o out/with-images/tensor-numpy/time_binarize.txt taskset -c 2 \
    python3 implementations/port/ChromHMM.py BinarizeBam \
    input/hg19.txt input/bam input/cellmarkfiletable.txt out/with-images/tensor-numpy/binary > out/with-images/tensor-numpy/binarize.log 2>&1
/usr/bin/time -f %e -o out/with-images/tensor-numpy/time_learnmodel.txt taskset -c 2 \
    python3 implementations/tensor/ChromHMM.py --numba-jit=no LearnModel \
    out/with-images/tensor-numpy/binary out/with-images/tensor-numpy/model 8 > out/with-images/tensor-numpy/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/with-images/tensor-numpy/time_segmentation.txt taskset -c 2 \
    python3 implementations/tensor/ChromHMM.py --numba-jit=no MakeSegmentation \
    out/with-images/tensor-numpy/model/model_8_999.txt out/with-images/tensor-numpy/binary out/with-images/tensor-numpy/segmentation > out/with-images/tensor-numpy/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o out/no-images/tensor-numpy/time_binarize.txt taskset -c 2 \
    python3 implementations/port/ChromHMM.py BinarizeBam \
    input/hg19.txt input/bam input/cellmarkfiletable.txt out/no-images/tensor-numpy/binary > out/no-images/tensor-numpy/binarize.log 2>&1
/usr/bin/time -f %e -o out/no-images/tensor-numpy/time_learnmodel.txt taskset -c 2 \
    python3 implementations/tensor/ChromHMM.py --numba-jit=no LearnModel -noimage \
    out/no-images/tensor-numpy/binary out/no-images/tensor-numpy/model 8 > out/no-images/tensor-numpy/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/no-images/tensor-numpy/time_segmentation.txt taskset -c 2 \
    python3 implementations/tensor/ChromHMM.py --numba-jit=no MakeSegmentation \
    out/no-images/tensor-numpy/model/model_8_999.txt out/no-images/tensor-numpy/binary out/no-images/tensor-numpy/segmentation > out/no-images/tensor-numpy/segmentation.log 2>&1


# tensor-numba: the tensor formulation in Python, compiled with numba.
echo "--- tensor-numba"
mkdir -p out/with-images/tensor-numba out/no-images/tensor-numba
#   with the images
/usr/bin/time -f %e -o out/with-images/tensor-numba/time_binarize.txt taskset -c 2 \
    python3 implementations/port/ChromHMM.py BinarizeBam \
    input/hg19.txt input/bam input/cellmarkfiletable.txt out/with-images/tensor-numba/binary > out/with-images/tensor-numba/binarize.log 2>&1
/usr/bin/time -f %e -o out/with-images/tensor-numba/time_learnmodel.txt taskset -c 2 \
    python3 implementations/tensor/ChromHMM.py --numba-jit=yes LearnModel \
    out/with-images/tensor-numba/binary out/with-images/tensor-numba/model 8 > out/with-images/tensor-numba/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/with-images/tensor-numba/time_segmentation.txt taskset -c 2 \
    python3 implementations/tensor/ChromHMM.py --numba-jit=yes MakeSegmentation \
    out/with-images/tensor-numba/model/model_8_999.txt out/with-images/tensor-numba/binary out/with-images/tensor-numba/segmentation > out/with-images/tensor-numba/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o out/no-images/tensor-numba/time_binarize.txt taskset -c 2 \
    python3 implementations/port/ChromHMM.py BinarizeBam \
    input/hg19.txt input/bam input/cellmarkfiletable.txt out/no-images/tensor-numba/binary > out/no-images/tensor-numba/binarize.log 2>&1
/usr/bin/time -f %e -o out/no-images/tensor-numba/time_learnmodel.txt taskset -c 2 \
    python3 implementations/tensor/ChromHMM.py --numba-jit=yes LearnModel -noimage \
    out/no-images/tensor-numba/binary out/no-images/tensor-numba/model 8 > out/no-images/tensor-numba/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/no-images/tensor-numba/time_segmentation.txt taskset -c 2 \
    python3 implementations/tensor/ChromHMM.py --numba-jit=yes MakeSegmentation \
    out/no-images/tensor-numba/model/model_8_999.txt out/no-images/tensor-numba/binary out/no-images/tensor-numba/segmentation > out/no-images/tensor-numba/segmentation.log 2>&1


# tensor-numba-p4: the tensor formulation in Python with numba, training on 4 threads (-p 4).
echo "--- tensor-numba-p4"
mkdir -p out/with-images/tensor-numba-p4 out/no-images/tensor-numba-p4
#   with the images
/usr/bin/time -f %e -o out/with-images/tensor-numba-p4/time_binarize.txt taskset -c 2 \
    python3 implementations/port/ChromHMM.py BinarizeBam \
    input/hg19.txt input/bam input/cellmarkfiletable.txt out/with-images/tensor-numba-p4/binary > out/with-images/tensor-numba-p4/binarize.log 2>&1
/usr/bin/time -f %e -o out/with-images/tensor-numba-p4/time_learnmodel.txt taskset -c 0-3 \
    python3 implementations/tensor/ChromHMM.py --numba-jit=yes LearnModel -p 4 \
    out/with-images/tensor-numba-p4/binary out/with-images/tensor-numba-p4/model 8 > out/with-images/tensor-numba-p4/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/with-images/tensor-numba-p4/time_segmentation.txt taskset -c 2 \
    python3 implementations/tensor/ChromHMM.py --numba-jit=yes MakeSegmentation \
    out/with-images/tensor-numba-p4/model/model_8_999.txt out/with-images/tensor-numba-p4/binary out/with-images/tensor-numba-p4/segmentation > out/with-images/tensor-numba-p4/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o out/no-images/tensor-numba-p4/time_binarize.txt taskset -c 2 \
    python3 implementations/port/ChromHMM.py BinarizeBam \
    input/hg19.txt input/bam input/cellmarkfiletable.txt out/no-images/tensor-numba-p4/binary > out/no-images/tensor-numba-p4/binarize.log 2>&1
/usr/bin/time -f %e -o out/no-images/tensor-numba-p4/time_learnmodel.txt taskset -c 0-3 \
    python3 implementations/tensor/ChromHMM.py --numba-jit=yes LearnModel -noimage -p 4 \
    out/no-images/tensor-numba-p4/binary out/no-images/tensor-numba-p4/model 8 > out/no-images/tensor-numba-p4/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/no-images/tensor-numba-p4/time_segmentation.txt taskset -c 2 \
    python3 implementations/tensor/ChromHMM.py --numba-jit=yes MakeSegmentation \
    out/no-images/tensor-numba-p4/model/model_8_999.txt out/no-images/tensor-numba-p4/binary out/no-images/tensor-numba-p4/segmentation > out/no-images/tensor-numba-p4/segmentation.log 2>&1


# tensor-java: the Java ChromHMM with the tensor forward-backward (implementations/tensor-java/, option -tensor).
echo "--- tensor-java"
mkdir -p out/with-images/tensor-java out/no-images/tensor-java
#   with the images
/usr/bin/time -f %e -o out/with-images/tensor-java/time_binarize.txt taskset -c 2 \
    java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam input/cellmarkfiletable.txt out/with-images/tensor-java/binary > out/with-images/tensor-java/binarize.log 2>&1
/usr/bin/time -f %e -o out/with-images/tensor-java/time_learnmodel.txt taskset -c 2 \
    java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar LearnModel -tensor -init random -nobed -noautoopen \
    out/with-images/tensor-java/binary out/with-images/tensor-java/model 8 hg19 > out/with-images/tensor-java/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/with-images/tensor-java/time_segmentation.txt taskset -c 2 \
    java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar MakeSegmentation -tensor \
    out/with-images/tensor-java/model/model_8_999.txt out/with-images/tensor-java/binary out/with-images/tensor-java/segmentation > out/with-images/tensor-java/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o out/no-images/tensor-java/time_binarize.txt taskset -c 2 \
    java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam input/cellmarkfiletable.txt out/no-images/tensor-java/binary > out/no-images/tensor-java/binarize.log 2>&1
/usr/bin/time -f %e -o out/no-images/tensor-java/time_learnmodel.txt taskset -c 2 \
    java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar LearnModel -tensor -noimage -init random -nobed -noautoopen \
    out/no-images/tensor-java/binary out/no-images/tensor-java/model 8 hg19 > out/no-images/tensor-java/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/no-images/tensor-java/time_segmentation.txt taskset -c 2 \
    java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar MakeSegmentation -tensor \
    out/no-images/tensor-java/model/model_8_999.txt out/no-images/tensor-java/binary out/no-images/tensor-java/segmentation > out/no-images/tensor-java/segmentation.log 2>&1


# tensor-java-p4: the Java ChromHMM with the tensor forward-backward, training on 4 threads (-p 4).
echo "--- tensor-java-p4"
mkdir -p out/with-images/tensor-java-p4 out/no-images/tensor-java-p4
#   with the images
/usr/bin/time -f %e -o out/with-images/tensor-java-p4/time_binarize.txt taskset -c 2 \
    java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam input/cellmarkfiletable.txt out/with-images/tensor-java-p4/binary > out/with-images/tensor-java-p4/binarize.log 2>&1
/usr/bin/time -f %e -o out/with-images/tensor-java-p4/time_learnmodel.txt taskset -c 0-3 \
    java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar LearnModel -tensor -p 4 -init random -nobed -noautoopen \
    out/with-images/tensor-java-p4/binary out/with-images/tensor-java-p4/model 8 hg19 > out/with-images/tensor-java-p4/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/with-images/tensor-java-p4/time_segmentation.txt taskset -c 2 \
    java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar MakeSegmentation -tensor \
    out/with-images/tensor-java-p4/model/model_8_999.txt out/with-images/tensor-java-p4/binary out/with-images/tensor-java-p4/segmentation > out/with-images/tensor-java-p4/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o out/no-images/tensor-java-p4/time_binarize.txt taskset -c 2 \
    java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam input/cellmarkfiletable.txt out/no-images/tensor-java-p4/binary > out/no-images/tensor-java-p4/binarize.log 2>&1
/usr/bin/time -f %e -o out/no-images/tensor-java-p4/time_learnmodel.txt taskset -c 0-3 \
    java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar LearnModel -tensor -noimage -p 4 -init random -nobed -noautoopen \
    out/no-images/tensor-java-p4/binary out/no-images/tensor-java-p4/model 8 hg19 > out/no-images/tensor-java-p4/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/no-images/tensor-java-p4/time_segmentation.txt taskset -c 2 \
    java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar MakeSegmentation -tensor \
    out/no-images/tensor-java-p4/model/model_8_999.txt out/no-images/tensor-java-p4/binary out/no-images/tensor-java-p4/segmentation > out/no-images/tensor-java-p4/segmentation.log 2>&1


# 2p-tensor-java: the Java ChromHMM with the tensor forward-backward, forward and backward pass on two threads
# (implementations/2p-tensor-java/, option -tensor). Training and segmentation on 2 cores.
echo "--- 2p-tensor-java"
mkdir -p out/with-images/2p-tensor-java out/no-images/2p-tensor-java
#   with the images
/usr/bin/time -f %e -o out/with-images/2p-tensor-java/time_binarize.txt taskset -c 2 \
    java -Xmx8000M -jar implementations/2p-tensor-java/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam input/cellmarkfiletable.txt out/with-images/2p-tensor-java/binary > out/with-images/2p-tensor-java/binarize.log 2>&1
/usr/bin/time -f %e -o out/with-images/2p-tensor-java/time_learnmodel.txt taskset -c 2,3 \
    java -Xmx8000M -jar implementations/2p-tensor-java/ChromHMM.jar LearnModel -tensor -init random -nobed -noautoopen \
    out/with-images/2p-tensor-java/binary out/with-images/2p-tensor-java/model 8 hg19 > out/with-images/2p-tensor-java/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/with-images/2p-tensor-java/time_segmentation.txt taskset -c 2,3 \
    java -Xmx8000M -jar implementations/2p-tensor-java/ChromHMM.jar MakeSegmentation -tensor \
    out/with-images/2p-tensor-java/model/model_8_999.txt out/with-images/2p-tensor-java/binary out/with-images/2p-tensor-java/segmentation > out/with-images/2p-tensor-java/segmentation.log 2>&1
#   without the images (-noimage)
/usr/bin/time -f %e -o out/no-images/2p-tensor-java/time_binarize.txt taskset -c 2 \
    java -Xmx8000M -jar implementations/2p-tensor-java/ChromHMM.jar BinarizeBam \
    input/hg19.txt input/bam input/cellmarkfiletable.txt out/no-images/2p-tensor-java/binary > out/no-images/2p-tensor-java/binarize.log 2>&1
/usr/bin/time -f %e -o out/no-images/2p-tensor-java/time_learnmodel.txt taskset -c 2,3 \
    java -Xmx8000M -jar implementations/2p-tensor-java/ChromHMM.jar LearnModel -tensor -noimage -init random -nobed -noautoopen \
    out/no-images/2p-tensor-java/binary out/no-images/2p-tensor-java/model 8 hg19 > out/no-images/2p-tensor-java/learnmodel.log 2>&1
/usr/bin/time -f %e -o out/no-images/2p-tensor-java/time_segmentation.txt taskset -c 2,3 \
    java -Xmx8000M -jar implementations/2p-tensor-java/ChromHMM.jar MakeSegmentation -tensor \
    out/no-images/2p-tensor-java/model/model_8_999.txt out/no-images/2p-tensor-java/binary out/no-images/2p-tensor-java/segmentation > out/no-images/2p-tensor-java/segmentation.log 2>&1
