#!/usr/bin/env bash
# ChromHMM pipeline: BAM -> binarization -> training (random init, no segmentation) -> segmentation.
# Every step runs twice: the Java ChromHMM and its Python port (baseline/ChromHMM.py).
#
# Run from the repository root:   baseline/run_chromhmm.sh
# Input BAMs are read from data_bam/. Java writes to chromhmm_run/, Python to chromhmm_run_py/.
set -e

# 1. Load the BAMs.
#    BinarizeBam reads the BAMs from data_bam/, and a table (cell, mark, BAM file) tells it
#    which histone mark each BAM holds. All four BAMs are H3K4me3 (one per chromosome), so
#    they share cell1/mark1 and ChromHMM pools their reads into one track.
#    The same table is used by Java and Python.
mkdir -p chromhmm_run
printf 'cell1\tmark1\t%s\n' \
    H1hesc_H3K4me3_chr19.bam \
    H1hesc_H3K4me3_chr21.bam \
    H1hesc_H3K4me3_chr22.bam \
    H1hesc_H3K4me3_chrY.bam \
    > chromhmm_run/cellmarkfiletable.txt

# 2. Binarization.
#    Reads are counted in 200 bp bins; a bin is 1 if its count passes a Poisson threshold
#    (p = 1e-4, mean = average reads per bin), else 0.
#    Output: binary/cell1_chrN_binary.txt, one per chromosome that has reads.
echo "--- Java"
java -Xmx8000M -jar baseline/chromhmm/ChromHMM.jar BinarizeBam \
    baseline/chromhmm/CHROMSIZES/hg38.txt data_bam chromhmm_run/cellmarkfiletable.txt \
    chromhmm_run/binary
echo "--- Python"
python3 baseline/ChromHMM.py BinarizeBam \
    baseline/chromhmm/CHROMSIZES/hg38.txt data_bam chromhmm_run/cellmarkfiletable.txt \
    chromhmm_run_py/binary

# 3. Training only (EM).
#    -init random  start from random parameters (seed 999)
#    -nobed        skip the segmentation at the end of training
#    -noautoopen   do not open the HTML report in a browser
#    8 states, assembly hg38. Output: model/model_8_999.txt (initial, transition and
#    emission probabilities). The Python port always runs with these three options.
echo "--- Java"
java -Xmx8000M -jar baseline/chromhmm/ChromHMM.jar LearnModel -init random -nobed -noautoopen \
    chromhmm_run/binary chromhmm_run/model 8 hg38
echo "--- Python"
python3 baseline/ChromHMM.py --numba-jit=no LearnModel \
    chromhmm_run_py/binary chromhmm_run_py/model 8

# 4. Segmentation with the saved model.
#    Loads model_8_999.txt and gives every bin its most probable state.
#    Output: segmentation/cell1_8_segments.bed
echo "--- Java"
java -Xmx8000M -jar baseline/chromhmm/ChromHMM.jar MakeSegmentation \
    chromhmm_run/model/model_8_999.txt chromhmm_run/binary chromhmm_run/segmentation
echo "--- Python"
python3 baseline/ChromHMM.py --numba-jit=no MakeSegmentation \
    chromhmm_run_py/model/model_8_999.txt chromhmm_run_py/binary chromhmm_run_py/segmentation
