#!/usr/bin/env bash
# Steps 3 and 4 with multicore training (-p 4), for the Java ChromHMM and the tensor ChromHMM (numba).
# -p switches both from the default incremental EM to standard Baum-Welch, with one chromosome per thread:
# 4 chromosomes here, so 4 threads. The two models agree up to rounding and the segmentations are identical.
#
# Run from the repository root, after baseline/run_chromhmm.sh: Java reads chromhmm_run/binary, the tensor
# version chromhmm_run_py/binary (the two are identical). Java writes to chromhmm_run_mc/, tensor to
# chromhmm_run_tensor_mc/.
set -e

# 3. Training only (EM), standard Baum-Welch on 4 threads: random init (seed 999), 8 states.
#    Output: model/model_8_999.txt and the emission and transition tables and images.
echo "--- Java"
java -Xmx8000M -jar baseline/chromhmm/ChromHMM.jar LearnModel -p 4 -init random -nobed -noautoopen \
    chromhmm_run/binary chromhmm_run_mc/model 8 hg38
echo "--- tensor"
python3 tensor/ChromHMM.py LearnModel -p 4 chromhmm_run_py/binary chromhmm_run_tensor_mc/model 8

# 4. Segmentation with the saved model (one thread: MakeSegmentation has no -p).
#    Output: segmentation/cell1_8_segments.bed
echo "--- Java"
java -Xmx8000M -jar baseline/chromhmm/ChromHMM.jar MakeSegmentation \
    chromhmm_run_mc/model/model_8_999.txt chromhmm_run/binary chromhmm_run_mc/segmentation
echo "--- tensor"
python3 tensor/ChromHMM.py MakeSegmentation \
    chromhmm_run_tensor_mc/model/model_8_999.txt chromhmm_run_py/binary chromhmm_run_tensor_mc/segmentation
