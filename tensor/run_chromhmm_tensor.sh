#!/usr/bin/env bash
# Steps 3 and 4 of baseline/run_chromhmm.sh with the tensor ChromHMM (tensor/ChromHMM.py).
# Every step runs twice: the tensor forward-backward as NumPy operations, and as loops compiled with numba.
#
# Run from the repository root, after baseline/run_chromhmm.sh: the binary files are the Python port's
# (chromhmm_run_py/binary). NumPy writes to chromhmm_run_tensor/, numba to chromhmm_run_tensor_numba/.
set -e

# 3. Training only (EM): random init (seed 999), 8 states, same settings as the port.
#    Output: model/model_8_999.txt and the emission and transition tables and images.
echo "--- NumPy"
python3 tensor/ChromHMM.py --numba-jit=no LearnModel chromhmm_run_py/binary chromhmm_run_tensor/model 8
echo "--- numba"
python3 tensor/ChromHMM.py --numba-jit=yes LearnModel chromhmm_run_py/binary chromhmm_run_tensor_numba/model 8

# 4. Segmentation with the saved model.
#    Output: segmentation/cell1_8_segments.bed
echo "--- NumPy"
python3 tensor/ChromHMM.py --numba-jit=no MakeSegmentation \
    chromhmm_run_tensor/model/model_8_999.txt chromhmm_run_py/binary chromhmm_run_tensor/segmentation
echo "--- numba"
python3 tensor/ChromHMM.py --numba-jit=yes MakeSegmentation \
    chromhmm_run_tensor_numba/model/model_8_999.txt chromhmm_run_py/binary chromhmm_run_tensor_numba/segmentation
