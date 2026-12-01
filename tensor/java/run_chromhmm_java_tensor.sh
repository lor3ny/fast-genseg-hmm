#!/usr/bin/env bash
# Steps 3 and 4 with the Java ChromHMM and its tensor forward-backward (tensor/java/ChromHMM.jar, option -tensor):
# training with the default incremental EM and with -p 4 (standard Baum-Welch, one chromosome per thread), then
# segmentation with each model. The models equal those of the Python tensor version (tensor/ChromHMM.py) to the
# last digit, and the segmentations equal Java's (chromhmm_run/ and chromhmm_run_mc/).
#
# Run from the repository root, after baseline/run_chromhmm.sh and tensor/java/build.sh. Writes the default EM to
# chromhmm_run_java_tensor/ and -p 4 to chromhmm_run_java_tensor_mc/.
set -e

# 3. Training only (EM): random init (seed 999), 8 states, as baseline/run_chromhmm.sh.
#    Output: model/model_8_999.txt and the emission and transition tables and images.
echo "--- default EM"
java -Xmx8000M -jar tensor/java/ChromHMM.jar LearnModel -tensor -init random -nobed -noautoopen \
    chromhmm_run/binary chromhmm_run_java_tensor/model 8 hg38
echo "--- -p 4"
java -Xmx8000M -jar tensor/java/ChromHMM.jar LearnModel -tensor -p 4 -init random -nobed -noautoopen \
    chromhmm_run/binary chromhmm_run_java_tensor_mc/model 8 hg38

# 4. Segmentation with the saved model.
#    Output: segmentation/cell1_8_segments.bed
echo "--- default EM"
java -Xmx8000M -jar tensor/java/ChromHMM.jar MakeSegmentation -tensor \
    chromhmm_run_java_tensor/model/model_8_999.txt chromhmm_run/binary chromhmm_run_java_tensor/segmentation
echo "--- -p 4"
java -Xmx8000M -jar tensor/java/ChromHMM.jar MakeSegmentation -tensor \
    chromhmm_run_java_tensor_mc/model/model_8_999.txt chromhmm_run/binary chromhmm_run_java_tensor_mc/segmentation
