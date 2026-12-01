#!/usr/bin/env bash
# Builds implementations/tensor-java/ChromHMM.jar: the Java ChromHMM 1.28 of chromhmm/ChromHMM.jar with the tensor
# forward-backward, switched on by the option -tensor of LearnModel and MakeSegmentation.
# Only two classes differ from the original: ChromHMM.java (the -tensor switch at the three forward-backward sites)
# and TensorForwardBackward.java (the tensor kernels). They are compiled against the original jar, which holds the
# other ChromHMM classes and the libraries.
#
# Run from the repository root:   implementations/tensor-java/build.sh
set -e

# compile the two classes
rm -rf implementations/tensor-java/classes
mkdir -p implementations/tensor-java/classes
javac -nowarn -encoding UTF-8 --release 17 -cp chromhmm/ChromHMM.jar -d implementations/tensor-java/classes \
    implementations/tensor-java/edu/mit/compbio/ChromHMM/ChromHMM.java implementations/tensor-java/edu/mit/compbio/ChromHMM/TensorForwardBackward.java

# the original jar with the new classes in place of the old ones
cp chromhmm/ChromHMM.jar implementations/tensor-java/ChromHMM.jar
jar uf implementations/tensor-java/ChromHMM.jar -C implementations/tensor-java/classes .
rm -rf implementations/tensor-java/classes
