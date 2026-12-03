#!/usr/bin/env bash
# Builds implementations/2p-tensor-java/ChromHMM.jar: the Java ChromHMM with the tensor forward-backward of
# tensor-java, but with the forward and the backward pass on two threads (option -tensor, as in tensor-java).
# Only the kernel differs from tensor-java: ChromHMM.java is tensor-java's, unchanged, compiled with this folder's
# TensorForwardBackward.java against the original jar, which holds the other ChromHMM classes and the libraries.
#
# Run from the repository root:   implementations/2p-tensor-java/build.sh
set -e

# compile the two classes: tensor-java's ChromHMM.java and this folder's kernel
rm -rf implementations/2p-tensor-java/classes
mkdir -p implementations/2p-tensor-java/classes
javac -nowarn -encoding UTF-8 --release 17 -cp chromhmm/ChromHMM.jar -d implementations/2p-tensor-java/classes \
    implementations/tensor-java/edu/mit/compbio/ChromHMM/ChromHMM.java implementations/2p-tensor-java/edu/mit/compbio/ChromHMM/TensorForwardBackward.java

# the original jar with the new classes in place of the old ones
cp chromhmm/ChromHMM.jar implementations/2p-tensor-java/ChromHMM.jar
jar uf implementations/2p-tensor-java/ChromHMM.jar -C implementations/2p-tensor-java/classes .
rm -rf implementations/2p-tensor-java/classes
