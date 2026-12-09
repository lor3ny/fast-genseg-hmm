#!/usr/bin/env bash
# Builds implementations/2p-tensor-java/ChromHMM.jar: the Java ChromHMM with the tensor forward-backward of
# tensor-java, but with the forward and the backward pass on two threads (option -tensor, as in tensor-java).
# Only the kernel differs from tensor-java: ChromHMM.java is tensor-java's, unchanged, compiled with this folder's
# TensorForwardBackward.java against the original jar, which holds the other ChromHMM classes and the libraries.
# Several builds can run at the same time (benchmark jobs on the nodes of a cluster, sharing this folder): each one
# compiles into a temporary folder of its own and writes the jar under another name, renamed ChromHMM.jar at the
# end, so that a run already using ChromHMM.jar keeps reading the old file.
#
# Run from the repository root:   implementations/2p-tensor-java/build.sh
set -e

# compile the two classes: tensor-java's ChromHMM.java and this folder's kernel, in a temporary folder of this build
classes=$(mktemp -d)
javac -nowarn -encoding UTF-8 --release 17 -cp chromhmm/ChromHMM.jar -d $classes \
    implementations/tensor-java/edu/mit/compbio/ChromHMM/ChromHMM.java implementations/2p-tensor-java/edu/mit/compbio/ChromHMM/TensorForwardBackward.java

# the original jar with the new classes in place of the old ones, written as ChromHMM.jar.<host>.<process> and then
# renamed
cp chromhmm/ChromHMM.jar implementations/2p-tensor-java/ChromHMM.jar.$HOSTNAME.$$
jar uf implementations/2p-tensor-java/ChromHMM.jar.$HOSTNAME.$$ -C $classes .
mv implementations/2p-tensor-java/ChromHMM.jar.$HOSTNAME.$$ implementations/2p-tensor-java/ChromHMM.jar
rm -rf $classes
