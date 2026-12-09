#!/usr/bin/env bash
# Builds implementations/tensor-java/ChromHMM.jar: the Java ChromHMM 1.28 of chromhmm/ChromHMM.jar with the tensor
# forward-backward, switched on by the option -tensor of LearnModel and MakeSegmentation.
# Only two classes differ from the original: ChromHMM.java (the -tensor switch at the three forward-backward sites)
# and TensorForwardBackward.java (the tensor kernels). They are compiled against the original jar, which holds the
# other ChromHMM classes and the libraries.
# Several builds can run at the same time (benchmark jobs on the nodes of a cluster, sharing this folder): each one
# compiles into a temporary folder of its own and writes the jar under another name, renamed ChromHMM.jar at the
# end, so that a run already using ChromHMM.jar keeps reading the old file.
#
# Run from the repository root:   implementations/tensor-java/build.sh
set -e

# compile the two classes, in a temporary folder of this build
classes=$(mktemp -d)
javac -nowarn -encoding UTF-8 --release 17 -cp chromhmm/ChromHMM.jar -d $classes \
    implementations/tensor-java/edu/mit/compbio/ChromHMM/ChromHMM.java implementations/tensor-java/edu/mit/compbio/ChromHMM/TensorForwardBackward.java

# the original jar with the new classes in place of the old ones, written as ChromHMM.jar.<host>.<process> and then
# renamed
cp chromhmm/ChromHMM.jar implementations/tensor-java/ChromHMM.jar.$HOSTNAME.$$
jar uf implementations/tensor-java/ChromHMM.jar.$HOSTNAME.$$ -C $classes .
mv implementations/tensor-java/ChromHMM.jar.$HOSTNAME.$$ implementations/tensor-java/ChromHMM.jar
rm -rf $classes
