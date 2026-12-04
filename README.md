# fast-genseg-hmm

Faster training and segmentation for ChromHMM, using the tensor formulation of the SC26 tensor Viterbi for HSMMs.
ChromHMM is a plain HMM, so the Brick's duration axis becomes the position inside a run of identical bins: each run
is handled with precomputed matrix powers instead of one bin at a time. Every tensor version gives Java's model to
rounding and the same segmentation.

## Layout

```
chromhmm/                  original Java ChromHMM 1.28 (the reference)
implementations/
  port/                    ChromHMM in Python, a line-by-line port of the Java code
  tensor/                  tensor version in Python: NumPy, or compiled with numba (--numba-jit); tests
  tensor-java/             tensor version inside the Java ChromHMM (option -tensor); build.sh
  2p-tensor-java/          tensor-java's kernel with forward and backward on two threads (option -tensor); build.sh
input/                     the input of every version: bam/, cellmarkfiletable.txt, hg19.txt
run_pipeline.sh            runs the pipeline with every version, one section each, with and without images
plot_pipeline.py           end-to-end plot of the last run, 1, 2 or 4 threads x with or without images: out/end_to_end.png
out/with-images/<version>/ results with ChromHMM's per-iteration images: binary/, model/, segmentation/, logs, times
out/no-images/<version>/   the same run with -noimage
benchmarks/                scaling benchmarks (threads, chromosomes, states) and E-step timings
```

## Versions

| Version | Implementation |
| --- | --- |
| `java`, `java-p4` | original Java ChromHMM; `-p 4` trains on 4 threads |
| `port-python`, `port-numba` | Python port, as plain Python (about 3 h, off by default) or compiled with numba |
| `tensor-numpy`, `tensor-numba`, `tensor-numba-p4` | tensor version in Python |
| `tensor-java`, `tensor-java-p4` | tensor version in Java |
| `2p-tensor-java` | tensor version in Java, forward and backward pass on 2 threads, then the runs split between them |

`-p 4` switches ChromHMM from its default incremental EM to standard Baum-Welch with one chromosome per thread, as Java does.
`2p-tensor-java` keeps the default incremental EM and uses 2 threads inside each chromosome.

## Run

Needs Java with a JDK 17+ compiler, and Python 3 with NumPy, numba and matplotlib (pytest for the tests).

```bash
./run_pipeline.sh                    # comment out a section to skip a version
python3 plot_pipeline.py             # times and speedups over the original, with and without images;
                                     # also checks each segmentation against Java's
python3 -m pytest implementations/tensor/test_ChromHMM.py
```

## Input

ENCODE H3K4me3 ChIP-seq of H1-hESC (Broad Histone, replicate 1), one BAM per chromosome, cut from the same hg19
alignment: the whole genome, chr1-22, chrX, chrY (about 15.5 M bins of 200 bp). Everything uses hg19, the assembly
the reads are aligned to: the chromosome sizes (input/hg19.txt, from chromhmm/CHROMSIZES) and ChromHMM's annotations.
