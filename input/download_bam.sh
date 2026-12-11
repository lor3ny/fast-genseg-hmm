#!/bin/bash
# Downloads the multi-mark input: 9 marks of H1-hESC from ENCODE Broad Histone (hg19, single-end, replicate 1, the
# marks of Ernst et al. 2011), splits each BAM into one file per chromosome (input/bam/H1hesc_<mark>_chr<N>.bam) and
# writes its table, input/cellmarkfiletable_9marks.txt, with one row per mark and chromosome (the input "9marks" of
# run_pipeline.sh). Run from the repository root.
# Needs curl and samtools. About 5 GB downloaded, removed after the split. Stops at the first error (a bad md5 sum).
set -e

# 1. Download the BAM files and their indexes into input/encode/
mkdir -p input/encode input/bam
for mark in Ctcf H3k27me3 H3k36me3 H4k20me1 H3k4me1 H3k4me2 H3k4me3 H3k27ac H3k9ac; do
    curl -sS -C - --output-dir input/encode -O https://hgdownload.soe.ucsc.edu/goldenPath/hg19/encodeDCC/wgEncodeBroadHistone/wgEncodeBroadHistoneH1hesc${mark}StdAlnRep1.bam
    curl -sS -C - --output-dir input/encode -O https://hgdownload.soe.ucsc.edu/goldenPath/hg19/encodeDCC/wgEncodeBroadHistone/wgEncodeBroadHistoneH1hesc${mark}StdAlnRep1.bam.bai
done

# 2. Check the downloads against ENCODE's md5 sums
cd input/encode
md5sum -c - <<EOF
16fe2d5dbea1b6c98eda3faeeee23827  wgEncodeBroadHistoneH1hescCtcfStdAlnRep1.bam
300f3a35bf615a5aed103c3ff513d457  wgEncodeBroadHistoneH1hescH3k27me3StdAlnRep1.bam
6bd00d47cfe1f0a2d649c9ecdcbaa19a  wgEncodeBroadHistoneH1hescH3k36me3StdAlnRep1.bam
871c05eb7e8600c249551076337f4fa4  wgEncodeBroadHistoneH1hescH4k20me1StdAlnRep1.bam
312d1cb89623c397501524d0b645eaa3  wgEncodeBroadHistoneH1hescH3k4me1StdAlnRep1.bam
6fa8a05a6a8d2c95f29cbd967cee8ca7  wgEncodeBroadHistoneH1hescH3k4me2StdAlnRep1.bam
3ec7b74d15dd630378dd12bf904b0ae2  wgEncodeBroadHistoneH1hescH3k4me3StdAlnRep1.bam
5d3aec9ad329b40eeaf5f8215a8f61cf  wgEncodeBroadHistoneH1hescH3k27acStdAlnRep1.bam
7da88eefb54b5bcf831afc104c2e692a  wgEncodeBroadHistoneH1hescH3k9acStdAlnRep1.bam
EOF
cd ../..

# 3. Split every BAM by chromosome (ENCODE's mark names -> ChromHMM's: Ctcf -> CTCF, H3k27me3 -> H3K27me3, ...)
for mark in Ctcf H3k27me3 H3k36me3 H4k20me1 H3k4me1 H3k4me2 H3k4me3 H3k27ac H3k9ac; do
    for chromosome in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 X Y; do
        samtools view -b -o input/bam/H1hesc_$(echo $mark | tr a-z A-Z | sed 's/ME/me/;s/AC/ac/')_chr$chromosome.bam \
            input/encode/wgEncodeBroadHistoneH1hesc${mark}StdAlnRep1.bam chr$chromosome
    done
done

# 4. The cell-mark table: cell, mark, file, ordered by chromosome then mark
for chromosome in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 X Y; do
    for mark in CTCF H3K27me3 H3K36me3 H4K20me1 H3K4me1 H3K4me2 H3K4me3 H3K27ac H3K9ac; do
        printf 'H1-hESC\t%s\tH1hesc_%s_chr%s.bam\n' $mark $mark $chromosome
    done
done > input/cellmarkfiletable_9marks.txt

# 5. Remove the full-genome downloads
rm -r input/encode
