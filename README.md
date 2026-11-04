# EpiSegMix baseline: the K562 example, pilot-region training, and scaling

Notes on the example shipped with the EpiSegMix baseline in `baseline/episegmix/`
(upstream: <https://gitlab.com/rahmannlab/episegmix>). All paths below are relative to `baseline/episegmix/`.
The data checks and ENCODE portal counts are as of 2026-10-02.

**The example run** referred to below trains on the ENCODE pilot regions (the default when the model YAML has no `chr:` key) and decodes the same bins:

```bash
M=models/8N_K562_1_DISTFIT.yaml
python src/get_counts.py -d $M -c run/train.txt -m run/train_meth.txt -r run/regions.txt
python src/init_HMM.py -d run/train.txt -e run/train_meth.txt -m $M -j run/init.json
./HMM/build/HMMChromSeg -t -m run/init.json -c run/train.txt -x run/train_meth.txt \
    -r run/regions.txt -i 200 -e 1 -p 4 \
    -o run/final_model.json -v run/viterbi.txt -d run/posterior.txt
```

## Summary

1. **The genome is the full genome.** `data/counts_K562_1.txt` covers all of hg38.
2. **Training on ~1% is the field's standard practice, and on this data it's a good approximation.** The example run trains on 1.2% of the genome.
3. **There are clear cases where whole-genome training matters, and much larger workloads are available.** Both are below.

## 1. Is the genome full?

It's the complete human reference genome (hg38), chromosomes 1–22, X and Y:
- 15,441,313 bins of 200 bp, which is 3.088 Gb.
- Every chromosome runs to within 200 bp of its hg38 length (chr1 ends at 248,956,400; hg38 chr1 is 248,956,422 bp), with no gaps.
- The follow-up paper by the same group reports a count matrix of exactly 15,441,313 bins, the same grid as this file.

What's left out: the mitochondrial genome, unplaced and alternative contigs, and the first 200 bp of each chromosome.

Some areas are nearly empty:
- chrY is 99.5% empty, because K562 comes from a female patient.
- chr9, 13–15, 21 and 22 are 28–42% empty, because they include centromeres and unsequenced chromosome arms that no read can map to.

The other two files in `data/` (the methylation inputs) are also whole-genome, on the same grid.

## 2. Why train on ~1%, and why it's acceptable

**What the "1%" is.** In 2007, ENCODE's pilot project picked 44 regions totaling about 30 Mb:
- about 15 Mb in 14 well-studied, gene-rich loci, chosen by hand;
- about 15 Mb in 30 regions picked at random but balanced by gene density and conservation, so they'd represent the rest of the genome.

The hg38 version in the repo (`src/encode_pilot_regions/hg38.bed`) has 45 regions (36 Mb). The 30 random ones are 500 kb each.

**It's the field's standard.**
- The EpiSegMix paper: *"we estimate parameters on the ENCODE pilot regions which contain a good representation of the whole genome and are thus commonly used to fit the model… The segmentation is performed genome-wide."* It also trained Segway, a competing tool, on the same regions.
- Segway's original paper trained on 1% of the genome, also on K562.

**Why it works.**
- **The model is small.** It has about 190 parameters: 64 for transitions and starting states, and about 16 per state for the distributions. The training set has 181,663 bins × 6 marks ≈ 1.1M observations. Once every state appears often enough, more bins barely change the estimates.
- **It's much cheaper.** Each training iteration costs time proportional to the number of bins, so the pilot set is about 85× cheaper. The Segway 2.0 paper puts whole-genome training at "∼100 times slower".

**Measured on this data** (pilot training set vs. whole genome, chrY excluded):

| Mark | Mean (pilot / genome) | Zero bins % | 99th percentile | Max |
|---|---|---|---|---|
| H3K27me3 | 0.589 / 0.564 | 64.9 / 64.3 | 4 / 4 | **13 / 224** |
| H3K9me3 | 0.792 / 0.850 | 55.9 / 51.7 | 5 / 5 | **22 / 317** |
| H3K36me3 | 0.607 / 0.546 | 69.2 / 69.8 | 6 / 6 | 34 / 93 |
| H3K4me3 | 1.914 / 1.754 | 41.8 / 37.5 | 17 / 9 | 247 / 367 |
| H3K4me1 | 0.614 / 0.516 | 75.5 / 77.6 | 9 / 8 | 46 / 126 |
| H3K27ac | 0.790 / 0.644 | 73.0 / 74.8 | 12 / 8 | 283 / 378 |

- **Typical values match closely.**
- **There's a mild bias toward active chromatin:** H3K27ac is 23% higher on average and H3K4me1 19% higher, while H3K9me3 heterochromatin is under-represented. That fits the hand-picked gene-rich loci.
- **The extreme high counts never appear in training.** Genome-wide maxima are 3–17× higher than anything the model sees.

## 3. When to train on the whole genome (or sample from all of it)

1. **States that are rare or confined to certain places.** chr3, chr17 and chrY have no pilot region at all, and chr19 has one. Chr19 holds the H3K9me3/H3K36me3 "ZNF gene" chromatin. A state covering under 1% of the genome may appear in only a handful of training segments.
2. **Duration modeling, which is EpiSegMix's main feature.**
   - Broad domains such as lamina-associated domains span 0.1–10 Mb (median 553 kb).
   - The random pilot regions are only 500 kb, so the model can't learn lengths longer than the window it sees.
   - In the example run, the 45 regions are also joined into one sequence (`run/regions.txt` contains only `0`), which adds artificial boundaries between them.
   - Training on whole chromosomes fixes both problems.
3. **Abnormal genomes such as K562 and other cancers.** K562 is near-triploid, with many structural changes and several distinct copy-number levels. Amplified regions produce counts the training set never contains, which is where those maxima come from.
4. **Heavy-tailed distributions.** The Sichel and BNB tail parameters are set by rare high-count bins, and those are exactly the bins the pilot set lacks.
5. **Many states or many marks.** Transition parameters grow with states². The 100-state "full-stack" ChromHMM model didn't use the pilot regions. It picked 300 random 1-Mb segments in each iteration (about 10% of the genome).
6. **Other species.** Pilot regions exist only for human (hg19/hg38).
7. **Many samples to compare.** The 2025 EpiSegMixMeth preprint fitted 154 separate per-sample models on a genome-wide matrix, and no mention of pilot regions was found in it. The accessible text doesn't explicitly state the training regions, though.

**Middle ground: a different random subset each iteration.**
- Segway 2.0 trains on a different random 1% of the genome each iteration. Training on a fixed region overfitted, while random sampling reached a higher likelihood on held-out data.
- EpiSegMix's command line has no sampling option. The closest substitute is `chr: [list of chromosomes]` in the model YAML (or `chr: all` for the whole genome).

## 4. Larger workloads

Two rough rules for this code:
- **Time.** One training iteration does about bins × states² log-space additions in forward-backward. The distribution updates (Minuit2 optimizations, with Bessel functions for Sichel) also scan every bin.
- **Memory.** Training keeps four bins × states tables of 8-byte numbers in RAM (`logAlpha`, `logBeta`, `logGamma`, `logEmission` in `HMM/HMM.cpp`), which comes to 32 × bins × states bytes.

| Scenario | Bins | States | Forward-backward work vs. the example run | Training RAM |
|---|---|---|---|---|
| Example run (pilot regions) | 0.18M | 8 | 1× | 47 MB |
| Whole genome, same model | 15.4M | 8 | 85× | 4.0 GB |
| Whole genome, 18 states (Roadmap-style) | 15.4M | 18 | ~430× | 8.9 GB |
| 25-bp bins, whole genome | 123.5M | 8 | ~680× | 32 GB |
| 6 ENCODE cell lines from the paper, joined end to end | 92.6M | 8 | ~510× | 24 GB |
| 154 IHEC epigenomes, joined end to end | 2.38B | 10 | ~20,000× | **~760 GB** |
| Full-stack scale (1,032 tracks, 100 states) | 15.4M | 100 | ~13,000× (emission work ~180,000×) | 49 GB, plus 64 GB of input |

Where to get the data:
- **More marks for the same cell.** The ENCODE portal lists 19 released K562 histone ChIP-seq experiments covering 12 marks, plus 776 transcription-factor ChIP-seq experiments. Download the BAM files and build counts with `get_counts/counts.sh -g hg38 -b 200`. Using `-b 50` or `-b 25` instead gives finer bins.
- **More cell types.** The paper's other cell lines are HepG2, GM12878, IMR90, H1 and SJCRH30 (accessions in its Supplementary S9). If several files are listed under `data:` in the model YAML, `get_counts.py` joins them, and `chr: all` gives one region per chromosome per sample.
- **IHEC EpiATLAS.** 4,867 harmonized ChIP-seq datasets of exactly the same 6 marks, on hg38, with 337 complete epigenomes. This is the most direct way to scale up.
- **Extreme scale.** The full-stack model (1,032 datasets, 127 epigenomes, 100 states) and EpiMap (about 10,000 maps across 833 biosamples).

## 5. Implications for the fast-genseg-hmm baseline

- **Forward-backward runs in parallel only across independent regions.** The pilot-region example run has a single region, so forward and backward each run on one thread. Only the emission, E-step and M-step loops use `-p 4`.
- **Whole-genome per-chromosome regions help, but only up to about 12×.** That gives 24 regions, but chr1 alone holds 8% of the bins, which caps the speed-up from region parallelism.
- **The joined-epigenome rows won't fit in memory as written.** This code keeps every table in RAM, so those runs need streaming or sampling. That's the gap a faster implementation could fill.

## Sources

- [EpiSegMix paper (Bioinformatics 2024, PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11026141/)
- [Segway 2012, Nature Methods](https://courses.cs.duke.edu/spring13/cps262/pdf/hoffman.2012.pdf)
- [Segway 2.0: minibatch training](https://pmc.ncbi.nlm.nih.gov/articles/PMC5860603/)
- [ENCODE pilot project, Nature 2007](https://www.nature.com/articles/nature05874)
- [Full-stack ChromHMM model (Vu & Ernst 2022)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8734071/)
- [EpiSegMixMeth preprint (bioRxiv 2025)](https://www.biorxiv.org/content/10.1101/2025.07.25.666820.full)
- [nf-core/epigenomesegmentation](https://github.com/nf-core/epigenomesegmentation)
- [IHEC EpiATLAS](https://ihec-epigenomes.org/epiatlas)
- [IHEC chromatin state map of 1,698 epigenomes](https://pmc.ncbi.nlm.nih.gov/articles/PMC13520368/)
- [K562 whole-genome analysis (Zhou 2019, Genome Research)](https://genome.cshlp.org/content/29/3/472.full)
- [Lamina-associated domains (Guelen 2008)](https://www.nature.com/articles/nature06947)
- [EpiMap overview](https://www.nature.com/articles/s41392-021-00620-5)
- [ENCODE portal (K562 experiments)](https://www.encodeproject.org/search/?type=Experiment&biosample_ontology.term_name=K562)
