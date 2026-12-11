#!/bin/bash
# Hardware-counter profile of the CPU versions of run_pipeline.sh with LIKWID. Every step of every version runs once
# per performance group under likwid-perfctr, which counts on every hardware thread of the machine from the start to
# the end of the step (no pinning, as in run_pipeline.sh). The commands are those of run_pipeline.sh, without images.
# Binarization is the same ChromHMM code in every version: it is profiled once, and every version trains on its output.
#
#   ./profile_likwid.sh <cpu name> <threads> <input> <chromosomes>  (as ./run_pipeline.sh cpu ...)
#   python3 summarize_likwid.py out/likwid_<cpu name>_<input>_<date>_<time>
#
# e.g. ./profile_likwid.sh ryzen_ai_9_hx_370 24 9marks full writes out/likwid_ryzen_ai_9_hx_370_9marks_<date>_<time>/ with
# machine.txt, cellmarkfiletable.txt, binary/ and, per version, <step>_<group>.csv (the counts, read by
# summarize_likwid.py), <step>_<group>.log (the output of the step), model/ and segmentation/.
#
# The groups (likwid-perfctr -a lists those of a CPU), each one more run of the whole pipeline (full genome on the
# laptop: about 20 minutes per group):
#   FLOPS_DP   double-precision FLOPs, scalar and packed (vectorised), with the instructions and the cycles
#   MEM        bytes read from and written to main memory, counted at the memory controllers
#   ENERGY     joules of the whole package (RAPL)
#
# Before a run (both settings last until the next reboot):
#   sudo sysctl kernel.nmi_watchdog=0    the NMI watchdog holds one of the six core counters, and FLOPS_DP needs all six
#                                        (the script stops if the watchdog is on)
#   powerprofilesctl set performance     on the laptop: power-saver caps the cores at 2 GHz
# The laptop's CPU (AMD Ryzen AI 9 HX 370, Zen 5 "Strix Point") is not in LIKWID 5.5.2: it uses LIKWID 5.5.2 patched
# for its model, installed in /opt/likwid-5.5.2-strix (source and patch in ~/dev/likwid-5.5.2-strix). Its sbin comes
# first on the PATH too: likwid-perfctr starts the first likwid-accessD of the PATH, and the one of LIKWID 5.5.1 in
# /usr/local/bin does not know this CPU. Elsewhere the likwid-perfctr on the PATH (e.g. a cluster module).
# Checked on the laptop on 2026-12-11 against likwid-bench kernels of known size: FLOPs exact (scalar, AVX2 and
# AVX-512, fast and dense cores), memory bytes within 2% (64 bytes per access), package energy within 3% of the
# amdgpu PPT sensor. The cores' RAPL energy is not used: its sum exceeds the package's.
set -e
export PATH=/opt/likwid-5.5.2-strix/bin:/opt/likwid-5.5.2-strix/sbin:$PATH


# The parameters, as in run_pipeline.sh: the name of the CPU, the threads of the parallel versions, the input (the
# table input/cellmarkfiletable_<input>.txt) and the chromosomes ("full", or the list with its ranges expanded:
# 1-3,X -> 1 2 3 X).
if [ $# -ne 4 ]; then
    echo "usage: ./profile_likwid.sh <cpu name> <threads> <input> <chromosomes>"
    echo "  e.g. ./profile_likwid.sh ryzen_ai_9_hx_370 24 9marks full   (chromosomes: full | 19,21,22,Y | 1-5 | 1-5,9,X)"
    exit 1
fi
cpu=$1
threads=$2
input=$3
selection=$4
case $cpu in ''|*[!A-Za-z0-9._-]*) echo "\"$cpu\": a name has only letters, digits, dots, dashes and underscores"; exit 1 ;; esac
case $threads in ''|0*|*[!0-9]*) echo "\"$threads\": the threads are a whole number, 1 or more (e.g. \$(nproc))"; exit 1 ;; esac
table=input/cellmarkfiletable_$input.txt
test -f $table || { echo "\"$input\": no $table (inputs: $(ls input/cellmarkfiletable_*.txt | sed 's|input/cellmarkfiletable_\(.*\)\.txt|\1|' | tr '\n' ' '))"; exit 1; }
chromosomes=""
if [ "$selection" != "full" ]; then
    for part in ${selection//,/ }; do
        case $part in
            *-*) chromosomes="$chromosomes $(seq -s ' ' ${part%-*} ${part#*-})" ;;
            *)   chromosomes="$chromosomes $part" ;;
        esac
    done
    for chromosome in $chromosomes; do
        grep -q "chr$chromosome\.bam$" $table || { echo "chromosome $chromosome is not in $table"; exit 1; }
    done
fi


# 0. Stop before the first step if LIKWID does not know this CPU, if the NMI watchdog is on, or if a version is not
#    built (./build_tensor.sh cpu <cpu name> builds them).
likwid-perfctr -a 2>&1 | grep -q FLOPS_DP || { echo "$(command -v likwid-perfctr) has no FLOPS_DP group for this CPU"; exit 1; }
test "$(cat /proc/sys/kernel/nmi_watchdog)" = 0 || { echo "the NMI watchdog is on: sudo sysctl kernel.nmi_watchdog=0 (until the next reboot)"; exit 1; }
#    LIKWID skips a counter whose control register is not zero ("ERROR: The selected register PMC0 is in use"), and
#    perf leaves its counters so: stop if a counter of the groups is taken. A forced run clears what perf left
#    (LIKWID zeroes the counters it used when it ends).
for group in FLOPS_DP MEM ENERGY; do
    if likwid-perfctr -c N -g $group true 2>&1 | grep -q 'is in use'; then
        echo "a counter of $group is in use: stop the program using it, or clear what perf left with"
        echo "  likwid-perfctr -f -c N -g $group true"
        exit 1
    fi
done
test -f chromhmm/ChromHMM.jar || { echo "chromhmm/ChromHMM.jar missing: run git submodule update --init"; exit 1; }
test -f implementations/tensor-java/ChromHMM.jar || { echo "implementations/tensor-java/ChromHMM.jar missing: run ./build_tensor.sh cpu $cpu"; exit 1; }
for file in ChromHMM.jar libtensorfb_cpu.so libtensorfb_omp.so libtensorfb_blas.so; do
    test -f implementations/tensor-native/build/$cpu/$file || { echo "implementations/tensor-native/build/$cpu/$file missing: run ./build_tensor.sh cpu $cpu"; exit 1; }
done


# The folder of this profile, out/likwid_<cpu name>_<input>_<date>_<time>, and its record, machine.txt.
run=out/likwid_${cpu}_${input}_$(date +%Y-%m-%d_%H-%M-%S)
mkdir -p out
mkdir $run
echo "--- results in $run"
set +e
{
    echo "command:      ./profile_likwid.sh $*"
    echo "cpu name:     $cpu"
    echo "threads:      $threads"
    echo "input:        $input ($table)"
    echo "chromosomes:  $selection"
    echo "started:      $(date '+%Y-%m-%d %H:%M:%S')"
    echo "host:         $(hostname)"
    echo "git commit:   $(git log -1 --format='%h %cd' --date=short) $(git diff --quiet HEAD -- . ':(exclude)out' || echo '+ uncommitted changes')"
    echo "cpu model:    $(lscpu | sed -n 's/^Model name: *//p' | head -1), $(nproc) CPUs"
    echo "memory:       $(free -g | awk '/^Mem:/ { print $2 " GB" }')"
    echo "likwid:       $(likwid-perfctr -v | head -1) ($(command -v likwid-perfctr))"
    echo "nmi watchdog: $(cat /proc/sys/kernel/nmi_watchdog)"
    echo "power:        profile $(powerprofilesctl get 2> /dev/null || echo -), governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2> /dev/null || echo -), max $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2> /dev/null || echo -) kHz"
    echo
    echo "--- lscpu"; lscpu
    echo "--- likwid-topology"; likwid-topology
    echo "--- java -version"; java -version
    echo "--- the BLAS of tensor-cpp-blas"; ldd implementations/tensor-native/build/$cpu/libtensorfb_blas.so | grep -i blas
    echo "--- git status (uncommitted changes, out/ left out)"; git status --short -- . ':(exclude)out'
} > $run/machine.txt 2>&1
set -e


# The cell-mark table of this profile: every row of the input's table for "full", else the rows of the chosen chromosomes, each once.
if [ "$selection" = "full" ]; then
    cp $table $run/cellmarkfiletable.txt
else
    for chromosome in $(echo $chromosomes | tr ' ' '\n' | sort -u -V); do
        grep "chr$chromosome\.bam$" $table >> $run/cellmarkfiletable.txt
    done
fi
echo "--- chromosomes: $(cut -f3 $run/cellmarkfiletable.txt | sed 's/.*\(chr[^.]*\)\.bam$/\1/' | uniq | tr '\n' ' ')"
echo "--- threads of the parallel versions: $threads"
mkdir $run/java $run/java-p $run/tensor-java $run/tensor-cpp $run/tensor-cpp-omp $run/tensor-cpp-blas $run/tensor-cpp-blas-omp


# One BLAS thread, as in run_pipeline.sh (the parallel versions make their own threads).
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1


# The profile: the whole pipeline once per group. Each run writes the same binary/, model/ and segmentation/ again.
for group in FLOPS_DP MEM ENERGY; do
    echo "=== $group"

    # binarization (ChromHMM's BinarizeBam, the same in every version), with the command of java
    echo "--- binarization"
    likwid-perfctr -c N -g $group -o $run/java/binarize_$group.csv \
        java -Xmx8000M -jar chromhmm/ChromHMM.jar BinarizeBam \
        input/hg19.txt input/bam $run/cellmarkfiletable.txt $run/binary > $run/java/binarize_$group.log 2>&1

    # java: the original ChromHMM, one thread
    echo "--- java"
    likwid-perfctr -c N -g $group -o $run/java/learnmodel_$group.csv \
        java -Xmx8000M -jar chromhmm/ChromHMM.jar LearnModel -d -1 -noimage -init random -nobed -noautoopen \
        $run/binary $run/java/model 8 hg19 > $run/java/learnmodel_$group.log 2>&1
    likwid-perfctr -c N -g $group -o $run/java/segmentation_$group.csv \
        java -Xmx8000M -jar chromhmm/ChromHMM.jar MakeSegmentation \
        $run/java/model/model_8_999.txt $run/binary $run/java/segmentation > $run/java/segmentation_$group.log 2>&1

    # java-p: the original ChromHMM, training on <threads> threads (-p)
    echo "--- java-p"
    likwid-perfctr -c N -g $group -o $run/java-p/learnmodel_$group.csv \
        java -Xmx8000M -jar chromhmm/ChromHMM.jar LearnModel -d -1 -noimage -p $threads -init random -nobed -noautoopen \
        $run/binary $run/java-p/model 8 hg19 > $run/java-p/learnmodel_$group.log 2>&1
    likwid-perfctr -c N -g $group -o $run/java-p/segmentation_$group.csv \
        java -Xmx8000M -jar chromhmm/ChromHMM.jar MakeSegmentation \
        $run/java-p/model/model_8_999.txt $run/binary $run/java-p/segmentation > $run/java-p/segmentation_$group.log 2>&1

    # tensor-java: the tensor kernel in Java, one thread
    echo "--- tensor-java"
    likwid-perfctr -c N -g $group -o $run/tensor-java/learnmodel_$group.csv \
        java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar LearnModel -d -1 -tensor -noimage -init random -nobed -noautoopen \
        $run/binary $run/tensor-java/model 8 hg19 > $run/tensor-java/learnmodel_$group.log 2>&1
    likwid-perfctr -c N -g $group -o $run/tensor-java/segmentation_$group.csv \
        java -Xmx8000M -jar implementations/tensor-java/ChromHMM.jar MakeSegmentation -tensor \
        $run/tensor-java/model/model_8_999.txt $run/binary $run/tensor-java/segmentation > $run/tensor-java/segmentation_$group.log 2>&1

    # tensor-cpp: the C++ kernel, one thread
    echo "--- tensor-cpp"
    likwid-perfctr -c N -g $group -o $run/tensor-cpp/learnmodel_$group.csv \
        java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_cpu.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar LearnModel -d -1 -tensor -noimage -init random -nobed -noautoopen \
        $run/binary $run/tensor-cpp/model 8 hg19 > $run/tensor-cpp/learnmodel_$group.log 2>&1
    likwid-perfctr -c N -g $group -o $run/tensor-cpp/segmentation_$group.csv \
        java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_cpu.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar MakeSegmentation -tensor \
        $run/tensor-cpp/model/model_8_999.txt $run/binary $run/tensor-cpp/segmentation > $run/tensor-cpp/segmentation_$group.log 2>&1

    # tensor-cpp-omp: the C++ kernel on <threads> OpenMP threads
    echo "--- tensor-cpp-omp"
    OMP_NUM_THREADS=$threads likwid-perfctr -c N -g $group -o $run/tensor-cpp-omp/learnmodel_$group.csv \
        java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_omp.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar LearnModel -d -1 -tensor -noimage -init random -nobed -noautoopen \
        $run/binary $run/tensor-cpp-omp/model 8 hg19 > $run/tensor-cpp-omp/learnmodel_$group.log 2>&1
    OMP_NUM_THREADS=$threads likwid-perfctr -c N -g $group -o $run/tensor-cpp-omp/segmentation_$group.csv \
        java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_omp.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar MakeSegmentation -tensor \
        $run/tensor-cpp-omp/model/model_8_999.txt $run/binary $run/tensor-cpp-omp/segmentation > $run/tensor-cpp-omp/segmentation_$group.log 2>&1

    # tensor-cpp-blas: the BLAS kernel (GEMMs), one thread
    echo "--- tensor-cpp-blas"
    OMP_NUM_THREADS=1 likwid-perfctr -c N -g $group -o $run/tensor-cpp-blas/learnmodel_$group.csv \
        java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar LearnModel -d -1 -tensor -noimage -init random -nobed -noautoopen \
        $run/binary $run/tensor-cpp-blas/model 8 hg19 > $run/tensor-cpp-blas/learnmodel_$group.log 2>&1
    OMP_NUM_THREADS=1 likwid-perfctr -c N -g $group -o $run/tensor-cpp-blas/segmentation_$group.csv \
        java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar MakeSegmentation -tensor \
        $run/tensor-cpp-blas/model/model_8_999.txt $run/binary $run/tensor-cpp-blas/segmentation > $run/tensor-cpp-blas/segmentation_$group.log 2>&1

    # tensor-cpp-blas-omp: the BLAS kernel on <threads> OpenMP threads
    echo "--- tensor-cpp-blas-omp"
    OMP_NUM_THREADS=$threads likwid-perfctr -c N -g $group -o $run/tensor-cpp-blas-omp/learnmodel_$group.csv \
        java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar LearnModel -d -1 -tensor -noimage -init random -nobed -noautoopen \
        $run/binary $run/tensor-cpp-blas-omp/model 8 hg19 > $run/tensor-cpp-blas-omp/learnmodel_$group.log 2>&1
    OMP_NUM_THREADS=$threads likwid-perfctr -c N -g $group -o $run/tensor-cpp-blas-omp/segmentation_$group.csv \
        java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/$cpu/libtensorfb_blas.so -Xmx8000M -jar implementations/tensor-native/build/$cpu/ChromHMM.jar MakeSegmentation -tensor \
        $run/tensor-cpp-blas-omp/model/model_8_999.txt $run/binary $run/tensor-cpp-blas-omp/segmentation > $run/tensor-cpp-blas-omp/segmentation_$group.log 2>&1
done
echo "finished:     $(date '+%Y-%m-%d %H:%M:%S')" >> $run/machine.txt
echo "--- done; the table:   python3 summarize_likwid.py $run"
