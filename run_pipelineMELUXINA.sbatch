#!/bin/bash -l
# The benchmark as one SLURM job: builds the versions on the node they run on (./build_tensor.sh), then runs the
# pipeline (./run_pipeline.sh) with every CPU of the node as threads. Submit from the repository root, with the
# arguments of run_pipeline.sh except the threads:
#   sbatch run_pipeline.sbatch cpu  <cpu name>            <input> <chromosomes>
#   sbatch run_pipeline.sbatch gpu  <gpu name>            <input> <chromosomes>
#   sbatch run_pipeline.sbatch both <cpu name> <gpu name> <input> <chromosomes>
# e.g.   sbatch run_pipeline.sbatch cpu epyc9654 9marks full
#        sbatch --gres=gpu:1 --partition=<gpu partition> run_pipeline.sbatch both epyc7763 a100 9marks full
# Without SLURM it does the same on this machine, with all its CPUs (nproc):
#   ./run_pipeline.sbatch both zen5-hx370 rtx4060 9marks full

#SBATCH --job-name=genseg-benchmark
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=01:00:00
#SBATCH --output=out/slurm-%j.log
#SBATCH --partition=gpu
#SBATCH --qos=default 
#SBATCH --account=p201236
#SBATCH --gres=gpu:1
set -e


# The software: JDK 22+ (java, javac, jar), make, g++ with OpenMP, a CBLAS (OpenBLAS), Python 3 with numpy, numba and
# matplotlib, GNU time (/usr/bin/time), and nvcc for the GPU. On a cluster, load the modules here, e.g.
# module load gcc openblas python cuda
# An OpenBLAS outside the system folders: tell the Makefile where it is (see BLAS in
# implementations/tensor-native/Makefile), e.g.
# export BLASINCLUDE=$OPENBLAS_ROOT/include BLASLIBS="-L$OPENBLAS_ROOT/lib -lopenblas"

# Java: the same version on every machine, Temurin 25.0.5.1 in $HOME/jdk-25, installed once per cluster (see "Java on
# a cluster" in the README; CINECA Leonardo has only openjdk/11). It goes first on the PATH, after the modules, so that
module load env/release   # MeluXina's default software environment; pin the version once you know it, e.g. env/release/2024.1
module load Java/23.0.2 || { module list; module spider Java/23.0.2; exit 1; }
module load numba
module load matplotlib
module load FlexiBLAS || { module spider FlexiBLAS; exit 1; }
module load time/1.9-GCCcore-14.2.0
export BLASINCLUDE=$EBROOTFLEXIBLAS/include/flexiblas BLASLIBS="-L$EBROOTFLEXIBLAS/lib -Wl,-rpath,$EBROOTFLEXIBLAS/lib -lflexiblas"

# From the repository root (sbatch starts the job in the folder it was called from)
test -f run_pipeline.sh || { echo "run from the repository root"; exit 1; }

# The threads: as many as the CPUs asked for above (--cpus-per-task=24), or every CPU of this machine without SLURM.
# Not SLURM_CPUS_ON_NODE: MeluXina gives the job the whole node, so it counts all its 128 hardware threads.
threads=${SLURM_CPUS_PER_TASK:-$(nproc)}

# The pipeline on the first <threads> physical cores only (CPUs 0-63 are the cores, 64-127 their SMT twins). Without
# it every program sees the whole node: the JVMs size their GC and JIT threads for 128 CPUs and the kernel spreads
# the threads over all 128. With it nproc, the JVMs, OpenMP and numba all see <threads> CPUs.
cores=0-$((threads-1))

# The OpenMP threads: one per physical core, on neighbouring cores. The logs then show where each OpenMP thread runs
# (OMP_DISPLAY_AFFINITY) and which BLAS FlexiBLAS loads (FLEXIBLAS_VERBOSE), and the SLURM log the CPUs of the job.
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_DISPLAY_AFFINITY=true FLEXIBLAS_VERBOSE=1
echo "threads $threads, cores $cores, SLURM_CPUS_PER_TASK $SLURM_CPUS_PER_TASK, SLURM_CPUS_ON_NODE $SLURM_CPUS_ON_NODE"
taskset -cp $$

# Build for this node, then run the pipeline, the threads before the input and the chromosomes
case "$1 $#" in
    "cpu 4"|"gpu 4")
        ./build_tensor.sh $1 $2
        taskset -c $cores ./run_pipeline.sh $1 $2 $threads $3 $4 ;;
    "both 5")
        ./build_tensor.sh $1 $2 $3
        taskset -c $cores ./run_pipeline.sh $1 $2 $3 $threads $4 $5 ;;
    *)
        echo "usage: sbatch run_pipeline.sbatch cpu <cpu name> <input> <chromosomes>"
        echo "       sbatch run_pipeline.sbatch gpu <gpu name> <input> <chromosomes>"
        echo "       sbatch run_pipeline.sbatch both <cpu name> <gpu name> <input> <chromosomes>"
        exit 1 ;;
esac
