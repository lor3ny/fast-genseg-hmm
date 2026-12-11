#!/usr/bin/env bash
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
#SBATCH --ntasks=24
#SBATCH --time=00:30:00
#SBATCH --output=out/slurm-%j.log
#SBATCH --partition=acc
#SBATCH --qos=acc_debug
#SBATCH --account=ehpc633
#SBATCH --gres=gpu:1
set -e


# The software: JDK 22+ (java, javac, jar), make, g++ with OpenMP, a CBLAS (OpenBLAS), Python 3 with numpy, numba and
# matplotlib, GNU time (/usr/bin/time), and nvcc for the GPU. On a cluster, load the modules here.
module load intel
module load mkl
module load java-openjdk/22.0.1
module load openblas/0.3.27-gcc
module load python

# An OpenBLAS outside the system folders: tell the Makefile where it is (see BLAS in
# implementations/tensor-native/Makefile). MareNostrum 5's openblas module sets no OPENBLAS_ROOT, so it is set here to
# the folder that `module show openblas/0.3.27-gcc` gives: change both together.
OPENBLAS_ROOT=/apps/ACC/OPENBLAS/0.3.27/GCC
export BLASINCLUDE=$OPENBLAS_ROOT/include BLASLIBS="-L$OPENBLAS_ROOT/lib -Wl,-rpath,$OPENBLAS_ROOT/lib -lopenblas"

# Java: the same version on every machine, Temurin 25.0.5.1 in $HOME/jdk-25, installed once per cluster (see "Java on
# a cluster" in the README; CINECA Leonardo has only openjdk/11). It goes first on the PATH, after the modules, so that
# a module's older Java does not hide it; on a machine without that folder (one with its own JDK 22+), nothing changes.
if [ -d "$HOME/jdk-25/bin" ]; then export PATH="$HOME/jdk-25/bin:$PATH"; fi

# From the repository root (sbatch starts the job in the folder it was called from)
test -f run_pipeline.sh || { echo "run from the repository root"; exit 1; }

# The threads: every CPU of the node given to the job, or every CPU of this machine without SLURM
threads=${SLURM_CPUS_ON_NODE:-$(nproc)}

# Build for this node, then run the pipeline, the threads before the input and the chromosomes
case "$1 $#" in
    "cpu 4"|"gpu 4")
        ./build_tensor.sh $1 $2
        ./run_pipeline.sh $1 $2 $threads $3 $4 ;;
    "both 5")
        ./build_tensor.sh $1 $2 $3
        ./run_pipeline.sh $1 $2 $3 $threads $4 $5 ;;
    *)
        echo "usage: sbatch run_pipeline.sbatch cpu <cpu name> <input> <chromosomes>"
        echo "       sbatch run_pipeline.sbatch gpu <gpu name> <input> <chromosomes>"
        echo "       sbatch run_pipeline.sbatch both <cpu name> <gpu name> <input> <chromosomes>"
        exit 1 ;;
esac
