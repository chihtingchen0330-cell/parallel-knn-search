#!/bin/bash
# Single-node scaling on CARC: serial kernels, OpenMP, MPI, hybrid (up to 32 cores)
#   sbatch scripts/carc_node.sl
#SBATCH --job-name=knn-node
#SBATCH --account=anakano_429
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=results/slurm-%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc/13.3.0 openmpi/5.0.5 openblas/0.3.28 python/3.11.9
make clean && make    # build on the compute node, since -march=native depends on the CPU
lscpu | grep "Model name"

ARGS="-b data/sift/sift_base.fvecs -q data/sift/sift_query.fvecs -k 10 -n 1000"
LOG=results/carc_node.log
: > "$LOG"
for rep in 1 2 3; do
    for m in naive blocked gemm; do
        ./bin/knn_serial -m $m $ARGS | tee -a "$LOG"
    done
    for t in 1 2 4 8 16 32; do
        for s in query db; do
            OMP_NUM_THREADS=$t OMP_PROC_BIND=close OMP_PLACES=cores \
                ./bin/knn_omp -s $s -m gemm $ARGS | tee -a "$LOG"
        done
    done
    for p in 1 2 4 8 16 32; do
        for r in gather reduce; do
            mpirun -np $p --bind-to core ./bin/knn_mpi -r $r -m gemm $ARGS | tee -a "$LOG"
        done
    done
    # hybrid: ranks x threads = 32
    for p in 2 4 8 16; do
        t=$((32 / p))
        OMP_NUM_THREADS=$t mpirun -np $p --map-by slot:PE=$t --bind-to core -x OMP_NUM_THREADS \
            ./bin/knn_hybrid -r reduce -m gemm $ARGS | tee -a "$LOG"
    done
done
python3 tools/parse_results.py "$LOG" -o results/carc_node.csv --tag machine=carc