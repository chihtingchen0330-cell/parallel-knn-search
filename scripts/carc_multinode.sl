#!/bin/bash
# Multi-node MPI on CARC: 8 ranks per node on 1, 2, 4 nodes, gather vs reduce merge
#   sbatch scripts/carc_multinode.sl
#SBATCH --job-name=knn-multi
#SBATCH --account=anakano_429
#SBATCH --partition=main
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=results/slurm-%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc/13.3.0 openmpi/5.0.5 openblas/0.3.28 python/3.11.9
make clean && make
scontrol show hostnames "$SLURM_JOB_NODELIST"

# 10000 queries, so each rank still has real work at 32 ranks
ARGS="-b data/sift/sift_base.fvecs -q data/sift/sift_query.fvecs -k 10"
LOG=results/carc_multinode.log
: > "$LOG"
for rep in 1 2 3; do
    for p in 8 16 32; do
        for r in gather reduce; do
            mpirun -np $p --map-by ppr:8:node --bind-to core \
                ./bin/knn_mpi -r $r -m gemm $ARGS | tee -a "$LOG"
        done
    done
done
python3 tools/parse_results.py "$LOG" -o results/carc_multinode.csv --tag machine=carc