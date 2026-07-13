#!/bin/bash
#SBATCH --job-name=mgwfbp-demo
#SBATCH --partition=small
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=12         # 4 ranks x 12 = 48 CPUs = full node (QOS requires >=48/node,
                                   # and holding the whole node keeps co-tenants off)
#SBATCH --time=00:20:00
#SBATCH --output=mgwfbp-demo_%j.log

# MODE: vanilla | mgwfbp | bypass   (pass with: sbatch --export=ALL,MODE=bypass job_mgwfbp.sh)
MODE=${MODE:-mgwfbp}
MODEL=${MODEL:-simple}
NP=$((SLURM_JOB_NUM_NODES * 4))

# --- environment (Param Sanganak: miniforge3 + Intel MPI) ---
. $HOME/miniforge3/etc/profile.d/conda.sh
conda activate horovod
export LD_LIBRARY_PATH=$HOME/miniforge3/envs/horovod/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$HOME/miniforge3/envs/horovod/x86_64-conda-linux-gnu/lib:$LD_LIBRARY_PATH
export OMP_NUM_THREADS=6           # 6 compute threads/rank; the other CPUs stay free
                                   # for Horovod's background (coordination) thread

# --- fusion mode ---
CFG=$PWD/mgwfbp_config_${MODEL}.json
unset HOROVOD_MGWFBP_CONFIG HOROVOD_MGWFBP_STATIC_SCHEDULE
if [ "$MODE" != "vanilla" ]; then
    export HOROVOD_MGWFBP_CONFIG=$CFG           # MG-WFBP fusion on
fi
if [ "$MODE" = "bypass" ]; then
    export HOROVOD_MGWFBP_STATIC_SCHEDULE=1     # record -> vote -> arm -> replay
    export HOROVOD_MGWFBP_STATIC_WARMUP=10
    export HOROVOD_LOG_LEVEL=info               # prints the "ARMED" line
fi
# NOTE: never set HOROVOD_FUSION_THRESHOLD=0 with MG-WFBP (fused groups need the buffer).

# --- hostfile from the allocation, 4 ranks per node ---
HOSTFILE=/tmp/hosts_$SLURM_JOB_ID
scontrol show hostnames "$SLURM_JOB_NODELIST" | sed 's/$/:4/' > "$HOSTFILE"

echo "MODE=$MODE MODEL=$MODEL np=$NP nodes=$SLURM_JOB_NUM_NODES"
mpirun -np "$NP" -f "$HOSTFILE" python train_simple.py \
    --model "$MODEL" --batch-size 32 --num-batches 20 --warmup-batches 5
rm -f "$HOSTFILE"
