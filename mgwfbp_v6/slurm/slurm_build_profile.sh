#!/bin/bash
#SBATCH --job-name=v6-build-profile
#SBATCH --partition=small
#SBATCH --account=pool_pmalakar
#SBATCH --qos=pool_pmalakar_ra
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:30:00
#SBATCH --output=v6_build_profile_%j.out
#SBATCH --error=v6_build_profile_%j.err

# Stage 1: build the MGWFBP profile (Phase B + Phase C + DP-v1 + Phase D + DP-v2).
# Run this ONCE per (np, model, batch_size, hardware) tuple.  The output
# profile dir is reused by slurm_compare.sh.
#
# Usage: edit --nodes / --ntasks-per-node above for desired np
#   sbatch slurm_build_profile.sh
#
# To override the model or batch size, set env vars before sbatch:
#   MODEL=resnet50 BATCH_SIZE=32 sbatch slurm_build_profile.sh

source $HOME/param_v6_deploy/scripts/setup_env.sh

MODEL=${MODEL:-resnet50}
BATCH_SIZE=${BATCH_SIZE:-32}
HWTAG=${HWTAG:-param-${SLURM_NNODES}node}
NP=$(( $SLURM_NNODES * $SLURM_NTASKS_PER_NODE ))
THREADS=$SLURM_CPUS_PER_TASK

echo "Building profile: model=$MODEL bs=$BATCH_SIZE np=$NP threads=$THREADS hwtag=$HWTAG"
echo "Allocated: $(scontrol show hostname $SLURM_NODELIST | tr '\n' ' ')"

HOSTFILE=/tmp/v6_hostfile_${SLURM_JOB_ID}
scontrol show hostname $SLURM_NODELIST | while read host; do
    echo "$host:$SLURM_NTASKS_PER_NODE"
done > $HOSTFILE
cat $HOSTFILE

cd $HOME/param_v6_deploy/scripts

python build_profiles.py \
    --np $NP \
    --nodes $SLURM_NNODES \
    --hostfile $HOSTFILE \
    --output-dir $HOME/param_v6_deploy \
    --model $MODEL \
    --batch-size $BATCH_SIZE \
    --threads $THREADS \
    --hwtag $HWTAG \
    --measure-batches 10

PROFILE_DIR=$HOME/param_v6_deploy/profiles/$NP/${MODEL}_bs${BATCH_SIZE}_${HWTAG}
echo ""
echo "Profile built at: $PROFILE_DIR"
echo "Manifest:"
cat $PROFILE_DIR/manifest.json
echo ""
echo "Next step: sbatch slurm_compare.sh"

rm -f $HOSTFILE
