#!/bin/bash
#SBATCH --job-name=v6-compare
#SBATCH --partition=small
#SBATCH --account=pool_pmalakar
#SBATCH --qos=pool_pmalakar_ra
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --output=v6_compare_%j.out
#SBATCH --error=v6_compare_%j.err

# Stage 2: 4-mode comparison run.
# Reads the profile built by slurm_build_profile.sh and runs interleaved
# trials of {uncached_vanilla, cached_vanilla, cached_mgwfbp, cached_bypass}.
#
# Usage: must match the np/model/bs of the profile you built
#   sbatch slurm_compare.sh
#
# Override modes via env: MODES=cached_vanilla,cached_mgwfbp sbatch slurm_compare.sh

source $HOME/param_v6_deploy/scripts/setup_env.sh

MODEL=${MODEL:-resnet50}
BATCH_SIZE=${BATCH_SIZE:-32}
HWTAG=${HWTAG:-param-${SLURM_NNODES}node}
TRIALS=${TRIALS:-5}
MODES=${MODES:-uncached_vanilla,cached_vanilla,cached_mgwfbp,cached_bypass}
NP=$(( $SLURM_NNODES * $SLURM_NTASKS_PER_NODE ))
THREADS=$SLURM_CPUS_PER_TASK

PROFILE_DIR=$HOME/param_v6_deploy/profiles/$NP/${MODEL}_bs${BATCH_SIZE}_${HWTAG}
if [ ! -f "$PROFILE_DIR/manifest.json" ]; then
    echo "ERROR: profile not found at $PROFILE_DIR"
    echo "Run sbatch slurm_build_profile.sh first."
    exit 1
fi

echo "Comparing: model=$MODEL bs=$BATCH_SIZE np=$NP trials=$TRIALS modes=$MODES"
echo "Profile: $PROFILE_DIR"
echo "Allocated: $(scontrol show hostname $SLURM_NODELIST | tr '\n' ' ')"

HOSTFILE=/tmp/v6_hostfile_${SLURM_JOB_ID}
scontrol show hostname $SLURM_NODELIST | while read host; do
    echo "$host:$SLURM_NTASKS_PER_NODE"
done > $HOSTFILE
cat $HOSTFILE

OUTDIR=$HOME/param_v6_deploy/results_${SLURM_JOB_ID}
mkdir -p $OUTDIR

cd $HOME/param_v6_deploy/scripts

python compare.py \
    --profile $PROFILE_DIR \
    --np $NP \
    --nodes $SLURM_NNODES \
    --hostfile $HOSTFILE \
    --output-dir $OUTDIR \
    --threads $THREADS \
    --trials $TRIALS \
    --modes $MODES

echo ""
echo "Running analyze.py..."
python analyze.py $OUTDIR

echo ""
echo "Results: $OUTDIR"
echo "Summary: $OUTDIR/comparison_summary.json"
echo "Stats:   $OUTDIR/analyze_summary.json"

rm -f $HOSTFILE
