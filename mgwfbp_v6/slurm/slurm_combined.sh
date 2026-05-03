#!/bin/bash
#SBATCH --job-name=v6-combined
#SBATCH --partition=small
#SBATCH --account=pool_pmalakar
#SBATCH --qos=pool_pmalakar_ra
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --output=v6_combined_%j.out
#SBATCH --error=v6_combined_%j.err

# Combined Stage 1 (build profile) + Stage 2 (compare) in ONE SLURM allocation.
# Both phases run on the SAME nodes, so the network profile built in Stage 1
# matches the nodes Stage 2 measures on.
#
# Overrides via env (no need to edit this file):
#   MODEL          (default: resnet50)
#   BATCH_SIZE     (default: 32)
#   TRIALS         (default: 5)
#   MODES          (default: uncached_vanilla,cached_vanilla,cached_mgwfbp,cached_bypass)
#   COMPARE_BATCHES (default: 20)
#   COMPARE_WARMUP  (default: 5)
#
# Usage:
#   sbatch slurm_combined.sh
#   MODEL=resnet50 BATCH_SIZE=32 TRIALS=10 sbatch slurm_combined.sh

set -e

source $HOME/param_v6_deploy/scripts/setup_env.sh

MODEL=${MODEL:-resnet50}
BATCH_SIZE=${BATCH_SIZE:-32}
TRIALS=${TRIALS:-5}
MODES=${MODES:-uncached_vanilla,cached_vanilla,cached_mgwfbp,cached_bypass}
COMPARE_BATCHES=${COMPARE_BATCHES:-20}
COMPARE_WARMUP=${COMPARE_WARMUP:-5}

# Single-source-of-truth derived values
TOTAL_NP=$(( SLURM_NNODES * SLURM_NTASKS_PER_NODE ))
THREADS=$SLURM_CPUS_PER_TASK
HWTAG="param-${SLURM_NNODES}node"
PROFILE_DIR=$HOME/param_v6_deploy/profiles/${TOTAL_NP}/${MODEL}_bs${BATCH_SIZE}_${HWTAG}
RESULTS_DIR=$HOME/param_v6_deploy/results_${SLURM_JOB_ID}
HOSTFILE=/tmp/v6_combined_hostfile_${SLURM_JOB_ID}

echo "============================================================"
echo "  V6 COMBINED STAGE 1 + STAGE 2"
echo "============================================================"
echo "  job_id      = $SLURM_JOB_ID"
echo "  total_np    = $TOTAL_NP   (nodes=$SLURM_NNODES x tasks/node=$SLURM_NTASKS_PER_NODE)"
echo "  threads     = $THREADS"
echo "  model       = $MODEL"
echo "  batch_size  = $BATCH_SIZE"
echo "  trials      = $TRIALS"
echo "  modes       = $MODES"
echo "  hwtag       = $HWTAG"
echo "  profile_dir = $PROFILE_DIR"
echo "  results_dir = $RESULTS_DIR"
echo "  allocated   = $(scontrol show hostname $SLURM_NODELIST | tr '\n' ' ')"
echo "============================================================"

# Build hostfile ONCE — used by both phases
scontrol show hostname $SLURM_NODELIST | while read host; do
    echo "$host:$SLURM_NTASKS_PER_NODE"
done > $HOSTFILE
echo "Hostfile contents:"
cat $HOSTFILE
echo

cleanup() {
    rm -f $HOSTFILE
}
trap cleanup EXIT

mkdir -p $RESULTS_DIR

# ---------- STAGE 1: build profile ----------
echo "============================================================"
echo "  STAGE 1: build profile"
echo "============================================================"
cd $HOME/param_v6_deploy/scripts

set +e
python build_profiles.py \
    --np $TOTAL_NP \
    --nodes $SLURM_NNODES \
    --hostfile $HOSTFILE \
    --output-dir $HOME/param_v6_deploy \
    --model $MODEL \
    --batch-size $BATCH_SIZE \
    --threads $THREADS \
    --hwtag $HWTAG \
    --measure-batches 10
STAGE1_EXIT=$?
set -e

# Fail-fast: profile must exist with manifest.json
if [ $STAGE1_EXIT -ne 0 ] || [ ! -f "$PROFILE_DIR/manifest.json" ]; then
    echo
    echo "############################################################"
    echo "  STAGE 1 FAILED (exit=$STAGE1_EXIT, manifest missing)"
    echo "  Aborting — NOT proceeding to Stage 2."
    echo "  Check the build_profiles.py output above for LookupValidationError"
    echo "  or other errors.  Profile dir: $PROFILE_DIR"
    echo "############################################################"
    exit 1
fi

echo
echo "Stage 1 OK.  Manifest:"
cat $PROFILE_DIR/manifest.json
echo

# ---------- STAGE 2: compare ----------
echo "============================================================"
echo "  STAGE 2: 4-mode comparison"
echo "============================================================"

python compare.py \
    --profile $PROFILE_DIR \
    --np $TOTAL_NP \
    --nodes $SLURM_NNODES \
    --hostfile $HOSTFILE \
    --output-dir $RESULTS_DIR \
    --threads $THREADS \
    --trials $TRIALS \
    --modes $MODES \
    --batches $COMPARE_BATCHES \
    --warmup $COMPARE_WARMUP

# ---------- Analyze ----------
echo
echo "============================================================"
echo "  ANALYZE"
echo "============================================================"
python analyze.py $RESULTS_DIR

echo
echo "Done."
echo "  Profile : $PROFILE_DIR"
echo "  Results : $RESULTS_DIR"
echo "  Summary : $RESULTS_DIR/comparison_summary.json"
echo "  Stats   : $RESULTS_DIR/analyze_summary.json"
