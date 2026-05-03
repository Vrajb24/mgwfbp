#!/bin/bash
#SBATCH --job-name=v6-combined-quick
#SBATCH --partition=small
#SBATCH --account=pool_pmalakar
#SBATCH --qos=pool_pmalakar_ra
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:45:00
#SBATCH --output=v6_combined_quick_%j.out
#SBATCH --error=v6_combined_quick_%j.err

# QUICK TEST variant of slurm_combined.sh — same combined Stage 1 + Stage 2
# pipeline, np=8, but with REDUCED trials/batches to verify the wiring
# end-to-end fast.
#
# Defaults relative to slurm_combined.sh:
#   TRIALS         = 2  (vs 5)
#   COMPARE_BATCHES= 5  (vs 20)
#   COMPARE_WARMUP = 5  (unchanged — must be >= WARMUP_SKIP=3)
#   measure-batches= 5  (vs 10; >3 so backward profile not empty)
#
# Same env-var overrides as slurm_combined.sh are honored.

set -e

source $HOME/param_v6_deploy/scripts/setup_env.sh

MODEL=${MODEL:-resnet50}
BATCH_SIZE=${BATCH_SIZE:-32}
TRIALS=${TRIALS:-2}
MODES=${MODES:-uncached_vanilla,cached_vanilla,cached_mgwfbp,cached_bypass}
COMPARE_BATCHES=${COMPARE_BATCHES:-5}
COMPARE_WARMUP=${COMPARE_WARMUP:-5}
MEASURE_BATCHES=${MEASURE_BATCHES:-5}

TOTAL_NP=$(( SLURM_NNODES * SLURM_NTASKS_PER_NODE ))
THREADS=$SLURM_CPUS_PER_TASK
HWTAG="param-${SLURM_NNODES}node-quick"
PROFILE_DIR=$HOME/param_v6_deploy/profiles/${TOTAL_NP}/${MODEL}_bs${BATCH_SIZE}_${HWTAG}
RESULTS_DIR=$HOME/param_v6_deploy/results_${SLURM_JOB_ID}
HOSTFILE=/tmp/v6_combined_quick_hostfile_${SLURM_JOB_ID}

echo "============================================================"
echo "  V6 COMBINED QUICK TEST (np=$TOTAL_NP, $TRIALS trials, $COMPARE_BATCHES timed batches)"
echo "============================================================"
echo "  job_id      = $SLURM_JOB_ID"
echo "  total_np    = $TOTAL_NP"
echo "  threads     = $THREADS"
echo "  model       = $MODEL"
echo "  batch_size  = $BATCH_SIZE"
echo "  trials      = $TRIALS"
echo "  modes       = $MODES"
echo "  meas batches= $MEASURE_BATCHES"
echo "  cmp batches = $COMPARE_BATCHES (+ $COMPARE_WARMUP warmup)"
echo "  hwtag       = $HWTAG"
echo "  profile_dir = $PROFILE_DIR"
echo "  results_dir = $RESULTS_DIR"
echo "  allocated   = $(scontrol show hostname $SLURM_NODELIST | tr '\n' ' ')"
echo "============================================================"

scontrol show hostname $SLURM_NODELIST | while read host; do
    echo "$host:$SLURM_NTASKS_PER_NODE"
done > $HOSTFILE
echo "Hostfile contents:"
cat $HOSTFILE
echo

cleanup() { rm -f $HOSTFILE; }
trap cleanup EXIT

mkdir -p $RESULTS_DIR

# ---------- STAGE 1 ----------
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
    --measure-batches $MEASURE_BATCHES
STAGE1_EXIT=$?
set -e

if [ $STAGE1_EXIT -ne 0 ] || [ ! -f "$PROFILE_DIR/manifest.json" ]; then
    echo
    echo "############################################################"
    echo "  STAGE 1 FAILED (exit=$STAGE1_EXIT, manifest missing)"
    echo "  Aborting — NOT proceeding to Stage 2."
    echo "############################################################"
    exit 1
fi

echo
echo "Stage 1 OK.  Manifest:"
cat $PROFILE_DIR/manifest.json
echo

# ---------- STAGE 2 ----------
echo "============================================================"
echo "  STAGE 2: 4-mode comparison (quick)"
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
echo "Done (quick)."
echo "  Profile : $PROFILE_DIR"
echo "  Results : $RESULTS_DIR"
