#!/bin/bash
set -u
source ~/miniconda3/etc/profile.d/conda.sh && conda activate horovod
export PATH=$HOME/local/bin:$PATH
export LD_LIBRARY_PATH=$HOME/local/lib:$LD_LIBRARY_PATH
export HOROVOD_CYCLE_TIME=0
export HOROVOD_LOG_LEVEL=info
SCRIPT=/home/vrajb24/static_schedule_verification/train_resnet50_no_barrier.py
OUTDIR=/home/vrajb24/static_schedule_verification/scaling

run_one() {
  local mode="$1"; local np="$2"; local idx="$3"
  local log="$OUTDIR/${mode}_np${np}_${idx}.log"
  export HOROVOD_MGWFBP_CONFIG=/home/vrajb24/mgwfbp_config_resnet50_np${np}.json
  case "$mode" in
    nocache)
      unset HOROVOD_MGWFBP_STATIC_SCHEDULE
      export HOROVOD_CACHE_CAPACITY=0 ;;
    bypass)
      export HOROVOD_MGWFBP_STATIC_SCHEDULE=1
      export HOROVOD_MGWFBP_STATIC_WARMUP=20
      unset HOROVOD_CACHE_CAPACITY ;;
  esac
  timeout 300 mpirun -np "$np" python "$SCRIPT" \
    --batch-size 4 --num-batches 30 --warmup-batches 5 > "$log" 2>&1
  local avg=$(grep "^Avg batch time:" "$log" | grep -oE "[0-9.]+" || echo NA)
  echo "${mode} np=${np} run=${idx}: avg=${avg} ms"
}

for np in 2 4 8; do
  for mode in nocache bypass; do
    for i in 1 2 3 4 5; do
      run_one "$mode" "$np" "$i"
    done
  done
done
