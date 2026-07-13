# Running MG-WFBP + bypass on Param Sanganak — quick start

Everything here uses the four files in this directory:
`simple_model.py` (a small CNN) · `train_simple.py` (the driver) ·
`make_config.py` (quick-start config generator) · `job_mgwfbp.sh` (SLURM job).

## 1. One-time setup: environment + build

```bash
# environment (miniforge3, NOT miniconda; Intel MPI comes from the cluster modules)
. $HOME/miniforge3/etc/profile.d/conda.sh
conda activate horovod
export LD_LIBRARY_PATH=$HOME/miniforge3/envs/horovod/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$HOME/miniforge3/envs/horovod/x86_64-conda-linux-gnu/lib:$LD_LIBRARY_PATH
```

Build the fork (from the repo root; PyTorch target only, direct CMake — do **not**
`pip install -e .`):

```bash
mkdir -p build_direct && cd build_direct
CMAKE_POLICY_VERSION_MINIMUM=3.5 cmake .. -DHOROVOD_WITH_PYTORCH=1 -DHOROVOD_WITH_MPI=1 \
    -DHOROVOD_WITHOUT_TENSORFLOW=1 -DHOROVOD_WITHOUT_MXNET=1 -DHOROVOD_WITHOUT_GLOO=1
make -j pytorch
cp horovod/torch/mpi_lib_v2*.so \
   $(python -c "import horovod.torch, os; print(os.path.dirname(horovod.torch.__file__))")/
```

If CMake picks up conda's flatbuffers headers (a `VerifyField` signature error), temporarily
rename `$CONDA_PREFIX/include/flatbuffers` during the build. Verify the build:
`nm -C .../mpi_lib_v2*.so | grep MGWFBP` should list the MG-WFBP symbols.
(`hvd.init()` aborts on the **login node** — no PMI server; that's expected. It works under SLURM.)

## 2. Generate an MG-WFBP config

```bash
cd examples/param_sanganak
python make_config.py --model simple --group-mb 16      # -> mgwfbp_config_simple.json
```

The JSON maps every gradient tensor to a `group_id`; Horovod will fuse only within groups.
`make_config.py` packs tensors greedily in reverse parameter order — good enough to try the
mechanism. (Optimal groupings come from the offline profiling + DP pipeline described in the
thesis; the runtime doesn't care which produced the file.)

## 3. Run

Three modes, same script — only environment variables differ:

```bash
# vanilla Horovod (reference)
sbatch --export=ALL,MODE=vanilla job_mgwfbp.sh

# MG-WFBP fusion
sbatch --export=ALL,MODE=mgwfbp  job_mgwfbp.sh

# MG-WFBP + static-schedule bypass
sbatch --export=ALL,MODE=bypass  job_mgwfbp.sh
```

What the modes set:

| mode | environment |
|---|---|
| vanilla | (nothing) |
| mgwfbp | `HOROVOD_MGWFBP_CONFIG=<config.json>` |
| bypass | + `HOROVOD_MGWFBP_STATIC_SCHEDULE=1`, `HOROVOD_MGWFBP_STATIC_WARMUP=10`, `HOROVOD_LOG_LEVEL=info` |

For a bypass run, look for these lines in the job log — they confirm the mechanism engaged:

```
MG-WFBP static schedule: ENABLED, warmup_target=10 ...
MG-WFBP static schedule: ARMED (cross-rank sync) after ...
```

After arming, the ranks replay the recorded fusion schedule locally and skip the per-cycle
negotiation entirely. Give the run enough batches for warmup + measurement (the job script's
5 + 20 is plenty).

## 4. The four rules that matter

1. **Request the full node's CPUs** (`ntasks-per-node × cpus-per-task = 48`) even if compute
   uses fewer threads — the QOS requires it, and it keeps other jobs off your nodes.
2. **Leave headroom for the background thread**: don't run 48 compute threads on a 48-core
   node (the job script uses 4 ranks × 6 OMP threads). A starved coordination thread destroys
   vanilla/mgwfbp scaling — that's the thesis's contention result.
3. **Never set `HOROVOD_FUSION_THRESHOLD=0`** with MG-WFBP — fused groups need the default
   64 MB fusion buffer (setting it to 0 segfaults in `MemcpyInFusionBuffer`).
4. **Let jobs exit cleanly** (no `HOROVOD_FORCE_EXIT`); profiler CSVs flush at teardown.

## 5. Optional: the built-in profiler

`export SIMPLEPROF_PREFIX=$PWD/sp` before `mpirun` → per-rank CSVs on one wall-clock axis:
`sp.rank<R>.compute.csv` (FWD/BWD/OPT, if the driver records them), `sp.rank<R>.negotiate.csv`
(one row per coordination cycle, `kind=negotiate` vs `kind=synth` after arming) and
`sp.rank<R>.allreduce.csv` (`start_ns,dur_ns,bytes,n_tensors,group_id` — the real data
movement, attributable per MG-WFBP group). Overhead is <1% at the recommended layout.
