#!/bin/bash
# ===========================================================================
#  Horovod demo launcher for Param Sanganak (SLURM batch script)
# ---------------------------------------------------------------------------
#  A SLURM batch script has TWO parts:
#    (A) the "#SBATCH" header  -> read by the scheduler BEFORE anything runs,
#                                 to decide what hardware to give you.
#    (B) the body (plain bash) -> runs ONCE, on the first allocated node,
#                                 after the scheduler grants the resources.
#
#  Submit it with:   sbatch run.sh
#  Watch it with:    squeue -u $USER          (ST column: PD=pending, R=running)
#  Read result in:   hvd_demo_<jobid>.out
# ===========================================================================


# ========================= (A) SLURM HEADER ================================
# Every "#SBATCH" line is a directive to the scheduler. They MUST appear
# before the first real command. (To the shell they look like comments, which
# is why they start with '#', but SLURM reads them specially.)

# ---- Standard SLURM parameters (portable to any SLURM cluster) ------------

#SBATCH --job-name=hvd_demo

#SBATCH --nodes=2

#SBATCH --ntasks-per-node=4

#SBATCH --cpus-per-task=12

#SBATCH --time=00:20:00

#SBATCH --output=hvd_demo_%j.out

#SBATCH --error=hvd_demo_%j.err

#SBATCH --partition=small

#SBATCH --account=<account_name>

#SBATCH --qos=<pool>

#SBATCH --mem-per-cpu=3800M


# ========================= (B) SCRIPT BODY ================================
# From here down it is an ordinary bash script running on the first node of
# your allocation. SLURM has also set helper variables we use below:
#   $SLURM_NNODES          = number of nodes           (2)
#   $SLURM_NTASKS          = total ranks               (8)
#   $SLURM_NTASKS_PER_NODE = ranks per node            (4)
#   $SLURM_CPUS_PER_TASK   = cores per rank            (12)
#   $SLURM_NODELIST        = the nodes you were given  (e.g. cn[101-102])
#   $SLURM_JOB_ID          = this job's numeric id

set -e
#      ^ "exit immediately if any command fails". Without this, a failed
#        module load or conda activate would be ignored and mpirun would
#        launch into a broken environment. Fail loud, fail early.

# ---- 1. Build the software environment ------------------------------------

module purge
#      ^ unload every module inherited from your login shell, so the job
#        starts from a known-clean state (no surprise conflicting versions).

module load hpc/compilers/intel/2025/mpi/2021.16
#      ^ load THE Intel MPI that Horovod was compiled against. The MPI used to
#        launch must match the one Horovod was built with, or ranks won't talk.
#        (Note: it is "hpc/compilers/intel/2025/mpi/2021.16" on Param, NOT the
#        "oneapi/mpi/latest" name you see in generic tutorials.)

source "$HOME/miniforge3/etc/profile.d/conda.sh"
#      ^ make the `conda` command available inside this non-interactive shell.

conda activate horovod
#      ^ activate the conda env that contains Python 3.11, PyTorch 2.1.2 (CPU)
#        and the custom-built Horovod. This puts the right `python` on PATH.

export I_MPI_PMI_LIBRARY=/usr/lib64/libpmi2.so
#      ^ *** THE SINGLE MOST IMPORTANT LINE ON PARAM. ***
#        PMI is the handshake that lets Intel MPI, when launched under SLURM,
#        DISCOVER the other ranks. Without it, each `python train.py` boots up
#        thinking it is alone (np=1) -> you would see the setup line print
#        "1 node: {host: 1}" once PER process instead of one combined
#        "8 ranks across 2 nodes" line. Everything else can be perfect and the
#        run is still silently broken if this is missing.

export LD_LIBRARY_PATH="$HOME/miniforge3/envs/horovod/x86_64-conda-linux-gnu/lib:$HOME/miniforge3/envs/horovod/lib:$LD_LIBRARY_PATH"
#      ^ point the dynamic loader at the conda toolchain's libstdc++ so the
#        Horovod .so finds a new-enough GLIBCXX (3.4.30). Without it, importing
#        horovod fails with a "GLIBCXX_3.4.30 not found" symbol error.

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
#      ^ tell each PyTorch process to use exactly the cores SLURM reserved for
#        it (12). This is the value train.py reads in torch.set_num_threads().
#        Without it, all 4 ranks on a node would each grab 48 cores and thrash.

export HOROVOD_CYCLE_TIME=0
#      ^ Horovod's tensor-fusion cycle timer (ms). 0 = default behavior with no
#        extra artificial batching delay before each allreduce.

# ---- 2. Turn the SLURM allocation into a hostfile mpirun can read ----------

HOSTFILE=/tmp/hostfile_${SLURM_JOB_ID}
#      ^ a unique temp path per job (the job id keeps concurrent jobs from
#        clobbering each other's hostfile). We use /tmp on purpose -- writing
#        it into the output dir caused a file-copy clash in earlier runs.

scontrol show hostname "$SLURM_NODELIST" > "$HOSTFILE"
#      ^ expand the compact nodelist (e.g. "cn[101-102]") into one hostname
#        per line and save it. mpirun reads this list to know which machines
#        to start processes on.

# ---- 3. Launch one process (rank) per task, correctly placed --------------

echo "Launching ${SLURM_NTASKS} ranks (${SLURM_NTASKS_PER_NODE}/node) on: $(paste -sd, "$HOSTFILE")"
#      ^ a friendly log line so the .out file records the scale and node list.

mpirun -envall \
    -np ${SLURM_NTASKS} \
    -ppn ${SLURM_NTASKS_PER_NODE} \
    -f "$HOSTFILE" \
    python train.py --model resnet50 --batch-size 32 --num-batches 30
#   mpirun starts all the ranks and wires them into one MPI group:
#     -envall  : export ALL the env vars we set above to every rank. (Param's
#                Intel MPI needs -envall; the usual "-genvall" does NOT work here.)
#     -np      : TOTAL number of ranks to start (8).
#     -ppn     : ranks PER node (4) -> forces correct placement (4 on each node,
#                not 8 crammed onto one). Pairs with the PMI line above.
#     -f       : the hostfile from step 2.
#   Then every rank runs the same `python train.py ...`; Horovod inside the
#   script is what makes those 8 processes cooperate as one training job.

rm -f "$HOSTFILE"
#      ^ tidy up the temp hostfile now that mpirun has finished.

echo "Done."
#      ^ marks the end of the run in the .out file.