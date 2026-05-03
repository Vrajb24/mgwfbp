#!/bin/bash
# Source this before running build_profiles.py, compare.py, or any mpirun:
#   source ~/param_v6_deploy/scripts/setup_env.sh
#
# Adapted for Param Sanganak (IIT Kanpur HPC):
# - Correct Intel MPI module
# - miniforge3 (not miniconda3)
# - PMI library for SLURM/Intel MPI integration
# - LD_LIBRARY_PATH includes conda's x86_64 lib for GLIBCXX_3.4.30

# Intel MPI on Param Sanganak
module purge 2>/dev/null
module load hpc/compilers/intel/2025/mpi/2021.16 2>/dev/null

# Conda (miniforge3, env=horovod)
if [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
    . "$HOME/miniforge3/etc/profile.d/conda.sh"
fi
conda activate horovod

# PMI library (required for Intel MPI + SLURM, otherwise singletons)
export I_MPI_PMI_LIBRARY=/usr/lib64/libpmi2.so

# Library paths
export LD_LIBRARY_PATH=$HOME/miniforge3/envs/horovod/x86_64-conda-linux-gnu/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$HOME/miniforge3/envs/horovod/lib:$LD_LIBRARY_PATH

# Verify
echo "Python:  $(which python)"
echo "MPI:     $(which mpirun)"
echo "Horovod: $(python -c 'import horovod; print(horovod.__version__)' 2>/dev/null || echo 'NOT FOUND')"
