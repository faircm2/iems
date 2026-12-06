#!/bin/bash
#SBATCH --job-name=lbm_cap08_backstep
#SBATCH --partition=genoa
#SBATCH --ntasks=1024
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --mem-per-cpu=6000
#SBATCH --time=30:00:00
#SBATCH --output=lbm_%j.out
#SBATCH --error=lbm_%j.err

# Channel with backward- and forward-facing step (Cap08). Parameters can be overridden via environment variables, e.g. HBS=12 sbatch free_surface_SchanChen_nondim_D3Q15_08_Zhang_Cap08_MPI_bwUniCluster_backstep.sh.

module purge
module load lang/miniforge3
source /opt/eb/milan/software/Miniforge3/24.11.3-0/etc/profile.d/conda.sh
conda activate lbm
PY=/home/fr/fr_jn194/.conda/envs/lbm/bin/python
MPIRUN=/home/fr/fr_jn194/.conda/envs/lbm/bin/mpirun
export OMPI_MCA_pml=ucx

echo "Running with ${SLURM_NTASKS} ranks on ${SLURM_JOB_NUM_NODES} node(s)"

"$MPIRUN" -n ${SLURM_NTASKS} --bind-to core --map-by core \
    "$PY" free_surface_SchanChen_nondim_D3Q15_08_Zhang_Cap08_MPI_bwUniCluster_backstep.py \
        --alpha ${ALPHA:-90} \
        --vf_sigma ${SIGMA:-0.01} \
        --vf_theta ${THETA:-60} \
        --tau_f ${TAUF:-1.0} \
        --multiples ${MULT:-1} \
        --rho_G ${RHOG:-0.01} \
        --rho_L ${RHOL:-10} \
        --periodic_x ${PERIODIC_X:-1} \
        --vf_W ${VFW:-4} \
        --nu ${NU:-2.9e-6} \
        --D ${DD:-1e-3} \
        --fill ${FILL:-38} \
        --h_backstep ${HBS:-25}
