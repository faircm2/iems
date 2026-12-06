#!/bin/bash
#SBATCH --job-name=lbm_herringbone
#SBATCH --partition=genoa
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --mem-per-cpu=6000
#SBATCH --time=30:00:00
#SBATCH --output=lbm_%j.out
#SBATCH --error=lbm_%j.err

# Herringbone channel (Cap08). Parameters can be overridden via environment variables, e.g. VFW=14 sbatch free_surface_SchanChen_nondim_D3Q15_08_Zhang_Cap08_MPI_bwUniCluster_herringbone_idealised.sh.

module purge
module load lang/miniforge3
source /opt/eb/milan/software/Miniforge3/24.11.3-0/etc/profile.d/conda.sh
conda activate lbm
PY=/home/fr/fr_jn194/.conda/envs/lbm/bin/python
MPIRUN=/home/fr/fr_jn194/.conda/envs/lbm/bin/mpirun
export OMPI_MCA_pml=ucx

echo "Running with ${SLURM_NTASKS} ranks on ${SLURM_JOB_NUM_NODES} node(s)"

export D_ND=64
"$MPIRUN" -n ${SLURM_NTASKS} --bind-to core --map-by core \
    "$PY" free_surface_SchanChen_nondim_D3Q15_08_Zhang_Cap08_MPI_bwUniCluster_herringbone_idealised.py \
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
        --D ${DD:-1.2e-3} \
        --fill ${FILL:-12} \
        --h_backstep ${HBS:-15}
