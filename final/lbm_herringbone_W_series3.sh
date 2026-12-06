#!/bin/bash
#SBATCH --job-name=lbm_Wseries3
#SBATCH --partition=genoa
#SBATCH --ntasks=512
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --mem-per-cpu=6000
#SBATCH --time=06:00:00
#SBATCH --array=0-3%2
#SBATCH --exclude=n4102
#SBATCH --signal=B:USR1@180
#SBATCH --output=lbm_Wseries3_%A_%a.out
#SBATCH --error=lbm_Wseries3_%A_%a.err

# Herringbone run, third interface-width series with the amplitude monitor: one array task per W.
# Submit from the workspace folder with: sbatch lbm_herringbone_W_series3.sh
WLIST=(11 13 15 16)
W=${WLIST[$SLURM_ARRAY_TASK_ID]}
SOLVER=free_surface_SchanChen_nondim_D3Q15_08_Zhang_Cap08_MPI_bwUniCluster_herringbone_idealised.py
OUT=lbm_Wseries3_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out

module purge
module load lang/miniforge3
source /opt/eb/milan/software/Miniforge3/24.11.3-0/etc/profile.d/conda.sh
conda activate lbm
PY=/home/fr/fr_jn194/.conda/envs/lbm/bin/python
MPIRUN=/home/fr/fr_jn194/.conda/envs/lbm/bin/mpirun
export OMPI_MCA_pml=ucx
export PYTHONUNBUFFERED=1

# geometry (read by the solver)
export D_ND=64
export XN=736
export TP=4.9
export XS=1.0

# amplitude monitor (steady_amplitude.py)
export AMP_CUTOFF=0.05
export AMP_STRIDE=10
export AMP_BATCH=20000
export AMP_NBATCH=4
export AMP_START=40000

echo "W series 3 (amplitude monitor): array task ${SLURM_ARRAY_TASK_ID}, W = ${W}, ${SLURM_NTASKS} ranks"

# move an older output folder with the same W aside
mkdir -p old_runs
for d in FreesurfaceImages/*_W${W}_xs1.0_*_x100*; do
    [ -d "$d" ] && mv "$d" "old_runs/W${W}_x100_before_series3_$(date +%m%d%H%M%S)"
done

"$MPIRUN" -n ${SLURM_NTASKS} --bind-to core --map-by core \
    "$PY" "$SOLVER" \
        --alpha 90 --vf_sigma 0.1 --vf_theta 60 --tau_f 0.6 --multiples 100 \
        --rho_G 0.01 --rho_L 10 --periodic_x 1 --vf_W ${W} --nu 1e-6 --D 1.2e-3 --fill 9.4 --h_backstep 15 &
MPI_PID=$!

# shortly before the time limit: stop the run so that the summary line is still written
trap 'echo "WATCHDOG: time limit close, stopping the run"; kill -TERM $MPI_PID' USR1

# watchdog: stop the run at the first NaN in the log
while kill -0 $MPI_PID 2>/dev/null; do
    sleep 20
    if grep -aq -E "Ma=nan|max\|u\|=nan" "$OUT"; then
        echo "WATCHDOG: NaN found in the log, stopping the run"
        kill -TERM $MPI_PID
        sleep 15
        kill -KILL $MPI_PID 2>/dev/null
        break
    fi
done
wait $MPI_PID 2>/dev/null

LAST=$(grep -a '^iter' "$OUT" | grep -av 'nan' | tail -n 1)
FIRST=$(grep -a '^iter' "$OUT" | grep -a -m1 'nan')
echo "W=${W} x100 amplitude monitor job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} | last finite: ${LAST} | first nan: ${FIRST:-none}" >> W_series_summary.txt
