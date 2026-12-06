#!/bin/bash
# Submits the first D3Q15 Inamuro (2004) run (lattice 200 x 50 x 50, 48,004 iterations as in the script, time limit 4 days, one single-core job) to NEMO2.
# Run ONCE from a new folder that holds the five files:
#   free_surface_SchanChen_nondim_D3Q15_1.py  lbm_plotter.py  profiler_class.py  run_D3Q15_inamuro01.py  submit_D3Q15_inamuro01.sh
# Results: d3q15_results01/ (progress.csv with the time per 100 iterations, d3q15_inamuro01_it<iteration>.npz, slurm_<job>.out), log d3q15_results01/d3q15_inamuro01.log

PY=/home/fr/fr_jn194/.conda/envs/lbm/bin/python

for F in free_surface_SchanChen_nondim_D3Q15_1.py lbm_plotter.py profiler_class.py run_D3Q15_inamuro01.py; do
    [ -f "$F" ] || { echo "STOP: $F is not in this folder"; exit 1; }
done
[ -d d3q15_results01 ] && { echo "STOP: d3q15_results01 exists - rename or delete it first"; exit 1; }
"$PY" run_D3Q15_inamuro01.py prepare || { echo "STOP: prepare failed"; exit 1; }
J=$(sbatch --parsable <<EOT
#!/bin/bash
#SBATCH --job-name=D3Q15inamuro01
#SBATCH --partition=genoa
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=6000
#SBATCH --time=4-00:00:00
#SBATCH --output=d3q15_results01/slurm_%j.out
export OMP_NUM_THREADS=1
$PY d3q15_inamuro01.py > d3q15_results01/d3q15_inamuro01.log 2>&1
EOT
)
echo "submitted job $J (d3q15_inamuro01)"

sleep 5
echo "=== squeue (state, reason)"
squeue -u "$USER" -o "%.12i %.12j %.8T %.10M %.6D %R"
