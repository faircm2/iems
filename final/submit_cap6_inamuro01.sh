#!/bin/bash
# Submits the first Cap6 run (Inamuro Cahn-Hilliard model alone, no Zhang force / wall condition; variants a = N100 and b = N300) to NEMO2 as two single-core jobs, time limit 1 day each.
# Run ONCE from a new folder that holds the four files:
#   free_surface_SchanChen_nondim_D2Q9_08_Cap6.py  plotter_2d.py  run_cap6_inamuro01.py  submit_cap6_inamuro01.sh
# Results: cap6_results01/ (cap6a_N100_it<iteration>.npz, _stats.csv, .log)

PY=/home/fr/fr_jn194/.conda/envs/lbm/bin/python

for F in free_surface_SchanChen_nondim_D2Q9_08_Cap6.py plotter_2d.py run_cap6_inamuro01.py; do
    [ -f "$F" ] || { echo "STOP: $F is not in this folder"; exit 1; }
done
[ -d cap6_results01 ] && { echo "STOP: cap6_results01 exists - rename or delete it first"; exit 1; }
"$PY" run_cap6_inamuro01.py prepare || { echo "STOP: prepare failed"; exit 1; }
for NAME in $(cat cap6_results01/runs.txt); do
    V=${NAME:4:1}
    J=$(sbatch --parsable <<EOT
#!/bin/bash
#SBATCH --job-name=cap6inamuro01$V
#SBATCH --partition=genoa
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=4000
#SBATCH --time=1-00:00:00
#SBATCH --output=cap6_results01/slurm_%j.out
export OMP_NUM_THREADS=1
$PY $NAME.py > cap6_results01/$NAME.log 2>&1
EOT
)
    echo "submitted job $J ($NAME)"
done

sleep 5
echo "=== squeue (state, reason)"
squeue -u "$USER" -o "%.12i %.12j %.8T %.10M %.6D %R"
