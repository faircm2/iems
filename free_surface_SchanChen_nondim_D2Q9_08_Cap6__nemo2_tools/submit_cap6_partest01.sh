#!/bin/bash
# Submits the Cap6 parameter test (11 single-core jobs: base, xi, Kf, tau_f, pressure tolerance; N100, 40,000 iterations each, time limit 8 h) to NEMO2.
# Run ONCE from a new folder that holds the four files:
#   free_surface_SchanChen_nondim_D2Q9_08_Cap6.py  plotter_2d.py  run_cap6_partest01.py  submit_cap6_partest01.sh
# Results: cap6_partest01/ (cap6p_<tag>_stats.csv, cap6p_<tag>_it<iteration>.npz, cap6p_<tag>.log)

PY=/home/fr/fr_jn194/.conda/envs/lbm/bin/python

for F in free_surface_SchanChen_nondim_D2Q9_08_Cap6.py plotter_2d.py run_cap6_partest01.py; do
    [ -f "$F" ] || { echo "STOP: $F is not in this folder"; exit 1; }
done
[ -d cap6_partest01 ] && { echo "STOP: cap6_partest01 exists - rename or delete it first"; exit 1; }
"$PY" run_cap6_partest01.py prepare || { echo "STOP: prepare failed"; exit 1; }
for NAME in $(cat cap6_partest01/runs.txt); do
    TAG=${NAME:6}
    J=$(sbatch --parsable <<EOT
#!/bin/bash
#SBATCH --job-name=c6p_$TAG
#SBATCH --partition=genoa
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=3000
#SBATCH --time=08:00:00
#SBATCH --output=cap6_partest01/slurm_%j.out
export OMP_NUM_THREADS=1
$PY $NAME.py > cap6_partest01/$NAME.log 2>&1
EOT
)
    echo "submitted job $J ($NAME)"
done

sleep 5
echo "=== squeue (state, reason)"
squeue -u "$USER" -o "%.12i %.12j %.8T %.10M %.6D %R" | grep -E "JOBID|c6p_"
