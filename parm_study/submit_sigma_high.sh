#!/bin/bash
# Study 8, high-sigma extension: where does the simulation break down? sigma 0.4, 0.5, 0.7.
# Same set-up as submit_sigma.sh (tau_f 1.0, tau_g 0.65, vf_W 4, theta 60, fill 38), 48001 iterations, 2048 ranks.
# usage on NEMO2:  bash parm_study/submit_sigma_high.sh      (DRY=1 only prints)
source "$(dirname "${BASH_SOURCE[0]}")/submit_lib.sh"
MAXITER=${MAXITER:-48001}
TIME=${TIME:-12:00:00}
DUMP=${DUMP:-250}
N=${N:-2048}
for s in 0.4 0.5 0.7; do
    sub "s8_sigma_${s}" $N $TIME STUDY_LEAN=1 STUDY_NORING=1 SIGMA=$s STUDY_MAXITER=$MAXITER STUDY_DUMP_EVERY=$DUMP
done
