#!/bin/bash

cd "$HOME/swamp/Densest-SWAMP/src" || exit 1

export JULIA_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

exec julia --threads=1 run_expts_revised.jl

# Launching
# cd ~/swamp/Densest-SWAMP/src
# chmod +x run_bash.sh
# mkdir -p ../results/journal_rerun
# nohup ./run_expts.sh > ../results/journal_rerun/launcher.log 2>&1 &
