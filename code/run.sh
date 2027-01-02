#!/bin/bash
# The whole test, in order. Needs: pip install -r requirements.txt, RUN=<an empty folder outside git>, MUJOCO_GL=egl. About 8 hours on 4 processor cores, no graphics card.
# Results are opened only once. To repeat the test: copy the folder without .git, empty results/, then run git init and commit.
set -e; cd "$(dirname "$0")"; export MUJOCO_GL=${MUJOCO_GL:-egl} OMP_NUM_THREADS=1; P=${PYTHON:-python}
case $1 in
models) $P model.py data 1400; for s in 1 2 3; do OMP_NUM_THREADS=4 $P model.py train $s 8000; OMP_NUM_THREADS=4 $P own.py $s 6000; done;;
practice) $P round.py make P; $P round.py make PC; $P round.py practice; $P round.py practice2; $P real_get.py; $P real.py practice;;
# from here on the plan has to be frozen
round1) $P round.py make 1; $P round.py open 1;;      # also round 2a
round2b) $P round.py make 2; $P round.py open 2;;
round2c) $P real.py test;;
verdict) $P round.py verdict;;
*) echo "models, practice, round1, round2b, round2c or verdict"; exit 1;;
esac
