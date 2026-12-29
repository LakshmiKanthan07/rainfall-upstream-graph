# waits for free memory, resumes after crashes; finished configs and seeds are kept
PY=python
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
free_gb() { g=$(powershell -NoProfile -c '[int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB)' | tr -d '\r'); echo "${g:-0}"; }
for name in $(for y in 2015 2014 2013 2012 2011; do echo rolling_${y}_up rolling_${y}_base; done); do
  C=configs/$name.yaml; done_flag=experiments/$name/.done; fails=0
  while [ ! -f $done_flag ]; do
    if [ "$(free_gb)" -lt 7 ]; then sleep 60; continue; fi
    echo "=== $name start $(date)"
    { { [ -f experiments/$name/processed.npz ] || $PY -u run.py preprocess --config $C; } &&
      $PY -u run.py train --config $C --resume &&
      $PY -u run.py evaluate --config $C --unlock-test && touch $done_flag; } && continue
    fails=$((fails+1)); echo "=== $name failed $fails $(date)"
    # a half-written processed.npz must not be reused
    grep -q "BadZipFile\|EOFError" <(tail -5 experiments/rolling/run.log) && rm -f experiments/$name/processed.npz
    [ $fails -ge 15 ] && { echo "GAVE UP on $name"; exit 1; }
    sleep 120
  done
done
echo ALL DONE
