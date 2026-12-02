#!/bin/bash
# Runs on a Colab VM (driven by scripts/colab_driver.sh), in /content/w:
#   bash colab_vm.sh setup          unpack code.tgz and assets.tgz, install requirements
#   bash colab_vm.sh run JOBS N [TAG]   run the "name|seed|flags" lines of JOBS, N at a time
#                                   (with TAG, logging to run_TAG.log and done_TAG.txt, so
#                                   several job lists can run side by side)
#   bash colab_vm.sh pack NAME      tar the new run folders and logs into NAME.partNNN (200 MB parts)
# setup.log and run.log end with SETUP DONE / ALL DONE (or SETUP FAILED); each
# finished job appends "name seed exit <code>" to done.txt. Uploads arrive as
# FILE.partNN pieces when large (the colab CLI fails on big files); setup
# joins them first.
cd /content/w || exit 1
case "$1" in
setup)
  {
    for parts in $(ls *.part[0-9][0-9] 2>/dev/null | sed 's/\.part[0-9][0-9]$//' | sort -u); do
      cat "$parts".part[0-9][0-9] > "$parts" && rm "$parts".part[0-9][0-9]
    done
    tar -xzf code.tgz && tar -xzf assets.tgz || { echo "SETUP FAILED: unpack"; exit 1; }
    sed -i 's/\r$//' requirements.txt
    # Colab's own torch is kept; the rest pinned as in requirements.txt.
    pip install -q "numpy>=2.0" tqdm tensorboard imageio imageio-ffmpeg "gymnasium>=1.4,<2" \
      "robosuite==1.5.1" "mujoco>=3.3,<3.4" h5py huggingface_hub scipy pytest \
      || { echo "SETUP FAILED: pip"; exit 1; }
    python scripts/setup_robosuite.py || { echo "SETUP FAILED: robosuite settings"; exit 1; }
    python -c "import torch, robosuite, mujoco; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0)); print('robosuite', robosuite.__version__, 'mujoco', mujoco.__version__)"
    nproc; free -g | head -2
    echo "SETUP DONE"
  } > setup.log 2>&1
  ;;
run)
  JOBS=$2; N=$3; SUFFIX=${4:+_$4}
  mkdir -p logs
  # One core per run for the simulator; the networks run on the GPU.
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
  {
    sed -i 's/\r$//' "$JOBS"
    running=0
    while IFS='|' read -r name seed flags; do
      [ -z "$name" ] && continue
      # A crashed run is retried once from scratch (its log as _try2); runs
      # on a shared Colab GPU have crashed with illegal memory accesses.
      ( python -m rlpd.train $flags --seed=$seed --run_name=$name --log_dir=runs > logs/${name}_s$seed.log 2>&1
        code=$?
        if [ $code -ne 0 ]; then
          python -m rlpd.train $flags --seed=$seed --run_name=$name --log_dir=runs > logs/${name}_s${seed}_try2.log 2>&1
          code=$?
        fi
        echo "$name $seed exit $code" >> done$SUFFIX.txt ) &
      echo "$(date +%T) start $name $seed"
      running=$((running + 1))
      if [ "$running" -ge "$N" ]; then wait -n; running=$((running - 1)); fi
    done < "$JOBS"
    wait
    echo "ALL DONE"
  } > run$SUFFIX.log 2>&1
  ;;
pack)
  # The run folders made on this VM (not the assets' corrector runs), and
  # logs, in parts small enough for `colab download`.
  rm -f "$2".part*
  new_runs=$(comm -23 <(find runs -mindepth 1 -maxdepth 1 -type d | sort) <(tar -tzf assets.tgz | cut -d/ -f1-2 | sort -u))
  tar -czf "$2" $new_runs logs done*.txt run*.log 2>/dev/null
  split -b 200M -d -a 3 "$2" "$2.part" && rm "$2"
  ls "$2".part*
  ;;
esac
