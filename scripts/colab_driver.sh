#!/bin/bash
# WSL: runs a job list on a Colab GPU VM (via the `colab` CLI), brings the
# results back and stops the VM, but only once they are downloaded intact:
# if they cannot be, it leaves the VM running (and says so) rather than lose them.
#   bash scripts/colab_driver.sh SESSION GPU JOBS N PACKAGE_DIR OUT_DIR
# PACKAGE_DIR holds code.tgz (git archive of rlpd, scripts, tests,
# requirements.txt) and assets.tgz (the runs/.../step_*.pt files the jobs'
# flags name, at those paths). JOBS has one "name|seed|flags" line per run
# (python -m rlpd.train flags; --seed, --run_name and --log_dir are added).
# Reuses SESSION if it exists, else creates it with --gpu GPU. Polls every 5
# minutes (which keeps the session alive), downloads results.tgz to OUT_DIR
# when every job is done, or a partial one on a failure or after MAX_HOURS
# (default 12). NEW_ATTEMPTS (default 10) bounds the tries to create the
# session (Colab refuses a second GPU session on some accounts). Each driver
# keeps its own colab session state in OUT, so parallel drivers cannot
# overwrite each other's records.
S=$1; GPU=$2; JOBS=$3; N=$4; P=$5; OUT=$6; MAX_HOURS=${MAX_HOURS:-12}; NEW_ATTEMPTS=${NEW_ATTEMPTS:-10}
HERE=$(cd "$(dirname "$0")" && pwd)
D=$OUT/exec_$S
mkdir -p "$D"
# How nvidia-smi names the GPU of each --gpu type (G4 is an RTX PRO 6000).
case "$GPU" in G4) GPU_NAME="RTX PRO 6000" ;; *) GPU_NAME=$GPU ;; esac
# A wrapper on PATH, since `timeout colab ...` would bypass a shell function.
COLAB_BIN=$(command -v colab || echo "$HOME/.local/bin/colab")
[ -x "$COLAB_BIN" ] || { echo "no colab CLI found"; exit 1; }
printf '#!/bin/bash
exec %s --config %s "$@"
' "$COLAB_BIN" "$OUT/colab_state.json" > "$D/colab"
chmod +x "$D/colab"
export PATH="$D:$PATH"
cat > "$D/status.py" <<'PY'
import os, subprocess
def read(name):
    try:
        return open(os.path.join("/content/w", name)).read()
    except FileNotFoundError:
        return ""
done = read("done.txt").splitlines()
setup = read("setup.log")
print("DONE", len(done))
print("FAILED", sum(not line.endswith(" exit 0") for line in done))
print("SETUP", "done" if "SETUP DONE" in setup else "failed" if "SETUP FAILED" in setup else "running")
# Every queue on the VM (run.log, and run_<suffix>.log for any extra queue
# started later with `colab_vm.sh run JOBS N SUFFIX`) must have finished.
queues = [f for f in os.listdir("/content/w") if f.startswith("run") and f.endswith(".log")]
print("ALL", int("run.log" in queues and all("ALL DONE" in read(f) for f in queues)))
print(subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; uptime",
                     shell=True, capture_output=True, text=True).stdout)
PY
cat > "$D/setup.py" <<PY
import subprocess
subprocess.Popen("cd /content/w && sed -i 's/\r\$//' colab_vm.sh && nohup bash colab_vm.sh setup > /dev/null 2>&1 &", shell=True)
print("setup started")
PY
cat > "$D/start.py" <<PY
import subprocess
subprocess.Popen("cd /content/w && nohup bash colab_vm.sh run jobs.txt $N > /dev/null 2>&1 &", shell=True)
print("run started")
PY
cat > "$D/mkdir.py" <<PY
import subprocess
print(subprocess.run("mkdir -p /content/w && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && nproc && free -g | head -2", shell=True, capture_output=True, text=True).stdout)
PY
# Packing a large batch takes longer than one exec may last, so it runs in
# the background and packstate.py reports when its parts are ready.
cat > "$D/pack.py" <<PY
import subprocess
subprocess.Popen("cd /content/w && nohup bash colab_vm.sh pack results.tgz > pack.log 2>&1 &", shell=True)
print("pack started")
PY
cat > "$D/packstate.py" <<'PY'
import glob, os, subprocess
busy = subprocess.run("pgrep -fc '^(tar -czf|split -b)'", shell=True, capture_output=True, text=True).stdout.strip() or "0"
print("BUSY", busy)
print("PARTS", " ".join(sorted(os.path.basename(p) for p in glob.glob("/content/w/results.tgz.part*"))))
print("WHOLE", int(os.path.exists("/content/w/results.tgz")))
PY
cat > "$D/tail.py" <<PY
import subprocess
print(subprocess.run("cd /content/w && tail -n 5 setup.log run.log 2>/dev/null; cat done.txt 2>/dev/null; for f in logs/*.log; do grep -l Traceback \$f; done 2>/dev/null | head -3 | xargs -r tail -n 15", shell=True, capture_output=True, text=True).stdout)
PY

X() { for attempt in 1 2 3 4 5 6; do reply=$(timeout 200 colab exec -s "$S" --timeout 150 -f "$1" < /dev/null 2>&1); echo "$reply" | grep -q "Connection was lost" || { echo "$reply"; return 0; }; sleep 15; done; echo "GAVE UP $1"; return 1; }
up1() { for attempt in 1 2 3; do timeout 900 colab upload -s "$S" "$1" "$2" < /dev/null > /dev/null 2>&1 && return 0; sleep 10; done; echo "FAILED upload $1"; return 1; }
# Large files go up as 50 MB parts (the CLI fails on big ones); setup joins them.
up() {
  if [ "$(stat -c %s "$1")" -le 50000000 ]; then up1 "$1" "$2"; return; fi
  rm -rf "$D/split" && mkdir -p "$D/split" && split -b 50M -d -a 2 "$1" "$D/split/$(basename "$2").part"
  for part in "$D"/split/*; do up1 "$part" "$(dirname "$2")/$(basename "$part")" || return 1; done
}
# Packs on the VM (waiting up to an hour), downloads the parts and checks the
# archive; returns nonzero if any step fails.
fetch() {
  X "$D/pack.py" | tail -1
  for check in $(seq 1 60); do
    sleep 60
    state=$(X "$D/packstate.py")
    busy=$(echo "$state" | awk '/^BUSY/ {print $2}'); whole=$(echo "$state" | awk '/^WHOLE/ {print $2}')
    parts=$(echo "$state" | awk '/^PARTS/ {$1=""; print}')
    [ "$busy" = "0" ] && [ "$whole" = "0" ] && [ -n "${parts// /}" ] && break
    parts=""
  done
  [ -n "${parts// /}" ] || { echo "$(date +%T) FAILED pack"; return 1; }
  rm -rf "$OUT/parts" && mkdir -p "$OUT/parts"
  for part in $parts; do
    timeout 1800 colab download -s "$S" "/content/w/$part" "$OUT/parts/$part" < /dev/null > /dev/null 2>&1 \
      || { echo "$(date +%T) FAILED download $part"; return 1; }
  done
  cat "$OUT"/parts/results.tgz.part* > "$OUT/$1" && gzip -t "$OUT/$1" \
    || { echo "$(date +%T) FAILED archive check"; return 1; }
  rm -rf "$OUT/parts"; echo "$(date +%T) downloaded $OUT/$1 ($(du -h "$OUT/$1" | cut -f1))"
}
finish() {
  echo "$(date +%T) $1"
  for attempt in 1 2 3; do
    if fetch "${2:-results_partial.tgz}"; then
      timeout 120 colab stop -s "$S" < /dev/null; echo "$(date +%T) stopped $S"; exit "${3:-1}"
    fi
    sleep 300
  done
  echo "$(date +%T) RESULTS NOT DOWNLOADED: leaving $S running so they are not lost"; exit 1
}

# ATTACH=1 skips creating, uploading, setup and starting: it only waits for
# the jobs already running on SESSION, then packs, downloads and stops it
# (to give a running batch a new MAX_HOURS without restarting its jobs).
if [ -n "${ATTACH:-}" ]; then echo "$(date +%T) attached to $S"; else
if ! timeout 120 colab sessions < /dev/null 2>&1 | grep -q "$S"; then
  for attempt in $(seq 1 "$NEW_ATTEMPTS"); do
    timeout 300 colab new -s "$S" --gpu "$GPU" < /dev/null > "$D/new.out" 2>&1; tail -n 1 "$D/new.out"
    X "$D/mkdir.py" | grep -q "$GPU_NAME" && break
    sleep 120
  done
fi
X "$D/mkdir.py" | grep -q "$GPU_NAME" || { echo "$(date +%T) no $GPU session"; timeout 120 colab stop -s "$S" < /dev/null; exit 1; }
echo "$(date +%T) session $S: $(X "$D/mkdir.py" | grep -v 'new version\|colab update\|silence this' | tr '\n' ' ')"
for f in "$P/code.tgz" "$P/assets.tgz" "$HERE/colab_vm.sh"; do up "$f" "/content/w/$(basename "$f")" || finish "FAILED upload"; done
up "$JOBS" /content/w/jobs.txt || finish "FAILED upload"
X "$D/setup.py" | tail -1
for attempt in $(seq 1 40); do
  sleep 30
  status=$(X "$D/status.py")
  echo "$status" | grep -q "^SETUP done" && break
  echo "$status" | grep -q "^SETUP failed" && { X "$D/tail.py"; finish "SETUP FAILED"; }
done
echo "$status" | grep -q "^SETUP done" || finish "SETUP TIMED OUT"
echo "$(date +%T) setup done"
X "$D/start.py" | tail -1
fi
total=$(grep -c . "$JOBS")
deadline=$(( $(date +%s) + MAX_HOURS * 3600 ))
while true; do
  sleep 300
  status=$(X "$D/status.py")
  # Stop it anyway, in case only the local record was lost and the VM still runs.
  echo "$status" | grep -q "appears to be lost\|Session not found" && { echo "$(date +%T) SESSION LOST"; timeout 120 colab stop -s "$S" < /dev/null; exit 1; }
  done_count=$(echo "$status" | awk '/^DONE/ {print $2}'); failed=$(echo "$status" | awk '/^FAILED/ {print $2}')
  echo "$(date +%T) ${done_count:-?}/$total done, ${failed:-?} failed | $(echo "$status" | grep -v '^[A-Z]* ' | tr '\n' ' ')"
  [ "${failed:-0}" -gt 0 ] 2>/dev/null && X "$D/tail.py" | sed 's/^/  vm| /'
  if echo "$status" | grep -q "^ALL 1"; then finish "ALL DONE" results.tgz 0; fi
  [ "$(date +%s)" -gt "$deadline" ] && finish "TIME LIMIT ($MAX_HOURS h)"
done
