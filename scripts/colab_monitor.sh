#!/bin/bash
# WSL: watches job runners already started on a Colab session (by
# scripts/colab_driver.sh, or by `colab_vm.sh run JOBS N TAG`), and when every
# one has logged ALL DONE (or after MAX_HOURS, default 12) packs and downloads
# the run folders to OUT, then always stops the session.
#   bash scripts/colab_monitor.sh SESSION OUT TAG...    (TAG "-" is the untagged runner)
# COLAB_CONFIG names the session's colab state file when it is not the default.
S=$1; OUT=$2; shift 2; TAGS="$*"; MAX_HOURS=${MAX_HOURS:-12}
D=$OUT/monitor_$S
mkdir -p "$D"
COLAB_BIN=$(command -v colab || echo "$HOME/.local/bin/colab")
[ -x "$COLAB_BIN" ] || { echo "no colab CLI found"; exit 1; }
printf '#!/bin/bash\nexec %s %s "$@"\n' "$COLAB_BIN" "${COLAB_CONFIG:+--config $COLAB_CONFIG}" > "$D/colab"
chmod +x "$D/colab"
export PATH="$D:$PATH"
cat > "$D/status.py" <<PY
import os, subprocess
def read(name):
    try:
        return open(os.path.join("/content/w", name)).read()
    except FileNotFoundError:
        return ""
for tag in "$TAGS".split():
    suffix = "" if tag == "-" else "_" + tag
    done = read(f"done{suffix}.txt").splitlines()
    failed = sum(not line.endswith(" exit 0") for line in done)
    print(f"RUNNER {tag} done {len(done)} failed {failed} all {int('ALL DONE' in read(f'run{suffix}.log'))}")
print(subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; uptime",
                     shell=True, capture_output=True, text=True).stdout)
PY
cat > "$D/pack.py" <<PY
import subprocess
print(subprocess.run("cd /content/w && bash \$([ -f /content/w/colab_vm2.sh ] && echo colab_vm2.sh || echo colab_vm.sh) pack results.tgz", shell=True, capture_output=True, text=True).stdout)
PY

X() { for attempt in 1 2 3 4 5 6; do reply=$(timeout 200 colab exec -s "$S" --timeout 150 -f "$1" < /dev/null 2>&1); echo "$reply" | grep -q "Connection was lost" || { echo "$reply"; return 0; }; sleep 15; done; echo "GAVE UP $1"; return 1; }
fetch() {
  parts=$(X "$D/pack.py" | grep -o 'results.tgz.part[0-9]*')
  rm -rf "$OUT/parts" && mkdir -p "$OUT/parts"
  for part in $parts; do
    timeout 1800 colab download -s "$S" "/content/w/$part" "$OUT/parts/$part" < /dev/null > /dev/null 2>&1 \
      || { echo "$(date +%T) FAILED download $part"; return 1; }
  done
  [ -n "$parts" ] && cat "$OUT"/parts/results.tgz.part* > "$OUT/$1" && rm -rf "$OUT/parts" \
    && echo "$(date +%T) downloaded $OUT/$1 ($(du -h "$OUT/$1" | cut -f1))" || echo "$(date +%T) FAILED download"
}
finish() { echo "$(date +%T) $1"; fetch "${2:-results_partial.tgz}"; timeout 120 colab stop -s "$S" < /dev/null; echo "$(date +%T) stopped $S"; exit "${3:-1}"; }

deadline=$(( $(date +%s) + MAX_HOURS * 3600 ))
n_runners=$(echo $TAGS | wc -w)
while true; do
  status=$(X "$D/status.py")
  if echo "$status" | grep -q "appears to be lost\|Session not found"; then
    echo "$(date +%T) SESSION LOST"; timeout 120 colab stop -s "$S" < /dev/null; exit 1
  fi
  echo "$(date +%T) $(echo "$status" | grep -v '^$' | tr '\n' ' ')"
  [ "$(echo "$status" | grep -c '^RUNNER .* all 1$')" -eq "$n_runners" ] && finish "ALL DONE" results.tgz 0
  [ "$(date +%s)" -gt "$deadline" ] && finish "TIME LIMIT ($MAX_HOURS h)"
  sleep 300
done
