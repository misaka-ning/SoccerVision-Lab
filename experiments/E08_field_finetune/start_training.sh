#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PY=${FOOTBALL_TRAIN_PYTHON:-/home/misaka/.local/share/vision-studio/gpu-runtime/bin/python}
EXTRA=()
if [[ $# -eq 1 && $1 == --resume ]]; then EXTRA=(--resume)
elif [[ $# -ne 0 ]]; then echo '用法：start_training.sh [--resume]' >&2; exit 2; fi
RUN=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["run"])' "$HERE/LOCAL_READY.json")
exec 9>"$HERE/.launch.lock"
flock -n 9 || { echo '另一个 E08 启动器正在工作。' >&2; exit 1; }
if [[ -f "$RUN/runner.pid" ]]; then
  read -r PID < "$RUN/runner.pid"
  if [[ $PID =~ ^[0-9]+$ ]] && kill -0 "$PID" 2>/dev/null && [[ -r /proc/$PID/cmdline ]] && tr '\0' ' ' < "/proc/$PID/cmdline" | grep -Fq "$HERE/e08.py train"; then
    echo "E08训练已存在 PID=$PID；请查看 status.sh。" >&2; exit 1
  fi
fi
# Run the full launch guard synchronously so a rejected job is not reported as submitted.
"$PY" "$HERE/e08.py" train --run "$RUN" "${EXTRA[@]}" --dry-run > /dev/null
LOG="$RUN/train_console_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
nohup "$PY" -u "$HERE/e08.py" train --run "$RUN" "${EXTRA[@]}" > "$LOG" 2>&1 < /dev/null 9>&- &
PID=$!
printf '%s\n' "$PID" > "$RUN/runner.pid"
printf '%s\n' "$LOG" > "$RUN/latest_console.txt"
echo "已提交 E08 球场微调 PID=$PID；请用 status.sh 确认实际状态。"
echo "日志：$LOG"
echo "查看状态：bash $HERE/status.sh"
