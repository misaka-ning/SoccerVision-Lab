#!/usr/bin/env bash
set -euo pipefail

monitor=/home/sunteng/codes/rfdetr_yolo/yolo/eval_monitor.py
if [[ ! -f "$monitor" ]]; then
  echo "Evaluation monitor not found: $monitor" >&2
  exit 1
fi

if pgrep -af "python3 $monitor|python $monitor" >/dev/null 2>&1; then
  echo "Evaluation monitor is already running."
  exit 0
fi

display_value=${DISPLAY:-:1}
xauthority_value=${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority}
exec env DISPLAY="$display_value" XAUTHORITY="$xauthority_value" python3 "$monitor"
