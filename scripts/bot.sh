#!/usr/bin/env bash
# Start/stop the Choana voice bot on the Spark (run from the repo root).
#   scripts/bot.sh start [webrtc|eval]   (default webrtc)
#   scripts/bot.sh stop | status | logs
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
PIDFILE=logs/bot.pid
LOG=logs/bot.log

running() { [[ -f $PIDFILE ]] && kill -0 "$(cat $PIDFILE)" 2>/dev/null; }

case "${1:-status}" in
  start)
    running && { echo "already running (pid $(cat $PIDFILE))"; exit 0; }
    transport="${2:-webrtc}"
    nohup .venv/bin/python -m choana.voice.bot -t "$transport" >"$LOG" 2>&1 &
    echo $! >"$PIDFILE"
    for _ in $(seq 1 60); do grep -q "Uvicorn running" "$LOG" 2>/dev/null && break; sleep 1; done
    if grep -q "Uvicorn running" "$LOG"; then
      echo "bot started (pid $(cat $PIDFILE), transport $transport, log $LOG)"
    else
      echo "bot did not come up; last log lines:"; tail -20 "$LOG"; exit 1
    fi
    ;;
  stop)
    if running; then kill "$(cat $PIDFILE)"; sleep 1; echo "bot stopped"; else echo "not running"; fi
    rm -f "$PIDFILE"
    ;;
  status) running && echo "running (pid $(cat $PIDFILE))" || echo "not running" ;;
  logs) tail -f "$LOG" ;;
  *) echo "usage: $0 start [webrtc|eval] | stop | status | logs"; exit 2 ;;
esac
