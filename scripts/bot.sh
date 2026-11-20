#!/usr/bin/env bash
# Start/stop Choana on the Spark (run from the repo root).
#   scripts/bot.sh start [gateway|eval|webrtc]   (default gateway)
#     gateway  Choana gateway: web UI + WebRTC sessions (python -m choana.server)
#     eval     Pipecat dev runner for the eval harness (pipecat eval run evals/...)
#     webrtc   Pipecat dev runner with its prebuilt client at /client
#   scripts/bot.sh stop | status | logs
# Extra arguments after the mode are passed to the gateway, e.g. --host 0.0.0.0.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
PIDFILE=logs/bot.pid
LOG=logs/bot.log

running() { [[ -f $PIDFILE ]] && kill -0 "$(cat $PIDFILE)" 2>/dev/null; }

case "${1:-status}" in
  start)
    running && { echo "already running (pid $(cat $PIDFILE))"; exit 0; }
    mode="${2:-gateway}"
    if [[ $mode == gateway ]]; then
      nohup .venv/bin/python -m choana.server "${@:3}" >"$LOG" 2>&1 &
    else
      nohup .venv/bin/python -m choana.voice.bot -t "$mode" >"$LOG" 2>&1 &
    fi
    echo $! >"$PIDFILE"
    for _ in $(seq 1 60); do grep -q "Uvicorn running" "$LOG" 2>/dev/null && break; sleep 1; done
    if grep -q "Uvicorn running" "$LOG"; then
      echo "started (pid $(cat $PIDFILE), mode $mode, log $LOG)"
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
  *) echo "usage: $0 start [gateway|eval|webrtc] [gateway args] | stop | status | logs"; exit 2 ;;
esac
